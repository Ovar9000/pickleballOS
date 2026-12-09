//! Pure-Rust AVX2+FMA3 inference engine for `MicroBallNet` (NHWC depthwise-separable FPN).
//!
//! Optimizations:
//! - All BatchNorm layers folded into Conv weights/biases at export time.
//! - Hidden widths `(c1, c2, c3, c4)` are multiples of 8 for full AVX2 `f32x8` utilization.
//! - **L2-cache vertical strip fusion** for full-resolution Stage 1 (`stem -> s1.dw -> s1.pw`)
//!   and Decoder Stage 1 (`upsample_add -> up1.dw -> up1.pw -> head`), eliminating ~95 MB/frame
//!   of intermediate DRAM traffic and scaling cleanly across CPU cores.
//! - Coarse Rayon row-band parallelism (no per-row scheduling overhead; sequential on tiny crops).

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::yuv_frontend::CandidateC;

const MAGIC: &[u8; 4] = b"PBM1";
const STRIP_H: usize = 16;

#[derive(Clone, Debug)]
struct PwLayer {
    cin: usize,
    cout: usize,
    // Stored as [cin][cout] (contiguous cout = multiple of 8 for AVX2 FMA)
    w: Vec<f32>,
    b: Vec<f32>,
}

#[derive(Clone, Debug)]
struct DwLayer {
    c: usize,
    stride: usize,
    // Stored as [9][c] (contiguous c = multiple of 8)
    w: Vec<f32>,
    b: Vec<f32>,
}

#[derive(Clone, Debug)]
struct DwPwBlock {
    dw: DwLayer,
    pw: PwLayer,
    residual: bool,
}

#[derive(Clone, Debug)]
pub struct MicroBallWeights {
    pub in_ch: usize,
    pub c1: usize,
    pub c2: usize,
    pub c3: usize,
    pub c4: usize,

    stem_pw: PwLayer,
    s1: DwPwBlock,
    s2_down: DwPwBlock,
    s2_res: DwPwBlock,
    s3_down: DwPwBlock,
    s3_res: DwPwBlock,
    s4_down: DwPwBlock,
    s4_res1: DwPwBlock,
    s4_res2: DwPwBlock,

    up3_lat: PwLayer,
    up3_ref: DwPwBlock,
    up2_lat: PwLayer,
    up2_ref: DwPwBlock,
    up1_lat: PwLayer,
    up1_ref: DwPwBlock,

    // Head: [3][c1]
    head_w: Vec<f32>,
    head_b: [f32; 3],
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32_vec<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn read_pw<R: Read>(r: &mut R, cin: usize, cout: usize) -> Result<PwLayer, String> {
    let w_oc = read_f32_vec(r, cout * cin)?;
    let b = read_f32_vec(r, cout)?;
    let mut w = vec![0.0f32; cin * cout];
    for oc in 0..cout {
        for ic in 0..cin {
            w[ic * cout + oc] = w_oc[oc * cin + ic];
        }
    }
    Ok(PwLayer { cin, cout, w, b })
}

fn read_dw<R: Read>(r: &mut R, c: usize, stride: usize) -> Result<DwLayer, String> {
    let w_c9 = read_f32_vec(r, c * 9)?;
    let b = read_f32_vec(r, c)?;
    let mut w = vec![0.0f32; 9 * c];
    for ch in 0..c {
        for k in 0..9 {
            w[k * c + ch] = w_c9[ch * 9 + k];
        }
    }
    Ok(DwLayer { c, stride, w, b })
}

fn read_dwpw<R: Read>(
    r: &mut R,
    cin: usize,
    cout: usize,
    stride: usize,
    residual: bool,
) -> Result<DwPwBlock, String> {
    let dw = read_dw(r, cin, stride)?;
    let pw = read_pw(r, cin, cout)?;
    Ok(DwPwBlock { dw, pw, residual })
}

impl MicroBallWeights {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != MAGIC {
            return Err(format!("invalid magic {:?}, expected {:?}", magic, MAGIC));
        }
        let in_ch = read_u32(&mut f)? as usize;
        let c1 = read_u32(&mut f)? as usize;
        let c2 = read_u32(&mut f)? as usize;
        let c3 = read_u32(&mut f)? as usize;
        let c4 = read_u32(&mut f)? as usize;
        for &c in &[c1, c2, c3, c4] {
            if c == 0 || c % 8 != 0 {
                return Err(format!("channel width {c} must be a positive multiple of 8"));
            }
        }

        let stem_pw = read_pw(&mut f, in_ch, c1)?;
        let s1 = read_dwpw(&mut f, c1, c1, 1, true)?;
        let s2_down = read_dwpw(&mut f, c1, c2, 2, false)?;
        let s2_res = read_dwpw(&mut f, c2, c2, 1, true)?;
        let s3_down = read_dwpw(&mut f, c2, c3, 2, false)?;
        let s3_res = read_dwpw(&mut f, c3, c3, 1, true)?;
        let s4_down = read_dwpw(&mut f, c3, c4, 2, false)?;
        let s4_res1 = read_dwpw(&mut f, c4, c4, 1, true)?;
        let s4_res2 = read_dwpw(&mut f, c4, c4, 1, true)?;

        let up3_lat = read_pw(&mut f, c4, c3)?;
        let up3_ref = read_dwpw(&mut f, c3, c3, 1, true)?;
        let up2_lat = read_pw(&mut f, c3, c2)?;
        let up2_ref = read_dwpw(&mut f, c2, c2, 1, true)?;
        let up1_lat = read_pw(&mut f, c2, c1)?;
        let up1_ref = read_dwpw(&mut f, c1, c1, 1, true)?;

        let head_w = read_f32_vec(&mut f, 3 * c1)?;
        let head_b_vec = read_f32_vec(&mut f, 3)?;
        let head_b = [head_b_vec[0], head_b_vec[1], head_b_vec[2]];

        Ok(Self {
            in_ch,
            c1,
            c2,
            c3,
            c4,
            stem_pw,
            s1,
            s2_down,
            s2_res,
            s3_down,
            s3_res,
            s4_down,
            s4_res1,
            s4_res2,
            up3_lat,
            up3_ref,
            up2_lat,
            up2_ref,
            up1_lat,
            up1_ref,
            head_w,
            head_b,
        })
    }
}

pub struct MicroBallEngine {
    pub weights: MicroBallWeights,
    pool: Option<ThreadPool>,
    num_threads: usize,
    // Reusable activation buffers (resized only when HxW grows)
    f1: Vec<f32>,
    f2: Vec<f32>,
    f3: Vec<f32>,
    f4: Vec<f32>,
    tmp1: Vec<f32>, // only needs h2*w2*c1 (4x smaller thanks to strip fusion!)
    tmp2: Vec<f32>,
    tmp3: Vec<f32>,
    tmp4: Vec<f32>,
    pub out_nhwc: Vec<f32>,
    pub crop_buf: Vec<f32>,
    pub last_h: usize,
    pub last_w: usize,
    pub last_off_x: f32,
    pub last_off_y: f32,
}

impl MicroBallEngine {
    pub fn new(weights: MicroBallWeights, num_threads: usize) -> Self {
        let eff_threads = if num_threads == 0 {
            // Cap auto-threads at 4: avoids SMT/L3 thrashing on 16-thread CPUs while keeping peak throughput.
            rayon::current_num_threads().clamp(1, 4)
        } else {
            num_threads
        };
        let pool = if eff_threads == 1 {
            None
        } else {
            ThreadPoolBuilder::new().num_threads(eff_threads).build().ok()
        };
        Self {
            weights,
            pool,
            num_threads: eff_threads,
            f1: Vec::new(),
            f2: Vec::new(),
            f3: Vec::new(),
            f4: Vec::new(),
            tmp1: Vec::new(),
            tmp2: Vec::new(),
            tmp3: Vec::new(),
            tmp4: Vec::new(),
            out_nhwc: Vec::new(),
            crop_buf: Vec::new(),
            last_h: 0,
            last_w: 0,
            last_off_x: 0.0,
            last_off_y: 0.0,
        }
    }

    fn ensure_bufs(&mut self, h: usize, w: usize) {
        let wts = &self.weights;
        let h2 = h / 2;
        let w2 = w / 2;
        let h4 = h / 4;
        let w4 = w / 4;
        let h8 = h / 8;
        let w8 = w / 8;

        let n1 = h * w * wts.c1;
        let n1_half = h2 * w2 * wts.c1;
        let n2 = h2 * w2 * wts.c2;
        let n3 = h4 * w4 * wts.c3;
        let n4 = h8 * w8 * wts.c4;

        if self.f1.len() < n1 {
            self.f1.resize(n1, 0.0);
        }
        if self.tmp1.len() < n1_half {
            self.tmp1.resize(n1_half, 0.0);
        }
        if self.f2.len() < n2 {
            self.f2.resize(n2, 0.0);
            self.tmp2.resize(n2, 0.0);
        }
        if self.f3.len() < n3 {
            self.f3.resize(n3, 0.0);
            self.tmp3.resize(n3, 0.0);
        }
        if self.f4.len() < n4 {
            self.f4.resize(n4, 0.0);
            self.tmp4.resize(n4, 0.0);
        }
        if self.out_nhwc.len() < h * w * 3 {
            self.out_nhwc.resize(h * w * 3, 0.0);
        }
    }

    pub fn forward(&mut self, input: &[f32], h: usize, w: usize) {
        assert!(h >= 8 && w >= 8 && h % 8 == 0 && w % 8 == 0);
        self.ensure_bufs(h, w);

        let wts = &self.weights;
        let nt = self.num_threads;
        let h2 = h / 2;
        let w2 = w / 2;
        let h4 = h / 4;
        let w4 = w / 4;
        let h8 = h / 8;
        let w8 = w / 8;

        let c1 = wts.c1;
        let c2 = wts.c2;
        let c3 = wts.c3;
        let c4 = wts.c4;

        let f1 = &mut self.f1[..h * w * c1];
        let tmp1 = &mut self.tmp1[..h2 * w2 * c1];
        let f2 = &mut self.f2[..h2 * w2 * c2];
        let tmp2 = &mut self.tmp2[..h2 * w2 * c2];
        let f3 = &mut self.f3[..h4 * w4 * c3];
        let tmp3 = &mut self.tmp3[..h4 * w4 * c3];
        let f4 = &mut self.f4[..h8 * w8 * c4];
        let tmp4 = &mut self.tmp4[..h8 * w8 * c4];
        let out = &mut self.out_nhwc[..h * w * 3];

        let mut exec = || {
            // Fused Stage 1 (L2-resident strips): input -> stem -> s1.dw -> s1.pw+res -> f1
            fused_stage1_strips(input, f1, h, w, &wts.stem_pw, &wts.s1, nt);

            // s2_down: dw(f1, s=2) -> tmp1, pw -> f2; then s2_res
            dw_conv_relu6(f1, tmp1, h, w, &wts.s2_down.dw, true, nt);
            pw_conv_relu6(tmp1, f2, h2, w2, &wts.s2_down.pw, None, true, nt);
            dw_conv_relu6(f2, tmp2, h2, w2, &wts.s2_res.dw, true, nt);
            pw_conv_inplace_res(tmp2, f2, h2, w2, &wts.s2_res.pw, wts.s2_res.residual, true, nt);

            // s3_down + s3_res
            let s3_dw_len = h4 * w4 * c2;
            dw_conv_relu6(f2, &mut tmp2[..s3_dw_len], h2, w2, &wts.s3_down.dw, true, nt);
            pw_conv_relu6(&tmp2[..s3_dw_len], f3, h4, w4, &wts.s3_down.pw, None, true, nt);
            dw_conv_relu6(f3, tmp3, h4, w4, &wts.s3_res.dw, true, nt);
            pw_conv_inplace_res(tmp3, f3, h4, w4, &wts.s3_res.pw, wts.s3_res.residual, true, nt);

            // s4_down + s4_res1 + s4_res2 (tiny spatial 36x80 -> run sequentially, zero sync cost!)
            let s4_dw_len = h8 * w8 * c3;
            dw_conv_relu6(f3, &mut tmp3[..s4_dw_len], h4, w4, &wts.s4_down.dw, true, 1);
            pw_conv_relu6(&tmp3[..s4_dw_len], f4, h8, w8, &wts.s4_down.pw, None, true, 1);
            dw_conv_relu6(f4, tmp4, h8, w8, &wts.s4_res1.dw, true, 1);
            pw_conv_inplace_res(tmp4, f4, h8, w8, &wts.s4_res1.pw, wts.s4_res1.residual, true, 1);
            dw_conv_relu6(f4, tmp4, h8, w8, &wts.s4_res2.dw, true, 1);
            pw_conv_inplace_res(tmp4, f4, h8, w8, &wts.s4_res2.pw, wts.s4_res2.residual, true, 1);

            // FPN Up3
            let lat3_len = h8 * w8 * c3;
            pw_conv_relu6(f4, &mut tmp3[..lat3_len], h8, w8, &wts.up3_lat, None, false, 1);
            upsample2x_add_inplace(&tmp3[..lat3_len], f3, h8, w8, c3, 1);
            dw_conv_relu6(f3, tmp3, h4, w4, &wts.up3_ref.dw, true, nt);
            pw_conv_inplace_res(tmp3, f3, h4, w4, &wts.up3_ref.pw, wts.up3_ref.residual, true, nt);

            // FPN Up2
            let lat2_len = h4 * w4 * c2;
            pw_conv_relu6(f3, &mut tmp2[..lat2_len], h4, w4, &wts.up2_lat, None, false, nt);
            upsample2x_add_inplace(&tmp2[..lat2_len], f2, h4, w4, c2, nt);
            dw_conv_relu6(f2, tmp2, h2, w2, &wts.up2_ref.dw, true, nt);
            pw_conv_inplace_res(tmp2, f2, h2, w2, &wts.up2_ref.pw, wts.up2_ref.residual, true, nt);

            // FPN Up1 lateral (h2*w2*c1 -> tmp1), then Fused Up1 + Head in L2-resident strips!
            pw_conv_relu6(f2, tmp1, h2, w2, &wts.up1_lat, None, false, nt);
            fused_up1_head_strips(
                f1,
                tmp1,
                out,
                h,
                w,
                &wts.up1_ref,
                &wts.head_w,
                &wts.head_b,
                nt,
            );
        };

        if let Some(pool) = &self.pool {
            pool.install(exec);
        } else {
            exec();
        }
    }

    pub fn decode_peaks(
        &self,
        h: usize,
        w: usize,
        off_x_full: f32,
        off_y_full: f32,
        prob_thr: f32,
        nms_radius_full: f32,
        max_cands: usize,
        out: &mut [CandidateC],
    ) -> usize {
        let p = prob_thr.clamp(1e-5, 1.0 - 1e-5);
        let logit_thr = (p / (1.0 - p)).ln();
        let buf = &self.out_nhwc[..h * w * 3];

        let mut peaks: Vec<(f32, usize, usize)> = Vec::with_capacity(32);
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let v = buf[(row + x) * 3];
                if v < logit_thr {
                    continue;
                }
                let mut is_max = true;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                'nbr: for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        if buf[(nrow + nx) * 3] > v {
                            is_max = false;
                            break 'nbr;
                        }
                    }
                }
                if is_max {
                    peaks.push((v, x, y));
                }
            }
        }

        peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let r2 = nms_radius_full * nms_radius_full;
        let limit = max_cands.min(out.len());
        let mut count = 0usize;

        for (logit, hx, hy) in peaks {
            let base = (hy * w + hx) * 3;
            let prob = 1.0 / (1.0 + (-logit).exp());
            let dx = 2.0 / (1.0 + (-buf[base + 1]).exp());
            let dy = 2.0 / (1.0 + (-buf[base + 2]).exp());
            let u = off_x_full + (hx as f32) * 2.0 + dx;
            let v = off_y_full + (hy as f32) * 2.0 + dy;

            let mut dup = false;
            for k in 0..count {
                let du = u - out[k].u;
                let dv = v - out[k].v;
                if du * du + dv * dv <= r2 {
                    dup = true;
                    break;
                }
            }
            if !dup {
                out[count] = CandidateC {
                    u,
                    v,
                    score: prob * 100.0,
                };
                count += 1;
                if count == limit {
                    break;
                }
            }
        }
        count
    }
}

// ============================================================================
// L2-Cache Vertical Strip-Fused Stage 1 & Up1+Head
// ============================================================================

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Fused `stem(input) -> s1.dw -> s1.pw + res -> f1` in L2-resident horizontal strips.
fn fused_stage1_strips(
    input: &[f32],
    f1: &mut [f32],
    h: usize,
    w: usize,
    stem: &PwLayer,
    s1: &DwPwBlock,
    nt: usize,
) {
    let cin = stem.cin;
    let c = stem.cout;
    let use_avx2 = has_avx2_fma();
    let out_row_elems = w * c;
    let strip_elems = STRIP_H * out_row_elems;

    let run_strip = |strip_idx: usize, f1_strip: &mut [f32], bufs: &mut (Vec<f32>, Vec<f32>)| {
        let y0 = strip_idx * STRIP_H;
        let rows = f1_strip.len() / out_row_elems;
        let y1 = y0 + rows;

        let halo_y0 = y0.saturating_sub(1);
        let halo_y1 = (y1 + 1).min(h);
        let halo_h = halo_y1 - halo_y0;
        let pad_top = y0 - halo_y0;

        let (sbuf, dbuf) = bufs;
        let need_s = halo_h * w * c;
        if sbuf.len() < need_s {
            sbuf.resize(need_s, 0.0);
        }
        if dbuf.len() < w * c {
            dbuf.resize(w * c, 0.0);
        }
        let sbuf_s = &mut sbuf[..need_s];
        let dbuf_s = &mut dbuf[..w * c];

        // 1. Stem PW into thread-local L2-resident sbuf[0..halo_h]
        for hy in 0..halo_h {
            let sy = halo_y0 + hy;
            let i_row = &input[sy * w * cin..(sy + 1) * w * cin];
            let s_row = &mut sbuf_s[hy * w * c..(hy + 1) * w * c];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { pw_conv_row_avx2(i_row, s_row, None, w, stem, true) };
                continue;
            }
            pw_conv_row_scalar(i_row, s_row, None, w, stem, true);
        }

        // 2. Per output row: s1.dw -> 1-row L1 dbuf + s1.pw + res -> f1_strip
        for ry in 0..rows {
            let local_y = pad_top + ry;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    dw_conv_row_avx2(sbuf_s, dbuf_s, halo_h, w, local_y, w, &s1.dw, true);
                    pw_conv_row_avx2(
                        dbuf_s,
                        &mut f1_strip[ry * out_row_elems..(ry + 1) * out_row_elems],
                        Some(&sbuf_s[local_y * out_row_elems..(local_y + 1) * out_row_elems]),
                        w,
                        &s1.pw,
                        true,
                    );
                }
                continue;
            }
            dw_conv_row_scalar(sbuf_s, dbuf_s, halo_h, w, local_y, w, &s1.dw, true);
            pw_conv_row_scalar(
                dbuf_s,
                &mut f1_strip[ry * out_row_elems..(ry + 1) * out_row_elems],
                Some(&sbuf_s[local_y * out_row_elems..(local_y + 1) * out_row_elems]),
                w,
                &s1.pw,
                true,
            );
        }
    };

    if nt > 1 && h * w >= 16384 {
        f1[..h * out_row_elems]
            .par_chunks_mut(strip_elems)
            .enumerate()
            .for_each_init(
                || (vec![0.0f32; (STRIP_H + 2) * w * c], vec![0.0f32; w * c]),
                |bufs, (idx, strip)| run_strip(idx, strip, bufs),
            );
    } else {
        let mut bufs = (vec![0.0f32; (STRIP_H + 2) * w * c], vec![0.0f32; w * c]);
        for (idx, strip) in f1[..h * out_row_elems].chunks_mut(strip_elems).enumerate() {
            run_strip(idx, strip, &mut bufs);
        }
    }
}

/// Fused `upsample2x(lat1) + f1 -> up1.dw -> up1.pw + res -> head(3ch) -> out` in L2-resident strips.
fn fused_up1_head_strips(
    f1: &[f32],
    lat1_half: &[f32],
    out: &mut [f32],
    h: usize,
    w: usize,
    up1: &DwPwBlock,
    head_w: &[f32],
    head_b: &[f32; 3],
    nt: usize,
) {
    let c = up1.pw.cout;
    let w2 = w / 2;
    let use_avx2 = has_avx2_fma();
    let out_row_elems = w * 3;
    let strip_elems = STRIP_H * out_row_elems;

    let run_strip = |strip_idx: usize, out_strip: &mut [f32], bufs: &mut (Vec<f32>, Vec<f32>, Vec<f32>)| {
        let y0 = strip_idx * STRIP_H;
        let rows = out_strip.len() / out_row_elems;
        let y1 = y0 + rows;

        let halo_y0 = y0.saturating_sub(1);
        let halo_y1 = (y1 + 1).min(h);
        let halo_h = halo_y1 - halo_y0;
        let pad_top = y0 - halo_y0;

        let (sbuf, dbuf, pbuf) = bufs;
        let need_s = halo_h * w * c;
        if sbuf.len() < need_s {
            sbuf.resize(need_s, 0.0);
        }
        if dbuf.len() < w * c {
            dbuf.resize(w * c, 0.0);
        }
        if pbuf.len() < w * c {
            pbuf.resize(w * c, 0.0);
        }
        let sbuf_s = &mut sbuf[..need_s];
        let dbuf_s = &mut dbuf[..w * c];
        let pbuf_s = &mut pbuf[..w * c];

        // 1. Add upsample2x(lat1_half) + f1 into thread-local L2-hot sbuf
        for hy in 0..halo_h {
            let sy = halo_y0 + hy;
            let f_row = &f1[sy * w * c..(sy + 1) * w * c];
            let l_row = &lat1_half[(sy / 2) * w2 * c..(sy / 2 + 1) * w2 * c];
            let s_row = &mut sbuf_s[hy * w * c..(hy + 1) * w * c];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { upsample2x_add_row_avx2(l_row, f_row, s_row, w2, c) };
                continue;
            }
            for sx in 0..w2 {
                let ls = &l_row[sx * c..(sx + 1) * c];
                for k in 0..2 {
                    let off = (2 * sx + k) * c;
                    for ch in 0..c {
                        s_row[off + ch] = f_row[off + ch] + ls[ch];
                    }
                }
            }
        }

        // 2. Per output row: up1.dw -> dbuf (L1) -> up1.pw + res -> pbuf (L1) -> head -> out_strip
        for ry in 0..rows {
            let local_y = pad_top + ry;
            let s_row = &sbuf_s[local_y * w * c..(local_y + 1) * w * c];
            let o_row = &mut out_strip[ry * out_row_elems..(ry + 1) * out_row_elems];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    dw_conv_row_avx2(sbuf_s, dbuf_s, halo_h, w, local_y, w, &up1.dw, true);
                    pw_conv_row_avx2(dbuf_s, pbuf_s, Some(s_row), w, &up1.pw, true);
                    head_row_3ch_avx2(pbuf_s, o_row, w, c, head_w, head_b);
                }
                continue;
            }
            dw_conv_row_scalar(sbuf_s, dbuf_s, halo_h, w, local_y, w, &up1.dw, true);
            pw_conv_row_scalar(dbuf_s, pbuf_s, Some(s_row), w, &up1.pw, true);
            head_row_3ch_scalar(pbuf_s, o_row, w, c, head_w, head_b);
        }
    };

    if nt > 1 && h * w >= 16384 {
        out[..h * out_row_elems]
            .par_chunks_mut(strip_elems)
            .enumerate()
            .for_each_init(
                || (vec![0.0f32; (STRIP_H + 2) * w * c], vec![0.0f32; w * c], vec![0.0f32; w * c]),
                |bufs, (idx, strip)| run_strip(idx, strip, bufs),
            );
    } else {
        let mut bufs = (vec![0.0f32; (STRIP_H + 2) * w * c], vec![0.0f32; w * c], vec![0.0f32; w * c]);
        for (idx, strip) in out[..h * out_row_elems].chunks_mut(strip_elems).enumerate() {
            run_strip(idx, strip, &mut bufs);
        }
    }
}

// ============================================================================
// Core SIMD kernels (AVX2 + FMA3 with coarse band parallelism)
// ============================================================================

#[inline(always)]
fn relu6_scalar(x: f32) -> f32 {
    x.clamp(0.0, 6.0)
}

fn coarse_chunk_rows(h: usize, w: usize, c: usize, nt: usize) -> usize {
    if nt <= 1 || h * w * c < 65536 {
        return h;
    }
    ((h + nt - 1) / nt).max(8)
}

fn dw_conv_relu6(
    inp: &[f32],
    out: &mut [f32],
    in_h: usize,
    in_w: usize,
    layer: &DwLayer,
    relu6: bool,
    nt: usize,
) {
    let c = layer.c;
    let s = layer.stride;
    let out_h = in_h / s;
    let out_w = in_w / s;
    let row_elems = out_w * c;
    let use_avx2 = has_avx2_fma();
    let chunk_rows = coarse_chunk_rows(out_h, out_w, c, nt);

    let run_band = |band_idx: usize, band: &mut [f32]| {
        let y0 = band_idx * chunk_rows;
        let rows = band.len() / row_elems;
        for ry in 0..rows {
            let oy = y0 + ry;
            let out_row = &mut band[ry * row_elems..(ry + 1) * row_elems];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { dw_conv_row_avx2(inp, out_row, in_h, in_w, oy, out_w, layer, relu6) };
                continue;
            }
            dw_conv_row_scalar(inp, out_row, in_h, in_w, oy, out_w, layer, relu6);
        }
    };

    if chunk_rows < out_h {
        out[..out_h * row_elems]
            .par_chunks_mut(chunk_rows * row_elems)
            .enumerate()
            .for_each(|(idx, band)| run_band(idx, band));
    } else {
        run_band(0, &mut out[..out_h * row_elems]);
    }
}

fn dw_conv_row_scalar(
    inp: &[f32],
    out_row: &mut [f32],
    in_h: usize,
    in_w: usize,
    oy: usize,
    out_w: usize,
    layer: &DwLayer,
    relu6: bool,
) {
    let c = layer.c;
    let s = layer.stride as isize;
    let iy_base = oy as isize * s - 1;

    for ox in 0..out_w {
        let ix_base = ox as isize * s - 1;
        let dst = &mut out_row[ox * c..(ox + 1) * c];
        dst.copy_from_slice(&layer.b);

        for ky in 0..3isize {
            let iy = iy_base + ky;
            if iy < 0 || iy >= in_h as isize {
                continue;
            }
            let row_off = (iy as usize) * in_w * c;
            for kx in 0..3isize {
                let ix = ix_base + kx;
                if ix < 0 || ix >= in_w as isize {
                    continue;
                }
                let src = &inp[row_off + (ix as usize) * c..row_off + (ix as usize + 1) * c];
                let w_tap = &layer.w[((ky * 3 + kx) as usize) * c..((ky * 3 + kx) as usize + 1) * c];
                for ch in 0..c {
                    dst[ch] += src[ch] * w_tap[ch];
                }
            }
        }
        if relu6 {
            for v in dst.iter_mut() {
                *v = relu6_scalar(*v);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dw_conv_row_avx2(
    inp: &[f32],
    out_row: &mut [f32],
    in_h: usize,
    in_w: usize,
    oy: usize,
    out_w: usize,
    layer: &DwLayer,
    relu6: bool,
) {
    let c = layer.c;
    let s = layer.stride as isize;
    let iy_base = oy as isize * s - 1;
    let zero = _mm256_setzero_ps();
    let six = _mm256_set1_ps(6.0);
    let inp_ptr = inp.as_ptr();
    let w_ptr = layer.w.as_ptr();
    let b_ptr = layer.b.as_ptr();
    let out_ptr = out_row.as_mut_ptr();

    let interior_y = iy_base >= 0 && iy_base + 2 < in_h as isize;

    for ox in 0..out_w {
        let ix_base = ox as isize * s - 1;
        let dst = out_ptr.add(ox * c);

        if interior_y && ix_base >= 0 && ix_base + 2 < in_w as isize {
            let r0 = (iy_base as usize) * in_w * c + (ix_base as usize) * c;
            let r1 = r0 + in_w * c;
            let r2 = r1 + in_w * c;

            let mut ch = 0usize;
            while ch < c {
                let mut acc = _mm256_loadu_ps(b_ptr.add(ch));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r0 + ch)), _mm256_loadu_ps(w_ptr.add(ch)), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r0 + c + ch)), _mm256_loadu_ps(w_ptr.add(c + ch)), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r0 + 2 * c + ch)), _mm256_loadu_ps(w_ptr.add(2 * c + ch)), acc);

                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r1 + ch)), _mm256_loadu_ps(w_ptr.add(3 * c + ch)), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r1 + c + ch)), _mm256_loadu_ps(w_ptr.add(4 * c + ch)), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r1 + 2 * c + ch)), _mm256_loadu_ps(w_ptr.add(5 * c + ch)), acc);

                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r2 + ch)), _mm256_loadu_ps(w_ptr.add(6 * c + ch)), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r2 + c + ch)), _mm256_loadu_ps(w_ptr.add(7 * c + ch)), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(inp_ptr.add(r2 + 2 * c + ch)), _mm256_loadu_ps(w_ptr.add(8 * c + ch)), acc);

                if relu6 {
                    acc = _mm256_min_ps(_mm256_max_ps(acc, zero), six);
                }
                _mm256_storeu_ps(dst.add(ch), acc);
                ch += 8;
            }
        } else {
            let mut ch = 0usize;
            while ch < c {
                let mut acc = _mm256_loadu_ps(b_ptr.add(ch));
                for ky in 0..3isize {
                    let iy = iy_base + ky;
                    if iy < 0 || iy >= in_h as isize {
                        continue;
                    }
                    let row_off = (iy as usize) * in_w * c;
                    for kx in 0..3isize {
                        let ix = ix_base + kx;
                        if ix < 0 || ix >= in_w as isize {
                            continue;
                        }
                        let s_ptr = inp_ptr.add(row_off + (ix as usize) * c + ch);
                        let k_ptr = w_ptr.add(((ky * 3 + kx) as usize) * c + ch);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(s_ptr), _mm256_loadu_ps(k_ptr), acc);
                    }
                }
                if relu6 {
                    acc = _mm256_min_ps(_mm256_max_ps(acc, zero), six);
                }
                _mm256_storeu_ps(dst.add(ch), acc);
                ch += 8;
            }
        }
    }
}

fn pw_conv_relu6(
    inp: &[f32],
    out: &mut [f32],
    h: usize,
    w: usize,
    layer: &PwLayer,
    add_res: Option<&[f32]>,
    relu6: bool,
    nt: usize,
) {
    let cin = layer.cin;
    let cout = layer.cout;
    let in_row = w * cin;
    let out_row_len = w * cout;
    let use_avx2 = has_avx2_fma();
    let chunk_rows = coarse_chunk_rows(h, w, cout, nt);

    let run_band = |band_idx: usize, band: &mut [f32]| {
        let y0 = band_idx * chunk_rows;
        let rows = band.len() / out_row_len;
        for ry in 0..rows {
            let y = y0 + ry;
            let i_row = &inp[y * in_row..(y + 1) * in_row];
            let o_row = &mut band[ry * out_row_len..(ry + 1) * out_row_len];
            let r_row = add_res.map(|r| &r[y * out_row_len..(y + 1) * out_row_len]);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { pw_conv_row_avx2(i_row, o_row, r_row, w, layer, relu6) };
                continue;
            }
            pw_conv_row_scalar(i_row, o_row, r_row, w, layer, relu6);
        }
    };

    if chunk_rows < h {
        out[..h * out_row_len]
            .par_chunks_mut(chunk_rows * out_row_len)
            .enumerate()
            .for_each(|(idx, band)| run_band(idx, band));
    } else {
        run_band(0, &mut out[..h * out_row_len]);
    }
}

fn pw_conv_inplace_res(
    inp: &[f32],
    out: &mut [f32],
    h: usize,
    w: usize,
    layer: &PwLayer,
    residual: bool,
    relu6: bool,
    nt: usize,
) {
    let cin = layer.cin;
    let cout = layer.cout;
    let in_row = w * cin;
    let out_row_len = w * cout;
    let use_avx2 = has_avx2_fma();
    let chunk_rows = coarse_chunk_rows(h, w, cout, nt);

    let run_band = |band_idx: usize, band: &mut [f32]| {
        let y0 = band_idx * chunk_rows;
        let rows = band.len() / out_row_len;
        for ry in 0..rows {
            let y = y0 + ry;
            let i_row = &inp[y * in_row..(y + 1) * in_row];
            let o_row = &mut band[ry * out_row_len..(ry + 1) * out_row_len];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { pw_conv_row_inplace_avx2(i_row, o_row, w, layer, residual, relu6) };
                continue;
            }
            pw_conv_row_inplace_scalar(i_row, o_row, w, layer, residual, relu6);
        }
    };

    if chunk_rows < h {
        out[..h * out_row_len]
            .par_chunks_mut(chunk_rows * out_row_len)
            .enumerate()
            .for_each(|(idx, band)| run_band(idx, band));
    } else {
        run_band(0, &mut out[..h * out_row_len]);
    }
}

fn pw_conv_row_scalar(
    i_row: &[f32],
    o_row: &mut [f32],
    r_row: Option<&[f32]>,
    w: usize,
    layer: &PwLayer,
    relu6: bool,
) {
    let cin = layer.cin;
    let cout = layer.cout;
    for x in 0..w {
        let src = &i_row[x * cin..(x + 1) * cin];
        let dst = &mut o_row[x * cout..(x + 1) * cout];
        dst.copy_from_slice(&layer.b);
        for ic in 0..cin {
            let v = src[ic];
            let w_ic = &layer.w[ic * cout..(ic + 1) * cout];
            for oc in 0..cout {
                dst[oc] += v * w_ic[oc];
            }
        }
        if let Some(rr) = r_row {
            let r = &rr[x * cout..(x + 1) * cout];
            for oc in 0..cout {
                dst[oc] += r[oc];
            }
        }
        if relu6 {
            for oc in 0..cout {
                dst[oc] = relu6_scalar(dst[oc]);
            }
        }
    }
}

fn pw_conv_row_inplace_scalar(
    i_row: &[f32],
    o_row: &mut [f32],
    w: usize,
    layer: &PwLayer,
    residual: bool,
    relu6: bool,
) {
    let cin = layer.cin;
    let cout = layer.cout;
    for x in 0..w {
        let src = &i_row[x * cin..(x + 1) * cin];
        let dst = &mut o_row[x * cout..(x + 1) * cout];
        if residual {
            for oc in 0..cout {
                dst[oc] += layer.b[oc];
            }
        } else {
            dst.copy_from_slice(&layer.b);
        }
        for ic in 0..cin {
            let v = src[ic];
            let w_ic = &layer.w[ic * cout..(ic + 1) * cout];
            for oc in 0..cout {
                dst[oc] += v * w_ic[oc];
            }
        }
        if relu6 {
            for oc in 0..cout {
                dst[oc] = relu6_scalar(dst[oc]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pw_conv_row_avx2(
    i_row: &[f32],
    o_row: &mut [f32],
    r_row: Option<&[f32]>,
    w: usize,
    layer: &PwLayer,
    relu6: bool,
) {
    let cin = layer.cin;
    let cout = layer.cout;
    let ip = i_row.as_ptr();
    let op = o_row.as_mut_ptr();
    let wp = layer.w.as_ptr();
    let bp = layer.b.as_ptr();
    let zero = _mm256_setzero_ps();
    let six = _mm256_set1_ps(6.0);

    let mut oc = 0usize;
    while oc + 16 <= cout {
        let b0 = _mm256_loadu_ps(bp.add(oc));
        let b1 = _mm256_loadu_ps(bp.add(oc + 8));

        let mut x = 0usize;
        while x + 4 <= w {
            let mut a00 = b0;
            let mut a01 = b1;
            let mut a10 = b0;
            let mut a11 = b1;
            let mut a20 = b0;
            let mut a21 = b1;
            let mut a30 = b0;
            let mut a31 = b1;

            let p0 = ip.add(x * cin);
            let p1 = ip.add((x + 1) * cin);
            let p2 = ip.add((x + 2) * cin);
            let p3 = ip.add((x + 3) * cin);

            for ic in 0..cin {
                let w0 = _mm256_loadu_ps(wp.add(ic * cout + oc));
                let w1 = _mm256_loadu_ps(wp.add(ic * cout + oc + 8));

                let v0 = _mm256_broadcast_ss(&*p0.add(ic));
                a00 = _mm256_fmadd_ps(v0, w0, a00);
                a01 = _mm256_fmadd_ps(v0, w1, a01);

                let v1 = _mm256_broadcast_ss(&*p1.add(ic));
                a10 = _mm256_fmadd_ps(v1, w0, a10);
                a11 = _mm256_fmadd_ps(v1, w1, a11);

                let v2 = _mm256_broadcast_ss(&*p2.add(ic));
                a20 = _mm256_fmadd_ps(v2, w0, a20);
                a21 = _mm256_fmadd_ps(v2, w1, a21);

                let v3 = _mm256_broadcast_ss(&*p3.add(ic));
                a30 = _mm256_fmadd_ps(v3, w0, a30);
                a31 = _mm256_fmadd_ps(v3, w1, a31);
            }

            if let Some(rr) = r_row {
                let rp = rr.as_ptr();
                a00 = _mm256_add_ps(a00, _mm256_loadu_ps(rp.add(x * cout + oc)));
                a01 = _mm256_add_ps(a01, _mm256_loadu_ps(rp.add(x * cout + oc + 8)));
                a10 = _mm256_add_ps(a10, _mm256_loadu_ps(rp.add((x + 1) * cout + oc)));
                a11 = _mm256_add_ps(a11, _mm256_loadu_ps(rp.add((x + 1) * cout + oc + 8)));
                a20 = _mm256_add_ps(a20, _mm256_loadu_ps(rp.add((x + 2) * cout + oc)));
                a21 = _mm256_add_ps(a21, _mm256_loadu_ps(rp.add((x + 2) * cout + oc + 8)));
                a30 = _mm256_add_ps(a30, _mm256_loadu_ps(rp.add((x + 3) * cout + oc)));
                a31 = _mm256_add_ps(a31, _mm256_loadu_ps(rp.add((x + 3) * cout + oc + 8)));
            }

            if relu6 {
                a00 = _mm256_min_ps(_mm256_max_ps(a00, zero), six);
                a01 = _mm256_min_ps(_mm256_max_ps(a01, zero), six);
                a10 = _mm256_min_ps(_mm256_max_ps(a10, zero), six);
                a11 = _mm256_min_ps(_mm256_max_ps(a11, zero), six);
                a20 = _mm256_min_ps(_mm256_max_ps(a20, zero), six);
                a21 = _mm256_min_ps(_mm256_max_ps(a21, zero), six);
                a30 = _mm256_min_ps(_mm256_max_ps(a30, zero), six);
                a31 = _mm256_min_ps(_mm256_max_ps(a31, zero), six);
            }

            _mm256_storeu_ps(op.add(x * cout + oc), a00);
            _mm256_storeu_ps(op.add(x * cout + oc + 8), a01);
            _mm256_storeu_ps(op.add((x + 1) * cout + oc), a10);
            _mm256_storeu_ps(op.add((x + 1) * cout + oc + 8), a11);
            _mm256_storeu_ps(op.add((x + 2) * cout + oc), a20);
            _mm256_storeu_ps(op.add((x + 2) * cout + oc + 8), a21);
            _mm256_storeu_ps(op.add((x + 3) * cout + oc), a30);
            _mm256_storeu_ps(op.add((x + 3) * cout + oc + 8), a31);
            x += 4;
        }

        while x < w {
            let mut a0 = b0;
            let mut a1 = b1;
            let p0 = ip.add(x * cin);
            for ic in 0..cin {
                let v0 = _mm256_broadcast_ss(&*p0.add(ic));
                a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(wp.add(ic * cout + oc)), a0);
                a1 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(wp.add(ic * cout + oc + 8)), a1);
            }
            if let Some(rr) = r_row {
                let rp = rr.as_ptr();
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(rp.add(x * cout + oc)));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(rp.add(x * cout + oc + 8)));
            }
            if relu6 {
                a0 = _mm256_min_ps(_mm256_max_ps(a0, zero), six);
                a1 = _mm256_min_ps(_mm256_max_ps(a1, zero), six);
            }
            _mm256_storeu_ps(op.add(x * cout + oc), a0);
            _mm256_storeu_ps(op.add(x * cout + oc + 8), a1);
            x += 1;
        }
        oc += 16;
    }

    while oc + 8 <= cout {
        let b0 = _mm256_loadu_ps(bp.add(oc));
        let mut x = 0usize;
        while x + 4 <= w {
            let mut a0 = b0;
            let mut a1 = b0;
            let mut a2 = b0;
            let mut a3 = b0;
            let p0 = ip.add(x * cin);
            let p1 = ip.add((x + 1) * cin);
            let p2 = ip.add((x + 2) * cin);
            let p3 = ip.add((x + 3) * cin);
            for ic in 0..cin {
                let w0 = _mm256_loadu_ps(wp.add(ic * cout + oc));
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p0.add(ic)), w0, a0);
                a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p1.add(ic)), w0, a1);
                a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p2.add(ic)), w0, a2);
                a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p3.add(ic)), w0, a3);
            }
            if let Some(rr) = r_row {
                let rp = rr.as_ptr();
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(rp.add(x * cout + oc)));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(rp.add((x + 1) * cout + oc)));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(rp.add((x + 2) * cout + oc)));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(rp.add((x + 3) * cout + oc)));
            }
            if relu6 {
                a0 = _mm256_min_ps(_mm256_max_ps(a0, zero), six);
                a1 = _mm256_min_ps(_mm256_max_ps(a1, zero), six);
                a2 = _mm256_min_ps(_mm256_max_ps(a2, zero), six);
                a3 = _mm256_min_ps(_mm256_max_ps(a3, zero), six);
            }
            _mm256_storeu_ps(op.add(x * cout + oc), a0);
            _mm256_storeu_ps(op.add((x + 1) * cout + oc), a1);
            _mm256_storeu_ps(op.add((x + 2) * cout + oc), a2);
            _mm256_storeu_ps(op.add((x + 3) * cout + oc), a3);
            x += 4;
        }
        while x < w {
            let mut a0 = b0;
            let p0 = ip.add(x * cin);
            for ic in 0..cin {
                a0 = _mm256_fmadd_ps(
                    _mm256_broadcast_ss(&*p0.add(ic)),
                    _mm256_loadu_ps(wp.add(ic * cout + oc)),
                    a0,
                );
            }
            if let Some(rr) = r_row {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(rr.as_ptr().add(x * cout + oc)));
            }
            if relu6 {
                a0 = _mm256_min_ps(_mm256_max_ps(a0, zero), six);
            }
            _mm256_storeu_ps(op.add(x * cout + oc), a0);
            x += 1;
        }
        oc += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pw_conv_row_inplace_avx2(
    i_row: &[f32],
    o_row: &mut [f32],
    w: usize,
    layer: &PwLayer,
    residual: bool,
    relu6: bool,
) {
    let cin = layer.cin;
    let cout = layer.cout;
    let ip = i_row.as_ptr();
    let op = o_row.as_mut_ptr();
    let wp = layer.w.as_ptr();
    let bp = layer.b.as_ptr();
    let zero = _mm256_setzero_ps();
    let six = _mm256_set1_ps(6.0);

    let mut oc = 0usize;
    while oc + 16 <= cout {
        let b0 = _mm256_loadu_ps(bp.add(oc));
        let b1 = _mm256_loadu_ps(bp.add(oc + 8));

        let mut x = 0usize;
        while x + 4 <= w {
            let (mut a00, mut a01, mut a10, mut a11, mut a20, mut a21, mut a30, mut a31) =
                if residual {
                    (
                        _mm256_add_ps(b0, _mm256_loadu_ps(op.add(x * cout + oc))),
                        _mm256_add_ps(b1, _mm256_loadu_ps(op.add(x * cout + oc + 8))),
                        _mm256_add_ps(b0, _mm256_loadu_ps(op.add((x + 1) * cout + oc))),
                        _mm256_add_ps(b1, _mm256_loadu_ps(op.add((x + 1) * cout + oc + 8))),
                        _mm256_add_ps(b0, _mm256_loadu_ps(op.add((x + 2) * cout + oc))),
                        _mm256_add_ps(b1, _mm256_loadu_ps(op.add((x + 2) * cout + oc + 8))),
                        _mm256_add_ps(b0, _mm256_loadu_ps(op.add((x + 3) * cout + oc))),
                        _mm256_add_ps(b1, _mm256_loadu_ps(op.add((x + 3) * cout + oc + 8))),
                    )
                } else {
                    (b0, b1, b0, b1, b0, b1, b0, b1)
                };

            let p0 = ip.add(x * cin);
            let p1 = ip.add((x + 1) * cin);
            let p2 = ip.add((x + 2) * cin);
            let p3 = ip.add((x + 3) * cin);

            for ic in 0..cin {
                let w0 = _mm256_loadu_ps(wp.add(ic * cout + oc));
                let w1 = _mm256_loadu_ps(wp.add(ic * cout + oc + 8));

                let v0 = _mm256_broadcast_ss(&*p0.add(ic));
                a00 = _mm256_fmadd_ps(v0, w0, a00);
                a01 = _mm256_fmadd_ps(v0, w1, a01);

                let v1 = _mm256_broadcast_ss(&*p1.add(ic));
                a10 = _mm256_fmadd_ps(v1, w0, a10);
                a11 = _mm256_fmadd_ps(v1, w1, a11);

                let v2 = _mm256_broadcast_ss(&*p2.add(ic));
                a20 = _mm256_fmadd_ps(v2, w0, a20);
                a21 = _mm256_fmadd_ps(v2, w1, a21);

                let v3 = _mm256_broadcast_ss(&*p3.add(ic));
                a30 = _mm256_fmadd_ps(v3, w0, a30);
                a31 = _mm256_fmadd_ps(v3, w1, a31);
            }

            if relu6 {
                a00 = _mm256_min_ps(_mm256_max_ps(a00, zero), six);
                a01 = _mm256_min_ps(_mm256_max_ps(a01, zero), six);
                a10 = _mm256_min_ps(_mm256_max_ps(a10, zero), six);
                a11 = _mm256_min_ps(_mm256_max_ps(a11, zero), six);
                a20 = _mm256_min_ps(_mm256_max_ps(a20, zero), six);
                a21 = _mm256_min_ps(_mm256_max_ps(a21, zero), six);
                a30 = _mm256_min_ps(_mm256_max_ps(a30, zero), six);
                a31 = _mm256_min_ps(_mm256_max_ps(a31, zero), six);
            }

            _mm256_storeu_ps(op.add(x * cout + oc), a00);
            _mm256_storeu_ps(op.add(x * cout + oc + 8), a01);
            _mm256_storeu_ps(op.add((x + 1) * cout + oc), a10);
            _mm256_storeu_ps(op.add((x + 1) * cout + oc + 8), a11);
            _mm256_storeu_ps(op.add((x + 2) * cout + oc), a20);
            _mm256_storeu_ps(op.add((x + 2) * cout + oc + 8), a21);
            _mm256_storeu_ps(op.add((x + 3) * cout + oc), a30);
            _mm256_storeu_ps(op.add((x + 3) * cout + oc + 8), a31);
            x += 4;
        }

        while x < w {
            let (mut a0, mut a1) = if residual {
                (
                    _mm256_add_ps(b0, _mm256_loadu_ps(op.add(x * cout + oc))),
                    _mm256_add_ps(b1, _mm256_loadu_ps(op.add(x * cout + oc + 8))),
                )
            } else {
                (b0, b1)
            };
            let p0 = ip.add(x * cin);
            for ic in 0..cin {
                let v0 = _mm256_broadcast_ss(&*p0.add(ic));
                a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(wp.add(ic * cout + oc)), a0);
                a1 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(wp.add(ic * cout + oc + 8)), a1);
            }
            if relu6 {
                a0 = _mm256_min_ps(_mm256_max_ps(a0, zero), six);
                a1 = _mm256_min_ps(_mm256_max_ps(a1, zero), six);
            }
            _mm256_storeu_ps(op.add(x * cout + oc), a0);
            _mm256_storeu_ps(op.add(x * cout + oc + 8), a1);
            x += 1;
        }
        oc += 16;
    }

    while oc + 8 <= cout {
        let b0 = _mm256_loadu_ps(bp.add(oc));
        let mut x = 0usize;
        while x + 4 <= w {
            let (mut a0, mut a1, mut a2, mut a3) = if residual {
                (
                    _mm256_add_ps(b0, _mm256_loadu_ps(op.add(x * cout + oc))),
                    _mm256_add_ps(b0, _mm256_loadu_ps(op.add((x + 1) * cout + oc))),
                    _mm256_add_ps(b0, _mm256_loadu_ps(op.add((x + 2) * cout + oc))),
                    _mm256_add_ps(b0, _mm256_loadu_ps(op.add((x + 3) * cout + oc))),
                )
            } else {
                (b0, b0, b0, b0)
            };
            let p0 = ip.add(x * cin);
            let p1 = ip.add((x + 1) * cin);
            let p2 = ip.add((x + 2) * cin);
            let p3 = ip.add((x + 3) * cin);
            for ic in 0..cin {
                let w0 = _mm256_loadu_ps(wp.add(ic * cout + oc));
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p0.add(ic)), w0, a0);
                a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p1.add(ic)), w0, a1);
                a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p2.add(ic)), w0, a2);
                a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*p3.add(ic)), w0, a3);
            }
            if relu6 {
                a0 = _mm256_min_ps(_mm256_max_ps(a0, zero), six);
                a1 = _mm256_min_ps(_mm256_max_ps(a1, zero), six);
                a2 = _mm256_min_ps(_mm256_max_ps(a2, zero), six);
                a3 = _mm256_min_ps(_mm256_max_ps(a3, zero), six);
            }
            _mm256_storeu_ps(op.add(x * cout + oc), a0);
            _mm256_storeu_ps(op.add((x + 1) * cout + oc), a1);
            _mm256_storeu_ps(op.add((x + 2) * cout + oc), a2);
            _mm256_storeu_ps(op.add((x + 3) * cout + oc), a3);
            x += 4;
        }
        while x < w {
            let mut a0 = if residual {
                _mm256_add_ps(b0, _mm256_loadu_ps(op.add(x * cout + oc)))
            } else {
                b0
            };
            let p0 = ip.add(x * cin);
            for ic in 0..cin {
                a0 = _mm256_fmadd_ps(
                    _mm256_broadcast_ss(&*p0.add(ic)),
                    _mm256_loadu_ps(wp.add(ic * cout + oc)),
                    a0,
                );
            }
            if relu6 {
                a0 = _mm256_min_ps(_mm256_max_ps(a0, zero), six);
            }
            _mm256_storeu_ps(op.add(x * cout + oc), a0);
            x += 1;
        }
        oc += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn upsample2x_add_row_avx2(
    l_row: &[f32],
    f_row: &[f32],
    out_row: &mut [f32],
    sw: usize,
    c: usize,
) {
    let lp = l_row.as_ptr();
    let fp = f_row.as_ptr();
    let op = out_row.as_mut_ptr();
    for sx in 0..sw {
        let mut ch = 0usize;
        let loff = sx * c;
        let o0 = (2 * sx) * c;
        let o1 = o0 + c;
        while ch < c {
            let lv = _mm256_loadu_ps(lp.add(loff + ch));
            _mm256_storeu_ps(op.add(o0 + ch), _mm256_add_ps(_mm256_loadu_ps(fp.add(o0 + ch)), lv));
            _mm256_storeu_ps(op.add(o1 + ch), _mm256_add_ps(_mm256_loadu_ps(fp.add(o1 + ch)), lv));
            ch += 8;
        }
    }
}

fn upsample2x_add_inplace(
    src_small: &[f32],
    dst_big: &mut [f32],
    sh: usize,
    sw: usize,
    c: usize,
    nt: usize,
) {
    let bh = sh * 2;
    let bw = sw * 2;
    let big_row = bw * c;
    let use_avx2 = has_avx2_fma();
    let chunk_rows = coarse_chunk_rows(bh, bw, c, nt);

    let run_band = |band_idx: usize, band: &mut [f32]| {
        let y0 = band_idx * chunk_rows;
        let rows = band.len() / big_row;
        for ry in 0..rows {
            let by = y0 + ry;
            let sy = by / 2;
            let src_r = &src_small[sy * sw * c..(sy + 1) * sw * c];
            let dst_r = &mut band[ry * big_row..(ry + 1) * big_row];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    let lp = src_r.as_ptr();
                    let dp = dst_r.as_mut_ptr();
                    for sx in 0..sw {
                        let loff = sx * c;
                        let o0 = (2 * sx) * c;
                        let o1 = o0 + c;
                        let mut ch = 0usize;
                        while ch < c {
                            let lv = _mm256_loadu_ps(lp.add(loff + ch));
                            _mm256_storeu_ps(dp.add(o0 + ch), _mm256_add_ps(_mm256_loadu_ps(dp.add(o0 + ch)), lv));
                            _mm256_storeu_ps(dp.add(o1 + ch), _mm256_add_ps(_mm256_loadu_ps(dp.add(o1 + ch)), lv));
                            ch += 8;
                        }
                    }
                }
                continue;
            }
            for sx in 0..sw {
                let s = &src_r[sx * c..(sx + 1) * c];
                for k in 0..2 {
                    let d = &mut dst_r[(2 * sx + k) * c..(2 * sx + k + 1) * c];
                    for ch in 0..c {
                        d[ch] += s[ch];
                    }
                }
            }
        }
    };

    if chunk_rows < bh {
        dst_big[..bh * big_row]
            .par_chunks_mut(chunk_rows * big_row)
            .enumerate()
            .for_each(|(idx, band)| run_band(idx, band));
    } else {
        run_band(0, &mut dst_big[..bh * big_row]);
    }
}

fn head_row_3ch_scalar(
    i_row: &[f32],
    o_row: &mut [f32],
    w: usize,
    c: usize,
    head_w: &[f32],
    head_b: &[f32; 3],
) {
    let w0 = &head_w[0..c];
    let w1 = &head_w[c..2 * c];
    let w2 = &head_w[2 * c..3 * c];
    for x in 0..w {
        let s = &i_row[x * c..(x + 1) * c];
        let mut s0 = head_b[0];
        let mut s1 = head_b[1];
        let mut s2 = head_b[2];
        for ch in 0..c {
            let v = s[ch];
            s0 += v * w0[ch];
            s1 += v * w1[ch];
            s2 += v * w2[ch];
        }
        o_row[x * 3] = s0;
        o_row[x * 3 + 1] = s1;
        o_row[x * 3 + 2] = s2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let hi1 = _mm_movehl_ps(shuf, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn head_row_3ch_avx2(
    i_row: &[f32],
    o_row: &mut [f32],
    w: usize,
    c: usize,
    head_w: &[f32],
    head_b: &[f32; 3],
) {
    let ip = i_row.as_ptr();
    let op = o_row.as_mut_ptr();
    let wp0 = head_w.as_ptr();
    let wp1 = wp0.add(c);
    let wp2 = wp1.add(c);
    let b0 = head_b[0];
    let b1 = head_b[1];
    let b2 = head_b[2];

    if c == 16 {
        let w0_0 = _mm256_loadu_ps(wp0);
        let w0_1 = _mm256_loadu_ps(wp0.add(8));
        let w1_0 = _mm256_loadu_ps(wp1);
        let w1_1 = _mm256_loadu_ps(wp1.add(8));
        let w2_0 = _mm256_loadu_ps(wp2);
        let w2_1 = _mm256_loadu_ps(wp2.add(8));
        for x in 0..w {
            let p = ip.add(x * 16);
            let v0 = _mm256_loadu_ps(p);
            let v1 = _mm256_loadu_ps(p.add(8));
            *op.add(x * 3) = b0 + hsum256_ps(_mm256_fmadd_ps(v1, w0_1, _mm256_mul_ps(v0, w0_0)));
            *op.add(x * 3 + 1) = b1 + hsum256_ps(_mm256_fmadd_ps(v1, w1_1, _mm256_mul_ps(v0, w1_0)));
            *op.add(x * 3 + 2) = b2 + hsum256_ps(_mm256_fmadd_ps(v1, w2_1, _mm256_mul_ps(v0, w2_0)));
        }
        return;
    }

    for x in 0..w {
        let p = ip.add(x * c);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut ch = 0usize;
        while ch < c {
            let v = _mm256_loadu_ps(p.add(ch));
            a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp0.add(ch)), a0);
            a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp1.add(ch)), a1);
            a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp2.add(ch)), a2);
            ch += 8;
        }
        *op.add(x * 3) = b0 + hsum256_ps(a0);
        *op.add(x * 3 + 1) = b1 + hsum256_ps(a1);
        *op.add(x * 3 + 2) = b2 + hsum256_ps(a2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pw_and_dw_avx2_match_scalar() {
        let h = 16;
        let w = 24;
        let cin = 16;
        let cout = 24;
        let inp: Vec<f32> = (0..h * w * cin).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
        let w_pw: Vec<f32> = (0..cin * cout).map(|i| ((i % 19) as f32 - 9.0) * 0.07).collect();
        let b_pw: Vec<f32> = (0..cout).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let pw = PwLayer { cin, cout, w: w_pw, b: b_pw };

        let mut o_s = vec![0.0f32; h * w * cout];
        let mut o_a = vec![0.0f32; h * w * cout];
        for y in 0..h {
            pw_conv_row_scalar(
                &inp[y * w * cin..(y + 1) * w * cin],
                &mut o_s[y * w * cout..(y + 1) * w * cout],
                None,
                w,
                &pw,
                true,
            );
        }
        pw_conv_relu6(&inp, &mut o_a, h, w, &pw, None, true, 2);
        for i in 0..o_s.len() {
            assert!((o_s[i] - o_a[i]).abs() < 1e-4, "pw mismatch at {i}: {} vs {}", o_s[i], o_a[i]);
        }

        for stride in [1usize, 2usize] {
            let w_dw: Vec<f32> = (0..9 * cin).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
            let b_dw: Vec<f32> = (0..cin).map(|i| (i as f32) * 0.03 - 0.2).collect();
            let dw = DwLayer { c: cin, stride, w: w_dw, b: b_dw };
            let oh = h / stride;
            let ow = w / stride;
            let mut d_s = vec![0.0f32; oh * ow * cin];
            let mut d_a = vec![0.0f32; oh * ow * cin];
            for oy in 0..oh {
                dw_conv_row_scalar(
                    &inp,
                    &mut d_s[oy * ow * cin..(oy + 1) * ow * cin],
                    h,
                    w,
                    oy,
                    ow,
                    &dw,
                    true,
                );
            }
            dw_conv_relu6(&inp, &mut d_a, h, w, &dw, true, 2);
            for i in 0..d_s.len() {
                assert!((d_s[i] - d_a[i]).abs() < 1e-4, "dw s={stride} mismatch at {i}: {} vs {}", d_s[i], d_a[i]);
            }
        }
    }
}
