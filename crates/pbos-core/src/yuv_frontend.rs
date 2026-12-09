//! Single-pass AVX2-accelerated YUV420p (and BGR24) motion, background, and 9-ch feature frontend.
//!
//! Outputs a half-resolution `(hh, hw, 9)` NHWC feature tensor with zero spatial information loss:
//! - Ch 0..3: exact 2x2 sub-pixels of `Y_t` (`/ 255.0`)
//! - Ch 4..5: native half-res `U_t, V_t` (`(x - 128) / 128.0`)
//! - Ch 6:    signed max-abs 2x2 of `Y_t - Y_{t-1}` (`/ 128.0`)
//! - Ch 7:    signed max-abs 2x2 of `Y_{t-1} - Y_{t-2}` (`/ 128.0`)
//! - Ch 8:    signed max-abs 2x2 of `Y_t - BG_y` (or `Y_t - Y_{t-2}` during cold start) (`/ 128.0`)
//!
//! Also maintains a fixed-point Q8 EMA background (`bg += (y_q8 - bg) >> bg_shift`), computes a
//! per-16x16-pixel active motion tile map, a 64x36 camera-motion thumbnail, and fast YUV classical
//! ball candidates in pure Rust without OpenCV BGR/HSV allocations.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const FEAT_CHANNELS: usize = 9;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CandidateC {
    pub u: f32,
    pub v: f32,
    pub score: f32,
}

pub struct YuvFrontend {
    pub roi_x0: usize,
    pub roi_y0: usize,
    pub roi_w: usize, // even, multiple of 16 preferred
    pub roi_h: usize, // even
    pub hw: usize,    // roi_w / 2
    pub hh: usize,    // roi_h / 2
    pub bg_shift: u32,
    pub frame_count: u64,

    // Ring of 3 full-res ROI luma frames (oldest -> newest indexed via ring_pos)
    y_ring: [Vec<u8>; 3],
    ring_idx: usize,

    // Fixed-point Q8 EMA luma background (roi_w * roi_h)
    bg_y_q8: Vec<u16>,
    // Cached u8 floor(bg_y_q8 >> 8) for fast SIMD diffing
    bg_y_u8: Vec<u8>,

    // Current half-res chroma inside ROI (hw * hh)
    u_cur: Vec<u8>,
    v_cur: Vec<u8>,

    // Output 9-ch NHWC tensor (hh * hw * 9), computed lazily on demand
    pub feat_nhwc: Vec<f32>,
    feat_dirty: bool,

    // Max |diff| per 8x8 half-res tile (= 16x16 full-res pixels)
    pub tiles_w: usize,
    pub tiles_h: usize,
    pub tile_energy: Vec<u8>,

    // 64x36 thumbnail for camera scene-change detection
    pub thumb: [i16; 64 * 36],
    pub prev_thumb: [i16; 64 * 36],
    pub has_thumb: bool,

    // Reusable scratch for connected components (classical YUV blobs)
    blob_mask: Vec<u8>,
}

impl YuvFrontend {
    pub fn new(roi_x0: usize, roi_y0: usize, roi_w: usize, roi_h: usize, bg_shift: u32) -> Self {
        let roi_w = (roi_w / 2) * 2;
        let roi_h = (roi_h / 2) * 2;
        let hw = roi_w / 2;
        let hh = roi_h / 2;
        let n_y = roi_w * roi_h;
        let n_uv = hw * hh;
        let tiles_w = (hw + 7) / 8;
        let tiles_h = (hh + 7) / 8;

        Self {
            roi_x0,
            roi_y0,
            roi_w,
            roi_h,
            hw,
            hh,
            bg_shift: bg_shift.clamp(1, 8),
            frame_count: 0,
            y_ring: [vec![0u8; n_y], vec![0u8; n_y], vec![0u8; n_y]],
            ring_idx: 0,
            bg_y_q8: vec![0u16; n_y],
            bg_y_u8: vec![0u8; n_y],
            u_cur: vec![128u8; n_uv],
            v_cur: vec![128u8; n_uv],
            feat_nhwc: vec![0.0f32; n_uv * FEAT_CHANNELS],
            feat_dirty: false,
            tiles_w,
            tiles_h,
            tile_energy: vec![0u8; tiles_w * tiles_h],
            thumb: [0i16; 64 * 36],
            prev_thumb: [0i16; 64 * 36],
            has_thumb: false,
            blob_mask: vec![0u8; n_y],
        }
    }

    pub fn reset(&mut self) {
        self.frame_count = 0;
        self.ring_idx = 0;
        self.has_thumb = false;
        self.feat_dirty = false;
        self.tile_energy.fill(0);
    }

    fn pre_push_update_bg(&mut self) {
        // Apply deferred causal EMA update from previous frame (exact match to end-of-frame update).
        if self.frame_count >= 2 {
            let prev_idx = (self.ring_idx + 2) % 3;
            update_ema_bg_dispatch(
                &self.y_ring[prev_idx],
                &mut self.bg_y_q8,
                &mut self.bg_y_u8,
                self.bg_shift,
            );
        }
    }

    /// Push a raw YUV420p frame directly from decoder (zero BGR/HSV conversion!).
    /// Returns mean absolute thumbnail difference vs previous frame (for scene-change detection).
    pub fn push_yuv420p(
        &mut self,
        y_plane: &[u8],
        y_stride: usize,
        u_plane: &[u8],
        u_stride: usize,
        v_plane: &[u8],
        v_stride: usize,
        full_w: usize,
        full_h: usize,
    ) -> f32 {
        self.pre_push_update_bg();
        let thumb_diff = self.update_thumbnail_from_y(y_plane, y_stride, full_w, full_h);

        let cur_slot = self.ring_idx;
        let dst_y = &mut self.y_ring[cur_slot];
        for row in 0..self.roi_h {
            let src_off = (self.roi_y0 + row) * y_stride + self.roi_x0;
            let dst_off = row * self.roi_w;
            dst_y[dst_off..dst_off + self.roi_w]
                .copy_from_slice(&y_plane[src_off..src_off + self.roi_w]);
        }

        let ux0 = self.roi_x0 / 2;
        let uy0 = self.roi_y0 / 2;
        for row in 0..self.hh {
            let u_off = (uy0 + row) * u_stride + ux0;
            let v_off = (uy0 + row) * v_stride + ux0;
            let dst_off = row * self.hw;
            self.u_cur[dst_off..dst_off + self.hw]
                .copy_from_slice(&u_plane[u_off..u_off + self.hw]);
            self.v_cur[dst_off..dst_off + self.hw]
                .copy_from_slice(&v_plane[v_off..v_off + self.hw]);
        }

        self.finalize_frame();
        thumb_diff
    }

    /// Push an OpenCV BGR24 frame; converts ONLY the ROI to BT.601 studio-range YUV420p.
    /// Returns mean absolute thumbnail difference vs previous frame.
    pub fn push_bgr24(
        &mut self,
        bgr: &[u8],
        bgr_stride: usize,
        full_w: usize,
        full_h: usize,
    ) -> f32 {
        self.pre_push_update_bg();
        let thumb_diff = self.update_thumbnail_from_bgr(bgr, bgr_stride, full_w, full_h);

        let cur_slot = self.ring_idx;
        let dst_y = &mut self.y_ring[cur_slot];
        let x0 = self.roi_x0;
        let y0 = self.roi_y0;
        let rw = self.roi_w;
        let hw = self.hw;

        // Convert ROI BGR24 -> BT.601 studio Y + 2x2 averaged U, V (exact match to I420).
        for hy in 0..self.hh {
            let r0_off = (y0 + 2 * hy) * bgr_stride + x0 * 3;
            let r1_off = (y0 + 2 * hy + 1) * bgr_stride + x0 * 3;
            let y0_off = (2 * hy) * rw;
            let uv_off = hy * hw;

            let row0 = &bgr[r0_off..r0_off + rw * 3];
            let row1 = &bgr[r1_off..r1_off + rw * 3];
            let (out_y0, out_y1) = dst_y[y0_off..y0_off + 2 * rw].split_at_mut(rw);
            let out_u = &mut self.u_cur[uv_off..uv_off + hw];
            let out_v = &mut self.v_cur[uv_off..uv_off + hw];

            bgr_two_rows_to_yuv420(row0, row1, out_y0, out_y1, out_u, out_v);
        }

        self.finalize_frame();
        thumb_diff
    }

    fn update_thumbnail_from_y(
        &mut self,
        y_plane: &[u8],
        y_stride: usize,
        full_w: usize,
        full_h: usize,
    ) -> f32 {
        self.prev_thumb = self.thumb;
        for ty in 0..36 {
            let sy = (ty * full_h + full_h / 2) / 36;
            let row_off = sy.min(full_h - 1) * y_stride;
            for tx in 0..64 {
                let sx = (tx * full_w + full_w / 2) / 64;
                self.thumb[ty * 64 + tx] = y_plane[row_off + sx.min(full_w - 1)] as i16;
            }
        }
        self.finish_thumb_diff()
    }

    fn update_thumbnail_from_bgr(
        &mut self,
        bgr: &[u8],
        bgr_stride: usize,
        full_w: usize,
        full_h: usize,
    ) -> f32 {
        self.prev_thumb = self.thumb;
        for ty in 0..36 {
            let sy = (ty * full_h + full_h / 2) / 36;
            let row_off = sy.min(full_h - 1) * bgr_stride;
            for tx in 0..64 {
                let sx = ((tx * full_w + full_w / 2) / 64).min(full_w - 1);
                let p = row_off + sx * 3;
                let b = bgr[p] as i32;
                let g = bgr[p + 1] as i32;
                let r = bgr[p + 2] as i32;
                let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
                self.thumb[ty * 64 + tx] = y as i16;
            }
        }
        self.finish_thumb_diff()
    }

    fn finish_thumb_diff(&mut self) -> f32 {
        if !self.has_thumb {
            self.has_thumb = true;
            return 0.0;
        }
        let mut sum: i32 = 0;
        for i in 0..(64 * 36) {
            sum += (self.thumb[i] - self.prev_thumb[i]).abs() as i32;
        }
        sum as f32 / (64.0 * 36.0)
    }

    fn finalize_frame(&mut self) {
        let cur_idx = self.ring_idx;

        if self.frame_count == 0 {
            let y_cur = &self.y_ring[cur_idx];
            for i in 0..y_cur.len() {
                let v = y_cur[i];
                self.bg_y_q8[i] = (v as u16) << 8;
                self.bg_y_u8[i] = v;
            }
        }

        self.frame_count += 1;
        self.ring_idx = (self.ring_idx + 1) % 3;
        self.feat_dirty = self.frame_count >= 3;
    }

    /// Materialize the full-ROI `(hh, hw, 9)` feature tensor lazily (only when full-court inference needs it).
    pub fn ensure_full_features(&mut self) {
        if !self.feat_dirty || self.frame_count < 3 {
            return;
        }
        let cur_idx = (self.ring_idx + 2) % 3;
        let prev1_idx = (self.ring_idx + 1) % 3;
        let prev2_idx = self.ring_idx;
        let bg_warm = self.frame_count > 8;

        let y_cur = &self.y_ring[cur_idx];
        let y_p1 = &self.y_ring[prev1_idx];
        let y_p2 = &self.y_ring[prev2_idx];
        let y_ref = if bg_warm { &self.bg_y_u8 } else { y_p2 };

        self.tile_energy.fill(0);
        build_features_9ch_dispatch(
            y_cur,
            y_p1,
            y_p2,
            y_ref,
            &self.u_cur,
            &self.v_cur,
            self.roi_w,
            self.hh,
            self.hw,
            self.tiles_w,
            &mut self.feat_nhwc,
            &mut self.tile_energy,
        );
        self.feat_dirty = false;
    }

    /// Copy the 9-ch features into an NCHW `(9, hh, hw)` buffer (for ONNX Runtime / PyTorch).
    pub fn copy_feat_nchw(&mut self, dst: &mut [f32]) {
        self.ensure_full_features();
        let hw = self.hw;
        let hh = self.hh;
        let plane = hw * hh;
        debug_assert!(dst.len() >= plane * FEAT_CHANNELS);
        let src = &self.feat_nhwc;
        for i in 0..plane {
            let base = i * FEAT_CHANNELS;
            for c in 0..FEAT_CHANNELS {
                dst[c * plane + i] = src[base + c];
            }
        }
    }

    /// Build a `(crop_hh, crop_hw, 9)` NHWC crop lazily straight from YUV planes (~0.07 ms,
    /// skips computing the other 96% of the full ROI!).
    pub fn extract_feat_crop_nhwc(
        &self,
        cx_full: f32,
        cy_full: f32,
        crop_hw: usize,
        crop_hh: usize,
        dst: &mut [f32],
    ) -> (usize, usize) {
        let ch_w = crop_hw.min(self.hw);
        let ch_h = crop_hh.min(self.hh);
        let hx0 = ((cx_full - self.roi_x0 as f32) * 0.5 - (ch_w as f32) * 0.5)
            .round()
            .clamp(0.0, (self.hw - ch_w) as f32) as usize;
        let hy0 = ((cy_full - self.roi_y0 as f32) * 0.5 - (ch_h as f32) * 0.5)
            .round()
            .clamp(0.0, (self.hh - ch_h) as f32) as usize;

        if !self.feat_dirty {
            for r in 0..ch_h {
                let src_off = ((hy0 + r) * self.hw + hx0) * FEAT_CHANNELS;
                let dst_off = r * ch_w * FEAT_CHANNELS;
                dst[dst_off..dst_off + ch_w * FEAT_CHANNELS]
                    .copy_from_slice(&self.feat_nhwc[src_off..src_off + ch_w * FEAT_CHANNELS]);
            }
            return (self.roi_x0 + hx0 * 2, self.roi_y0 + hy0 * 2);
        }

        const INV255: f32 = 1.0 / 255.0;
        const INV128: f32 = 1.0 / 128.0;
        let cur_idx = (self.ring_idx + 2) % 3;
        let p1_idx = (self.ring_idx + 1) % 3;
        let p2_idx = self.ring_idx;
        let bg_warm = self.frame_count > 8;

        let y_cur = &self.y_ring[cur_idx];
        let y_p1 = &self.y_ring[p1_idx];
        let y_p2 = &self.y_ring[p2_idx];
        let y_ref = if bg_warm { &self.bg_y_u8 } else { y_p2 };
        let rw = self.roi_w;
        let hw = self.hw;

        for ry in 0..ch_h {
            let hy = hy0 + ry;
            let r0 = (2 * hy) * rw;
            let r1 = (2 * hy + 1) * rw;
            let uv_row = hy * hw;
            let dst_row = ry * ch_w * FEAT_CHANNELS;
            for rx in 0..ch_w {
                let hx = hx0 + rx;
                let x = 2 * hx;
                let i00 = r0 + x;
                let i01 = i00 + 1;
                let i10 = r1 + x;
                let i11 = i10 + 1;

                let c00 = y_cur[i00] as i32;
                let c01 = y_cur[i01] as i32;
                let c10 = y_cur[i10] as i32;
                let c11 = y_cur[i11] as i32;
                let p1_00 = y_p1[i00] as i32;
                let p1_01 = y_p1[i01] as i32;
                let p1_10 = y_p1[i10] as i32;
                let p1_11 = y_p1[i11] as i32;

                let d1 = signed_max4(c00 - p1_00, c01 - p1_01, c10 - p1_10, c11 - p1_11);
                let d2 = signed_max4(
                    p1_00 - y_p2[i00] as i32,
                    p1_01 - y_p2[i01] as i32,
                    p1_10 - y_p2[i10] as i32,
                    p1_11 - y_p2[i11] as i32,
                );
                let dbg = signed_max4(
                    c00 - y_ref[i00] as i32,
                    c01 - y_ref[i01] as i32,
                    c10 - y_ref[i10] as i32,
                    c11 - y_ref[i11] as i32,
                );
                let o = dst_row + rx * FEAT_CHANNELS;
                dst[o] = c00 as f32 * INV255;
                dst[o + 1] = c01 as f32 * INV255;
                dst[o + 2] = c10 as f32 * INV255;
                dst[o + 3] = c11 as f32 * INV255;
                dst[o + 4] = (self.u_cur[uv_row + hx] as f32 - 128.0) * INV128;
                dst[o + 5] = (self.v_cur[uv_row + hx] as f32 - 128.0) * INV128;
                dst[o + 6] = d1 as f32 * INV128;
                dst[o + 7] = d2 as f32 * INV128;
                dst[o + 8] = dbg as f32 * INV128;
            }
        }
        (self.roi_x0 + hx0 * 2, self.roi_y0 + hy0 * 2)
    }

    /// Fast native YUV optic-yellow/lime + 3-frame motion classical ball candidates.
    /// Runs in ~0.25 ms on 720p ROI (zero HSV conversion!).
    pub fn classical_candidates_yuv(
        &mut self,
        diff_thr: u8,
        y_min: u8,
        u_max: u8,
        v_min: u8,
        v_max: u8,
        min_area: usize,
        max_area: usize,
        max_side: usize,
        out: &mut [CandidateC],
    ) -> usize {
        if self.frame_count < 3 {
            return 0;
        }
        // Latest frame was stored at (ring_idx + 2) % 3 before increment.
        let cur_idx = (self.ring_idx + 2) % 3;
        let p1_idx = (self.ring_idx + 1) % 3;
        let p2_idx = self.ring_idx;

        let y_cur = &self.y_ring[cur_idx];
        let y_p1 = &self.y_ring[p1_idx];
        let y_p2 = &self.y_ring[p2_idx];
        let rw = self.roi_w;
        let rh = self.roi_h;
        let hw = self.hw;

        self.blob_mask.fill(0);
        for hy in 0..self.hh {
            let uv_row = hy * hw;
            let r0 = (2 * hy) * rw;
            let r1 = (2 * hy + 1) * rw;
            for hx in 0..hw {
                let u = self.u_cur[uv_row + hx];
                let v = self.v_cur[uv_row + hx];
                // Fast chroma gate at half-res: skip 98%+ of court immediately!
                if u > u_max || v < v_min || v > v_max {
                    continue;
                }
                let x = 2 * hx;
                for &idx in &[r0 + x, r0 + x + 1, r1 + x, r1 + x + 1] {
                    let yc = y_cur[idx];
                    if yc >= y_min
                        && yc.abs_diff(y_p1[idx]) >= diff_thr
                        && yc.abs_diff(y_p2[idx]) >= diff_thr
                    {
                        self.blob_mask[idx] = 1;
                    }
                }
            }
        }

        // Connected-components BFS over sparse foreground pixels.
        let mut count = 0usize;
        let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
        for y in 0..rh {
            let row_off = y * rw;
            for x in 0..rw {
                if self.blob_mask[row_off + x] != 1 {
                    continue;
                }
                self.blob_mask[row_off + x] = 2;
                stack.clear();
                stack.push((x, y));
                let mut area = 0usize;
                let mut sx = 0usize;
                let mut sy = 0usize;
                let mut min_x = x;
                let mut max_x = x;
                let mut min_y = y;
                let mut max_y = y;

                while let Some((cx, cy)) = stack.pop() {
                    area += 1;
                    sx += cx;
                    sy += cy;
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);

                    let y_lo = cy.saturating_sub(1);
                    let y_hi = (cy + 1).min(rh - 1);
                    let x_lo = cx.saturating_sub(1);
                    let x_hi = (cx + 1).min(rw - 1);
                    for ny in y_lo..=y_hi {
                        let noff = ny * rw;
                        for nx in x_lo..=x_hi {
                            if self.blob_mask[noff + nx] == 1 {
                                self.blob_mask[noff + nx] = 2;
                                stack.push((nx, ny));
                            }
                        }
                    }
                }

                let bw = max_x - min_x + 1;
                let bh = max_y - min_y + 1;
                if area >= min_area && area <= max_area && bw.max(bh) <= max_side {
                    if count < out.len() {
                        out[count] = CandidateC {
                            u: self.roi_x0 as f32 + (sx as f32 / area as f32),
                            v: self.roi_y0 as f32 + (sy as f32 / area as f32),
                            score: area as f32,
                        };
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// Extract a normalized 16x8 U-V chrominance histogram for a player box (replaces BGR->HSV).
    pub fn uv_box_histogram(
        &self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        hist_out: &mut [f32; 64],
    ) -> bool {
        let bw = x2 - x1;
        let bh = y2 - y1;
        if bw < 8.0 || bh < 16.0 {
            return false;
        }
        let a0 = ((x1 + 0.2 * bw - self.roi_x0 as f32) * 0.5).round().max(0.0) as usize;
        let a1 = ((x2 - 0.2 * bw - self.roi_x0 as f32) * 0.5)
            .round()
            .clamp(0.0, self.hw as f32) as usize;
        let b0 = ((y1 + 0.18 * bh - self.roi_y0 as f32) * 0.5).round().max(0.0) as usize;
        let b1 = ((y1 + 0.72 * bh - self.roi_y0 as f32) * 0.5)
            .round()
            .clamp(0.0, self.hh as f32) as usize;
        if a1 <= a0 + 1 || b1 <= b0 + 1 {
            return false;
        }
        hist_out.fill(0.0);
        let mut total = 0.0f32;
        for hy in b0..b1 {
            let off = hy * self.hw;
            for hx in a0..a1 {
                let u_bin = (self.u_cur[off + hx] >> 5) as usize; // 8 bins
                let v_bin = (self.v_cur[off + hx] >> 5) as usize; // 8 bins
                hist_out[u_bin * 8 + v_bin] += 1.0;
                total += 1.0;
            }
        }
        if total <= 0.0 {
            return false;
        }
        let inv = 1.0 / total;
        for v in hist_out.iter_mut() {
            *v *= inv;
        }
        true
    }
}

#[inline(always)]
fn bgr_two_rows_to_yuv420(
    row0: &[u8],
    row1: &[u8],
    out_y0: &mut [u8],
    out_y1: &mut [u8],
    out_u: &mut [u8],
    out_v: &mut [u8],
) {
    let hw = out_u.len();
    for hx in 0..hw {
        let p00 = hx * 6;
        let p01 = p00 + 3;

        let b00 = row0[p00] as i32;
        let g00 = row0[p00 + 1] as i32;
        let r00 = row0[p00 + 2] as i32;

        let b01 = row0[p01] as i32;
        let g01 = row0[p01 + 1] as i32;
        let r01 = row0[p01 + 2] as i32;

        let b10 = row1[p00] as i32;
        let g10 = row1[p00 + 1] as i32;
        let r10 = row1[p00 + 2] as i32;

        let b11 = row1[p01] as i32;
        let g11 = row1[p01 + 1] as i32;
        let r11 = row1[p01 + 2] as i32;

        out_y0[2 * hx] = (((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16) as u8;
        out_y0[2 * hx + 1] = (((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16) as u8;
        out_y1[2 * hx] = (((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16) as u8;
        out_y1[2 * hx + 1] = (((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16) as u8;

        let r_avg = (r00 + r01 + r10 + r11 + 2) >> 2;
        let g_avg = (g00 + g01 + g10 + g11 + 2) >> 2;
        let b_avg = (b00 + b01 + b10 + b11 + 2) >> 2;

        out_u[hx] = (((-38 * r_avg - 74 * g_avg + 112 * b_avg + 128) >> 8) + 128) as u8;
        out_v[hx] = (((112 * r_avg - 94 * g_avg - 18 * b_avg + 128) >> 8) + 128) as u8;
    }
}

#[inline(always)]
fn signed_max4(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let mut best = a;
    let mut best_abs = a.abs();
    let ba = b.abs();
    if ba > best_abs {
        best = b;
        best_abs = ba;
    }
    let ca = c.abs();
    if ca > best_abs {
        best = c;
        best_abs = ca;
    }
    if d.abs() > best_abs {
        best = d;
    }
    best
}

fn update_ema_bg_dispatch(y_cur: &[u8], bg_q8: &mut [u16], bg_u8: &mut [u8], shift: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                update_ema_bg_avx2(y_cur, bg_q8, bg_u8, shift);
            }
            return;
        }
    }
    update_ema_bg_scalar(y_cur, bg_q8, bg_u8, shift);
}

fn update_ema_bg_scalar(y_cur: &[u8], bg_q8: &mut [u16], bg_u8: &mut [u8], shift: u32) {
    let n = y_cur.len();
    for i in 0..n {
        let target = (y_cur[i] as i32) << 8;
        let cur = bg_q8[i] as i32;
        let next = (cur + ((target - cur) >> shift)).clamp(0, 65535) as u16;
        bg_q8[i] = next;
        bg_u8[i] = (next >> 8) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_ema_bg_avx2(y_cur: &[u8], bg_q8: &mut [u16], bg_u8: &mut [u8], shift: u32) {
    let n = y_cur.len();
    let mut i = 0usize;
    let shift_v = _mm_cvtsi32_si128(shift as i32);

    // Process 16 pixels per iteration (u8x16 -> u16x16 in one YMM register).
    // Note: max value is 255<<8 = 65280 > 32767, so compute signed delta in i32 via 2 halves.
    while i + 16 <= n {
        let y8 = _mm_loadu_si128(y_cur.as_ptr().add(i) as *const __m128i);
        let bg16 = _mm256_loadu_si256(bg_q8.as_ptr().add(i) as *const __m256i);

        let y_lo_i32 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(y8), 8);
        let y_hi_i32 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(y8, 8)), 8);

        let bg_lo_i32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(bg16));
        let bg_hi_i32 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(bg16, 1));

        let d_lo = _mm256_sra_epi32(_mm256_sub_epi32(y_lo_i32, bg_lo_i32), shift_v);
        let d_hi = _mm256_sra_epi32(_mm256_sub_epi32(y_hi_i32, bg_hi_i32), shift_v);

        let n_lo = _mm256_add_epi32(bg_lo_i32, d_lo);
        let n_hi = _mm256_add_epi32(bg_hi_i32, d_hi);

        // Pack back to u16 (lane-preserving via permute4x64)
        let packed_u16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(n_lo, n_hi), 0xD8);
        _mm256_storeu_si256(bg_q8.as_mut_ptr().add(i) as *mut __m256i, packed_u16);

        // Shift >> 8 and pack u16 -> u8
        let shifted = _mm256_srli_epi16(packed_u16, 8);
        let lo128 = _mm256_castsi256_si128(shifted);
        let hi128 = _mm256_extracti128_si256(shifted, 1);
        let out_u8 = _mm_packus_epi16(lo128, hi128);
        _mm_storeu_si128(bg_u8.as_mut_ptr().add(i) as *mut __m128i, out_u8);

        i += 16;
    }

    if i < n {
        update_ema_bg_scalar(&y_cur[i..], &mut bg_q8[i..], &mut bg_u8[i..], shift);
    }
}

fn build_features_9ch_dispatch(
    y_cur: &[u8],
    y_p1: &[u8],
    y_p2: &[u8],
    y_ref: &[u8],
    u_cur: &[u8],
    v_cur: &[u8],
    roi_w: usize,
    hh: usize,
    hw: usize,
    tiles_w: usize,
    feat_nhwc: &mut [f32],
    tile_energy: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                build_features_9ch_avx2(
                    y_cur,
                    y_p1,
                    y_p2,
                    y_ref,
                    u_cur,
                    v_cur,
                    roi_w,
                    hh,
                    hw,
                    tiles_w,
                    feat_nhwc,
                    tile_energy,
                );
            }
            return;
        }
    }
    build_features_9ch_scalar(
        y_cur,
        y_p1,
        y_p2,
        y_ref,
        u_cur,
        v_cur,
        roi_w,
        hh,
        hw,
        tiles_w,
        feat_nhwc,
        tile_energy,
    );
}

fn build_features_9ch_scalar(
    y_cur: &[u8],
    y_p1: &[u8],
    y_p2: &[u8],
    y_ref: &[u8],
    u_cur: &[u8],
    v_cur: &[u8],
    roi_w: usize,
    hh: usize,
    hw: usize,
    tiles_w: usize,
    feat_nhwc: &mut [f32],
    tile_energy: &mut [u8],
) {
    const INV255: f32 = 1.0 / 255.0;
    const INV128: f32 = 1.0 / 128.0;

    for hy in 0..hh {
        let r0 = (2 * hy) * roi_w;
        let r1 = (2 * hy + 1) * roi_w;
        let uv_row = hy * hw;
        let ty = (hy / 8) * tiles_w;
        for hx in 0..hw {
            let x = 2 * hx;
            let i00 = r0 + x;
            let i01 = i00 + 1;
            let i10 = r1 + x;
            let i11 = i10 + 1;

            let c00 = y_cur[i00] as i32;
            let c01 = y_cur[i01] as i32;
            let c10 = y_cur[i10] as i32;
            let c11 = y_cur[i11] as i32;

            let p1_00 = y_p1[i00] as i32;
            let p1_01 = y_p1[i01] as i32;
            let p1_10 = y_p1[i10] as i32;
            let p1_11 = y_p1[i11] as i32;

            let d1 = signed_max4(c00 - p1_00, c01 - p1_01, c10 - p1_10, c11 - p1_11);
            let d2 = signed_max4(
                p1_00 - y_p2[i00] as i32,
                p1_01 - y_p2[i01] as i32,
                p1_10 - y_p2[i10] as i32,
                p1_11 - y_p2[i11] as i32,
            );
            let dbg = signed_max4(
                c00 - y_ref[i00] as i32,
                c01 - y_ref[i01] as i32,
                c10 - y_ref[i10] as i32,
                c11 - y_ref[i11] as i32,
            );

            let e = d1.abs().max(dbg.abs()).min(255) as u8;
            let tidx = ty + (hx / 8);
            if e > tile_energy[tidx] {
                tile_energy[tidx] = e;
            }

            let out = (uv_row + hx) * FEAT_CHANNELS;
            feat_nhwc[out] = c00 as f32 * INV255;
            feat_nhwc[out + 1] = c01 as f32 * INV255;
            feat_nhwc[out + 2] = c10 as f32 * INV255;
            feat_nhwc[out + 3] = c11 as f32 * INV255;
            feat_nhwc[out + 4] = (u_cur[uv_row + hx] as f32 - 128.0) * INV128;
            feat_nhwc[out + 5] = (v_cur[uv_row + hx] as f32 - 128.0) * INV128;
            feat_nhwc[out + 6] = d1 as f32 * INV128;
            feat_nhwc[out + 7] = d2 as f32 * INV128;
            feat_nhwc[out + 8] = dbg as f32 * INV128;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn signed_max_i16_avx2(a: __m256i, b: __m256i) -> __m256i {
    // Pick b where |b| > |a|, else a (matches scalar tie-break order).
    let abs_a = _mm256_abs_epi16(a);
    let abs_b = _mm256_abs_epi16(b);
    let mask = _mm256_cmpgt_epi16(abs_b, abs_a);
    _mm256_blendv_epi8(a, b, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_even_odd_u8_to_i16(row_ptr: *const u8) -> (__m128i, __m128i) {
    // Load 16 consecutive u8 bytes: [e0, o0, e1, o1, ..., e7, o7]
    let v = _mm_loadu_si128(row_ptr as *const __m128i);
    let mask_lo = _mm_set1_epi16(0x00FF);
    let even = _mm_and_si128(v, mask_lo); // [e0, e1, ..., e7] as i16
    let odd = _mm_srli_epi16(v, 8);       // [o0, o1, ..., o7] as i16
    (even, odd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn build_features_9ch_avx2(
    y_cur: &[u8],
    y_p1: &[u8],
    y_p2: &[u8],
    y_ref: &[u8],
    u_cur: &[u8],
    v_cur: &[u8],
    roi_w: usize,
    hh: usize,
    hw: usize,
    tiles_w: usize,
    feat_nhwc: &mut [f32],
    tile_energy: &mut [u8],
) {
    let inv255 = _mm256_set1_ps(1.0 / 255.0);
    let inv128 = _mm256_set1_ps(1.0 / 128.0);
    let c128_i16 = _mm_set1_epi16(128);

    let mut c0_buf = [0.0f32; 8];
    let mut c1_buf = [0.0f32; 8];
    let mut c2_buf = [0.0f32; 8];
    let mut c3_buf = [0.0f32; 8];
    let mut c4_buf = [0.0f32; 8];
    let mut c5_buf = [0.0f32; 8];
    let mut c6_buf = [0.0f32; 8];
    let mut c7_buf = [0.0f32; 8];
    let mut c8_buf = [0.0f32; 8];
    let mut e_buf = [0i16; 8];

    for hy in 0..hh {
        let r0 = (2 * hy) * roi_w;
        let r1 = (2 * hy + 1) * roi_w;
        let uv_row = hy * hw;
        let ty = (hy / 8) * tiles_w;

        let mut hx = 0usize;
        while hx + 8 <= hw {
            let x = 2 * hx;
            let (yc00, yc01) = deinterleave_even_odd_u8_to_i16(y_cur.as_ptr().add(r0 + x));
            let (yc10, yc11) = deinterleave_even_odd_u8_to_i16(y_cur.as_ptr().add(r1 + x));

            let (p100, p101) = deinterleave_even_odd_u8_to_i16(y_p1.as_ptr().add(r0 + x));
            let (p110, p111) = deinterleave_even_odd_u8_to_i16(y_p1.as_ptr().add(r1 + x));

            let (p200, p201) = deinterleave_even_odd_u8_to_i16(y_p2.as_ptr().add(r0 + x));
            let (p210, p211) = deinterleave_even_odd_u8_to_i16(y_p2.as_ptr().add(r1 + x));

            let (rf00, rf01) = deinterleave_even_odd_u8_to_i16(y_ref.as_ptr().add(r0 + x));
            let (rf10, rf11) = deinterleave_even_odd_u8_to_i16(y_ref.as_ptr().add(r1 + x));

            // Pack (d1 in low 128, dbg in high 128) for 256-bit signed_max
            let d1_00 = _mm_sub_epi16(yc00, p100);
            let d1_01 = _mm_sub_epi16(yc01, p101);
            let d1_10 = _mm_sub_epi16(yc10, p110);
            let d1_11 = _mm_sub_epi16(yc11, p111);

            let bg_00 = _mm_sub_epi16(yc00, rf00);
            let bg_01 = _mm_sub_epi16(yc01, rf01);
            let bg_10 = _mm_sub_epi16(yc10, rf10);
            let bg_11 = _mm_sub_epi16(yc11, rf11);

            let pair_00 = _mm256_set_m128i(bg_00, d1_00);
            let pair_01 = _mm256_set_m128i(bg_01, d1_01);
            let pair_10 = _mm256_set_m128i(bg_10, d1_10);
            let pair_11 = _mm256_set_m128i(bg_11, d1_11);

            let m0 = signed_max_i16_avx2(pair_00, pair_01);
            let m1 = signed_max_i16_avx2(m0, pair_10);
            let m_d1_bg = signed_max_i16_avx2(m1, pair_11);

            let d1_max = _mm256_castsi256_si128(m_d1_bg);
            let bg_max = _mm256_extracti128_si256(m_d1_bg, 1);

            // d2 = signed_max4(p1 - p2)
            let d2_00 = _mm_sub_epi16(p100, p200);
            let d2_01 = _mm_sub_epi16(p101, p201);
            let d2_10 = _mm_sub_epi16(p110, p210);
            let d2_11 = _mm_sub_epi16(p111, p211);

            let d2_a = _mm256_castsi128_si256(d2_00);
            let d2_b = _mm256_castsi128_si256(d2_01);
            let d2_c = _mm256_castsi128_si256(d2_10);
            let d2_d = _mm256_castsi128_si256(d2_11);
            let d2_max = _mm256_castsi256_si128(signed_max_i16_avx2(
                signed_max_i16_avx2(signed_max_i16_avx2(d2_a, d2_b), d2_c),
                d2_d,
            ));

            // Tile energy: max(|d1_max|, |bg_max|) across these 8 half-res cols (= 1 full tile width!)
            let e_vec = _mm_max_epi16(_mm_abs_epi16(d1_max), _mm_abs_epi16(bg_max));
            _mm_storeu_si128(e_buf.as_mut_ptr() as *mut __m128i, e_vec);
            let mut tile_max = tile_energy[ty + (hx / 8)] as i16;
            for &ev in &e_buf {
                if ev > tile_max {
                    tile_max = ev;
                }
            }
            tile_energy[ty + (hx / 8)] = tile_max.min(255) as u8;

            // U, V (8 bytes -> 8 i16 centered at 128)
            let u8_v = _mm_loadl_epi64(u_cur.as_ptr().add(uv_row + hx) as *const __m128i);
            let v8_v = _mm_loadl_epi64(v_cur.as_ptr().add(uv_row + hx) as *const __m128i);
            let u16 = _mm_sub_epi16(_mm_cvtepu8_epi16(u8_v), c128_i16);
            let v16 = _mm_sub_epi16(_mm_cvtepu8_epi16(v8_v), c128_i16);

            // Convert all 9 channels to f32x8
            _mm256_storeu_ps(
                c0_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(yc00)), inv255),
            );
            _mm256_storeu_ps(
                c1_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(yc01)), inv255),
            );
            _mm256_storeu_ps(
                c2_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(yc10)), inv255),
            );
            _mm256_storeu_ps(
                c3_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(yc11)), inv255),
            );
            _mm256_storeu_ps(
                c4_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(u16)), inv128),
            );
            _mm256_storeu_ps(
                c5_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v16)), inv128),
            );
            _mm256_storeu_ps(
                c6_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(d1_max)), inv128),
            );
            _mm256_storeu_ps(
                c7_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(d2_max)), inv128),
            );
            _mm256_storeu_ps(
                c8_buf.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(bg_max)), inv128),
            );

            let base_out = (uv_row + hx) * FEAT_CHANNELS;
            for k in 0..8 {
                let o = base_out + k * FEAT_CHANNELS;
                feat_nhwc[o] = c0_buf[k];
                feat_nhwc[o + 1] = c1_buf[k];
                feat_nhwc[o + 2] = c2_buf[k];
                feat_nhwc[o + 3] = c3_buf[k];
                feat_nhwc[o + 4] = c4_buf[k];
                feat_nhwc[o + 5] = c5_buf[k];
                feat_nhwc[o + 6] = c6_buf[k];
                feat_nhwc[o + 7] = c7_buf[k];
                feat_nhwc[o + 8] = c8_buf[k];
            }

            hx += 8;
        }

        // Tail if hw is not a multiple of 8
        const INV255: f32 = 1.0 / 255.0;
        const INV128: f32 = 1.0 / 128.0;
        while hx < hw {
            let x = 2 * hx;
            let i00 = r0 + x;
            let i01 = i00 + 1;
            let i10 = r1 + x;
            let i11 = i10 + 1;
            let c00 = y_cur[i00] as i32;
            let c01 = y_cur[i01] as i32;
            let c10 = y_cur[i10] as i32;
            let c11 = y_cur[i11] as i32;
            let p1_00 = y_p1[i00] as i32;
            let p1_01 = y_p1[i01] as i32;
            let p1_10 = y_p1[i10] as i32;
            let p1_11 = y_p1[i11] as i32;
            let d1 = signed_max4(c00 - p1_00, c01 - p1_01, c10 - p1_10, c11 - p1_11);
            let d2 = signed_max4(
                p1_00 - y_p2[i00] as i32,
                p1_01 - y_p2[i01] as i32,
                p1_10 - y_p2[i10] as i32,
                p1_11 - y_p2[i11] as i32,
            );
            let dbg = signed_max4(
                c00 - y_ref[i00] as i32,
                c01 - y_ref[i01] as i32,
                c10 - y_ref[i10] as i32,
                c11 - y_ref[i11] as i32,
            );
            let e = d1.abs().max(dbg.abs()).min(255) as u8;
            let tidx = ty + (hx / 8);
            if e > tile_energy[tidx] {
                tile_energy[tidx] = e;
            }
            let out = (uv_row + hx) * FEAT_CHANNELS;
            feat_nhwc[out] = c00 as f32 * INV255;
            feat_nhwc[out + 1] = c01 as f32 * INV255;
            feat_nhwc[out + 2] = c10 as f32 * INV255;
            feat_nhwc[out + 3] = c11 as f32 * INV255;
            feat_nhwc[out + 4] = (u_cur[uv_row + hx] as f32 - 128.0) * INV128;
            feat_nhwc[out + 5] = (v_cur[uv_row + hx] as f32 - 128.0) * INV128;
            feat_nhwc[out + 6] = d1 as f32 * INV128;
            feat_nhwc[out + 7] = d2 as f32 * INV128;
            feat_nhwc[out + 8] = dbg as f32 * INV128;
            hx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_matches_scalar_features_and_ema() {
        let w = 96;
        let h = 48;
        let hw = w / 2;
        let hh = h / 2;
        let n = w * h;
        let y0: Vec<u8> = (0..n).map(|i| ((i * 37 + 13) % 251) as u8).collect();
        let y1: Vec<u8> = (0..n).map(|i| ((i * 53 + 97) % 241) as u8).collect();
        let y2: Vec<u8> = (0..n).map(|i| ((i * 19 + 200) % 239) as u8).collect();
        let yref: Vec<u8> = (0..n).map(|i| ((i * 11 + 50) % 223) as u8).collect();
        let u: Vec<u8> = (0..(hw * hh)).map(|i| ((i * 29 + 7) % 256) as u8).collect();
        let v: Vec<u8> = (0..(hw * hh)).map(|i| ((i * 43 + 91) % 256) as u8).collect();

        let tw = (hw + 7) / 8;
        let th = (hh + 7) / 8;
        let mut f_scalar = vec![0.0f32; hw * hh * FEAT_CHANNELS];
        let mut e_scalar = vec![0u8; tw * th];
        build_features_9ch_scalar(
            &y0, &y1, &y2, &yref, &u, &v, w, hh, hw, tw, &mut f_scalar, &mut e_scalar,
        );

        let mut f_disp = vec![0.0f32; hw * hh * FEAT_CHANNELS];
        let mut e_disp = vec![0u8; tw * th];
        build_features_9ch_dispatch(
            &y0, &y1, &y2, &yref, &u, &v, w, hh, hw, tw, &mut f_disp, &mut e_disp,
        );

        for i in 0..f_scalar.len() {
            assert!(
                (f_scalar[i] - f_disp[i]).abs() < 1e-6,
                "mismatch at {i}: {} vs {}",
                f_scalar[i],
                f_disp[i]
            );
        }
        assert_eq!(e_scalar, e_disp);

        // EMA test
        let mut bg_q8_s: Vec<u16> = yref.iter().map(|&x| (x as u16) << 8).collect();
        let mut bg_u8_s = yref.clone();
        let mut bg_q8_d = bg_q8_s.clone();
        let mut bg_u8_d = bg_u8_s.clone();
        update_ema_bg_scalar(&y0, &mut bg_q8_s, &mut bg_u8_s, 6);
        update_ema_bg_dispatch(&y0, &mut bg_q8_d, &mut bg_u8_d, 6);
        assert_eq!(bg_q8_s, bg_q8_d);
        assert_eq!(bg_u8_s, bg_u8_d);
    }
}
