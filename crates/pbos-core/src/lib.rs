//! C-ABI entrypoint for `pbos-core` (`pbos_core.dll` / `libpbos_core.so`).
//! Zero-copy bridge callable from Python (any 3.x venv via ctypes) or native Rust/C callers.

pub mod micro_cnn;
pub mod yuv_frontend;

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;
use std::slice;

use micro_cnn::{MicroBallEngine, MicroBallWeights};
use yuv_frontend::{CandidateC, YuvFrontend, FEAT_CHANNELS};

#[no_mangle]
pub extern "C" fn pbos_has_avx2() -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return 1;
        }
    }
    0
}

// ============================================================================
// YuvFrontend FFI
// ============================================================================

#[no_mangle]
pub extern "C" fn pbos_frontend_new(
    roi_x0: usize,
    roi_y0: usize,
    roi_w: usize,
    roi_h: usize,
    bg_shift: u32,
) -> *mut YuvFrontend {
    Box::into_raw(Box::new(YuvFrontend::new(roi_x0, roi_y0, roi_w, roi_h, bg_shift)))
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_free(ptr: *mut YuvFrontend) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_reset(ptr: *mut YuvFrontend) {
    if let Some(f) = ptr.as_mut() {
        f.reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_push_yuv420p(
    ptr: *mut YuvFrontend,
    y_ptr: *const u8,
    y_stride: usize,
    u_ptr: *const u8,
    u_stride: usize,
    v_ptr: *const u8,
    v_stride: usize,
    full_w: usize,
    full_h: usize,
) -> f32 {
    let f = &mut *ptr;
    let y = slice::from_raw_parts(y_ptr, y_stride * full_h);
    let u = slice::from_raw_parts(u_ptr, u_stride * (full_h / 2));
    let v = slice::from_raw_parts(v_ptr, v_stride * (full_h / 2));
    f.push_yuv420p(y, y_stride, u, u_stride, v, v_stride, full_w, full_h)
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_push_bgr24(
    ptr: *mut YuvFrontend,
    bgr_ptr: *const u8,
    bgr_stride: usize,
    full_w: usize,
    full_h: usize,
) -> f32 {
    let f = &mut *ptr;
    let bgr = slice::from_raw_parts(bgr_ptr, bgr_stride * full_h);
    f.push_bgr24(bgr, bgr_stride, full_w, full_h)
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_frame_count(ptr: *const YuvFrontend) -> u64 {
    (*ptr).frame_count
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_feat_ptr(ptr: *mut YuvFrontend) -> *const f32 {
    let f = &mut *ptr;
    f.ensure_full_features();
    f.feat_nhwc.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_copy_nchw(ptr: *mut YuvFrontend, dst: *mut f32) {
    let f = &mut *ptr;
    let out = slice::from_raw_parts_mut(dst, f.hw * f.hh * FEAT_CHANNELS);
    f.copy_feat_nchw(out);
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_classical_yuv(
    ptr: *mut YuvFrontend,
    diff_thr: u8,
    y_min: u8,
    u_max: u8,
    v_min: u8,
    v_max: u8,
    min_area: usize,
    max_area: usize,
    max_side: usize,
    out_ptr: *mut CandidateC,
    max_out: usize,
) -> usize {
    let f = &mut *ptr;
    let out = slice::from_raw_parts_mut(out_ptr, max_out);
    f.classical_candidates_yuv(
        diff_thr, y_min, u_max, v_min, v_max, min_area, max_area, max_side, out,
    )
}

#[no_mangle]
pub unsafe extern "C" fn pbos_frontend_uv_hist(
    ptr: *const YuvFrontend,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    out64: *mut f32,
) -> i32 {
    let f = &*ptr;
    let arr = &mut *(out64 as *mut [f32; 64]);
    if f.uv_box_histogram(x1, y1, x2, y2, arr) {
        1
    } else {
        0
    }
}

// ============================================================================
// MicroBallEngine FFI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn pbos_microball_load(
    path_utf8: *const c_char,
    num_threads: usize,
) -> *mut MicroBallEngine {
    if path_utf8.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(s) = CStr::from_ptr(path_utf8).to_str() else {
        return std::ptr::null_mut();
    };
    let Ok(weights) = MicroBallWeights::load(Path::new(s)) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(MicroBallEngine::new(weights, num_threads)))
}

#[no_mangle]
pub unsafe extern "C" fn pbos_microball_free(ptr: *mut MicroBallEngine) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

/// Run full-ROI MicroBallNet directly on `YuvFrontend.feat_nhwc` (zero-copy!) and decode peaks.
#[no_mangle]
pub unsafe extern "C" fn pbos_microball_detect_frontend(
    eng_ptr: *mut MicroBallEngine,
    fe_ptr: *mut YuvFrontend,
    prob_thr: f32,
    nms_radius_full: f32,
    max_cands: usize,
    out_ptr: *mut CandidateC,
) -> usize {
    let eng = &mut *eng_ptr;
    let fe = &mut *fe_ptr;
    if fe.frame_count < 3 {
        return 0;
    }
    fe.ensure_full_features();
    eng.forward(&fe.feat_nhwc, fe.hh, fe.hw);
    eng.last_h = fe.hh;
    eng.last_w = fe.hw;
    eng.last_off_x = fe.roi_x0 as f32;
    eng.last_off_y = fe.roi_y0 as f32;
    let out = slice::from_raw_parts_mut(out_ptr, max_cands);
    eng.decode_peaks(
        fe.hh,
        fe.hw,
        fe.roi_x0 as f32,
        fe.roi_y0 as f32,
        prob_thr,
        nms_radius_full,
        max_cands,
        out,
    )
}

/// Run cropped MicroBallNet around `(cx_full, cy_full)` directly from `YuvFrontend.feat_nhwc`.
#[no_mangle]
pub unsafe extern "C" fn pbos_microball_detect_crop(
    eng_ptr: *mut MicroBallEngine,
    fe_ptr: *const YuvFrontend,
    cx_full: f32,
    cy_full: f32,
    crop_half_w: usize,
    crop_half_h: usize,
    prob_thr: f32,
    nms_radius_full: f32,
    max_cands: usize,
    out_ptr: *mut CandidateC,
) -> usize {
    let eng = &mut *eng_ptr;
    let fe = &*fe_ptr;
    if fe.frame_count < 3 {
        return 0;
    }
    let ch_w = ((crop_half_w.min(fe.hw)) / 8) * 8;
    let ch_h = ((crop_half_h.min(fe.hh)) / 8) * 8;
    if ch_w < 8 || ch_h < 8 {
        return 0;
    }
    let need = ch_h * ch_w * FEAT_CHANNELS;
    if eng.crop_buf.len() < need {
        eng.crop_buf.resize(need, 0.0);
    }
    let mut crop_buf = std::mem::take(&mut eng.crop_buf);
    let (ox, oy) = fe.extract_feat_crop_nhwc(cx_full, cy_full, ch_w, ch_h, &mut crop_buf[..need]);
    eng.forward(&crop_buf[..need], ch_h, ch_w);
    eng.crop_buf = crop_buf;
    eng.last_h = ch_h;
    eng.last_w = ch_w;
    eng.last_off_x = ox as f32;
    eng.last_off_y = oy as f32;
    let out = slice::from_raw_parts_mut(out_ptr, max_cands);
    eng.decode_peaks(
        ch_h,
        ch_w,
        ox as f32,
        oy as f32,
        prob_thr,
        nms_radius_full,
        max_cands,
        out,
    )
}

/// Re-decode peaks from the previous forward pass (full or crop) at a different threshold (~0.01 ms).
#[no_mangle]
pub unsafe extern "C" fn pbos_microball_decode_last(
    eng_ptr: *const MicroBallEngine,
    prob_thr: f32,
    nms_radius_full: f32,
    max_cands: usize,
    out_ptr: *mut CandidateC,
) -> usize {
    let eng = &*eng_ptr;
    if eng.last_h == 0 || eng.last_w == 0 {
        return 0;
    }
    let out = slice::from_raw_parts_mut(out_ptr, max_cands);
    eng.decode_peaks(
        eng.last_h,
        eng.last_w,
        eng.last_off_x,
        eng.last_off_y,
        prob_thr,
        nms_radius_full,
        max_cands,
        out,
    )
}

/// Raw forward pass on an arbitrary NHWC f32 tensor `(h, w, 9)` writing `(h, w, 3)` logits out.
#[no_mangle]
pub unsafe extern "C" fn pbos_microball_forward_raw(
    eng_ptr: *mut MicroBallEngine,
    in_ptr: *const f32,
    h: usize,
    w: usize,
    out_ptr: *mut f32,
) {
    let eng = &mut *eng_ptr;
    let inp = slice::from_raw_parts(in_ptr, h * w * eng.weights.in_ch);
    eng.forward(inp, h, w);
    let out = slice::from_raw_parts_mut(out_ptr, h * w * 3);
    out.copy_from_slice(&eng.out_nhwc[..h * w * 3]);
}
