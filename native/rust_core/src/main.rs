// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Rust 1.101 + Blood 0.0.29 + Bare-Metal Apple Silicon Metal 4
// Zero llama.cpp, Zero MLX, Zero Python on inference hot path.
mod blood_ffi;
mod loader;
mod photon;

use std::ffi::{CStr, CString};
use std::path::Path;
use std::time::Instant;

#[repr(C)]
struct FmMetalCtx {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn fm_metal_init(metallib_path: *const std::os::raw::c_char) -> *mut FmMetalCtx;
    fn fm_metal_free(ctx: *mut FmMetalCtx);
    fn fm_metal_device_name(ctx: *const FmMetalCtx) -> *const std::os::raw::c_char;
    fn fm_metal_max_mem(ctx: *const FmMetalCtx) -> u64;
    fn fm_metal_bench_q4(
        ctx: *mut FmMetalCtx,
        kernel_kind: u32,
        m: u32,
        k: u32,
        n: u32,
        iters: u32,
        out_max_diff_vs_sg: *mut f32,
    ) -> f64;
    fn fm_metal_bench_52layer_verify(
        ctx: *mut FmMetalCtx,
        m: u32,
        num_layers: u32,
        hidden_size: u32,
        ffn_size: u32,
    ) -> f64;
}

fn main() {
    unsafe {
        blood_ffi::blood_thread_enter();
    }

    println!("=== ForkMind v4 Native (Rust 1.101 + Blood 0.0.29 + Bare-Metal Metal 4) ===");

    // 1. Blood FFI: PEND Verifier + Truth Guardrail + 7-State Sleep
    let draft = [10i32, 99, 30, 40, 50, 60, 70, 80];
    let top1 = [10i32, 20, 30, 40, 50, 60, 70, 80, 90];
    let r_vals = [0.0f32, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let c_vals = [0.9f32, 0.50, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90];

    let iters_blood = 100_000u32;
    let t0 = Instant::now();
    let mut last_res = blood_ffi::PendResult {
        accepted: 0,
        bonus_token: 0,
        rescued: 0,
        concurrent_spans: 0,
        early_rejects: 0,
    };
    for _ in 0..iters_blood {
        last_res = blood_ffi::pend_verify(&draft, &top1, &r_vals, &c_vals, 0.85, 0.80, 0.60, 0.25, 4);
    }
    let dt_ns = t0.elapsed().as_nanos() as f64 / iters_blood as f64;
    let sleep_next = blood_ffi::sleep_step(5, 300, 1, 3);
    let tg_bg = blood_ffi::truth_guard(1, 3, 1, 1);
    let tg_user = blood_ffi::truth_guard(1, 3, 0, 1);
    println!(
        "[Blood FFI] PEND={:.1} ns/call (acc={}, resc={}) | Sleep(5->active)={} | TruthGuard(bg={}, user={})",
        dt_ns, last_res.accepted, last_res.rescued, sleep_next, tg_bg, tg_user
    );

    // 2. PHOTON 256-Agent Hierarchical KV Scheduler
    let mut sched = photon::PhotonScheduler::new(65_536, 4096, 512);
    for id in 0..256u32 {
        assert!(sched.admit_agent(id, 65_536).is_some());
    }
    let ratio = sched.total_logical_tokens() as f64 / sched.total_compressed_kv_tokens() as f64;
    println!(
        "[PHOTON] Admitted {} concurrent agents | logical={}M tok -> compressed={}K KV slots ({:.1}x compress)",
        sched.slots.len(),
        sched.total_logical_tokens() / 1_000_000,
        sched.total_compressed_kv_tokens() / 1_000,
        ratio
    );

    // 3. Bare-Metal Metal 4 GPU Benchmark
    let metallib = Path::new("../metal/forkmind.metallib");
    if metallib.is_file() {
        let c_path = CString::new(metallib.to_str().unwrap()).unwrap();
        let ctx = unsafe { fm_metal_init(c_path.as_ptr()) };
        if !ctx.is_null() {
            let dev_name = unsafe { CStr::from_ptr(fm_metal_device_name(ctx)).to_string_lossy() };
            let max_gb = unsafe { fm_metal_max_mem(ctx) as f64 / (1024.0 * 1024.0 * 1024.0) };
            println!("[Metal 4] Device: {} | Max Working Set: {:.2} GiB", dev_name, max_gb);

            let (k, n) = (2560u32, 10240u32);
            let weight_bytes = (n as f64) * (k as f64) * 0.5 + (n as f64) * ((k / 64) as f64) * 4.0;
            for &(kind, label, m) in &[
                (1u32, "vec4_128", 1u32),
                (2u32, "mma_8x8 ", 8u32),
                (2u32, "mma_8x8 ", 16u32),
            ] {
                let mut diff = 0.0f32;
                let ms = unsafe { fm_metal_bench_q4(ctx, kind, m, k, n, 100, &mut diff) };
                let total_bytes = weight_bytes + (m as f64) * (k as f64 + n as f64) * 2.0;
                let gbps = (total_bytes / 1e9) / (ms / 1000.0);
                println!(
                    "[Metal 4] {} M={:2}: {:.4} ms/call | {:5.1} GB/s | max_diff={:.5}",
                    label, m, ms, gbps, diff
                );
            }

            let ms_8 = unsafe { fm_metal_bench_52layer_verify(ctx, 8, 52, 6144, 16384) };
            println!(
                "[Metal 4 52L] Single-CB 30B Verify (M=8): {:.2} ms/pass | est. {:.1} t/s (MAT=3.5)",
                ms_8,
                3.5 / (ms_8 / 1000.0)
            );
            unsafe { fm_metal_free(ctx) };
        }
    }

    // 4. Zero-Copy SafeTensors & GGUF Inspection
    for p_str in [
        "/Users/tak633b/projects/glimmer15-upgrade/models/ja-dflash2-v2-mlx-4bit/model.safetensors",
        "/Users/tak633b/projects/glimmer15-upgrade/models/gsq-rco/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf",
    ] {
        let p = Path::new(p_str);
        if p.is_file() {
            let t0 = Instant::now();
            let res = if p_str.ends_with(".gguf") {
                loader::inspect_gguf(p)
            } else {
                loader::inspect_safetensors(p)
            };
            if let Ok(s) = res {
                println!(
                    "[Loader] {} ({:.2} GB, {} tensors) in {:.2} ms",
                    s.format,
                    s.file_bytes as f64 / 1e9,
                    s.tensor_count,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }

    unsafe {
        blood_ffi::blood_thread_leave();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blood_ffi_pend_photon_sleep_truth() {
        unsafe { blood_ffi::blood_thread_enter() };
        let res = blood_ffi::pend_verify(
            &[10, 99, 30, 40, 50],
            &[10, 20, 30, 40, 50, 60],
            &[0.0, 0.30, 0.0, 0.0, 0.0],
            &[0.9, 0.50, 0.90, 0.90, 0.90],
            0.85, 0.80, 0.60, 0.25, 4,
        );
        assert_eq!(res.accepted, 5);
        assert_eq!(res.bonus_token, 60);
        assert_eq!(res.rescued, 1);

        assert_eq!(blood_ffi::sleep_step(5, 300, 1, 3), 0);
        assert_eq!(blood_ffi::truth_guard(1, 3, 1, 1), 1);
        assert_eq!(blood_ffi::truth_guard(1, 3, 0, 1), 3);

        let mut sched = photon::PhotonScheduler::new(32_768, 4096, 512);
        for id in 0..256 {
            assert!(sched.admit_agent(id, 65_536).is_some());
        }
        assert!(sched.admit_agent(256, 65_536).is_none());
        unsafe { blood_ffi::blood_thread_leave() };
    }
}
