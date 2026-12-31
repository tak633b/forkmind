// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Rust + Blood 0.0.29 + Bare-Metal Apple Silicon Metal 4
mod blood_ffi;
mod loader;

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
    fn fm_metal_bench_q4_verify(
        ctx: *mut FmMetalCtx,
        m: u32,
        k: u32,
        n: u32,
        iters: u32,
    ) -> f64;
}

fn main() {
    unsafe {
        blood_ffi::blood_thread_enter();
    }

    println!("=== ForkMind v4 Native (Rust 1.101 + Blood 0.0.29 + Bare-Metal Metal 4) ===");

    // 1. Blood FFI Benchmark: PEND Verifier + PHOTON Planner + 7-State Sleep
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
    println!(
        "[Blood FFI] PEND verify (100k iters): {:.1} ns/call | accepted={} bonus={} rescued={}",
        dt_ns, last_res.accepted, last_res.bonus_token, last_res.rescued
    );

    // 2. Blood PHOTON Multi-Agent Hierarchical KV Plan
    for (label, ctx_toks, kv_mb) in [
        ("M5-16GB  (16K ctx,  2GB KV)", 16_384u32, 2_048u32),
        ("M1-64GB  (64K ctx, 24GB KV)", 65_536u32, 24_576u32),
        ("M5-128GB (64K ctx, 64GB KV)", 65_536u32, 65_536u32),
    ] {
        let plan = blood_ffi::photon_plan(ctx_toks, 512, kv_mb, 4096);
        let ratio = ctx_toks as f64 / plan.compressed_kv_tokens.max(1) as f64;
        println!(
            "[Blood PHOTON] {}: {} -> {} KV slots ({:.1}x compress) | max_agents={}",
            label, ctx_toks, plan.compressed_kv_tokens, ratio, plan.max_concurrent_agents
        );
    }

    let sleep_next = blood_ffi::sleep_step(5, 300, 1, 3);
    assert_eq!(sleep_next, 0, "Sleep preemption must return 0 (ACTIVE)");
    println!("[Blood Sleep] 7-state preemption verified: DREAMING(5) + user_active=1 -> ACTIVE({})", sleep_next);

    // 3. Bare-Metal Metal 4 GPU Benchmark (Zero llama.cpp, Zero MLX, Zero Python!)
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
            for &m in &[1u32, 8, 12, 16] {
                let ms = unsafe { fm_metal_bench_q4_verify(ctx, m, k, n, 100) };
                let total_bytes = weight_bytes + (m as f64) * (k as f64 + n as f64) * 2.0;
                let gbps = (total_bytes / 1e9) / (ms / 1000.0);
                println!(
                    "[Metal 4] q4_verify_sg M={:2} K={} N={}: {:.4} ms/call | {:.1} GB/s effective",
                    m, k, n, ms, gbps
                );
            }
            unsafe { fm_metal_free(ctx) };
        }
    } else {
        println!("[Metal 4] metallib not found at {}", metallib.display());
    }

    // 4. Zero-Copy Model Inspection (SafeTensors & GGUF)
    for p_str in [
        "/Users/tak633b/models/glimmer15/oQ6e/model-00001-of-00005.safetensors",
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
                    "[Loader] {} ({:.2} GB, {} tensors) inspected in {:.2} ms",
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
