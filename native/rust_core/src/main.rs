// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Rust 1.101 + Blood 0.0.29 + Bare-Metal Apple Silicon Metal 4
// Zero llama.cpp, Zero MLX, Zero Python on inference hot path.
mod blood_ffi;
mod glimmer;
mod loader;
mod memory;
mod photon;
mod server;
mod tokenizer;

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
    fn fm_metal_bench_nax_bf16(
        ctx: *mut FmMetalCtx,
        mode: u32,
        m: u32,
        k: u32,
        n: u32,
        iters: u32,
        out_max_diff: *mut f32,
    ) -> f64;
    fn fm_metal_run_real_glimmer_layer0(
        ctx: *mut FmMetalCtx,
        mmap_base: *const std::ffi::c_void,
        mmap_len: usize,
        token_id: u32,
        hidden_size: u32,
        q_dim: u32,
        off_emb_w: usize, len_emb_w: usize,
        off_emb_s: usize, len_emb_s: usize,
        off_emb_b: usize, len_emb_b: usize,
        off_rms_w: usize, len_rms_w: usize,
        off_q_w: usize, len_q_w: usize,
        off_q_s: usize, len_q_s: usize,
        off_q_b: usize, len_q_b: usize,
        out_embed_6: *mut f32,
        out_norm_6: *mut f32,
        out_q_6: *mut f32,
    ) -> f64;
}

fn resolve_metallib() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("FORKMIND_METALLIB") {
        let pb = std::path::PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let rel = std::path::PathBuf::from("../metal/forkmind.metallib");
    if rel.is_file() {
        return rel;
    }
    if let Ok(exe) = std::env::current_exe() {
        // target/release/forkmind-native -> ../../metal/forkmind.metallib or ../../../metal/forkmind.metallib
        for anc in exe.ancestors().take(5) {
            let cand = anc.join("metal/forkmind.metallib");
            if cand.is_file() {
                return cand;
            }
        }
    }
    rel
}

fn main() {
    unsafe {
        blood_ffi::blood_thread_enter();
    }

    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "--bench-nax" {
        let metallib = resolve_metallib();
        let c_lib = CString::new(metallib.to_str().unwrap()).unwrap();
        let ctx = unsafe { fm_metal_init(c_lib.as_ptr()) };
        assert!(!ctx.is_null(), "fm_metal_init failed");
        let dev = unsafe { CStr::from_ptr(fm_metal_device_name(ctx)).to_string_lossy() };
        println!("=== ForkMind NAX BF16 Q4 Kernel Benchmark ({}) ===", dev);
        let shapes: &[(&str, u32, u32)] = &[
            ("Glimmer Fused Gate+Up (6656->39936)", 6656, 39936),
            ("Glimmer MLP Down      (19968->6656)", 19968, 6656),
            ("Glimmer Fused QKVG    (6656->8704) ", 6656, 8704),
        ];
        for &(label, k, n) in shapes {
            println!("\n--- {} ---", label);
            let w_bytes = (n as f64) * (k as f64) * 0.5 + (n as f64) * ((k / 64) as f64) * 4.0;
            let cases: &[(&str, u32, u32, u32)] = &[
                ("old_nax_m8   M=8  ", 0, 8, 20),
                ("new_reg_m8   M=8  ", 2, 8, 20),
                ("old_nax_m16  M=16 ", 1, 16, 20),
                ("new_reg_m16  M=16 ", 3, 16, 20),
                ("new_prefill  M=16 ", 4, 16, 20),
                ("new_prefill  M=128", 4, 128, 10),
                ("new_prefill  M=256", 4, 256, 10),
                ("int8_prefill M=16 ", 5, 16, 20),
                ("int8_prefill M=128", 5, 128, 10),
                ("int8_prefill M=256", 5, 256, 10),
            ];
            for &(cname, mode, m, iters) in cases {
                let mut diff = 0.0f32;
                let ms = unsafe { fm_metal_bench_nax_bf16(ctx, mode, m, k, n, iters, &mut diff) };
                let bw = (w_bytes / 1e9) / (ms / 1000.0);
                let tflops = (2.0 * (m as f64) * (k as f64) * (n as f64) / 1e12) / (ms / 1000.0);
                println!("  {}: {:7.3} ms | {:6.1} GB/s | {:5.2} TFLOPS | max_diff={:.5}", cname, ms, bw, tflops, diff);
            }
        }
        unsafe {
            fm_metal_free(ctx);
            blood_ffi::blood_thread_leave();
        }
        return;
    }
    if args.len() >= 4 && args[1] == "serve" {
        let model_dir = Path::new(&args[2]);
        let port: u16 = args[3].parse().unwrap_or(18990);
        let draft_dir = args.get(4).filter(|s| !s.is_empty() && *s != "-").map(Path::new);
        let block_size: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
        let use_pend: bool = args.get(6).map(|s| s == "pend" || s == "1").unwrap_or(false);
        let metallib = resolve_metallib();
        server::run_server("127.0.0.1", port, &metallib, model_dir, draft_dir, block_size, use_pend);
        unsafe { blood_ffi::blood_thread_leave() };
        return;
    }
    if args.len() >= 5 && args[1] == "--generate" {
        let model_dir = Path::new(&args[2]);
        let prompt_ids: Vec<u32> = args[3]
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect();
        let max_new: usize = args[4].parse().unwrap_or(24);
        let draft_dir = args.get(5).filter(|s| !s.is_empty() && *s != "-").map(Path::new);
        let block_size: u32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(8);
        let use_pend: bool = args.get(7).map(|s| s == "pend" || s == "1").unwrap_or(false);
        let metallib = resolve_metallib();
        glimmer::run_native_generate(&metallib, model_dir, draft_dir, &prompt_ids, max_new, block_size, use_pend);
        unsafe { blood_ffi::blood_thread_leave() };
        return;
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

            // 4. REAL Muse-Glimmer-1.5-30B Zero-Copy mmap -> MTLBuffer Layer 0 Forward!
            let shard1 = Path::new("/Users/tak633b/projects/glimmer15-upgrade/models/glimmer15-qat-mlx-4bit/model-00001-of-00004.safetensors");
            if shard1.is_file() {
                let t_map = Instant::now();
                if let Ok(mm) = loader::MmapSafeTensors::open(shard1) {
                    let map_ms = t_map.elapsed().as_secs_f64() * 1000.0;
                    if let (Some(ew), Some(es), Some(eb), Some(rw), Some(qw), Some(qs), Some(qb)) = (
                        mm.get("language_model.model.embed_tokens.weight"),
                        mm.get("language_model.model.embed_tokens.scales"),
                        mm.get("language_model.model.embed_tokens.biases"),
                        mm.get("language_model.model.layers.0.input_layernorm.weight"),
                        mm.get("language_model.model.layers.0.self_attn.q_proj.weight"),
                        mm.get("language_model.model.layers.0.self_attn.q_proj.scales"),
                        mm.get("language_model.model.layers.0.self_attn.q_proj.biases"),
                    ) {
                        let mut e6 = [0.0f32; 6];
                        let mut n6 = [0.0f32; 6];
                        let mut q6 = [0.0f32; 6];
                        let gpu_ms = unsafe {
                            fm_metal_run_real_glimmer_layer0(
                                ctx,
                                mm.base_ptr() as *const std::ffi::c_void,
                                mm.byte_len(),
                                100,
                                6656,
                                4096,
                                ew.data_start, ew.byte_len,
                                es.data_start, es.byte_len,
                                eb.data_start, eb.byte_len,
                                rw.data_start, rw.byte_len,
                                qw.data_start, qw.byte_len,
                                qs.data_start, qs.byte_len,
                                qb.data_start, qb.byte_len,
                                e6.as_mut_ptr(),
                                n6.as_mut_ptr(),
                                q6.as_mut_ptr(),
                            )
                        };
                        println!(
                            "[REAL Glimmer-1.5 UMA Zero-Copy] mmap 5.85GB ({} tensors) in {:.2} ms | GPU embed+norm+q_proj in {:.3} ms",
                            mm.tensors.len(), map_ms, gpu_ms
                        );
                        println!("  embed[0..6] = {:?}", e6);
                        println!("  norm [0..6] = {:?}", n6);
                        println!("  qproj[0..6] = {:?}", q6);
                    }
                }
            }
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

        // Test Rust Native Ontology SQLite + Blood TruthGuard
        let tmp_db = Path::new("/tmp/forkmind_v4_test_mem.db");
        let _ = std::fs::remove_file(tmp_db);
        let mem = memory::OntologyMemory::open(tmp_db).expect("open sqlite memory");
        // Background unverified fact must be blocked by Blood TruthGuard!
        assert_eq!(mem.add_fact("Agent", "mode", "hallucinated", true).unwrap(), false);
        // User-verified bi-temporal fact succeeds and supersedes previous value!
        assert_eq!(mem.add_fact("Engine", "status", "alpha", false).unwrap(), true);
        assert_eq!(mem.add_fact("Engine", "status", "production", false).unwrap(), true);
        let facts = mem.query_active_facts("Engine", 5);
        assert_eq!(facts.len(), 1);
        assert!(facts[0].contains("production"));
        let fts = mem.query_fts("production", 5);
        assert!(!fts.is_empty());
        let _ = std::fs::remove_file(tmp_db);

        unsafe { blood_ffi::blood_thread_leave() };
    }
}
