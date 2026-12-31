// SPDX-License-Identifier: Apache-2.0
// Multi-shard SafeTensors Loader & Full 52-Layer Muse-Glimmer-1.5-30B Native Generator
use crate::loader::MmapSafeTensors;
use std::ffi::{c_void, CString};
use std::path::Path;
use std::time::Instant;

unsafe extern "C" {
    fn fm_glimmer_create(
        metallib_path: *const std::os::raw::c_char,
        num_layers: u32,
        hidden_size: u32,
        ffn_size: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        vocab_size: u32,
        max_seq: u32,
        sliding_window: u32,
    ) -> *mut c_void;

    fn fm_glimmer_set_global(
        handle: *mut c_void,
        ew: *const c_void, ew_len: usize,
        es: *const c_void, es_len: usize,
        eb: *const c_void, eb_len: usize,
        fn_w: *const c_void, fn_len: usize,
        lw: *const c_void, lw_len: usize,
        ls: *const c_void, ls_len: usize,
        lb: *const c_void, lb_len: usize,
    );

    fn fm_glimmer_set_layer_proj(
        handle: *mut c_void,
        layer_idx: u32,
        proj_kind: u32,
        w: *const c_void, w_len: usize,
        s: *const c_void, s_len: usize,
        b: *const c_void, b_len: usize,
    );

    fn fm_glimmer_set_layer_norm(
        handle: *mut c_void,
        layer_idx: u32,
        norm_kind: u32,
        w: *const c_void, w_len: usize,
    );

    fn fm_glimmer_step(
        handle: *mut c_void,
        token_id: u32,
        pos: u32,
        compute_logits: u32,
        out_gpu_ms: *mut f64,
    ) -> i32;

    fn fm_glimmer_free(handle: *mut c_void);
}

fn find_tensor<'a>(shards: &'a [MmapSafeTensors], key: &str) -> (*const c_void, usize) {
    for sh in shards {
        if let Some(sp) = sh.get(key) {
            let ptr = unsafe { sh.base_ptr().add(sp.data_start) as *const c_void };
            return (ptr, sp.byte_len);
        }
    }
    panic!("Missing required tensor in SafeTensors shards: {}", key);
}

pub fn run_native_generate(
    metallib_path: &Path,
    model_dir: &Path,
    prompt_ids: &[u32],
    max_new_tokens: usize,
) -> Vec<i32> {
    let t_load = Instant::now();
    // Discover all *.safetensors shards in model_dir
    let mut shard_paths: Vec<_> = std::fs::read_dir(model_dir)
        .expect("read_dir model_dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shard_paths.sort();

    let shards: Vec<MmapSafeTensors> = shard_paths
        .iter()
        .map(|p| MmapSafeTensors::open(p).expect("mmap shard"))
        .collect();

    let c_lib = CString::new(metallib_path.to_str().unwrap()).unwrap();
    let handle = unsafe {
        fm_glimmer_create(
            c_lib.as_ptr(),
            52,     // num_layers
            6656,   // hidden_size
            19968,  // ffn_size
            32,     // num_q_heads
            2,      // num_kv_heads
            128,    // head_dim
            202048, // vocab_size
            2048,   // max_seq
            2048,   // sliding_window
        )
    };
    assert!(!handle.is_null(), "fm_glimmer_create failed");

    // Global tensors
    let (ew, ewl) = find_tensor(&shards, "language_model.model.embed_tokens.weight");
    let (es, esl) = find_tensor(&shards, "language_model.model.embed_tokens.scales");
    let (eb, ebl) = find_tensor(&shards, "language_model.model.embed_tokens.biases");
    let (fnw, fnl) = find_tensor(&shards, "language_model.model.norm.weight");
    let (lw, lwl) = find_tensor(&shards, "lm_head.weight");
    let (ls, lsl) = find_tensor(&shards, "lm_head.scales");
    let (lb, lbl) = find_tensor(&shards, "lm_head.biases");
    unsafe {
        fm_glimmer_set_global(handle, ew, ewl, es, esl, eb, ebl, fnw, fnl, lw, lwl, ls, lsl, lb, lbl);
    }

    // All 52 layers
    let proj_names = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.gate_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];
    let norm_names = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
    ];

    for l in 0..52u32 {
        for (pk, pname) in proj_names.iter().enumerate() {
            let kw = format!("language_model.model.layers.{}.{}.weight", l, pname);
            let ks = format!("language_model.model.layers.{}.{}.scales", l, pname);
            let kb = format!("language_model.model.layers.{}.{}.biases", l, pname);
            let (w, wl) = find_tensor(&shards, &kw);
            let (s, sl) = find_tensor(&shards, &ks);
            let (b, bl) = find_tensor(&shards, &kb);
            unsafe { fm_glimmer_set_layer_proj(handle, l, pk as u32, w, wl, s, sl, b, bl) };
        }
        for (nk, nname) in norm_names.iter().enumerate() {
            let kn = format!("language_model.model.layers.{}.{}", l, nname);
            let (w, wl) = find_tensor(&shards, &kn);
            unsafe { fm_glimmer_set_layer_norm(handle, l, nk as u32, w, wl) };
        }
    }
    drop(shards); // All weights are now resident in Metal GPU buffers!

    println!(
        "[ForkMind v4 Native] Loaded ALL 52 layers (30B Q4) into Metal 4 in {:.2}s",
        t_load.elapsed().as_secs_f64()
    );

    // Prefill prompt tokens
    let mut pos: u32 = 0;
    let mut next_tok: i32 = -1;
    let t_pf = Instant::now();
    for (i, &tid) in prompt_ids.iter().enumerate() {
        let is_last = if i + 1 == prompt_ids.len() { 1 } else { 0 };
        let mut gms = 0.0f64;
        next_tok = unsafe { fm_glimmer_step(handle, tid, pos, is_last, &mut gms) };
        pos += 1;
    }
    let pf_s = t_pf.elapsed().as_secs_f64();
    println!(
        "[ForkMind v4 Native] Prefilled {} tokens in {:.2}s ({:.1} tok/s) -> first_tok={}",
        prompt_ids.len(),
        pf_s,
        prompt_ids.len() as f64 / pf_s.max(1e-6),
        next_tok
    );

    // Autoregressive bare-metal Metal 4 decode loop
    let mut out_ids = Vec::with_capacity(max_new_tokens);
    if next_tok >= 0 {
        out_ids.push(next_tok);
    }
    let t_dec = Instant::now();
    let mut total_gpu_ms = 0.0f64;
    for _ in 1..max_new_tokens {
        if next_tok == 200001 || next_tok == 200002 || next_tok < 0 {
            break;
        }
        let mut gms = 0.0f64;
        next_tok = unsafe { fm_glimmer_step(handle, next_tok as u32, pos, 1, &mut gms) };
        total_gpu_ms += gms;
        pos += 1;
        out_ids.push(next_tok);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let gen_n = out_ids.len().saturating_sub(1);
    println!(
        "[ForkMind v4 Native] Decoded {} tokens in {:.2}s = {:.1} t/s (avg GPU {:.1} ms/tok)",
        gen_n,
        dec_s,
        gen_n as f64 / dec_s.max(1e-6),
        if gen_n > 0 { total_gpu_ms / gen_n as f64 } else { 0.0 }
    );
    println!("GENERATED_IDS={:?}", out_ids);

    unsafe { fm_glimmer_free(handle) };
    out_ids
}
