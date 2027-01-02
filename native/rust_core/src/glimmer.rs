// SPDX-License-Identifier: Apache-2.0
// Multi-shard SafeTensors Loader & Full 52-Layer Muse-Glimmer-1.5-30B + DFlash-2 + Blood PEND Engine
use crate::blood_ffi;
use crate::loader::MmapSafeTensors;
use std::ffi::{c_void, CString};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const EOS_IDS: [i32; 3] = [200001, 200002, 200008];
const DFLASH_MASK_ID: u32 = 201818;
/// Attention span of the sliding layers and of the draft. A trained property of both models
/// (`sliding_window` in their config.json), unrelated to how long a request may be.
const SLIDING_WINDOW: u32 = 2048;
pub const DEFAULT_CONTEXT: u32 = 24_576;
/// `max_position_embeddings` of both models.
const MAX_CONTEXT: u32 = 1_048_576;

/// Tokens one request may occupy (prompt + output), from `FORKMIND_CONTEXT` or the default.
/// Each token costs 73,728 bytes of BF16 KV cache, allocated in full at load.
pub fn context_from_env() -> u32 {
    let value = std::env::var("FORKMIND_CONTEXT").ok();
    parse_context(value.as_deref()).unwrap_or_else(|e| panic!("{}", e))
}

fn parse_context(value: Option<&str>) -> Result<u32, String> {
    let Some(text) = value.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(DEFAULT_CONTEXT);
    };
    match text.parse::<u32>() {
        Ok(n) if (256..=MAX_CONTEXT).contains(&n) => Ok(n),
        _ => Err(format!("FORKMIND_CONTEXT must be a whole number from 256 to {}, got {:?}", MAX_CONTEXT, text)),
    }
}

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

    fn fm_dflash_init(
        handle: *mut c_void,
        num_layers: u32,
        num_kv_heads: u32,
        target_layer_ids: *const u32,
    ) -> i32;

    fn fm_dflash_set_global(
        handle: *mut c_void,
        fc_w: *const c_void, fc_wl: usize,
        fc_s: *const c_void, fc_sl: usize,
        fc_b: *const c_void, fc_bl: usize,
        hnorm: *const c_void, hnorm_l: usize,
        fnorm: *const c_void, fnorm_l: usize,
        hproj: *const c_void, hproj_l: usize,
        pred_cb: *const c_void, pred_l: usize,
        succ_cb: *const c_void, succ_l: usize,
    );

    fn fm_dflash_set_layer_proj(
        handle: *mut c_void,
        layer_idx: u32,
        proj_kind: u32,
        w: *const c_void, wl: usize,
        s: *const c_void, sl: usize,
        b: *const c_void, bl: usize,
    );

    fn fm_dflash_set_layer_dense(
        handle: *mut c_void,
        layer_idx: u32,
        tensor_kind: u32,
        w: *const c_void, wl: usize,
    );

    fn fm_glimmer_finalize_fusion(handle: *mut c_void);
    fn fm_glimmer_reset_kv(handle: *mut c_void);

    fn fm_glimmer_forward_batch(
        handle: *mut c_void,
        token_ids: *const u32,
        m: u32,
        pos: u32,
        compute_logits: u32,
        capture_hidden: u32,
        ingest_dflash_ctx: u32,
        out_top1: *mut i32,
        out_r: *mut f32,
        out_c: *mut f32,
        out_gpu_ms: *mut f64,
    ) -> i32;

    fn fm_dflash_propose(
        handle: *mut c_void,
        anchor_token: u32,
        mask_token: u32,
        block_size: u32,
        ctx_rows: u32,
        out_draft_ids: *mut i32,
        out_gpu_ms: *mut f64,
    ) -> i32;

    fn fm_glimmer_free(handle: *mut c_void);
}

fn open_shards(dir: &Path) -> Vec<MmapSafeTensors> {
    let mut shard_paths: Vec<_> = std::fs::read_dir(dir)
        .expect("read_dir model_dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shard_paths.sort();
    shard_paths
        .iter()
        .map(|p| MmapSafeTensors::open(p).expect("mmap shard"))
        .collect()
}

enum TensorView {
    Borrowed(*const c_void, usize),
    Owned(Vec<u16>),
}

impl TensorView {
    fn as_ptr_len(&self) -> (*const c_void, usize) {
        match self {
            TensorView::Borrowed(p, l) => (*p, *l),
            TensorView::Owned(v) => (v.as_ptr() as *const c_void, v.len() * 2),
        }
    }
}

#[inline]
fn f16_bits_to_bf16_bits(h: u16) -> u16 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFFu32 << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    let rounding = 0x7FFFu32 + ((f32_bits >> 16) & 1);
    (f32_bits.wrapping_add(rounding) >> 16) as u16
}

fn find_tensor_any(shards: &[MmapSafeTensors], keys: &[&str]) -> (*const c_void, usize) {
    for &key in keys {
        for sh in shards {
            if let Some(sp) = sh.get(key) {
                let ptr = unsafe { sh.base_ptr().add(sp.data_start) as *const c_void };
                return (ptr, sp.byte_len);
            }
        }
    }
    panic!("Missing required tensor in SafeTensors shards: {:?}", keys);
}

fn find_tensor(shards: &[MmapSafeTensors], key: &str) -> (*const c_void, usize) {
    find_tensor_any(shards, &[key])
}

/// Loads a floating-point tensor (scales, biases, norms) as BF16, automatically converting
/// IEEE-754 F16 -> BF16 once at load time (for F16 mixed-precision MLX models like oQe-9.2G).
fn find_tensor_bf16_any(shards: &[MmapSafeTensors], keys: &[&str]) -> TensorView {
    for &key in keys {
        for sh in shards {
            if let Some(sp) = sh.get(key) {
                let ptr = unsafe { sh.base_ptr().add(sp.data_start) };
                if !sp.is_f16 {
                    return TensorView::Borrowed(ptr as *const c_void, sp.byte_len);
                }
                let n = sp.byte_len / 2;
                let src = unsafe { std::slice::from_raw_parts(ptr as *const u16, n) };
                let mut dst = Vec::with_capacity(n);
                for &h in src {
                    dst.push(f16_bits_to_bf16_bits(h));
                }
                return TensorView::Owned(dst);
            }
        }
    }
    panic!("Missing required tensor in SafeTensors shards: {:?}", keys);
}

fn find_tensor_bf16(shards: &[MmapSafeTensors], key: &str) -> TensorView {
    find_tensor_bf16_any(shards, &[key])
}

pub struct GenerateStats {
    pub tokens: Vec<i32>,
    pub prompt_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub target_gpu_ms: f64,
    pub draft_gpu_ms: f64,
    pub verify_rounds: usize,
    pub total_accepted: usize,
    pub pend_rescued: usize,
}

pub struct GlimmerEngine {
    handle: *mut c_void,
    pub has_dflash: bool,
    /// Rows in the KV cache. Nothing wraps or checks writes past it, so callers must keep
    /// `prompt + max_new_tokens <= context` (the last verify block ends exactly there).
    pub context: u32,
}

unsafe impl Send for GlimmerEngine {}

impl Drop for GlimmerEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { fm_glimmer_free(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Splash-inspired N-gram Lookup Speculation (`LookupIndex`):
/// Searches `history` backwards for the latest match of the trailing 4-gram or 3-gram
/// and proposes up to `max_draft` continuation tokens, allowing us to skip the 5-layer
/// DFlash-2 draft GPU pass completely on repeated code/JSON/template spans!
fn ngram_lookup_draft(history: &[i32], max_draft: usize) -> Option<Vec<i32>> {
    let len = history.len();
    if len < 8 || max_draft < 2 {
        return None;
    }
    let search_window = len.min(4096);
    let win_start = len - search_window;
    for &n in &[4usize, 3usize] {
        if len <= n + 2 {
            continue;
        }
        let needle = &history[len - n..len];
        // Scan backwards from most recent valid match position so latest edit/context wins
        let mut i = len - n - 1;
        loop {
            if &history[i..i + n] == needle {
                let avail = (len - (i + n)).min(max_draft);
                if avail >= 2 {
                    return Some(history[i + n..i + n + avail].to_vec());
                }
            }
            if i <= win_start {
                break;
            }
            i -= 1;
        }
    }
    None
}

impl GlimmerEngine {
    pub fn load(metallib_path: &Path, model_dir: &Path, draft_dir: Option<&Path>, context: u32) -> Self {
        let t_load = Instant::now();
        let shards = open_shards(model_dir);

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
                context, // max_seq
                SLIDING_WINDOW,
            )
        };
        assert!(!handle.is_null(), "fm_glimmer_create failed");

        let (ew, ewl) = find_tensor(&shards, "language_model.model.embed_tokens.weight");
        let es_v = find_tensor_bf16(&shards, "language_model.model.embed_tokens.scales");
        let eb_v = find_tensor_bf16(&shards, "language_model.model.embed_tokens.biases");
        let fnw_v = find_tensor_bf16(&shards, "language_model.model.norm.weight");
        let (lw, lwl) = find_tensor_any(&shards, &["lm_head.weight", "language_model.lm_head.weight"]);
        let ls_v = find_tensor_bf16_any(&shards, &["lm_head.scales", "language_model.lm_head.scales"]);
        let lb_v = find_tensor_bf16_any(&shards, &["lm_head.biases", "language_model.lm_head.biases"]);
        let (es, esl) = es_v.as_ptr_len();
        let (eb, ebl) = eb_v.as_ptr_len();
        let (fnw, fnl) = fnw_v.as_ptr_len();
        let (ls, lsl) = ls_v.as_ptr_len();
        let (lb, lbl) = lb_v.as_ptr_len();
        unsafe {
            fm_glimmer_set_global(handle, ew, ewl, es, esl, eb, ebl, fnw, fnl, lw, lwl, ls, lsl, lb, lbl);
        }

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
                let (w, wl) = find_tensor(&shards, &format!("language_model.model.layers.{}.{}.weight", l, pname));
                let s_v = find_tensor_bf16(&shards, &format!("language_model.model.layers.{}.{}.scales", l, pname));
                let b_v = find_tensor_bf16(&shards, &format!("language_model.model.layers.{}.{}.biases", l, pname));
                let (s, sl) = s_v.as_ptr_len();
                let (b, bl) = b_v.as_ptr_len();
                unsafe { fm_glimmer_set_layer_proj(handle, l, pk as u32, w, wl, s, sl, b, bl) };
            }
            for (nk, nname) in norm_names.iter().enumerate() {
                let n_v = find_tensor_bf16(&shards, &format!("language_model.model.layers.{}.{}", l, nname));
                let (nw, nwl) = n_v.as_ptr_len();
                unsafe { fm_glimmer_set_layer_norm(handle, l, nk as u32, nw, nwl) };
            }
        }
        drop(shards);

        let mut has_dflash = false;
        if let Some(ddir) = draft_dir {
            let dshards = open_shards(ddir);
            let target_ids: [u32; 5] = [1, 13, 25, 37, 49];
            let ready = unsafe { fm_dflash_init(handle, 5, 8, target_ids.as_ptr()) };
            assert!(ready != 0, "fm_dflash_init failed: no memory for a {}-token draft KV cache", context);

            let (fc_w, fc_wl) = find_tensor(&dshards, "fc.weight");
            let (fc_s, fc_sl) = find_tensor(&dshards, "fc.scales");
            let (fc_b, fc_bl) = find_tensor(&dshards, "fc.biases");
            let (hn, hnl) = find_tensor(&dshards, "hidden_norm.weight");
            let (fn_, fnl_) = find_tensor(&dshards, "norm.weight");
            let (hp, hpl) = find_tensor(&dshards, "candidate_selector.hidden_projection.weight");
            let (pcb, pcbl) = find_tensor(&dshards, "candidate_selector.predecessor_codebook.weight");
            let (scb, scbl) = find_tensor(&dshards, "candidate_selector.successor_codebook.weight");
            unsafe {
                fm_dflash_set_global(
                    handle, fc_w, fc_wl, fc_s, fc_sl, fc_b, fc_bl,
                    hn, hnl, fn_, fnl_, hp, hpl, pcb, pcbl, scb, scbl,
                );
            }

            let df_projs = [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ];
            let df_dense = [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "attention_conv.base_kernel",
                "attention_conv.kernel_projection.weight",
                "mlp_conv.base_kernel",
                "mlp_conv.kernel_projection.weight",
            ];

            for l in 0..5u32 {
                for (pk, pname) in df_projs.iter().enumerate() {
                    let (w, wl) = find_tensor(&dshards, &format!("layers.{}.{}.weight", l, pname));
                    let (s, sl) = find_tensor(&dshards, &format!("layers.{}.{}.scales", l, pname));
                    let (b, bl) = find_tensor(&dshards, &format!("layers.{}.{}.biases", l, pname));
                    unsafe { fm_dflash_set_layer_proj(handle, l, pk as u32, w, wl, s, sl, b, bl) };
                }
                for (dk, dname) in df_dense.iter().enumerate() {
                    let (w, wl) = find_tensor(&dshards, &format!("layers.{}.{}", l, dname));
                    unsafe { fm_dflash_set_layer_dense(handle, l, dk as u32, w, wl) };
                }
            }
            drop(dshards);
            has_dflash = true;
        }
        unsafe { fm_glimmer_finalize_fusion(handle) };

        println!(
            "[ForkMind v4 Native] Loaded 52L 30B Q4{} into Metal 4 in {:.2}s",
            if has_dflash { " + 5L DFlash-2 Draft" } else { "" },
            t_load.elapsed().as_secs_f64()
        );

        Self { handle, has_dflash, context }
    }

    /// Setting `stop` ends generation before the next GPU pass (prefill chunk or decode round).
    pub fn generate<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        block_size: u32,
        use_pend: bool,
        stop: &AtomicBool,
        mut on_tokens: F,
    ) -> GenerateStats
    where
        F: FnMut(&[i32]),
    {
        unsafe { fm_glimmer_reset_kv(self.handle) };

        let t_pf = Instant::now();
        let mut pos: u32 = 0;
        let mut first_tok: i32 = -1;
        let capture = if self.has_dflash { 1u32 } else { 0u32 };

        // Batched prefill in large chunks of 128 (uses M5 NAX 32x128 prefill tile!)
        let mut idx = 0usize;
        while idx < prompt_ids.len() && !stop.load(Ordering::Relaxed) {
            let chunk_end = (idx + 128).min(prompt_ids.len());
            let chunk = &prompt_ids[idx..chunk_end];
            let is_last = chunk_end == prompt_ids.len();
            let compute_logits = if is_last { 2u32 } else { 0u32 }; // 2 = logits for last row only
            let mut top1 = [0i32; 16];
            let mut gms = 0.0f64;
            let t = unsafe {
                fm_glimmer_forward_batch(
                    self.handle,
                    chunk.as_ptr(),
                    chunk.len() as u32,
                    pos,
                    compute_logits,
                    capture,
                    capture, // ingest_dflash_ctx immediately during prefill!
                    top1.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut gms,
                )
            };
            if is_last {
                first_tok = t;
            }
            pos += chunk.len() as u32;
            idx = chunk_end;
        }
        let prefill_s = t_pf.elapsed().as_secs_f64();

        let mut out_ids = Vec::with_capacity(max_new_tokens);
        let mut target_gpu_ms = 0.0f64;
        let mut draft_gpu_ms = 0.0f64;
        let mut verify_rounds = 0usize;
        let mut total_accepted = 0usize;
        let mut pend_rescued = 0usize;

        if first_tok < 0 {
            return GenerateStats {
                tokens: out_ids,
                prompt_tokens: prompt_ids.len(),
                prefill_s,
                decode_s: 0.0,
                target_gpu_ms,
                draft_gpu_ms,
                verify_rounds,
                total_accepted,
                pend_rescued,
            };
        }
        out_ids.push(first_tok);
        on_tokens(&[first_tok]);
        if EOS_IDS.contains(&first_tok) {
            return GenerateStats {
                tokens: out_ids,
                prompt_tokens: prompt_ids.len(),
                prefill_s,
                decode_s: 0.0,
                target_gpu_ms,
                draft_gpu_ms,
                verify_rounds,
                total_accepted,
                pend_rescued,
            };
        }

        let t_dec = Instant::now();

        if !self.has_dflash || block_size <= 1 {
            // Pure AR decode
            let mut cur_tok = first_tok;
            while out_ids.len() < max_new_tokens && !stop.load(Ordering::Relaxed) {
                let tid = cur_tok as u32;
                let mut top1 = [0i32; 1];
                let mut gms = 0.0f64;
                cur_tok = unsafe {
                    fm_glimmer_forward_batch(
                        self.handle,
                        &tid,
                        1,
                        pos,
                        1,
                        0,
                        0,
                        top1.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        &mut gms,
                    )
                };
                target_gpu_ms += gms;
                pos += 1;
                if cur_tok < 0 {
                    break;
                }
                out_ids.push(cur_tok);
                on_tokens(&[cur_tok]);
                if EOS_IDS.contains(&cur_tok) {
                    break;
                }
            }
        } else {
            // Native DFlash-2 + N-gram Lookup + Blood PEND Speculative Decoding Loop!
            let mut pending_ctx_rows: u32 = 0; // Prompt ctx already ingested during prefill
            let mut cur_bs: u32 = if block_size >= 16 { 8 } else { block_size };
            let mut ema_acc: f32 = 2.5;
            let mut history: Vec<i32> = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
            for &id in prompt_ids {
                history.push(id as i32);
            }
            history.push(first_tok);
            while out_ids.len() < max_new_tokens && !stop.load(Ordering::Relaxed) {
                let remain = max_new_tokens - out_ids.len();
                let bs = (cur_bs as usize).min(remain + 1).min(16) as u32;
                if bs <= 1 {
                    break;
                }
                let anchor = *out_ids.last().unwrap() as u32;
                let mut draft_ids = [0i32; 16];
                let n_draft_u: usize;
                let mut pre_ingest_mode: u32 = 0;

                // Try zero-cost N-gram Lookup Speculation first (skips 5-layer DFlash GPU pass!)
                if let Some(ng) = ngram_lookup_draft(&history, (bs - 1) as usize) {
                    n_draft_u = ng.len();
                    for (i, &tok) in ng.iter().enumerate() {
                        draft_ids[i] = tok;
                    }
                    // Pre-ingest any pending target hidden states inside the target verify CB!
                    if pending_ctx_rows > 0 {
                        pre_ingest_mode = pending_ctx_rows + 2;
                    }
                } else {
                    let mut d_ms = 0.0f64;
                    let n_draft = unsafe {
                        fm_dflash_propose(
                            self.handle,
                            anchor,
                            DFLASH_MASK_ID,
                            bs,
                            pending_ctx_rows,
                            draft_ids.as_mut_ptr(),
                            &mut d_ms,
                        )
                    };
                    draft_gpu_ms += d_ms;
                    if n_draft <= 0 {
                        break;
                    }
                    n_draft_u = n_draft as usize;
                }
                let verify_m = (n_draft_u + 1) as u32;

                // Build verify block: [anchor, draft_0, ..., draft_{n_draft-1}] (M = verify_m)
                let mut verify_in = [0u32; 16];
                verify_in[0] = anchor;
                for i in 0..n_draft_u {
                    verify_in[i + 1] = draft_ids[i] as u32;
                }
                let mut top1 = [0i32; 16];
                let mut r_vals = [0.0f32; 16];
                let mut c_vals = [0.0f32; 16];
                let mut t_ms = 0.0f64;
                unsafe {
                    fm_glimmer_forward_batch(
                        self.handle,
                        verify_in.as_ptr(),
                        verify_m,
                        pos,
                        1, // compute logits for all verify_m rows
                        1, // capture 5-layer hidden states into b_tap
                        pre_ingest_mode, // 0 or (pending_ctx_rows + 2) for zero-sync pre-ingest
                        top1.as_mut_ptr(),
                        r_vals.as_mut_ptr(),
                        c_vals.as_mut_ptr(),
                        &mut t_ms,
                    );
                }
                target_gpu_ms += t_ms;
                verify_rounds += 1;

                // Blood 0.0.29 FFI PEND verification (~127 ns!)
                // Note: top1[0..n_draft] predicts positions 1..n_draft; top1[n_draft] is bonus!
                let (tau_r, z0, lambda_z, tau_d, w_max) = if use_pend {
                    // Calibrated PEND (arXiv:2612.46503v1): rescues near-tie Japanese particles/synonyms
                    // (p(draft) >= 0.15 * p(top1)) when >=1 confident downstream token aligns with target top1!
                    (0.85f32, 0.25f32, 0.20f32, 0.30f32, 6i32)
                } else {
                    // Exact lossless greedy verification
                    (-1.0f32, -1.0f32, -1.0f32, -1.0f32, 0i32)
                };
                let pend = blood_ffi::pend_verify(
                    &draft_ids[..n_draft_u],
                    &top1[..=n_draft_u],
                    &r_vals[..n_draft_u],
                    &c_vals[..n_draft_u],
                    tau_r,
                    z0,
                    lambda_z,
                    tau_d,
                    w_max,
                );

                let acc = (pend.accepted as usize).min(n_draft_u);
                total_accepted += acc;
                pend_rescued += pend.rescued as usize;

                // Update Adaptive Block Size (8 <-> 16) when max block_size >= 16
                if block_size >= 16 {
                    ema_acc = 0.65 * ema_acc + 0.35 * (acc as f32);
                    if cur_bs == 8 && (acc >= 5 || ema_acc >= 3.5) {
                        cur_bs = 16;
                    } else if cur_bs == 16 && ema_acc < 2.6 && acc <= 2 {
                        cur_bs = 8;
                    }
                }

                // Commit accepted draft tokens + bonus token
                let mut step_emitted = Vec::with_capacity(acc + 1);
                let mut hit_eos = false;
                for i in 0..acc {
                    let tok = draft_ids[i];
                    step_emitted.push(tok);
                    if EOS_IDS.contains(&tok) {
                        hit_eos = true;
                        break;
                    }
                }
                if !hit_eos && out_ids.len() + step_emitted.len() < max_new_tokens {
                    let bonus = pend.bonus_token;
                    step_emitted.push(bonus);
                    if EOS_IDS.contains(&bonus) {
                        hit_eos = true;
                    }
                }

                // Truncate to max_new_tokens
                let allowed = max_new_tokens - out_ids.len();
                if step_emitted.len() > allowed {
                    step_emitted.truncate(allowed);
                }
                out_ids.extend_from_slice(&step_emitted);
                history.extend_from_slice(&step_emitted);
                on_tokens(&step_emitted);

                // Advance target KV position by (acc + 1) — zero-copy rollback of rejected tail!
                pos += (acc + 1) as u32;
                // Next DFlash-2 propose will ingest b_tap[0 .. acc + 1] into draft KV cache!
                pending_ctx_rows = (acc + 1) as u32;

                if hit_eos {
                    break;
                }
            }
        }

        let decode_s = t_dec.elapsed().as_secs_f64();
        GenerateStats {
            tokens: out_ids,
            prompt_tokens: prompt_ids.len(),
            prefill_s,
            decode_s,
            target_gpu_ms,
            draft_gpu_ms,
            verify_rounds,
            total_accepted,
            pend_rescued,
        }
    }
}

pub fn run_native_generate(
    metallib_path: &Path,
    model_dir: &Path,
    draft_dir: Option<&Path>,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    block_size: u32,
    use_pend: bool,
) -> Vec<i32> {
    let mut engine = GlimmerEngine::load(metallib_path, model_dir, draft_dir, context_from_env());
    let stats = engine.generate(prompt_ids, max_new_tokens, block_size, use_pend, &AtomicBool::new(false), |_| {});
    let gen_n = stats.tokens.len().saturating_sub(1);
    println!(
        "[ForkMind v4 Native] Prefilled {} tok in {:.2}s ({:.1} tok/s)",
        stats.prompt_tokens,
        stats.prefill_s,
        stats.prompt_tokens as f64 / stats.prefill_s.max(1e-6),
    );
    if stats.verify_rounds > 0 {
        let mat = (stats.total_accepted + stats.verify_rounds) as f64 / stats.verify_rounds as f64;
        println!(
            "[ForkMind v4 Native + DFlash-2{}] Decoded {} tok in {:.2}s = {:.1} t/s | MAT={:.2} | rounds={} | rescued={} | avg target={:.1}ms draft={:.1}ms",
            if use_pend { " + Blood PEND" } else { " (Exact)" },
            gen_n,
            stats.decode_s,
            gen_n as f64 / stats.decode_s.max(1e-6),
            mat,
            stats.verify_rounds,
            stats.pend_rescued,
            stats.target_gpu_ms / stats.verify_rounds as f64,
            stats.draft_gpu_ms / stats.verify_rounds as f64,
        );
    } else {
        println!(
            "[ForkMind v4 Native AR] Decoded {} tok in {:.2}s = {:.1} t/s (avg GPU {:.1} ms/tok)",
            gen_n,
            stats.decode_s,
            gen_n as f64 / stats.decode_s.max(1e-6),
            if gen_n > 0 { stats.target_gpu_ms / gen_n as f64 } else { 0.0 },
        );
    }
    println!("GENERATED_IDS={:?}", stats.tokens);
    stats.tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_defaults_and_can_be_set_from_outside() {
        assert_eq!(parse_context(None), Ok(24_576));
        assert_eq!(parse_context(Some("")), Ok(24_576));
        assert_eq!(parse_context(Some(" 8192 ")), Ok(8192));
        assert_eq!(parse_context(Some("1048576")), Ok(1_048_576));
        for bad in ["0", "255", "1048577", "-1", "24k", "99999999999"] {
            assert!(parse_context(Some(bad)).unwrap_err().contains("FORKMIND_CONTEXT"), "{}", bad);
        }
    }

    #[test]
    fn test_ngram_lookup_draft() {
        let h = vec![10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40];
        let d = ngram_lookup_draft(&h, 7).expect("should match 4-gram");
        assert_eq!(d, vec![50, 60, 70, 80, 99, 10, 20]);
        assert!(ngram_lookup_draft(&[1, 2, 3, 4, 5], 7).is_none());
    }
}
