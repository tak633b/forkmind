// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Full 52-Layer Muse-Glimmer-1.5-30B + DFlash-2 Draft Engine
// Bare-Metal Apple Silicon Metal 4 (Zero llama.cpp, Zero MLX, Zero Python!)
// Features:
//   - Single-CB batched prefill & M=1..16 speculative verification
//   - Zero-copy 5-layer hidden-state tap ([1, 13, 25, 37, 49]) into DFlash-2
//   - Full 5-layer DFlash-2 draft model (GroupedDynamicCausalConv + CandidateSelector)
//   - GPU Top-16 + PEND statistics feeding Blood 0.0.29 FFI `forkmind_pend_verify`
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FM_MAX_BATCH 128
#define FM_MAX_VERIFY 16
#define FM_DFLASH_LAYERS 5
#define FM_DFLASH_TOPK 16
#define FM_SELECTOR_RANK 256

typedef struct { uint32_t M, K, N, group_size; } QmmParams;
typedef struct { uint32_t hidden_size; float eps; } RmsParams;
typedef struct { uint32_t hidden_size; float eps; uint32_t add_to_residual; } CenteredRmsParams;
typedef struct { uint32_t dim; float eps; float scale; } ScalelessRmsParams;
typedef struct { uint32_t token_id; uint32_t hidden_size; float embed_scale; } EmbedQ4Params;
typedef struct { uint32_t M; uint32_t hidden_size; float embed_scale; uint32_t group_size; } BatchEmbedParams;
typedef struct { uint32_t num_heads; uint32_t head_dim; uint32_t pos_offset; float theta; } RopeParams;
typedef struct { uint32_t num_q_heads, num_kv_heads, head_dim, pos, window; float scale; } KvWriteAttnParams;
typedef struct {
    uint32_t num_q_heads, num_kv_heads, head_dim, pos, M, window, is_causal, has_gate;
    float scale;
} BatchKvAttnParams;
typedef struct { uint32_t M, H, num_slots, slot_idx; } TapHiddenParams;
typedef struct { uint32_t M, H, group_size, stage, add_to_out; } DynConvParams;
typedef struct { uint32_t dim; float eps; } HeadRmsParams;
typedef struct { uint32_t vocab_size; uint32_t compute_pend; } ArgmaxParams;
typedef struct { uint32_t M, FFN; } SwigluSplitParams;
typedef struct { uint32_t M, q_dim, kv_dim; } SplitQkvgParams;

typedef struct {
    id<MTLBuffer> w;
    id<MTLBuffer> s;
    id<MTLBuffer> b;
    uint32_t bits;       // auto-detected: 2, 3, 4, 6, or 8
    uint32_t group_size; // auto-detected: 64 or 128
} Q4Linear;

typedef struct {
    id<MTLBuffer> in_norm;
    id<MTLBuffer> post_attn_norm;
    id<MTLBuffer> pre_ffn_norm;
    id<MTLBuffer> post_ffn_norm;
    Q4Linear q, k, v, o, attn_gate;
    Q4Linear mlp_gate, mlp_up, mlp_down;
    Q4Linear qkvg;        // fused [q; k; v; attn_gate] (when same bit-width)
    Q4Linear mlp_gate_up; // fused [mlp_gate; mlp_up]   (when same bit-width)
    bool has_fused_qkvg;
    bool has_fused_mlp;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    bool is_sliding;
} GlimmerLayer;

typedef struct {
    id<MTLBuffer> in_norm;
    id<MTLBuffer> post_attn_norm;
    id<MTLBuffer> q_norm;
    id<MTLBuffer> k_norm;
    id<MTLBuffer> attn_conv_base; // BF16 [2, 2, H]
    id<MTLBuffer> attn_conv_proj; // BF16 [1664, H]
    id<MTLBuffer> mlp_conv_base;  // BF16 [2, 2, H]
    id<MTLBuffer> mlp_conv_proj;  // BF16 [1664, H]
    Q4Linear q, k, v, o;
    Q4Linear qkv;
    Q4Linear mlp_gate, mlp_up, mlp_down;
    Q4Linear mlp_gate_up;
    bool has_fused_qkv;
    bool has_fused_mlp;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
} DFlashLayer;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

@interface FmGlimmerObj : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    bool is_m5;

    // Pipelines
    id<MTLComputePipelineState> p_emb_q2;
    id<MTLComputePipelineState> p_emb_q3;
    id<MTLComputePipelineState> p_emb_batch;
    id<MTLComputePipelineState> p_emb_q6;
    id<MTLComputePipelineState> p_emb_q8;
    id<MTLComputePipelineState> p_srms;
    id<MTLComputePipelineState> p_crms_batch;
    id<MTLComputePipelineState> p_rms;
    id<MTLComputePipelineState> p_q2_m1;
    id<MTLComputePipelineState> p_q3_m1;
    id<MTLComputePipelineState> p_q4_m1;
    id<MTLComputePipelineState> p_q6_m1;
    id<MTLComputePipelineState> p_q8_m1;
    id<MTLComputePipelineState> p_q2_m8;
    id<MTLComputePipelineState> p_q3_m8;
    id<MTLComputePipelineState> p_q4_m8;
    id<MTLComputePipelineState> p_q8_m8;
    id<MTLComputePipelineState> p_q2_mm;
    id<MTLComputePipelineState> p_q3_mm;
    id<MTLComputePipelineState> p_q4_mm;
    id<MTLComputePipelineState> p_q4_prefill;
    id<MTLComputePipelineState> p_qact_i8;
    id<MTLComputePipelineState> p_q4_prefill_i8;
    id<MTLComputePipelineState> p_q6_mm;
    id<MTLComputePipelineState> p_q8_mm;
    id<MTLComputePipelineState> p_rope_batch;
    id<MTLComputePipelineState> p_kvw_batch;
    id<MTLComputePipelineState> p_gqa_batch;
    id<MTLComputePipelineState> p_gqa_flash;
    id<MTLComputePipelineState> p_swi;
    id<MTLComputePipelineState> p_swi_split;
    id<MTLComputePipelineState> p_split_qkv;
    id<MTLComputePipelineState> p_split_qkvg;
    id<MTLComputePipelineState> p_tap;
    id<MTLComputePipelineState> p_dense;
    id<MTLComputePipelineState> p_dynconv;
    id<MTLComputePipelineState> p_hrms;
    id<MTLComputePipelineState> p_topk;

    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t ffn_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq;
    uint32_t sliding_window;

    Q4Linear embed_tokens;
    Q4Linear lm_head;
    id<MTLBuffer> final_norm;

    GlimmerLayer *layers;

    // Target batched scratch buffers (sized for FM_MAX_BATCH rows)
    id<MTLBuffer> b_tok_ids;  // Shared uint32[16]
    id<MTLBuffer> b_h;        // [16, H]
    id<MTLBuffer> b_norm;     // [16, H]
    id<MTLBuffer> b_q;        // [16, q_dim]
    id<MTLBuffer> b_k;        // [16, kv_dim]
    id<MTLBuffer> b_v;        // [16, kv_dim]
    id<MTLBuffer> b_agate;    // [16, q_dim]
    id<MTLBuffer> b_qkvg;     // [16, 2*q_dim + 2*kv_dim]
    id<MTLBuffer> b_attn;     // [16, q_dim]
    id<MTLBuffer> b_o;        // [16, H]
    id<MTLBuffer> b_mgate;    // [128, FFN]
    id<MTLBuffer> b_act_i8;   // [128, max(H, FFN)] int8 activation scratch for M5 INT8 prefill
    id<MTLBuffer> b_act_meta; // [128, max(H, FFN)/64] float2(sx, xsum)
    id<MTLBuffer> b_mup;      // [16, FFN]
    id<MTLBuffer> b_mgate_up; // [16, 2*FFN]
    id<MTLBuffer> b_logits;   // [16, vocab]
    id<MTLBuffer> b_tap;      // [16, 5 * H]

    // Shared GPU->CPU outputs for Top-16 + PEND stats
    id<MTLBuffer> b_top1;     // int32[16]
    id<MTLBuffer> b_r_vals;   // float[16]
    id<MTLBuffer> b_c_vals;   // float[16]
    id<MTLBuffer> b_topk_ids; // int32[16 * 16]
    id<MTLBuffer> b_topk_val; // float[16 * 16]

    // Optional DFlash-2 Draft Model state
    bool has_dflash;
    uint32_t df_num_layers;
    uint32_t df_num_kv_heads;
    uint32_t df_ctx_len;
    uint32_t df_target_ids[FM_DFLASH_LAYERS];
    Q4Linear df_fc;
    id<MTLBuffer> df_hidden_norm;
    id<MTLBuffer> df_final_norm;
    id<MTLBuffer> df_sel_hproj; // BF16 [256, H]
    uint16_t *df_pred_cb;       // Host copy BF16 [vocab, 256]
    uint16_t *df_succ_cb;       // Host copy BF16 [vocab, 256]
    DFlashLayer *df_layers;

    // DFlash-2 scratch buffers
    id<MTLBuffer> df_b_ctx;    // [16, H]
    id<MTLBuffer> df_b_h;      // [16, H]
    id<MTLBuffer> df_b_xnorm;  // [16, H]
    id<MTLBuffer> df_b_xconv;  // [16, H]
    id<MTLBuffer> df_b_dyn;    // [16, 1664]
    id<MTLBuffer> df_b_k;      // [16, 8*128]
    id<MTLBuffer> df_b_v;      // [16, 8*128]
    id<MTLBuffer> df_b_hproj;  // Shared BF16 [16, 256]
}
@end

@implementation FmGlimmerObj
@end

static id<MTLComputePipelineState> g_load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "[Glimmer] missing kernel: %s\n", [name UTF8String]); return nil; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "[Glimmer] pso fail %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]); }
    return pso;
}

static id<MTLBuffer> mk_buf(id<MTLDevice> dev, const void *src, size_t len) {
    return [dev newBufferWithBytes:src length:len options:MTLResourceStorageModeShared];
}

// GPU-Private buffer upload via Blit encoder (enables Apple Silicon GPU SLC/DRAM compression!)
static id<MTLBuffer> mk_priv_buf(id<MTLDevice> dev, id<MTLCommandQueue> queue, const void *src, size_t len) {
    @autoreleasepool {
        id<MTLBuffer> stg = [dev newBufferWithBytes:src length:len options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0 size:len];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return dst;
    }
}

static id<MTLBuffer> concat_priv_bufs(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLBuffer> __strong *src_list, int count) {
    @autoreleasepool {
        size_t total = 0;
        for (int i = 0; i < count; ++i) total += [src_list[i] length];
        id<MTLBuffer> dst = [dev newBufferWithLength:total options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t off = 0;
        for (int i = 0; i < count; ++i) {
            size_t len = [src_list[i] length];
            [blit copyFromBuffer:src_list[i] sourceOffset:0 toBuffer:dst destinationOffset:off size:len];
            off += len;
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return dst;
    }
}

void *fm_glimmer_create(
    const char *metallib_path,
    uint32_t num_layers,
    uint32_t hidden_size,
    uint32_t ffn_size,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t vocab_size,
    uint32_t max_seq,
    uint32_t sliding_window
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) return NULL;

        FmGlimmerObj *m = [[FmGlimmerObj alloc] init];
        m->dev = dev;
        m->queue = queue;
        m->lib = lib;
        m->is_m5 = ([[dev name] rangeOfString:@"M5"].location != NSNotFound);

        m->p_emb_q2     = g_load_pso(dev, lib, @"forkmind_embed_q2_bf16_batch");
        m->p_emb_q3     = g_load_pso(dev, lib, @"forkmind_embed_q3_bf16_batch");
        m->p_emb_batch  = g_load_pso(dev, lib, @"forkmind_embed_q4_bf16_batch");
        m->p_emb_q6     = g_load_pso(dev, lib, @"forkmind_embed_q6_bf16_batch");
        m->p_emb_q8     = g_load_pso(dev, lib, @"forkmind_embed_q8_bf16_batch");
        m->p_srms       = g_load_pso(dev, lib, @"forkmind_scaleless_rmsnorm_bf16");
        m->p_crms_batch = g_load_pso(dev, lib, @"forkmind_centered_rmsnorm_bf16_batch");
        m->p_rms        = g_load_pso(dev, lib, @"forkmind_rmsnorm_bf16");
        m->p_q2_m1      = g_load_pso(dev, lib, @"forkmind_q2_gemv_bf16_vec4");
        m->p_q3_m1      = g_load_pso(dev, lib, @"forkmind_q3_gemv_bf16_vec4");
        m->p_q4_m1      = g_load_pso(dev, lib, @"forkmind_q4_gemv_bf16_vec4");
        m->p_q6_m1      = g_load_pso(dev, lib, @"forkmind_q6_gemv_bf16_vec4");
        m->p_q8_m1      = g_load_pso(dev, lib, @"forkmind_q8_gemv_bf16_vec4");
        if (m->is_m5) {
            m->p_q2_m8      = g_load_pso(dev, lib, @"forkmind_q2_verify_bf16_nax");
            m->p_q3_m8      = g_load_pso(dev, lib, @"forkmind_q3_verify_bf16_nax");
            m->p_q4_m8      = g_load_pso(dev, lib, @"forkmind_q4_verify_bf16_nax_reg_m8");
            m->p_q8_m8      = g_load_pso(dev, lib, @"forkmind_q8_verify_bf16_nax");
            m->p_q2_mm      = g_load_pso(dev, lib, @"forkmind_q2_verify_bf16_nax");
            m->p_q3_mm      = g_load_pso(dev, lib, @"forkmind_q3_verify_bf16_nax");
            m->p_q4_mm         = g_load_pso(dev, lib, @"forkmind_q4_verify_bf16_nax_reg_m16");
            m->p_q4_prefill    = g_load_pso(dev, lib, @"forkmind_q4_prefill_bf16_nax_reg");
            m->p_qact_i8       = g_load_pso(dev, lib, @"forkmind_quantize_act_int8_g64");
            m->p_q4_prefill_i8 = g_load_pso(dev, lib, @"forkmind_q4_prefill_int8_nax");
            m->p_q6_mm         = g_load_pso(dev, lib, @"forkmind_q6_verify_bf16_nax");
            m->p_q8_mm      = g_load_pso(dev, lib, @"forkmind_q8_verify_bf16_nax");
        } else {
            // M1 / M2 / M3 / M4: zero-bank-conflict BN=32 hardware simdgroup_half8x8 MMA
            m->p_q2_m8  = g_load_pso(dev, lib, @"forkmind_q2_verify_bf16_mma");
            m->p_q3_m8  = g_load_pso(dev, lib, @"forkmind_q3_verify_bf16_mma");
            m->p_q4_m8  = g_load_pso(dev, lib, @"forkmind_q4_verify_bf16_mma");
            m->p_q8_m8  = g_load_pso(dev, lib, @"forkmind_q8_verify_bf16_mma");
            m->p_q2_mm  = g_load_pso(dev, lib, @"forkmind_q2_verify_bf16_mma");
            m->p_q3_mm  = g_load_pso(dev, lib, @"forkmind_q3_verify_bf16_mma");
            m->p_q4_mm  = g_load_pso(dev, lib, @"forkmind_q4_verify_bf16_mma");
            m->p_q6_mm  = g_load_pso(dev, lib, @"forkmind_q6_verify_bf16_nax");
            m->p_q8_mm  = g_load_pso(dev, lib, @"forkmind_q8_verify_bf16_mma");
        }
        m->p_rope_batch = g_load_pso(dev, lib, @"forkmind_rope_bf16_batch");
        m->p_kvw_batch  = g_load_pso(dev, lib, @"forkmind_kv_write_bf16_batch");
        m->p_gqa_batch  = g_load_pso(dev, lib, @"forkmind_gqa_batch_bf16");
        m->p_gqa_flash  = g_load_pso(dev, lib, @"forkmind_gqa_flash_bf16");
        m->p_swi        = g_load_pso(dev, lib, @"forkmind_swiglu_bf16");
        m->p_swi_split  = g_load_pso(dev, lib, @"forkmind_swiglu_split_bf16");
        m->p_split_qkv  = g_load_pso(dev, lib, @"forkmind_split_qkv_bf16");
        m->p_split_qkvg = g_load_pso(dev, lib, @"forkmind_split_qkvg_bf16");
        m->p_tap        = g_load_pso(dev, lib, @"forkmind_tap_hidden_bf16");
        m->p_dense      = g_load_pso(dev, lib, @"forkmind_dense_bf16_gemm");
        m->p_dynconv    = g_load_pso(dev, lib, @"forkmind_grouped_dyn_conv_bf16");
        m->p_hrms       = g_load_pso(dev, lib, @"forkmind_rmsnorm_head_bf16");
        m->p_topk       = g_load_pso(dev, lib, @"forkmind_topk16_pend_bf16");

        if (!m->p_emb_batch || !m->p_srms || !m->p_crms_batch || !m->p_rms || !m->p_q4_m1 ||
            !m->p_q4_mm || !m->p_rope_batch || !m->p_kvw_batch || !m->p_gqa_batch || !m->p_swi ||
            !m->p_tap || !m->p_dense || !m->p_dynconv || !m->p_hrms || !m->p_topk) {
            return NULL;
        }

        m->num_layers = num_layers;
        m->hidden_size = hidden_size;
        m->ffn_size = ffn_size;
        m->num_q_heads = num_q_heads;
        m->num_kv_heads = num_kv_heads;
        m->head_dim = head_dim;
        m->vocab_size = vocab_size;
        m->max_seq = max_seq;
        m->sliding_window = sliding_window;

        m->layers = (GlimmerLayer *)calloc(num_layers, sizeof(GlimmerLayer));
        size_t kv_bytes = (size_t)max_seq * num_kv_heads * head_dim * 2;
        for (uint32_t l = 0; l < num_layers; ++l) {
            m->layers[l].is_sliding = ((l % 4) != 3);
            m->layers[l].k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
            m->layers[l].v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
            if (!m->layers[l].k_cache || !m->layers[l].v_cache) return NULL;
        }

        uint32_t q_dim = num_q_heads * head_dim;
        uint32_t kv_dim = num_kv_heads * head_dim;
        m->b_tok_ids  = [dev newBufferWithLength:(FM_MAX_BATCH + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m->b_h        = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * hidden_size * 2 options:MTLResourceStorageModePrivate];
        m->b_norm     = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * hidden_size * 2 options:MTLResourceStorageModePrivate];
        m->b_q        = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * q_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_k        = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * kv_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_v        = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * kv_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_agate    = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * q_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_qkvg     = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * (2 * q_dim + 2 * kv_dim) * 2 options:MTLResourceStorageModePrivate];
        m->b_attn     = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * q_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_o        = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * hidden_size * 2 options:MTLResourceStorageModePrivate];
        m->b_mgate    = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * ffn_size * 2 options:MTLResourceStorageModePrivate];
        uint32_t max_k = (ffn_size > hidden_size * FM_DFLASH_LAYERS) ? ffn_size : (hidden_size * FM_DFLASH_LAYERS);
        m->b_act_i8   = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * max_k options:MTLResourceStorageModePrivate];
        m->b_act_meta = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * (max_k / 64) * 8 options:MTLResourceStorageModePrivate];
        m->b_mup      = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * ffn_size * 2 options:MTLResourceStorageModePrivate];
        m->b_mgate_up = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * (2 * ffn_size) * 2 options:MTLResourceStorageModePrivate];
        m->b_logits   = [dev newBufferWithLength:(size_t)FM_MAX_VERIFY * vocab_size * 2 options:MTLResourceStorageModePrivate];
        m->b_tap      = [dev newBufferWithLength:(size_t)FM_MAX_BATCH * FM_DFLASH_LAYERS * hidden_size * 2 options:MTLResourceStorageModePrivate];

        m->b_top1     = [dev newBufferWithLength:FM_MAX_BATCH * sizeof(int32_t) options:MTLResourceStorageModeShared];
        m->b_r_vals   = [dev newBufferWithLength:FM_MAX_BATCH * sizeof(float) options:MTLResourceStorageModeShared];
        m->b_c_vals   = [dev newBufferWithLength:FM_MAX_BATCH * sizeof(float) options:MTLResourceStorageModeShared];
        m->b_topk_ids = [dev newBufferWithLength:FM_MAX_BATCH * FM_DFLASH_TOPK * sizeof(int32_t) options:MTLResourceStorageModeShared];
        m->b_topk_val = [dev newBufferWithLength:FM_MAX_BATCH * FM_DFLASH_TOPK * sizeof(float) options:MTLResourceStorageModeShared];

        m->has_dflash = false;
        m->df_ctx_len = 0;
        m->df_target_ids[0] = 1;
        m->df_target_ids[1] = 13;
        m->df_target_ids[2] = 25;
        m->df_target_ids[3] = 37;
        m->df_target_ids[4] = 49;

        return (__bridge_retained void *)m;
    }
}

static inline void detect_qbits_gs(size_t w_len, size_t s_len, uint32_t K, uint32_t N, uint32_t *out_bits, uint32_t *out_gs) {
    uint64_t total_elems = (uint64_t)N * (uint64_t)K;
    if (s_len == 0 || total_elems == 0) {
        *out_bits = 4;
        *out_gs = 64;
        return;
    }
    uint32_t b = (uint32_t)((w_len * 8ULL + total_elems / 2ULL) / total_elems);
    uint32_t gs = (uint32_t)((total_elems * 2ULL + s_len / 2ULL) / s_len);
    *out_bits = (b == 2 || b == 3 || b == 4 || b == 6 || b == 8) ? b : 4;
    *out_gs   = (gs == 128) ? 128 : 64;
}

void fm_glimmer_set_global(
    void *handle,
    const void *ew, size_t ew_len, const void *es, size_t es_len, const void *eb, size_t eb_len,
    const void *fn, size_t fn_len,
    const void *lw, size_t lw_len, const void *ls, size_t ls_len, const void *lb, size_t lb_len
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        m->embed_tokens.w = mk_priv_buf(m->dev, m->queue, ew, ew_len);
        m->embed_tokens.s = mk_priv_buf(m->dev, m->queue, es, es_len);
        m->embed_tokens.b = mk_priv_buf(m->dev, m->queue, eb, eb_len);
        detect_qbits_gs(ew_len, es_len, m->hidden_size, m->vocab_size, &m->embed_tokens.bits, &m->embed_tokens.group_size);
        m->final_norm     = mk_priv_buf(m->dev, m->queue, fn, fn_len);
        m->lm_head.w      = mk_priv_buf(m->dev, m->queue, lw, lw_len);
        m->lm_head.s      = mk_priv_buf(m->dev, m->queue, ls, ls_len);
        m->lm_head.b      = mk_priv_buf(m->dev, m->queue, lb, lb_len);
        detect_qbits_gs(lw_len, ls_len, m->hidden_size, m->vocab_size, &m->lm_head.bits, &m->lm_head.group_size);
    }
}

void fm_glimmer_set_layer_proj(
    void *handle, uint32_t layer_idx, uint32_t proj_kind,
    const void *w, size_t w_len, const void *s, size_t s_len, const void *b, size_t b_len
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        GlimmerLayer *L = &m->layers[layer_idx];
        uint32_t H = m->hidden_size, FFN = m->ffn_size;
        uint32_t q_dim = m->num_q_heads * m->head_dim;
        uint32_t kv_dim = m->num_kv_heads * m->head_dim;
        Q4Linear *dst = NULL;
        uint32_t K = H, N = H;
        switch (proj_kind) {
            case 0: dst = &L->q;         K = H;   N = q_dim;  break;
            case 1: dst = &L->k;         K = H;   N = kv_dim; break;
            case 2: dst = &L->v;         K = H;   N = kv_dim; break;
            case 3: dst = &L->o;         K = q_dim; N = H;    break;
            case 4: dst = &L->attn_gate; K = H;   N = q_dim;  break;
            case 5: dst = &L->mlp_gate;  K = H;   N = FFN;    break;
            case 6: dst = &L->mlp_up;    K = H;   N = FFN;    break;
            case 7: dst = &L->mlp_down;  K = FFN; N = H;      break;
            default: return;
        }
        dst->w = mk_priv_buf(m->dev, m->queue, w, w_len);
        dst->s = mk_priv_buf(m->dev, m->queue, s, s_len);
        dst->b = mk_priv_buf(m->dev, m->queue, b, b_len);
        detect_qbits_gs(w_len, s_len, K, N, &dst->bits, &dst->group_size);
    }
}

void fm_glimmer_set_layer_norm(
    void *handle, uint32_t layer_idx, uint32_t norm_kind, const void *w, size_t w_len
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        GlimmerLayer *L = &m->layers[layer_idx];
        id<MTLBuffer> buf = mk_buf(m->dev, w, w_len);
        switch (norm_kind) {
            case 0: L->in_norm = buf; break;
            case 1: L->post_attn_norm = buf; break;
            case 2: L->pre_ffn_norm = buf; break;
            case 3: L->post_ffn_norm = buf; break;
            default: break;
        }
    }
}

// ---------------------------------------------------------------------------
// DFlash-2 Draft Model Setup (shares embed_tokens, lm_head, and GPU device!)
// ---------------------------------------------------------------------------
// Returns 0 when the draft KV cache could not be allocated.
int32_t fm_dflash_init(void *handle, uint32_t num_layers, uint32_t num_kv_heads, const uint32_t *target_layer_ids) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        m->has_dflash = true;
        m->df_num_layers = num_layers;
        m->df_num_kv_heads = num_kv_heads;
        m->df_ctx_len = 0;
        for (uint32_t i = 0; i < FM_DFLASH_LAYERS; ++i) {
            m->df_target_ids[i] = target_layer_ids[i];
        }
        m->df_layers = (DFlashLayer *)calloc(num_layers, sizeof(DFlashLayer));
        size_t kv_bytes = (size_t)(m->max_seq + FM_MAX_BATCH) * num_kv_heads * m->head_dim * 2;
        for (uint32_t l = 0; l < num_layers; ++l) {
            m->df_layers[l].k_cache = [m->dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
            m->df_layers[l].v_cache = [m->dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
            if (!m->df_layers[l].k_cache || !m->df_layers[l].v_cache) return 0;
        }
        uint32_t H = m->hidden_size;
        uint32_t df_kv_dim = num_kv_heads * m->head_dim;
        uint32_t dyn_dim = 4 * (H / 16); // 4 * 416 = 1664
        m->df_b_ctx   = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * H * 2 options:MTLResourceStorageModePrivate];
        m->df_b_h     = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * H * 2 options:MTLResourceStorageModePrivate];
        m->df_b_xnorm = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * H * 2 options:MTLResourceStorageModePrivate];
        m->df_b_xconv = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * H * 2 options:MTLResourceStorageModePrivate];
        m->df_b_dyn   = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * dyn_dim * 2 options:MTLResourceStorageModePrivate];
        m->df_b_k     = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * df_kv_dim * 2 options:MTLResourceStorageModePrivate];
        m->df_b_v     = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * df_kv_dim * 2 options:MTLResourceStorageModePrivate];
        m->df_b_hproj = [m->dev newBufferWithLength:(size_t)FM_MAX_BATCH * FM_SELECTOR_RANK * 2 options:MTLResourceStorageModeShared];
        return 1;
    }
}

void fm_dflash_set_global(
    void *handle,
    const void *fc_w, size_t fc_wl, const void *fc_s, size_t fc_sl, const void *fc_b, size_t fc_bl,
    const void *hnorm, size_t hnorm_l,
    const void *fnorm, size_t fnorm_l,
    const void *hproj, size_t hproj_l,
    const void *pred_cb, size_t pred_l,
    const void *succ_cb, size_t succ_l
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        m->df_fc.w        = mk_priv_buf(m->dev, m->queue, fc_w, fc_wl);
        m->df_fc.s        = mk_priv_buf(m->dev, m->queue, fc_s, fc_sl);
        m->df_fc.b        = mk_priv_buf(m->dev, m->queue, fc_b, fc_bl);
        detect_qbits_gs(fc_wl, fc_sl, FM_DFLASH_LAYERS * m->hidden_size, m->hidden_size, &m->df_fc.bits, &m->df_fc.group_size);
        m->df_hidden_norm = mk_priv_buf(m->dev, m->queue, hnorm, hnorm_l);
        m->df_final_norm  = mk_priv_buf(m->dev, m->queue, fnorm, fnorm_l);
        m->df_sel_hproj   = mk_priv_buf(m->dev, m->queue, hproj, hproj_l);
        m->df_pred_cb = (uint16_t *)malloc(pred_l);
        memcpy(m->df_pred_cb, pred_cb, pred_l);
        m->df_succ_cb = (uint16_t *)malloc(succ_l);
        memcpy(m->df_succ_cb, succ_cb, succ_l);
    }
}

// proj_kind: 0=q, 1=k, 2=v, 3=o, 4=mlp_gate, 5=mlp_up, 6=mlp_down
void fm_dflash_set_layer_proj(
    void *handle, uint32_t layer_idx, uint32_t proj_kind,
    const void *w, size_t wl, const void *s, size_t sl, const void *b, size_t bl
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        DFlashLayer *L = &m->df_layers[layer_idx];
        uint32_t H = m->hidden_size, FFN = m->ffn_size;
        uint32_t q_dim = m->num_q_heads * m->head_dim;
        uint32_t df_kv_dim = m->df_num_kv_heads * m->head_dim;
        Q4Linear *dst = NULL;
        uint32_t K = H, N = H;
        switch (proj_kind) {
            case 0: dst = &L->q;        K = H;   N = q_dim;     break;
            case 1: dst = &L->k;        K = H;   N = df_kv_dim; break;
            case 2: dst = &L->v;        K = H;   N = df_kv_dim; break;
            case 3: dst = &L->o;        K = q_dim; N = H;       break;
            case 4: dst = &L->mlp_gate; K = H;   N = FFN;       break;
            case 5: dst = &L->mlp_up;   K = H;   N = FFN;       break;
            case 6: dst = &L->mlp_down; K = FFN; N = H;         break;
            default: return;
        }
        dst->w = mk_priv_buf(m->dev, m->queue, w, wl);
        dst->s = mk_priv_buf(m->dev, m->queue, s, sl);
        dst->b = mk_priv_buf(m->dev, m->queue, b, bl);
        detect_qbits_gs(wl, sl, K, N, &dst->bits, &dst->group_size);
    }
}

// tensor_kind: 0=in_norm, 1=post_attn_norm, 2=q_norm, 3=k_norm,
//              4=attn_conv_base, 5=attn_conv_proj, 6=mlp_conv_base, 7=mlp_conv_proj
void fm_dflash_set_layer_dense(
    void *handle, uint32_t layer_idx, uint32_t tensor_kind, const void *w, size_t wl
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        DFlashLayer *L = &m->df_layers[layer_idx];
        id<MTLBuffer> buf = mk_priv_buf(m->dev, m->queue, w, wl);
        switch (tensor_kind) {
            case 0: L->in_norm = buf; break;
            case 1: L->post_attn_norm = buf; break;
            case 2: L->q_norm = buf; break;
            case 3: L->k_norm = buf; break;
            case 4: L->attn_conv_base = buf; break;
            case 5: L->attn_conv_proj = buf; break;
            case 6: L->mlp_conv_base = buf; break;
            case 7: L->mlp_conv_proj = buf; break;
            default: break;
        }
    }
}

void fm_glimmer_finalize_fusion(void *handle) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        for (uint32_t l = 0; l < m->num_layers; ++l) {
            GlimmerLayer *L = &m->layers[l];
            // Fuse Q + K + V + AttnGate into 1 GPU-Private Q4Linear (when same bit-width AND group_size!)
            if (L->q.bits == L->k.bits && L->q.bits == L->v.bits && L->q.bits == L->attn_gate.bits &&
                L->q.group_size == L->k.group_size && L->q.group_size == L->v.group_size && L->q.group_size == L->attn_gate.group_size) {
                id<MTLBuffer> ws[4] = { L->q.w, L->k.w, L->v.w, L->attn_gate.w };
                id<MTLBuffer> ss[4] = { L->q.s, L->k.s, L->v.s, L->attn_gate.s };
                id<MTLBuffer> bs[4] = { L->q.b, L->k.b, L->v.b, L->attn_gate.b };
                L->qkvg.w = concat_priv_bufs(m->dev, m->queue, ws, 4);
                L->qkvg.s = concat_priv_bufs(m->dev, m->queue, ss, 4);
                L->qkvg.b = concat_priv_bufs(m->dev, m->queue, bs, 4);
                L->qkvg.bits = L->q.bits;
                L->qkvg.group_size = L->q.group_size;
                L->has_fused_qkvg = true;
                L->q.w = nil; L->q.s = nil; L->q.b = nil;
                L->k.w = nil; L->k.s = nil; L->k.b = nil;
                L->v.w = nil; L->v.s = nil; L->v.b = nil;
                L->attn_gate.w = nil; L->attn_gate.s = nil; L->attn_gate.b = nil;
            }
            // Fuse MLP Gate + Up into 1 GPU-Private Q4Linear (when same bit-width AND group_size!)
            if (L->mlp_gate.bits == L->mlp_up.bits && L->mlp_gate.group_size == L->mlp_up.group_size) {
                id<MTLBuffer> ws[2] = { L->mlp_gate.w, L->mlp_up.w };
                id<MTLBuffer> ss[2] = { L->mlp_gate.s, L->mlp_up.s };
                id<MTLBuffer> bs[2] = { L->mlp_gate.b, L->mlp_up.b };
                L->mlp_gate_up.w = concat_priv_bufs(m->dev, m->queue, ws, 2);
                L->mlp_gate_up.s = concat_priv_bufs(m->dev, m->queue, ss, 2);
                L->mlp_gate_up.b = concat_priv_bufs(m->dev, m->queue, bs, 2);
                L->mlp_gate_up.bits = L->mlp_gate.bits;
                L->mlp_gate_up.group_size = L->mlp_gate.group_size;
                L->has_fused_mlp = true;
                L->mlp_gate.w = nil; L->mlp_gate.s = nil; L->mlp_gate.b = nil;
                L->mlp_up.w = nil;   L->mlp_up.s = nil;   L->mlp_up.b = nil;
            }
        }
        // Also fuse DFlash-2 Draft Q+K+V and MLP Gate+Up into GPU-Private buffers (saves 15 Q4 dispatches/round!)
        if (m->has_dflash) {
            for (uint32_t l = 0; l < m->df_num_layers; ++l) {
                DFlashLayer *DL = &m->df_layers[l];
                if (DL->q.w && DL->k.w && DL->v.w && DL->q.bits == DL->k.bits && DL->q.bits == DL->v.bits &&
                    DL->q.group_size == DL->k.group_size && DL->q.group_size == DL->v.group_size) {
                    id<MTLBuffer> ws[3] = { DL->q.w, DL->k.w, DL->v.w };
                    id<MTLBuffer> ss[3] = { DL->q.s, DL->k.s, DL->v.s };
                    id<MTLBuffer> bs[3] = { DL->q.b, DL->k.b, DL->v.b };
                    DL->qkv.w = concat_priv_bufs(m->dev, m->queue, ws, 3);
                    DL->qkv.s = concat_priv_bufs(m->dev, m->queue, ss, 3);
                    DL->qkv.b = concat_priv_bufs(m->dev, m->queue, bs, 3);
                    DL->qkv.bits = DL->q.bits;
                    DL->qkv.group_size = DL->q.group_size;
                    DL->has_fused_qkv = true;
                    // Keep DL->k and DL->v for enc_dflash_ingest_ctx; release DL->q
                    DL->q.w = nil; DL->q.s = nil; DL->q.b = nil;
                }
                if (DL->mlp_gate.w && DL->mlp_up.w && DL->mlp_gate.bits == DL->mlp_up.bits &&
                    DL->mlp_gate.group_size == DL->mlp_up.group_size) {
                    id<MTLBuffer> ws[2] = { DL->mlp_gate.w, DL->mlp_up.w };
                    id<MTLBuffer> ss[2] = { DL->mlp_gate.s, DL->mlp_up.s };
                    id<MTLBuffer> bs[2] = { DL->mlp_gate.b, DL->mlp_up.b };
                    DL->mlp_gate_up.w = concat_priv_bufs(m->dev, m->queue, ws, 2);
                    DL->mlp_gate_up.s = concat_priv_bufs(m->dev, m->queue, ss, 2);
                    DL->mlp_gate_up.b = concat_priv_bufs(m->dev, m->queue, bs, 2);
                    DL->mlp_gate_up.bits = DL->mlp_gate.bits;
                    DL->mlp_gate_up.group_size = DL->mlp_gate.group_size;
                    DL->has_fused_mlp = true;
                    DL->mlp_gate.w = nil; DL->mlp_gate.s = nil; DL->mlp_gate.b = nil;
                    DL->mlp_up.w = nil;   DL->mlp_up.s = nil;   DL->mlp_up.b = nil;
                }
            }
        }
    }
}

void fm_glimmer_reset_kv(void *handle) {
    FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
    m->df_ctx_len = 0;
}

// ---------------------------------------------------------------------------
// Dispatch Helpers
// ---------------------------------------------------------------------------
static inline void enc_embed_m(
    id<MTLComputeCommandEncoder> enc,
    FmGlimmerObj *m,
    id<MTLBuffer> tok_ids,
    id<MTLBuffer> out_h,
    uint32_t M
) {
    uint32_t H = m->hidden_size;
    BatchEmbedParams ep = { M, H, 1.0f, m->embed_tokens.group_size };
    uint32_t threads_x = H / 8;
    if (m->embed_tokens.bits == 2) {
        [enc setComputePipelineState:m->p_emb_q2];
        threads_x = H / 16;
    } else if (m->embed_tokens.bits == 3) {
        [enc setComputePipelineState:m->p_emb_q3];
        threads_x = H / 8;
    } else if (m->embed_tokens.bits == 6) {
        [enc setComputePipelineState:m->p_emb_q6];
        threads_x = H / 4;
    } else if (m->embed_tokens.bits == 8) {
        [enc setComputePipelineState:m->p_emb_q8];
        threads_x = H / 4;
    } else {
        [enc setComputePipelineState:m->p_emb_batch];
    }
    [enc setBuffer:m->embed_tokens.w offset:0 atIndex:0];
    [enc setBuffer:m->embed_tokens.s offset:0 atIndex:1];
    [enc setBuffer:m->embed_tokens.b offset:0 atIndex:2];
    [enc setBuffer:tok_ids offset:0 atIndex:3];
    [enc setBuffer:out_h offset:0 atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(threads_x, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void enc_q4_m(
    id<MTLComputeCommandEncoder> enc,
    FmGlimmerObj *m,
    id<MTLBuffer> x, NSUInteger x_off,
    Q4Linear *lin,
    id<MTLBuffer> y, NSUInteger y_off,
    uint32_t M, uint32_t K, uint32_t N
) {
    QmmParams qp = { M, K, N, lin->group_size ? lin->group_size : 64 };
    if (M == 1) {
        if (lin->bits == 2) {
            [enc setComputePipelineState:m->p_q2_m1];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lin->w offset:0 atIndex:1];
            [enc setBuffer:lin->s offset:0 atIndex:2];
            [enc setBuffer:lin->b offset:0 atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lin->bits == 3) {
            [enc setComputePipelineState:m->p_q3_m1];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lin->w offset:0 atIndex:1];
            [enc setBuffer:lin->s offset:0 atIndex:2];
            [enc setBuffer:lin->b offset:0 atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lin->bits == 6) {
            [enc setComputePipelineState:m->p_q6_m1];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lin->w offset:0 atIndex:1];
            [enc setBuffer:lin->s offset:0 atIndex:2];
            [enc setBuffer:lin->b offset:0 atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lin->bits == 8) {
            [enc setComputePipelineState:m->p_q8_m1];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lin->w offset:0 atIndex:1];
            [enc setBuffer:lin->s offset:0 atIndex:2];
            [enc setBuffer:lin->b offset:0 atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:m->p_q4_m1];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lin->w offset:0 atIndex:1];
            [enc setBuffer:lin->s offset:0 atIndex:2];
            [enc setBuffer:lin->b offset:0 atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else if (m->is_m5 && lin->bits == 4) {
        if (M >= 32 && (K & 63u) == 0u && m->p_qact_i8 && m->p_q4_prefill_i8 && m->b_act_i8 && m->b_act_meta) {
            typedef struct { uint32_t M; uint32_t K; } QuantActParams;
            QuantActParams qap = { M, K };
            [enc setComputePipelineState:m->p_qact_i8];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:m->b_act_i8 offset:0 atIndex:1];
            [enc setBuffer:m->b_act_meta offset:0 atIndex:2];
            [enc setBytes:&qap length:sizeof(qap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(K / 64, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:m->p_q4_prefill_i8];
            [enc setBuffer:m->b_act_i8 offset:0 atIndex:0];
            [enc setBuffer:m->b_act_meta offset:0 atIndex:1];
            [enc setBuffer:lin->w offset:0 atIndex:2];
            [enc setBuffer:lin->s offset:0 atIndex:3];
            [enc setBuffer:lin->b offset:0 atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 127) / 128, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M > 16 && m->p_q4_prefill) {
            [enc setComputePipelineState:m->p_q4_prefill];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lin->w offset:0 atIndex:1];
            [enc setBuffer:lin->s offset:0 atIndex:2];
            [enc setBuffer:lin->b offset:0 atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 127) / 128, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:(M <= 8) ? m->p_q4_m8 : m->p_q4_mm];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lin->w offset:0 atIndex:1];
            [enc setBuffer:lin->s offset:0 atIndex:2];
            [enc setBuffer:lin->b offset:0 atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else if (M > 16) {
        // Fallback chunking for non-Q4 or non-M5 when prefilling M > 16 rows
        for (uint32_t r = 0; r < M; r += 16) {
            uint32_t chunk = (M - r > 16) ? 16 : (M - r);
            enc_q4_m(enc, m, x, x_off + (size_t)r * K * 2, lin, y, y_off + (size_t)r * N * 2, chunk, K, N);
        }
    } else if (!m->is_m5 && (lin->bits == 2 || lin->bits == 3 || lin->bits == 4 || lin->bits == 8)) {
        id<MTLComputePipelineState> pso = (lin->bits == 2) ? m->p_q2_mm
                                        : (lin->bits == 3) ? m->p_q3_mm
                                        : (lin->bits == 8) ? m->p_q8_mm
                                                           : m->p_q4_mm;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:lin->w offset:0 atIndex:1];
        [enc setBuffer:lin->s offset:0 atIndex:2];
        [enc setBuffer:lin->b offset:0 atIndex:3];
        [enc setBuffer:y offset:y_off atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (lin->bits == 2 || lin->bits == 3) {
        id<MTLComputePipelineState> pso = (lin->bits == 2) ? m->p_q2_mm : m->p_q3_mm;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:lin->w offset:0 atIndex:1];
        [enc setBuffer:lin->s offset:0 atIndex:2];
        [enc setBuffer:lin->b offset:0 atIndex:3];
        [enc setBuffer:y offset:y_off atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        id<MTLComputePipelineState> pso = (lin->bits == 6) ? m->p_q6_mm : m->p_q8_mm;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:lin->w offset:0 atIndex:1];
        [enc setBuffer:lin->s offset:0 atIndex:2];
        [enc setBuffer:lin->b offset:0 atIndex:3];
        [enc setBuffer:y offset:y_off atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static inline void enc_dense_m(
    id<MTLComputeCommandEncoder> enc,
    FmGlimmerObj *m,
    id<MTLBuffer> x, NSUInteger x_off,
    id<MTLBuffer> w,
    id<MTLBuffer> y, NSUInteger y_off,
    uint32_t M, uint32_t K, uint32_t N
) {
    QmmParams qp = { M, K, N, 0 };
    [enc setComputePipelineState:m->p_dense];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:y offset:y_off atIndex:2];
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void enc_dflash_ingest_ctx(
    id<MTLComputeCommandEncoder> enc,
    FmGlimmerObj *m,
    uint32_t S
) {
    if (S == 0 || !m->has_dflash) return;
    uint32_t H = m->hidden_size;
    uint32_t kv_dim = m->df_num_kv_heads * m->head_dim;
    MTLSize tg256 = MTLSizeMake(256, 1, 1);

    // b_tap [S, 5*H] -> fc -> df_b_ctx [S, H] -> hidden_norm
    enc_q4_m(enc, m, m->b_tap, 0, &m->df_fc, m->df_b_ctx, 0, S, FM_DFLASH_LAYERS * H, H);
    RmsParams rp = { H, 1e-5f };
    [enc setComputePipelineState:m->p_rms];
    [enc setBuffer:m->df_b_ctx offset:0 atIndex:0];
    [enc setBuffer:m->df_hidden_norm offset:0 atIndex:1];
    [enc setBuffer:m->df_b_ctx offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:tg256];

    for (uint32_t l = 0; l < m->df_num_layers; ++l) {
        DFlashLayer *L = &m->df_layers[l];
        enc_q4_m(enc, m, m->df_b_ctx, 0, &L->k, m->df_b_k, 0, S, H, kv_dim);
        enc_q4_m(enc, m, m->df_b_ctx, 0, &L->v, m->df_b_v, 0, S, H, kv_dim);

        HeadRmsParams hr = { m->head_dim, 1e-5f };
        [enc setComputePipelineState:m->p_hrms];
        [enc setBuffer:m->df_b_k offset:0 atIndex:0];
        [enc setBuffer:L->k_norm offset:0 atIndex:1];
        [enc setBytes:&hr length:sizeof(hr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(S * m->df_num_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        RopeParams rk = { m->df_num_kv_heads, m->head_dim, m->df_ctx_len, 500000.0f };
        [enc setComputePipelineState:m->p_rope_batch];
        [enc setBuffer:m->df_b_k offset:0 atIndex:0];
        [enc setBytes:&rk length:sizeof(rk) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(m->head_dim / 2, m->df_num_kv_heads, S) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        BatchKvAttnParams kvp = {
            m->num_q_heads, m->df_num_kv_heads, m->head_dim, m->df_ctx_len, S, m->sliding_window, 0, 0, 0.0f
        };
        [enc setComputePipelineState:m->p_kvw_batch];
        [enc setBuffer:m->df_b_k offset:0 atIndex:0];
        [enc setBuffer:m->df_b_v offset:0 atIndex:1];
        [enc setBuffer:L->k_cache offset:0 atIndex:2];
        [enc setBuffer:L->v_cache offset:0 atIndex:3];
        [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(kv_dim, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    m->df_ctx_len += S;
}

// ---------------------------------------------------------------------------
// Batched 52-Layer Muse-Glimmer-1.5 Forward Pass (M = 1..16)
// Used for:
//   - Fast Batched Prefill (M <= 16, compute_logits = 0 or 1, ingest_dflash = 1)
//   - Single-token AR Decode (M = 1)
//   - Speculative Block Verification (M = block_size, outputs top1/r/c for Blood PEND!)
// ---------------------------------------------------------------------------
int32_t fm_glimmer_forward_batch(
    void *handle,
    const uint32_t *token_ids,
    uint32_t M,
    uint32_t pos,
    uint32_t compute_logits,
    uint32_t capture_hidden,
    uint32_t ingest_dflash_ctx,
    int32_t *out_top1,
    float *out_r,
    float *out_c,
    double *out_gpu_ms
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        if (M == 0 || M > FM_MAX_BATCH) return -1;
        memcpy([m->b_tok_ids contents], token_ids, M * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t H = m->hidden_size;
        uint32_t FFN = m->ffn_size;
        uint32_t q_dim = m->num_q_heads * m->head_dim;
        uint32_t kv_dim = m->num_kv_heads * m->head_dim;
        MTLSize tg256 = MTLSizeMake(256, 1, 1);

        // Optional pre-ingest: when ingest_dflash_ctx >= 2, ingest (ingest_dflash_ctx - 2) previously
        // tapped hidden rows into DFlash-2 KV cache BEFORE running the target layers (overwrites b_tap).
        // Enables zero-sync N-gram Lookup Speculation skipping fm_dflash_propose!
        if (ingest_dflash_ctx >= 2 && m->has_dflash) {
            uint32_t pre_rows = ingest_dflash_ctx - 2;
            if (pre_rows > 0 && pre_rows <= FM_MAX_BATCH) {
                enc_dflash_ingest_ctx(enc, m, pre_rows);
            }
        }

        // 1. Batched Quantized Embedding (auto 4/6/8-bit) + Scaleless RMSNorm
        enc_embed_m(enc, m, m->b_tok_ids, m->b_h, M);

        ScalelessRmsParams emb_n = { H, 1e-5f, 1.0f };
        [enc setComputePipelineState:m->p_srms];
        [enc setBuffer:m->b_h offset:0 atIndex:0];
        [enc setBytes:&emb_n length:sizeof(emb_n) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg256];

        // 2. All 52 Decoder Layers
        float attn_scale = 1.0f / sqrtf((float)m->head_dim);
        uint32_t tap_slot = 0;

        for (uint32_t l = 0; l < m->num_layers; ++l) {
            GlimmerLayer *L = &m->layers[l];

            // input_layernorm (CenteredRMSNorm, eps=1e-5)
            CenteredRmsParams cp_in = { H, 1e-5f, 0 };
            [enc setComputePipelineState:m->p_crms_batch];
            [enc setBuffer:m->b_h offset:0 atIndex:0];
            [enc setBuffer:L->in_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_norm offset:0 atIndex:2];
            [enc setBytes:&cp_in length:sizeof(cp_in) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg256];

            // Q, K, V, Attention Gate (fused single dispatch when same bit-width!)
            if (L->has_fused_qkvg) {
                uint32_t qkvg_dim = 2 * q_dim + 2 * kv_dim;
                enc_q4_m(enc, m, m->b_norm, 0, &L->qkvg, m->b_qkvg, 0, M, H, qkvg_dim);
                SplitQkvgParams sp = { M, q_dim, kv_dim };
                [enc setComputePipelineState:m->p_split_qkvg];
                [enc setBuffer:m->b_qkvg offset:0 atIndex:0];
                [enc setBuffer:m->b_q offset:0 atIndex:1];
                [enc setBuffer:m->b_k offset:0 atIndex:2];
                [enc setBuffer:m->b_v offset:0 atIndex:3];
                [enc setBuffer:m->b_agate offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(qkvg_dim, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_q4_m(enc, m, m->b_norm, 0, &L->q, m->b_q, 0, M, H, q_dim);
                enc_q4_m(enc, m, m->b_norm, 0, &L->k, m->b_k, 0, M, H, kv_dim);
                enc_q4_m(enc, m, m->b_norm, 0, &L->v, m->b_v, 0, M, H, kv_dim);
                enc_q4_m(enc, m, m->b_norm, 0, &L->attn_gate, m->b_agate, 0, M, H, q_dim);
            }

            // Per-head scaleless QK-norm
            ScalelessRmsParams qn = { m->head_dim, 1e-5f, 3.87f };
            [enc setComputePipelineState:m->p_srms];
            [enc setBuffer:m->b_q offset:0 atIndex:0];
            [enc setBytes:&qn length:sizeof(qn) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(M * m->num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            ScalelessRmsParams kn = { m->head_dim, 1e-5f, 1.0f };
            [enc setBuffer:m->b_k offset:0 atIndex:0];
            [enc setBytes:&kn length:sizeof(kn) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(M * m->num_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // RoPE ONLY on sliding layers (l % 4 != 3)
            if (L->is_sliding) {
                RopeParams rq = { m->num_q_heads, m->head_dim, pos, 500000.0f };
                [enc setComputePipelineState:m->p_rope_batch];
                [enc setBuffer:m->b_q offset:0 atIndex:0];
                [enc setBytes:&rq length:sizeof(rq) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(m->head_dim / 2, m->num_q_heads, M) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                RopeParams rk = { m->num_kv_heads, m->head_dim, pos, 500000.0f };
                [enc setBuffer:m->b_k offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(m->head_dim / 2, m->num_kv_heads, M) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            }

            // Write K, V to cache
            BatchKvAttnParams kvp = {
                m->num_q_heads, m->num_kv_heads, m->head_dim, pos, M,
                L->is_sliding ? m->sliding_window : 0u, 1, 1, attn_scale
            };
            [enc setComputePipelineState:m->p_kvw_batch];
            [enc setBuffer:m->b_k offset:0 atIndex:0];
            [enc setBuffer:m->b_v offset:0 atIndex:1];
            [enc setBuffer:L->k_cache offset:0 atIndex:2];
            [enc setBuffer:L->v_cache offset:0 atIndex:3];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kv_dim, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Fused Causal GQA + Glimmer Sigmoid Output Gate (use 8-SG FlashDecoding for longer history!)
            if (m->p_gqa_flash && (pos + M) >= 128) {
                [enc setComputePipelineState:m->p_gqa_flash];
                [enc setBuffer:m->b_q offset:0 atIndex:0];
                [enc setBuffer:L->k_cache offset:0 atIndex:1];
                [enc setBuffer:L->v_cache offset:0 atIndex:2];
                [enc setBuffer:m->b_agate offset:0 atIndex:3];
                [enc setBuffer:m->b_attn offset:0 atIndex:4];
                [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m->num_q_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:m->p_gqa_batch];
                [enc setBuffer:m->b_q offset:0 atIndex:0];
                [enc setBuffer:L->k_cache offset:0 atIndex:1];
                [enc setBuffer:L->v_cache offset:0 atIndex:2];
                [enc setBuffer:m->b_agate offset:0 atIndex:3];
                [enc setBuffer:m->b_attn offset:0 atIndex:4];
                [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m->num_q_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // O proj
            enc_q4_m(enc, m, m->b_attn, 0, &L->o, m->b_o, 0, M, q_dim, H);

            // post_attention_layernorm + residual add
            CenteredRmsParams cp_post = { H, 1e-8f, 1 };
            [enc setComputePipelineState:m->p_crms_batch];
            [enc setBuffer:m->b_o offset:0 atIndex:0];
            [enc setBuffer:L->post_attn_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_h offset:0 atIndex:2];
            [enc setBytes:&cp_post length:sizeof(cp_post) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg256];

            // pre_feedforward_layernorm
            [enc setBuffer:m->b_h offset:0 atIndex:0];
            [enc setBuffer:L->pre_ffn_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_norm offset:0 atIndex:2];
            [enc setBytes:&cp_in length:sizeof(cp_in) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg256];

            // MLP (fused Gate+Up single dispatch when same bit-width!)
            if (L->has_fused_mlp) {
                enc_q4_m(enc, m, m->b_norm, 0, &L->mlp_gate_up, m->b_mgate_up, 0, M, H, 2 * FFN);
                SwigluSplitParams ssp = { M, FFN };
                [enc setComputePipelineState:m->p_swi_split];
                [enc setBuffer:m->b_mgate_up offset:0 atIndex:0];
                [enc setBuffer:m->b_mgate offset:0 atIndex:1];
                [enc setBytes:&ssp length:sizeof(ssp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(FFN, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_q4_m(enc, m, m->b_norm, 0, &L->mlp_gate, m->b_mgate, 0, M, H, FFN);
                enc_q4_m(enc, m, m->b_norm, 0, &L->mlp_up, m->b_mup, 0, M, H, FFN);
                uint32_t total_ffn = M * FFN;
                [enc setComputePipelineState:m->p_swi];
                [enc setBuffer:m->b_mgate offset:0 atIndex:0];
                [enc setBuffer:m->b_mup offset:0 atIndex:1];
                [enc setBuffer:m->b_mgate offset:0 atIndex:2];
                [enc setBytes:&total_ffn length:sizeof(total_ffn) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(total_ffn, 1, 1) threadsPerThreadgroup:tg256];
            }

            enc_q4_m(enc, m, m->b_mgate, 0, &L->mlp_down, m->b_o, 0, M, FFN, H);

            // post_feedforward_layernorm + residual add
            [enc setComputePipelineState:m->p_crms_batch];
            [enc setBuffer:m->b_o offset:0 atIndex:0];
            [enc setBuffer:L->post_ffn_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_h offset:0 atIndex:2];
            [enc setBytes:&cp_post length:sizeof(cp_post) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg256];

            // Zero-copy 5-layer hidden tap for DFlash-2!
            if (capture_hidden && tap_slot < FM_DFLASH_LAYERS && l == m->df_target_ids[tap_slot]) {
                TapHiddenParams tp = { M, H, FM_DFLASH_LAYERS, tap_slot };
                [enc setComputePipelineState:m->p_tap];
                [enc setBuffer:m->b_h offset:0 atIndex:0];
                [enc setBuffer:m->b_tap offset:0 atIndex:1];
                [enc setBytes:&tp length:sizeof(tp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                tap_slot++;
            }
        }

        // Optional: immediately ingest all M tapped hidden rows into DFlash-2 KV cache (for prefill!)
        if (capture_hidden && ingest_dflash_ctx == 1 && m->has_dflash) {
            enc_dflash_ingest_ctx(enc, m, M);
        }

        // 3. Final RMSNorm + lm_head + GPU Top-16 & PEND stats
        if (compute_logits) {
            // If compute_logits == 2 (prefill last chunk), only compute logits for row M-1!
            uint32_t lm_rows = (compute_logits == 2) ? 1 : M;
            NSUInteger row_off = (compute_logits == 2) ? ((size_t)(M - 1) * H * 2) : 0;

            RmsParams fn_p = { H, 1e-5f };
            [enc setComputePipelineState:m->p_rms];
            [enc setBuffer:m->b_h offset:row_off atIndex:0];
            [enc setBuffer:m->final_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_norm offset:0 atIndex:2];
            [enc setBytes:&fn_p length:sizeof(fn_p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(lm_rows, 1, 1) threadsPerThreadgroup:tg256];

            enc_q4_m(enc, m, m->b_norm, 0, &m->lm_head, m->b_logits, 0, lm_rows, H, m->vocab_size);

            ArgmaxParams ap = { m->vocab_size, (lm_rows > 1) ? 1u : 0u };
            [enc setComputePipelineState:m->p_topk];
            [enc setBuffer:m->b_logits offset:0 atIndex:0];
            [enc setBuffer:m->b_top1 offset:0 atIndex:1];
            [enc setBuffer:m->b_r_vals offset:0 atIndex:2];
            [enc setBuffer:m->b_c_vals offset:0 atIndex:3];
            [enc setBuffer:m->b_topk_ids offset:0 atIndex:4];
            [enc setBuffer:m->b_topk_val offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc setBuffer:m->b_tok_ids offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(lm_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }
        if (!compute_logits) return -1;

        uint32_t lm_rows = (compute_logits == 2) ? 1 : M;
        const int32_t *t1 = (const int32_t *)[m->b_top1 contents];
        const float *rv = (const float *)[m->b_r_vals contents];
        const float *cv = (const float *)[m->b_c_vals contents];
        if (out_top1) memcpy(out_top1, t1, lm_rows * sizeof(int32_t));
        if (out_r)    memcpy(out_r, rv, lm_rows * sizeof(float));
        if (out_c)    memcpy(out_c, cv, lm_rows * sizeof(float));
        return t1[0];
    }
}

// Legacy single-token wrapper for backwards compatibility
int32_t fm_glimmer_step(void *handle, uint32_t token_id, uint32_t pos, uint32_t compute_logits, double *out_gpu_ms) {
    int32_t top1 = -1;
    return fm_glimmer_forward_batch(handle, &token_id, 1, pos, compute_logits, 0, 0, &top1, NULL, NULL, out_gpu_ms);
}

// ---------------------------------------------------------------------------
// Native DFlash-2 Draft Propose (1 single Metal CommandBuffer + <0.03ms CandidateSelector!)
// Ingests `ctx_rows` from target `b_tap[0..ctx_rows]` into DFlash-2 KV cache,
// runs all 5 DFlash-2 layers on `[anchor, mask, ..., mask]` (length `block_size`),
// computes Top-16 logits + hidden_projection on GPU, then selects path via codebooks.
// Writes `block_size - 1` proposed tokens into `out_draft_ids`.
// ---------------------------------------------------------------------------
int32_t fm_dflash_propose(
    void *handle,
    uint32_t anchor_token,
    uint32_t mask_token,
    uint32_t block_size,
    uint32_t ctx_rows,
    int32_t *out_draft_ids,
    double *out_gpu_ms
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        if (!m->has_dflash || block_size < 2 || block_size > FM_MAX_VERIFY) return -1;

        uint32_t L = block_size;
        uint32_t Lm1 = L - 1;
        uint32_t *tids = (uint32_t *)[m->b_tok_ids contents];
        tids[0] = anchor_token;
        for (uint32_t i = 1; i < L; ++i) tids[i] = mask_token;

        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t H = m->hidden_size;
        uint32_t FFN = m->ffn_size;
        uint32_t q_dim = m->num_q_heads * m->head_dim;
        uint32_t df_kv_dim = m->df_num_kv_heads * m->head_dim;
        uint32_t dyn_dim = 4 * (H / 16); // 1664
        MTLSize tg256 = MTLSizeMake(256, 1, 1);

        // 1. Ingest newly accepted target hidden rows into DFlash-2 context KV cache
        if (ctx_rows > 0) {
            enc_dflash_ingest_ctx(enc, m, ctx_rows);
        }
        uint32_t ctx_len = m->df_ctx_len;

        // 2. Embed block [anchor, mask, ..., mask] using shared target embed_tokens (raw, auto 4/6/8-bit!)
        enc_embed_m(enc, m, m->b_tok_ids, m->df_b_h, L);

        // 3. All 5 DFlash-2 Decoder Layers
        float attn_scale = 1.0f / sqrtf((float)m->head_dim);
        for (uint32_t l = 0; l < m->df_num_layers; ++l) {
            DFlashLayer *DL = &m->df_layers[l];

            // input_layernorm (plain RMSNorm)
            RmsParams rp = { H, 1e-5f };
            [enc setComputePipelineState:m->p_rms];
            [enc setBuffer:m->df_b_h offset:0 atIndex:0];
            [enc setBuffer:DL->in_norm offset:0 atIndex:1];
            [enc setBuffer:m->df_b_xnorm offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:tg256];

            // attention_conv.prepare(xnorm)
            enc_dense_m(enc, m, m->df_b_xnorm, 0, DL->attn_conv_proj, m->df_b_dyn, 0, L, H, dyn_dim);
            DynConvParams cp_prep = { L, H, 16, 0, 0 };
            [enc setComputePipelineState:m->p_dynconv];
            [enc setBuffer:m->df_b_xnorm offset:0 atIndex:0];
            [enc setBuffer:m->df_b_dyn offset:0 atIndex:1];
            [enc setBuffer:DL->attn_conv_base offset:0 atIndex:2];
            [enc setBuffer:m->df_b_xconv offset:0 atIndex:3];
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Q, K_prop, V_prop (fused single dispatch!)
            if (DL->has_fused_qkv) {
                uint32_t qkv_dim = q_dim + 2 * df_kv_dim;
                enc_q4_m(enc, m, m->df_b_xconv, 0, &DL->qkv, m->b_qkvg, 0, L, H, qkv_dim);
                SplitQkvgParams sp = { L, q_dim, df_kv_dim };
                [enc setComputePipelineState:m->p_split_qkv];
                [enc setBuffer:m->b_qkvg offset:0 atIndex:0];
                [enc setBuffer:m->b_q offset:0 atIndex:1];
                [enc setBuffer:m->df_b_k offset:0 atIndex:2];
                [enc setBuffer:m->df_b_v offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(qkv_dim, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_q4_m(enc, m, m->df_b_xconv, 0, &DL->q, m->b_q, 0, L, H, q_dim);
                enc_q4_m(enc, m, m->df_b_xconv, 0, &DL->k, m->df_b_k, 0, L, H, df_kv_dim);
                enc_q4_m(enc, m, m->df_b_xconv, 0, &DL->v, m->df_b_v, 0, L, H, df_kv_dim);
            }

            // Weighted per-head q_norm & k_norm
            HeadRmsParams hr = { m->head_dim, 1e-5f };
            [enc setComputePipelineState:m->p_hrms];
            [enc setBuffer:m->b_q offset:0 atIndex:0];
            [enc setBuffer:DL->q_norm offset:0 atIndex:1];
            [enc setBytes:&hr length:sizeof(hr) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(L * m->num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setBuffer:m->df_b_k offset:0 atIndex:0];
            [enc setBuffer:DL->k_norm offset:0 atIndex:1];
            [enc setBytes:&hr length:sizeof(hr) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(L * m->df_num_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // RoPE at offset = ctx_len
            RopeParams rq = { m->num_q_heads, m->head_dim, ctx_len, 500000.0f };
            [enc setComputePipelineState:m->p_rope_batch];
            [enc setBuffer:m->b_q offset:0 atIndex:0];
            [enc setBytes:&rq length:sizeof(rq) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(m->head_dim / 2, m->num_q_heads, L) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            RopeParams rk = { m->df_num_kv_heads, m->head_dim, ctx_len, 500000.0f };
            [enc setBuffer:m->df_b_k offset:0 atIndex:0];
            [enc setBytes:&rk length:sizeof(rk) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(m->head_dim / 2, m->df_num_kv_heads, L) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            // Temporarily write K_prop, V_prop at [ctx_len .. ctx_len + L - 1] (zero concat copy!)
            BatchKvAttnParams kvp = {
                m->num_q_heads, m->df_num_kv_heads, m->head_dim, ctx_len, L,
                m->sliding_window, 0 /* non-causal */, 0 /* no gate */, attn_scale
            };
            [enc setComputePipelineState:m->p_kvw_batch];
            [enc setBuffer:m->df_b_k offset:0 atIndex:0];
            [enc setBuffer:m->df_b_v offset:0 atIndex:1];
            [enc setBuffer:DL->k_cache offset:0 atIndex:2];
            [enc setBuffer:DL->v_cache offset:0 atIndex:3];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(df_kv_dim, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Bidirectional GQA over [0..ctx_len+L)
            if (m->p_gqa_flash && (ctx_len + L) >= 128) {
                [enc setComputePipelineState:m->p_gqa_flash];
                [enc setBuffer:m->b_q offset:0 atIndex:0];
                [enc setBuffer:DL->k_cache offset:0 atIndex:1];
                [enc setBuffer:DL->v_cache offset:0 atIndex:2];
                [enc setBuffer:m->b_agate offset:0 atIndex:3]; // unused when has_gate=0
                [enc setBuffer:m->b_attn offset:0 atIndex:4];
                [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m->num_q_heads, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:m->p_gqa_batch];
                [enc setBuffer:m->b_q offset:0 atIndex:0];
                [enc setBuffer:DL->k_cache offset:0 atIndex:1];
                [enc setBuffer:DL->v_cache offset:0 atIndex:2];
                [enc setBuffer:m->b_agate offset:0 atIndex:3]; // unused when has_gate=0
                [enc setBuffer:m->b_attn offset:0 atIndex:4];
                [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m->num_q_heads, L, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // O proj -> attention_conv.finish + residual add into df_b_h
            enc_q4_m(enc, m, m->b_attn, 0, &DL->o, m->b_o, 0, L, q_dim, H);
            DynConvParams cp_fin = { L, H, 16, 1, 1 };
            [enc setComputePipelineState:m->p_dynconv];
            [enc setBuffer:m->b_o offset:0 atIndex:0];
            [enc setBuffer:m->df_b_dyn offset:0 atIndex:1];
            [enc setBuffer:DL->attn_conv_base offset:0 atIndex:2];
            [enc setBuffer:m->df_b_h offset:0 atIndex:3];
            [enc setBytes:&cp_fin length:sizeof(cp_fin) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // post_attention_layernorm -> mlp_conv.prepare -> MLP -> mlp_conv.finish + residual
            [enc setComputePipelineState:m->p_rms];
            [enc setBuffer:m->df_b_h offset:0 atIndex:0];
            [enc setBuffer:DL->post_attn_norm offset:0 atIndex:1];
            [enc setBuffer:m->df_b_xnorm offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:tg256];

            enc_dense_m(enc, m, m->df_b_xnorm, 0, DL->mlp_conv_proj, m->df_b_dyn, 0, L, H, dyn_dim);
            [enc setComputePipelineState:m->p_dynconv];
            [enc setBuffer:m->df_b_xnorm offset:0 atIndex:0];
            [enc setBuffer:m->df_b_dyn offset:0 atIndex:1];
            [enc setBuffer:DL->mlp_conv_base offset:0 atIndex:2];
            [enc setBuffer:m->df_b_xconv offset:0 atIndex:3];
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (DL->has_fused_mlp) {
                enc_q4_m(enc, m, m->df_b_xconv, 0, &DL->mlp_gate_up, m->b_mgate_up, 0, L, H, 2 * FFN);
                SwigluSplitParams ssp = { L, FFN };
                [enc setComputePipelineState:m->p_swi_split];
                [enc setBuffer:m->b_mgate_up offset:0 atIndex:0];
                [enc setBuffer:m->b_mgate offset:0 atIndex:1];
                [enc setBytes:&ssp length:sizeof(ssp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(FFN, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_q4_m(enc, m, m->df_b_xconv, 0, &DL->mlp_gate, m->b_mgate, 0, L, H, FFN);
                enc_q4_m(enc, m, m->df_b_xconv, 0, &DL->mlp_up, m->b_mup, 0, L, H, FFN);

                uint32_t total_ffn = L * FFN;
                [enc setComputePipelineState:m->p_swi];
                [enc setBuffer:m->b_mgate offset:0 atIndex:0];
                [enc setBuffer:m->b_mup offset:0 atIndex:1];
                [enc setBuffer:m->b_mgate offset:0 atIndex:2];
                [enc setBytes:&total_ffn length:sizeof(total_ffn) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(total_ffn, 1, 1) threadsPerThreadgroup:tg256];
            }

            enc_q4_m(enc, m, m->b_mgate, 0, &DL->mlp_down, m->b_o, 0, L, FFN, H);

            [enc setComputePipelineState:m->p_dynconv];
            [enc setBuffer:m->b_o offset:0 atIndex:0];
            [enc setBuffer:m->df_b_dyn offset:0 atIndex:1];
            [enc setBuffer:DL->mlp_conv_base offset:0 atIndex:2];
            [enc setBuffer:m->df_b_h offset:0 atIndex:3];
            [enc setBytes:&cp_fin length:sizeof(cp_fin) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 4. Final RMSNorm on rows 1..L-1 (Lm1 rows) -> hidden_projection + lm_head + Top-16
        RmsParams fn_p = { H, 1e-5f };
        [enc setComputePipelineState:m->p_rms];
        [enc setBuffer:m->df_b_h offset:(size_t)H * 2 atIndex:0];
        [enc setBuffer:m->df_final_norm offset:0 atIndex:1];
        [enc setBuffer:m->b_norm offset:0 atIndex:2];
        [enc setBytes:&fn_p length:sizeof(fn_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Lm1, 1, 1) threadsPerThreadgroup:tg256];

        enc_dense_m(enc, m, m->b_norm, 0, m->df_sel_hproj, m->df_b_hproj, 0, Lm1, H, FM_SELECTOR_RANK);
        enc_q4_m(enc, m, m->b_norm, 0, &m->lm_head, m->b_logits, 0, Lm1, H, m->vocab_size);

        ArgmaxParams ap = { m->vocab_size, 0u };
        [enc setComputePipelineState:m->p_topk];
        [enc setBuffer:m->b_logits offset:0 atIndex:0];
        [enc setBuffer:m->b_top1 offset:0 atIndex:1];
        [enc setBuffer:m->b_r_vals offset:0 atIndex:2];
        [enc setBuffer:m->b_c_vals offset:0 atIndex:3];
        [enc setBuffer:m->b_topk_ids offset:0 atIndex:4];
        [enc setBuffer:m->b_topk_val offset:0 atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc setBuffer:m->b_tok_ids offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Lm1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }

        // 5. CandidateSelector (greedy temperature=0): <0.03 ms on CPU!
        const int32_t *topk_ids = (const int32_t *)[m->b_topk_ids contents];
        const float   *topk_val = (const float *)[m->b_topk_val contents];
        const uint16_t *hproj   = (const uint16_t *)[m->df_b_hproj contents];

        int32_t pred = (int32_t)anchor_token;
        float ph[FM_SELECTOR_RANK];
        for (uint32_t p = 0; p < Lm1; ++p) {
            const uint16_t *pred_row = m->df_pred_cb + (size_t)pred * FM_SELECTOR_RANK;
            const uint16_t *hp_row   = hproj + (size_t)p * FM_SELECTOR_RANK;
            for (uint32_t r = 0; r < FM_SELECTOR_RANK; ++r) {
                ph[r] = bf16_to_f32(pred_row[r]) * bf16_to_f32(hp_row[r]);
            }
            float best_score = -1e30f;
            int32_t best_tok = topk_ids[p * FM_DFLASH_TOPK];
            for (uint32_t k = 0; k < FM_DFLASH_TOPK; ++k) {
                int32_t cand = topk_ids[p * FM_DFLASH_TOPK + k];
                const uint16_t *succ_row = m->df_succ_cb + (size_t)cand * FM_SELECTOR_RANK;
                float edge = 0.0f;
                for (uint32_t r = 0; r < FM_SELECTOR_RANK; ++r) {
                    edge += ph[r] * bf16_to_f32(succ_row[r]);
                }
                float score = topk_val[p * FM_DFLASH_TOPK + k] + edge;
                if (score > best_score) {
                    best_score = score;
                    best_tok = cand;
                }
            }
            pred = best_tok;
            out_draft_ids[p] = pred;
        }
        return (int32_t)Lm1;
    }
}

void fm_glimmer_free(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge_transfer FmGlimmerObj *)handle;
        if (m->layers) {
            for (uint32_t l = 0; l < m->num_layers; ++l) {
                m->layers[l].in_norm = nil;
                m->layers[l].post_attn_norm = nil;
                m->layers[l].pre_ffn_norm = nil;
                m->layers[l].post_ffn_norm = nil;
                m->layers[l].k_cache = nil;
                m->layers[l].v_cache = nil;
            }
            free(m->layers);
            m->layers = NULL;
        }
        if (m->df_layers) {
            for (uint32_t l = 0; l < m->df_num_layers; ++l) {
                m->df_layers[l].k_cache = nil;
                m->df_layers[l].v_cache = nil;
            }
            free(m->df_layers);
            m->df_layers = NULL;
        }
        if (m->df_pred_cb) { free(m->df_pred_cb); m->df_pred_cb = NULL; }
        if (m->df_succ_cb) { free(m->df_succ_cb); m->df_succ_cb = NULL; }
    }
}
