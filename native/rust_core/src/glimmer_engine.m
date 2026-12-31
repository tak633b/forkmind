// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Full 52-Layer Muse-Glimmer-1.5-30B Bare-Metal Metal 4 Engine
// Zero llama.cpp, Zero MLX, Zero Python. Encodes ALL 52 layers + lm_head + GPU Argmax
// into ONE continuous MTLCommandBuffer per token!
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t M, K, N, group_size; } QmmParams;
typedef struct { uint32_t hidden_size; float eps; } RmsParams;
typedef struct { uint32_t hidden_size; float eps; uint32_t add_to_residual; } CenteredRmsParams;
typedef struct { uint32_t dim; float eps; float scale; } ScalelessRmsParams;
typedef struct { uint32_t token_id; uint32_t hidden_size; float embed_scale; } EmbedQ4Params;
typedef struct { uint32_t num_heads; uint32_t head_dim; uint32_t pos_offset; float theta; } RopeParams;
typedef struct { uint32_t num_q_heads, num_kv_heads, head_dim, pos, window; float scale; } KvWriteAttnParams;
typedef struct { uint32_t vocab_size; } ArgmaxParams;

typedef struct {
    id<MTLBuffer> w;
    id<MTLBuffer> s;
    id<MTLBuffer> b;
} Q4Linear;

typedef struct {
    id<MTLBuffer> in_norm;
    id<MTLBuffer> post_attn_norm;
    id<MTLBuffer> pre_ffn_norm;
    id<MTLBuffer> post_ffn_norm;
    Q4Linear q, k, v, o, attn_gate;
    Q4Linear mlp_gate, mlp_up, mlp_down;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    bool is_sliding;
} GlimmerLayer;

@interface FmGlimmerObj : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> p_emb;
    id<MTLComputePipelineState> p_srms;
    id<MTLComputePipelineState> p_crms;
    id<MTLComputePipelineState> p_rms;
    id<MTLComputePipelineState> p_q4;
    id<MTLComputePipelineState> p_rope;
    id<MTLComputePipelineState> p_kvw;
    id<MTLComputePipelineState> p_gqa;
    id<MTLComputePipelineState> p_swi;
    id<MTLComputePipelineState> p_argm;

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

    // Reusable scratch buffers
    id<MTLBuffer> b_h;
    id<MTLBuffer> b_norm;
    id<MTLBuffer> b_q;
    id<MTLBuffer> b_k;
    id<MTLBuffer> b_v;
    id<MTLBuffer> b_agate;
    id<MTLBuffer> b_attn;
    id<MTLBuffer> b_o;
    id<MTLBuffer> b_mgate;
    id<MTLBuffer> b_mup;
    id<MTLBuffer> b_logits;
    id<MTLBuffer> b_out_id;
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
        m->p_emb  = g_load_pso(dev, lib, @"forkmind_embed_q4_bf16");
        m->p_srms = g_load_pso(dev, lib, @"forkmind_scaleless_rmsnorm_bf16");
        m->p_crms = g_load_pso(dev, lib, @"forkmind_centered_rmsnorm_bf16");
        m->p_rms  = g_load_pso(dev, lib, @"forkmind_rmsnorm_bf16");
        m->p_q4   = g_load_pso(dev, lib, @"forkmind_q4_gemv_bf16_vec4");
        m->p_rope = g_load_pso(dev, lib, @"forkmind_rope_bf16");
        m->p_kvw  = g_load_pso(dev, lib, @"forkmind_kv_write_bf16");
        m->p_gqa  = g_load_pso(dev, lib, @"forkmind_gqa_decode_bf16");
        m->p_swi  = g_load_pso(dev, lib, @"forkmind_swiglu_bf16");
        m->p_argm = g_load_pso(dev, lib, @"forkmind_argmax_bf16");
        if (!m->p_emb || !m->p_srms || !m->p_crms || !m->p_rms || !m->p_q4 || !m->p_rope || !m->p_kvw || !m->p_gqa || !m->p_swi || !m->p_argm) {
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
        }

        uint32_t q_dim = num_q_heads * head_dim;
        uint32_t kv_dim = num_kv_heads * head_dim;
        m->b_h      = [dev newBufferWithLength:(size_t)hidden_size * 2 options:MTLResourceStorageModePrivate];
        m->b_norm   = [dev newBufferWithLength:(size_t)hidden_size * 2 options:MTLResourceStorageModePrivate];
        m->b_q      = [dev newBufferWithLength:(size_t)q_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_k      = [dev newBufferWithLength:(size_t)kv_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_v      = [dev newBufferWithLength:(size_t)kv_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_agate  = [dev newBufferWithLength:(size_t)q_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_attn   = [dev newBufferWithLength:(size_t)q_dim * 2 options:MTLResourceStorageModePrivate];
        m->b_o      = [dev newBufferWithLength:(size_t)hidden_size * 2 options:MTLResourceStorageModePrivate];
        m->b_mgate  = [dev newBufferWithLength:(size_t)ffn_size * 2 options:MTLResourceStorageModePrivate];
        m->b_mup    = [dev newBufferWithLength:(size_t)ffn_size * 2 options:MTLResourceStorageModePrivate];
        m->b_logits = [dev newBufferWithLength:(size_t)vocab_size * 2 options:MTLResourceStorageModePrivate];
        m->b_out_id = [dev newBufferWithLength:sizeof(int32_t) options:MTLResourceStorageModeShared];

        return (__bridge_retained void *)m;
    }
}

static id<MTLBuffer> mk_buf(id<MTLDevice> dev, const void *src, size_t len) {
    return [dev newBufferWithBytes:src length:len options:MTLResourceStorageModeShared];
}

void fm_glimmer_set_global(
    void *handle,
    const void *ew, size_t ew_len, const void *es, size_t es_len, const void *eb, size_t eb_len,
    const void *fn, size_t fn_len,
    const void *lw, size_t lw_len, const void *ls, size_t ls_len, const void *lb, size_t lb_len
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        m->embed_tokens.w = mk_buf(m->dev, ew, ew_len);
        m->embed_tokens.s = mk_buf(m->dev, es, es_len);
        m->embed_tokens.b = mk_buf(m->dev, eb, eb_len);
        m->final_norm     = mk_buf(m->dev, fn, fn_len);
        m->lm_head.w      = mk_buf(m->dev, lw, lw_len);
        m->lm_head.s      = mk_buf(m->dev, ls, ls_len);
        m->lm_head.b      = mk_buf(m->dev, lb, lb_len);
    }
}

// proj_kind: 0=q, 1=k, 2=v, 3=o, 4=attn_gate, 5=mlp_gate, 6=mlp_up, 7=mlp_down
void fm_glimmer_set_layer_proj(
    void *handle, uint32_t layer_idx, uint32_t proj_kind,
    const void *w, size_t w_len, const void *s, size_t s_len, const void *b, size_t b_len
) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        GlimmerLayer *L = &m->layers[layer_idx];
        Q4Linear *dst = NULL;
        switch (proj_kind) {
            case 0: dst = &L->q; break;
            case 1: dst = &L->k; break;
            case 2: dst = &L->v; break;
            case 3: dst = &L->o; break;
            case 4: dst = &L->attn_gate; break;
            case 5: dst = &L->mlp_gate; break;
            case 6: dst = &L->mlp_up; break;
            case 7: dst = &L->mlp_down; break;
            default: return;
        }
        dst->w = mk_buf(m->dev, w, w_len);
        dst->s = mk_buf(m->dev, s, s_len);
        dst->b = mk_buf(m->dev, b, b_len);
    }
}

// norm_kind: 0=input, 1=post_attn, 2=pre_ffn, 3=post_ffn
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

static inline void enc_q4(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> p_q4,
    id<MTLBuffer> x,
    Q4Linear *lin,
    id<MTLBuffer> y,
    uint32_t K,
    uint32_t N
) {
    QmmParams qp = { 1, K, N, 64 };
    [enc setComputePipelineState:p_q4];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:lin->w offset:0 atIndex:1];
    [enc setBuffer:lin->s offset:0 atIndex:2];
    [enc setBuffer:lin->b offset:0 atIndex:3];
    [enc setBuffer:y offset:0 atIndex:4];
    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Execute ONE full 52-layer token forward pass in ONE Metal CommandBuffer.
// If `compute_logits` is 0 (prefill intermediate token), skips lm_head & returns -1.
int32_t fm_glimmer_step(void *handle, uint32_t token_id, uint32_t pos, uint32_t compute_logits, double *out_gpu_ms) {
    @autoreleasepool {
        FmGlimmerObj *m = (__bridge FmGlimmerObj *)handle;
        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t H = m->hidden_size;
        uint32_t FFN = m->ffn_size;
        uint32_t q_dim = m->num_q_heads * m->head_dim;
        uint32_t kv_dim = m->num_kv_heads * m->head_dim;
        MTLSize tg256 = MTLSizeMake(256, 1, 1);

        // 1. Embedding lookup (4-bit quantized) + scaleless RMSNorm
        EmbedQ4Params ep = { token_id, H, 1.0f };
        [enc setComputePipelineState:m->p_emb];
        [enc setBuffer:m->embed_tokens.w offset:0 atIndex:0];
        [enc setBuffer:m->embed_tokens.s offset:0 atIndex:1];
        [enc setBuffer:m->embed_tokens.b offset:0 atIndex:2];
        [enc setBuffer:m->b_h offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        ScalelessRmsParams emb_n = { H, 1e-5f, 1.0f };
        [enc setComputePipelineState:m->p_srms];
        [enc setBuffer:m->b_h offset:0 atIndex:0];
        [enc setBytes:&emb_n length:sizeof(emb_n) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];

        // 2. All 52 Decoder Layers
        float attn_scale = 1.0f / sqrtf((float)m->head_dim);
        for (uint32_t l = 0; l < m->num_layers; ++l) {
            GlimmerLayer *L = &m->layers[l];

            // input_layernorm (CenteredRMSNorm, eps=1e-5)
            CenteredRmsParams cp_in = { H, 1e-5f, 0 };
            [enc setComputePipelineState:m->p_crms];
            [enc setBuffer:m->b_h offset:0 atIndex:0];
            [enc setBuffer:L->in_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_norm offset:0 atIndex:2];
            [enc setBytes:&cp_in length:sizeof(cp_in) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];

            // Q, K, V, Attention Gate projections
            enc_q4(enc, m->p_q4, m->b_norm, &L->q, m->b_q, H, q_dim);
            enc_q4(enc, m->p_q4, m->b_norm, &L->k, m->b_k, H, kv_dim);
            enc_q4(enc, m->p_q4, m->b_norm, &L->v, m->b_v, H, kv_dim);
            enc_q4(enc, m->p_q4, m->b_norm, &L->attn_gate, m->b_agate, H, q_dim);

            // Scaleless per-head QK-norm (Q scaled by 3.87, K scaled by 1.0)
            ScalelessRmsParams qn = { m->head_dim, 1e-5f, 3.87f };
            [enc setComputePipelineState:m->p_srms];
            [enc setBuffer:m->b_q offset:0 atIndex:0];
            [enc setBytes:&qn length:sizeof(qn) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(m->num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            ScalelessRmsParams kn = { m->head_dim, 1e-5f, 1.0f };
            [enc setBuffer:m->b_k offset:0 atIndex:0];
            [enc setBytes:&kn length:sizeof(kn) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(m->num_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // RoPE ONLY on sliding_attention layers (l % 4 != 3); full_attention is NoPE!
            if (L->is_sliding) {
                RopeParams rq = { m->num_q_heads, m->head_dim, pos, 500000.0f };
                [enc setComputePipelineState:m->p_rope];
                [enc setBuffer:m->b_q offset:0 atIndex:0];
                [enc setBytes:&rq length:sizeof(rq) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(m->head_dim / 2, m->num_q_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                RopeParams rk = { m->num_kv_heads, m->head_dim, pos, 500000.0f };
                [enc setBuffer:m->b_k offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(m->head_dim / 2, m->num_kv_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            }

            // Write K, V into layer KV cache
            KvWriteAttnParams kvp = {
                m->num_q_heads, m->num_kv_heads, m->head_dim, pos,
                L->is_sliding ? m->sliding_window : 0u, attn_scale
            };
            [enc setComputePipelineState:m->p_kvw];
            [enc setBuffer:m->b_k offset:0 atIndex:0];
            [enc setBuffer:m->b_v offset:0 atIndex:1];
            [enc setBuffer:L->k_cache offset:0 atIndex:2];
            [enc setBuffer:L->v_cache offset:0 atIndex:3];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Fused GQA Attention + Sigmoid Output Gate
            [enc setComputePipelineState:m->p_gqa];
            [enc setBuffer:m->b_q offset:0 atIndex:0];
            [enc setBuffer:L->k_cache offset:0 atIndex:1];
            [enc setBuffer:L->v_cache offset:0 atIndex:2];
            [enc setBuffer:m->b_agate offset:0 atIndex:3];
            [enc setBuffer:m->b_attn offset:0 atIndex:4];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(m->num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // O proj
            enc_q4(enc, m->p_q4, m->b_attn, &L->o, m->b_o, q_dim, H);

            // post_attention_layernorm (CenteredRMSNorm, eps=1e-8) + residual add into b_h
            CenteredRmsParams cp_post = { H, 1e-8f, 1 };
            [enc setComputePipelineState:m->p_crms];
            [enc setBuffer:m->b_o offset:0 atIndex:0];
            [enc setBuffer:L->post_attn_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_h offset:0 atIndex:2];
            [enc setBytes:&cp_post length:sizeof(cp_post) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];

            // pre_feedforward_layernorm (CenteredRMSNorm, eps=1e-5)
            [enc setBuffer:m->b_h offset:0 atIndex:0];
            [enc setBuffer:L->pre_ffn_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_norm offset:0 atIndex:2];
            [enc setBytes:&cp_in length:sizeof(cp_in) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];

            // MLP Gate + Up + SwiGLU + Down
            enc_q4(enc, m->p_q4, m->b_norm, &L->mlp_gate, m->b_mgate, H, FFN);
            enc_q4(enc, m->p_q4, m->b_norm, &L->mlp_up, m->b_mup, H, FFN);

            [enc setComputePipelineState:m->p_swi];
            [enc setBuffer:m->b_mgate offset:0 atIndex:0];
            [enc setBuffer:m->b_mup offset:0 atIndex:1];
            [enc setBuffer:m->b_mgate offset:0 atIndex:2];
            [enc setBytes:&FFN length:sizeof(FFN) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(FFN, 1, 1) threadsPerThreadgroup:tg256];

            enc_q4(enc, m->p_q4, m->b_mgate, &L->mlp_down, m->b_o, FFN, H);

            // post_feedforward_layernorm (CenteredRMSNorm, eps=1e-8) + residual add into b_h
            [enc setComputePipelineState:m->p_crms];
            [enc setBuffer:m->b_o offset:0 atIndex:0];
            [enc setBuffer:L->post_ffn_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_h offset:0 atIndex:2];
            [enc setBytes:&cp_post length:sizeof(cp_post) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];
        }

        // 3. Final plain RMSNorm + lm_head (202,048 vocab) + GPU Argmax
        if (compute_logits) {
            RmsParams fn_p = { H, 1e-5f };
            [enc setComputePipelineState:m->p_rms];
            [enc setBuffer:m->b_h offset:0 atIndex:0];
            [enc setBuffer:m->final_norm offset:0 atIndex:1];
            [enc setBuffer:m->b_norm offset:0 atIndex:2];
            [enc setBytes:&fn_p length:sizeof(fn_p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];

            enc_q4(enc, m->p_q4, m->b_norm, &m->lm_head, m->b_logits, H, m->vocab_size);

            ArgmaxParams ap = { m->vocab_size };
            [enc setComputePipelineState:m->p_argm];
            [enc setBuffer:m->b_logits offset:0 atIndex:0];
            [enc setBuffer:m->b_out_id offset:0 atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_gpu_ms) {
            *out_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }
        if (!compute_logits) return -1;
        return *((const int32_t *)[m->b_out_id contents]);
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
    }
}
