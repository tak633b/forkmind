// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Apple Silicon Metal 4 Bridge (Zero llama.cpp, Zero MLX, Zero Python)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t group_size;
} QmmParams;

typedef struct {
    uint32_t hidden_size;
    float eps;
} RmsParams;

typedef struct {
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t pos_offset;
    float theta;
} RopeParams;

typedef struct {
    uint32_t vocab_size;
} ArgmaxParams;

typedef struct {
    void *device;
    void *queue;
    void *library;
    void *pso_q4_vec4;
    void *pso_q4_mma;
    void *pso_q4_sg;
    void *pso_add_rms;
    void *pso_rmsnorm;
    void *pso_swiglu;
    void *pso_rope;
    void *pso_argmax;
    char device_name[128];
    uint64_t recommended_max_mem;
} FmMetalCtx;

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[Metal] missing kernel: %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[Metal] pso error (%s): %s\n", [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

FmMetalCtx *fm_metal_init(const char *metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return NULL;

        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            fprintf(stderr, "[Metal] failed to load metallib: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        id<MTLComputePipelineState> p_vec4 = load_pso(dev, lib, @"forkmind_q4_gemv_vec4");
        id<MTLComputePipelineState> p_mma  = load_pso(dev, lib, @"forkmind_q4_verify_mma");
        id<MTLComputePipelineState> p_sg   = load_pso(dev, lib, @"forkmind_q4_verify_sg");
        id<MTLComputePipelineState> p_arms = load_pso(dev, lib, @"forkmind_add_rmsnorm_f16");
        id<MTLComputePipelineState> p_rms  = load_pso(dev, lib, @"forkmind_rmsnorm_f16");
        id<MTLComputePipelineState> p_swi  = load_pso(dev, lib, @"forkmind_swiglu_f16");
        id<MTLComputePipelineState> p_rope = load_pso(dev, lib, @"forkmind_rope_f16");
        id<MTLComputePipelineState> p_argm = load_pso(dev, lib, @"forkmind_argmax_f16");
        if (!p_vec4 || !p_mma || !p_sg || !p_arms || !p_rms || !p_swi || !p_rope || !p_argm) {
            return NULL;
        }

        FmMetalCtx *ctx = (FmMetalCtx *)calloc(1, sizeof(FmMetalCtx));
        ctx->device = (__bridge_retained void *)dev;
        ctx->queue = (__bridge_retained void *)queue;
        ctx->library = (__bridge_retained void *)lib;
        ctx->pso_q4_vec4 = (__bridge_retained void *)p_vec4;
        ctx->pso_q4_mma  = (__bridge_retained void *)p_mma;
        ctx->pso_q4_sg   = (__bridge_retained void *)p_sg;
        ctx->pso_add_rms = (__bridge_retained void *)p_arms;
        ctx->pso_rmsnorm = (__bridge_retained void *)p_rms;
        ctx->pso_swiglu  = (__bridge_retained void *)p_swi;
        ctx->pso_rope    = (__bridge_retained void *)p_rope;
        ctx->pso_argmax  = (__bridge_retained void *)p_argm;
        strncpy(ctx->device_name, [[dev name] UTF8String], sizeof(ctx->device_name) - 1);
        ctx->recommended_max_mem = (uint64_t)[dev recommendedMaxWorkingSetSize];
        return ctx;
    }
}

void fm_metal_free(FmMetalCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        void *ptrs[] = {
            ctx->pso_q4_vec4, ctx->pso_q4_mma, ctx->pso_q4_sg,
            ctx->pso_add_rms, ctx->pso_rmsnorm, ctx->pso_swiglu,
            ctx->pso_rope, ctx->pso_argmax, ctx->library, ctx->queue, ctx->device
        };
        for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i) {
            if (ptrs[i]) { id o = (__bridge_transfer id)ptrs[i]; (void)o; }
        }
    }
    free(ctx);
}

const char *fm_metal_device_name(const FmMetalCtx *ctx) { return ctx ? ctx->device_name : "unknown"; }
uint64_t fm_metal_max_mem(const FmMetalCtx *ctx) { return ctx ? ctx->recommended_max_mem : 0; }

// kernel_kind: 0=sg baseline, 1=vec4 (M<=4), 2=hardware simdgroup_matrix MMA (M<=16)
double fm_metal_bench_q4(
    FmMetalCtx *ctx,
    uint32_t kernel_kind,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t iters,
    float *out_max_diff_vs_sg
) {
    if (!ctx || iters == 0) return -1.0;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLComputePipelineState> pso_sg = (__bridge id<MTLComputePipelineState>)ctx->pso_q4_sg;
        id<MTLComputePipelineState> pso = pso_sg;
        MTLSize tg = MTLSizeMake(128, 1, 1);
        MTLSize grid = MTLSizeMake((N + 3) / 4, 1, 1);

        if (kernel_kind == 1) {
            pso = (__bridge id<MTLComputePipelineState>)ctx->pso_q4_vec4;
            grid = MTLSizeMake((N + 7) / 8, 1, 1);
        } else if (kernel_kind == 2) {
            pso = (__bridge id<MTLComputePipelineState>)ctx->pso_q4_mma;
            grid = MTLSizeMake((N + 31) / 32, 1, 1);
        }

        size_t x_bytes = (size_t)M * K * sizeof(uint16_t);
        size_t w_bytes = (size_t)N * (K / 8) * sizeof(uint32_t);
        size_t s_bytes = (size_t)N * (K / 64) * sizeof(uint16_t);
        size_t y_bytes = (size_t)M * N * sizeof(uint16_t);

        id<MTLBuffer> bx = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_ref = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

        // Deterministic small FP16 test values (~0.125) to verify exactness without overflow
        uint16_t *xp = (uint16_t *)[bx contents];
        for (size_t i = 0; i < (size_t)M * K; ++i) xp[i] = (i & 1) ? 0x2E00 : 0x2C00; // ~0.09375, 0.0625
        uint32_t *wp = (uint32_t *)[bw contents];
        for (size_t i = 0; i < (size_t)N * (K / 8); ++i) wp[i] = 0x12345678u ^ (uint32_t)(i * 2654435761u);
        uint16_t *sp = (uint16_t *)[bs contents];
        uint16_t *bp = (uint16_t *)[bb contents];
        for (size_t i = 0; i < (size_t)N * (K / 64); ++i) {
            sp[i] = 0x2400; // 0.015625
            bp[i] = 0xA800; // -0.03125
        }

        QmmParams params = { M, K, N, 64 };

        // Optional exactness check against reference sg kernel
        if (out_max_diff_vs_sg != NULL) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_sg];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bs offset:0 atIndex:2];
            [enc setBuffer:bb offset:0 atIndex:3];
            [enc setBuffer:by_ref offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:tg];

            [enc setComputePipelineState:pso];
            [enc setBuffer:by offset:0 atIndex:4];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const __fp16 *r0 = (const __fp16 *)[by_ref contents];
            const __fp16 *r1 = (const __fp16 *)[by contents];
            float max_d = 0.0f;
            for (size_t i = 0; i < (size_t)M * N; ++i) {
                float d = fabsf((float)r0[i] - (float)r1[i]);
                if (d > max_d) max_d = d;
            }
            *out_max_diff_vs_sg = max_d;
        }

        // Warmup 5 iters
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bs offset:0 atIndex:2];
            [enc setBuffer:bb offset:0 atIndex:3];
            [enc setBuffer:by offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            for (uint32_t i = 0; i < 5; ++i) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Timed run
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBuffer:by offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        double gpu_sec = [cb GPUEndTime] - [cb GPUStartTime];
        return (gpu_sec * 1000.0) / (double)iters;
    }
}

// Single-Command-Buffer 52-Layer Transformer Verify Benchmark (Muse-Glimmer-1.5 30B shape!)
// Encodes ALL 52 layers (RMSNorm + QKV + O + RoPE + AddRMSNorm + Gate + Up + SwiGLU + Down)
// in ONE continuous Metal command buffer (zero Python, zero CPU-GPU sync between layers!).
double fm_metal_bench_52layer_verify(
    FmMetalCtx *ctx,
    uint32_t M,
    uint32_t num_layers,
    uint32_t hidden_size,
    uint32_t ffn_size
) {
    if (!ctx) return -1.0;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLComputePipelineState> p_q4   = (M <= 4)
            ? (__bridge id<MTLComputePipelineState>)ctx->pso_q4_vec4
            : (__bridge id<MTLComputePipelineState>)ctx->pso_q4_mma;
        id<MTLComputePipelineState> p_arms = (__bridge id<MTLComputePipelineState>)ctx->pso_add_rms;
        id<MTLComputePipelineState> p_swi  = (__bridge id<MTLComputePipelineState>)ctx->pso_swiglu;
        id<MTLComputePipelineState> p_rope = (__bridge id<MTLComputePipelineState>)ctx->pso_rope;

        // Allocate reusable layer-sized buffers (simulating full 52-layer streaming weights via 4-bank ring
        // so L2 cache cannot fit the entire 30B model; 4 banks x ~300MB = ~1.2GB >> 48MB SLC!)
        const uint32_t BANKS = 4;
        size_t qkv_n = hidden_size + hidden_size / 8; // GQA 32/2
        size_t act_bytes = (size_t)M * ffn_size * sizeof(uint16_t);
        id<MTLBuffer> b_res  = [dev newBufferWithLength:(size_t)M * hidden_size * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm = [dev newBufferWithLength:(size_t)M * hidden_size * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_qkv  = [dev newBufferWithLength:(size_t)M * qkv_n * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o    = [dev newBufferWithLength:(size_t)M * hidden_size * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gate = [dev newBufferWithLength:act_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [dev newBufferWithLength:act_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rw   = [dev newBufferWithLength:(size_t)hidden_size * 2 options:MTLResourceStorageModeShared];

        // Weight banks (QKV, O, Gate, Up, Down)
        NSMutableArray<id<MTLBuffer>> *w_qkv = [NSMutableArray arrayWithCapacity:BANKS];
        NSMutableArray<id<MTLBuffer>> *w_o   = [NSMutableArray arrayWithCapacity:BANKS];
        NSMutableArray<id<MTLBuffer>> *w_g   = [NSMutableArray arrayWithCapacity:BANKS];
        NSMutableArray<id<MTLBuffer>> *w_u   = [NSMutableArray arrayWithCapacity:BANKS];
        NSMutableArray<id<MTLBuffer>> *w_d   = [NSMutableArray arrayWithCapacity:BANKS];
        id<MTLBuffer> s_big = [dev newBufferWithLength:(size_t)ffn_size * (ffn_size / 64) * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_big = [dev newBufferWithLength:(size_t)ffn_size * (ffn_size / 64) * 2 options:MTLResourceStorageModeShared];

        for (uint32_t i = 0; i < BANKS; ++i) {
            [w_qkv addObject:[dev newBufferWithLength:(size_t)qkv_n * (hidden_size / 8) * 4 options:MTLResourceStorageModeShared]];
            [w_o   addObject:[dev newBufferWithLength:(size_t)hidden_size * (hidden_size / 8) * 4 options:MTLResourceStorageModeShared]];
            [w_g   addObject:[dev newBufferWithLength:(size_t)ffn_size * (hidden_size / 8) * 4 options:MTLResourceStorageModeShared]];
            [w_u   addObject:[dev newBufferWithLength:(size_t)ffn_size * (hidden_size / 8) * 4 options:MTLResourceStorageModeShared]];
            [w_d   addObject:[dev newBufferWithLength:(size_t)hidden_size * (ffn_size / 8) * 4 options:MTLResourceStorageModeShared]];
        }

        MTLSize tg = MTLSizeMake(128, 1, 1);
        uint32_t col_div = (M <= 4) ? 8 : 32;
        RmsParams rp = { hidden_size, 1e-5f };
        RopeParams rop = { 32, hidden_size / 32, 64, 500000.0f };
        uint32_t swi_n = M * ffn_size;

        // Warmup 1 pass + Timed 3 passes
        double total_ms = 0.0;
        for (int run = 0; run < 4; ++run) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (uint32_t l = 0; l < num_layers; ++l) {
                uint32_t bk = l % BANKS;

                // 1. Fused Add + RMSNorm
                [enc setComputePipelineState:p_arms];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:b_o offset:0 atIndex:1];
                [enc setBuffer:b_rw offset:0 atIndex:2];
                [enc setBuffer:b_norm offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 2. QKV proj
                QmmParams pqkv = { M, hidden_size, (uint32_t)qkv_n, 64 };
                [enc setComputePipelineState:p_q4];
                [enc setBuffer:b_norm offset:0 atIndex:0];
                [enc setBuffer:w_qkv[bk] offset:0 atIndex:1];
                [enc setBuffer:s_big offset:0 atIndex:2];
                [enc setBuffer:b_big offset:0 atIndex:3];
                [enc setBuffer:b_qkv offset:0 atIndex:4];
                [enc setBytes:&pqkv length:sizeof(pqkv) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)((qkv_n + col_div - 1) / col_div), 1, 1) threadsPerThreadgroup:tg];

                // 3. RoPE
                [enc setComputePipelineState:p_rope];
                [enc setBuffer:b_qkv offset:0 atIndex:0];
                [enc setBytes:&rop length:sizeof(rop) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(rop.head_dim / 2, rop.num_heads, M) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                // 4. O proj
                QmmParams po = { M, hidden_size, hidden_size, 64 };
                [enc setComputePipelineState:p_q4];
                [enc setBuffer:b_qkv offset:0 atIndex:0];
                [enc setBuffer:w_o[bk] offset:0 atIndex:1];
                [enc setBuffer:s_big offset:0 atIndex:2];
                [enc setBuffer:b_big offset:0 atIndex:3];
                [enc setBuffer:b_o offset:0 atIndex:4];
                [enc setBytes:&po length:sizeof(po) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((hidden_size + col_div - 1) / col_div, 1, 1) threadsPerThreadgroup:tg];

                // 5. Fused Add + Post-Attn RMSNorm
                [enc setComputePipelineState:p_arms];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:b_o offset:0 atIndex:1];
                [enc setBuffer:b_rw offset:0 atIndex:2];
                [enc setBuffer:b_norm offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 6. Gate + Up proj
                QmmParams pgu = { M, hidden_size, ffn_size, 64 };
                [enc setComputePipelineState:p_q4];
                [enc setBuffer:b_norm offset:0 atIndex:0];
                [enc setBuffer:w_g[bk] offset:0 atIndex:1];
                [enc setBuffer:s_big offset:0 atIndex:2];
                [enc setBuffer:b_big offset:0 atIndex:3];
                [enc setBuffer:b_gate offset:0 atIndex:4];
                [enc setBytes:&pgu length:sizeof(pgu) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((ffn_size + col_div - 1) / col_div, 1, 1) threadsPerThreadgroup:tg];

                [enc setBuffer:w_u[bk] offset:0 atIndex:1];
                [enc setBuffer:b_up offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((ffn_size + col_div - 1) / col_div, 1, 1) threadsPerThreadgroup:tg];

                // 7. Fused SwiGLU
                [enc setComputePipelineState:p_swi];
                [enc setBuffer:b_gate offset:0 atIndex:0];
                [enc setBuffer:b_up offset:0 atIndex:1];
                [enc setBuffer:b_gate offset:0 atIndex:2];
                [enc setBytes:&swi_n length:sizeof(swi_n) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(swi_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 8. Down proj
                QmmParams pd = { M, ffn_size, hidden_size, 64 };
                [enc setComputePipelineState:p_q4];
                [enc setBuffer:b_gate offset:0 atIndex:0];
                [enc setBuffer:w_d[bk] offset:0 atIndex:1];
                [enc setBuffer:s_big offset:0 atIndex:2];
                [enc setBuffer:b_big offset:0 atIndex:3];
                [enc setBuffer:b_o offset:0 atIndex:4];
                [enc setBytes:&pd length:sizeof(pd) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((hidden_size + col_div - 1) / col_div, 1, 1) threadsPerThreadgroup:tg];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (run > 0) {
                total_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            }
        }
        return total_ms / 3.0;
    }
}
