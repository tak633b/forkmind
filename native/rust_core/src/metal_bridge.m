// SPDX-License-Identifier: Apache-2.0
// Minimal Apple Silicon Metal Bridge (Zero llama.cpp, Zero MLX, Zero Python)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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
    void *device;
    void *queue;
    void *library;
    void *pso_q4_verify;
    void *pso_rmsnorm;
    void *pso_swiglu;
    char device_name[128];
    uint64_t recommended_max_mem;
} FmMetalCtx;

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

        id<MTLFunction> fn_q4 = [lib newFunctionWithName:@"forkmind_q4_verify_sg"];
        id<MTLFunction> fn_rms = [lib newFunctionWithName:@"forkmind_rmsnorm_f16"];
        id<MTLFunction> fn_swi = [lib newFunctionWithName:@"forkmind_swiglu_f16"];
        if (!fn_q4 || !fn_rms || !fn_swi) return NULL;

        id<MTLComputePipelineState> pso_q4 = [dev newComputePipelineStateWithFunction:fn_q4 error:&err];
        id<MTLComputePipelineState> pso_rms = [dev newComputePipelineStateWithFunction:fn_rms error:&err];
        id<MTLComputePipelineState> pso_swi = [dev newComputePipelineStateWithFunction:fn_swi error:&err];
        if (!pso_q4 || !pso_rms || !pso_swi) return NULL;

        FmMetalCtx *ctx = (FmMetalCtx *)calloc(1, sizeof(FmMetalCtx));
        ctx->device = (__bridge_retained void *)dev;
        ctx->queue = (__bridge_retained void *)queue;
        ctx->library = (__bridge_retained void *)lib;
        ctx->pso_q4_verify = (__bridge_retained void *)pso_q4;
        ctx->pso_rmsnorm = (__bridge_retained void *)pso_rms;
        ctx->pso_swiglu = (__bridge_retained void *)pso_swi;
        strncpy(ctx->device_name, [[dev name] UTF8String], sizeof(ctx->device_name) - 1);
        ctx->recommended_max_mem = (uint64_t)[dev recommendedMaxWorkingSetSize];
        return ctx;
    }
}

void fm_metal_free(FmMetalCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->pso_q4_verify) { id o = (__bridge_transfer id)ctx->pso_q4_verify; (void)o; }
        if (ctx->pso_rmsnorm)   { id o = (__bridge_transfer id)ctx->pso_rmsnorm; (void)o; }
        if (ctx->pso_swiglu)    { id o = (__bridge_transfer id)ctx->pso_swiglu; (void)o; }
        if (ctx->library)       { id o = (__bridge_transfer id)ctx->library; (void)o; }
        if (ctx->queue)         { id o = (__bridge_transfer id)ctx->queue; (void)o; }
        if (ctx->device)        { id o = (__bridge_transfer id)ctx->device; (void)o; }
    }
    free(ctx);
}

const char *fm_metal_device_name(const FmMetalCtx *ctx) {
    return ctx ? ctx->device_name : "unknown";
}

uint64_t fm_metal_max_mem(const FmMetalCtx *ctx) {
    return ctx ? ctx->recommended_max_mem : 0;
}

// Benchmark forkmind_q4_verify_sg directly on Metal GPU (single command buffer for `iters` dispatches).
// Returns average GPU execution time in milliseconds per matmul call.
double fm_metal_bench_q4_verify(
    FmMetalCtx *ctx,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t iters
) {
    if (!ctx || iters == 0) return -1.0;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx->pso_q4_verify;

        size_t x_bytes = (size_t)M * K * sizeof(uint16_t);
        size_t w_bytes = (size_t)N * (K / 8) * sizeof(uint32_t);
        size_t s_bytes = (size_t)N * (K / 64) * sizeof(uint16_t);
        size_t y_bytes = (size_t)M * N * sizeof(uint16_t);

        id<MTLBuffer> bx = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

        memset([bx contents], 0x3C, x_bytes);
        memset([bw contents], 0x55, w_bytes);
        memset([bs contents], 0x38, s_bytes);
        memset([bb contents], 0x00, s_bytes);

        QmmParams params = { M, K, N, 64 };
        MTLSize tg = MTLSizeMake(128, 1, 1); // 4 simdgroups x 32 lanes
        MTLSize grid = MTLSizeMake((N + 3) / 4, 1, 1);

        // Warmup 5 iterations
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

        // Timed run using GPU hardware timestamps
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
