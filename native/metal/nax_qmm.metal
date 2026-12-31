// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Bare-Metal Apple Silicon Metal Kernels (Zero llama.cpp, Zero Python)
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. Affine 4-bit Group-64 Quantized Matmul (Verify-width M=1..16, Single Weight Pass)
//    y[m, n] = sum_k x[m, k] * (scale[n, k/64] * q[n, k] + bias[n, k/64])
//    Packed MLX affine4 layout: uint32 holds 8 x 4-bit unsigned codes (LSB first).
//    One simdgroup (32 lanes) computes 1 output column n across ALL M rows in one
//    pass over W[n, :], amortizing weight memory bandwidth by M×!
// ---------------------------------------------------------------------------
constant uint MAX_VERIFY_M = 16;

struct QmmParams {
    uint M;
    uint K;
    uint N;
    uint group_size;
};

kernel void forkmind_q4_verify_sg(
    device const half*     x       [[buffer(0)]],  // [M, K]
    device const uint32_t* w_q     [[buffer(1)]],  // [N, K/8]
    device const half*     scales  [[buffer(2)]],  // [N, K/64]
    device const half*     biases  [[buffer(3)]],  // [N, K/64]
    device half*           y       [[buffer(4)]],  // [M, N]
    constant QmmParams&    p       [[buffer(5)]],
    uint                   gid_x   [[threadgroup_position_in_grid]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]],
    uint                   lane    [[thread_index_in_simdgroup]]
) {
    // 4 simdgroups per threadgroup -> 4 output columns per threadgroup
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint M = min(p.M, MAX_VERIFY_M);
    uint K = p.K;
    uint k_words = K >> 3;       // K / 8 uint32 words per row
    uint k_groups = K >> 6;      // K / 64 quant groups per row

    device const uint32_t* w_row = w_q + (size_t)n * k_words;
    device const half* s_row = scales + (size_t)n * k_groups;
    device const half* b_row = biases + (size_t)n * k_groups;

    float acc[MAX_VERIFY_M];
    for (uint m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }

    // Each lane processes 1 uint32 word (8 weights) per iteration -> 32 lanes = 256 K / step
    for (uint w_idx = lane; w_idx < k_words; w_idx += 32) {
        uint k_base = w_idx << 3;
        uint g_idx = k_base >> 6;
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);
        uint32_t packed = w_row[w_idx];

        // Dequantize 8 weights ONCE into registers, reuse across all M rows
        float w0 = fma(float((packed >>  0) & 0xFu), sc, bi);
        float w1 = fma(float((packed >>  4) & 0xFu), sc, bi);
        float w2 = fma(float((packed >>  8) & 0xFu), sc, bi);
        float w3 = fma(float((packed >> 12) & 0xFu), sc, bi);
        float w4 = fma(float((packed >> 16) & 0xFu), sc, bi);
        float w5 = fma(float((packed >> 20) & 0xFu), sc, bi);
        float w6 = fma(float((packed >> 24) & 0xFu), sc, bi);
        float w7 = fma(float((packed >> 28) & 0xFu), sc, bi);

        for (uint m = 0; m < M; ++m) {
            device const half* xm = x + (size_t)m * K + k_base;
            float dot = 0.0f;
            dot = fma(float(xm[0]), w0, dot);
            dot = fma(float(xm[1]), w1, dot);
            dot = fma(float(xm[2]), w2, dot);
            dot = fma(float(xm[3]), w3, dot);
            dot = fma(float(xm[4]), w4, dot);
            dot = fma(float(xm[5]), w5, dot);
            dot = fma(float(xm[6]), w6, dot);
            dot = fma(float(xm[7]), w7, dot);
            acc[m] += dot;
        }
    }

    for (uint m = 0; m < M; ++m) {
        float sum = simd_sum(acc[m]);
        if (lane == 0) {
            y[(size_t)m * p.N + n] = half(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm (FP16)
// ---------------------------------------------------------------------------
struct RmsParams {
    uint hidden_size;
    float eps;
};

kernel void forkmind_rmsnorm_f16(
    device const half* x      [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device half*       out    [[buffer(2)]],
    constant RmsParams& p     [[buffer(3)]],
    uint               row    [[threadgroup_position_in_grid]],
    uint               tid    [[thread_index_in_threadgroup]],
    uint               tg_sz  [[threads_per_threadgroup]]
) {
    device const half* xr = x + (size_t)row * p.hidden_size;
    device half* orow = out + (size_t)row * p.hidden_size;

    float local_ss = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_sz) {
        float v = float(xr[i]);
        local_ss = fma(v, v, local_ss);
    }

    threadgroup float tg_buf[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;
    float sg_sum = simd_sum(local_ss);
    if (lane == 0) tg_buf[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_ss = 0.0f;
    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_buf[0];
    for (uint i = tid; i < p.hidden_size; i += tg_sz) {
        orow[i] = half(float(xr[i]) * inv_rms * float(weight[i]));
    }
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU: out = silu(gate) * up (FP16)
// ---------------------------------------------------------------------------
kernel void forkmind_swiglu_f16(
    device const half* gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    device half*       out  [[buffer(2)]],
    constant uint&     n    [[buffer(3)]],
    uint               gid  [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = float(gate[gid]);
    float silu = g / (1.0f + exp(-g));
    out[gid] = half(silu * float(up[gid]));
}
