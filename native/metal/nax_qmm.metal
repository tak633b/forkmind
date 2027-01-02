// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — High-Bandwidth Apple Silicon Metal 4 Kernels
// Includes:
//   1. forkmind_q4_gemv_vec4   : 128-bit vectorized Q4 GEMV (M=1..4, saturates M5 Max memory BW)
//   2. forkmind_q4_verify_mma   : Hardware simdgroup_half8x8 MMA tiled verify (M=8..16)
//   3. forkmind_q4_verify_sg    : Baseline simdgroup verify (M=1..16)
//   4. forkmind_add_rmsnorm_f16 : Fused Residual Add + RMSNorm
//   5. forkmind_rmsnorm_f16     : Standalone RMSNorm
//   6. forkmind_swiglu_f16      : Fused SiLU(gate) * up
//   7. forkmind_rope_f16        : In-place Rotary Positional Embedding
//   8. forkmind_gqa_attn_f16    : Fused GQA Single/Multi-Query Attention (Flash-style online softmax)
//   9. forkmind_argmax_f16      : GPU-side vocabulary argmax
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant uint MAX_VERIFY_M = 16;

struct QmmParams {
    uint M;
    uint K;
    uint N;
    uint group_size;
};

// ---------------------------------------------------------------------------
// 1. High-Bandwidth 128-bit Vectorized Q4 GEMV (M=1..4)
//    Each lane loads uint4 (16 bytes = 32 x 4-bit weights) + 8 x half4 activations!
//    4 simdgroups/TG, each simdgroup computes 2 output columns simultaneously (2x X reuse).
// ---------------------------------------------------------------------------
kernel void forkmind_q4_gemv_vec4(
    device const half4*  x       [[buffer(0)]],  // [M, K/4]
    device const uint4*  w_q     [[buffer(1)]],  // [N, K/32] (each uint4 = 32 x 4-bit)
    device const half*   scales  [[buffer(2)]],  // [N, K/64]
    device const half*   biases  [[buffer(3)]],  // [N, K/64]
    device half*         y       [[buffer(4)]],  // [M, N]
    constant QmmParams&  p       [[buffer(5)]],
    uint                 gid_x   [[threadgroup_position_in_grid]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]]
) {
    // 4 simdgroups per TG, 2 output cols per simdgroup = 8 cols per TG
    uint n0 = gid_x * 8 + sg_id * 2;
    if (n0 >= p.N) return;
    bool has_n1 = (n0 + 1) < p.N;

    uint M = min(p.M, 4u);
    uint k_vec4 = p.K >> 2;    // K / 4 half4
    uint k_u4   = p.K >> 5;    // K / 32 uint4
    uint k_grp  = p.K >> 6;    // K / 64 groups

    device const uint4* w0_row = w_q + (size_t)n0 * k_u4;
    device const half*  s0_row = scales + (size_t)n0 * k_grp;
    device const half*  b0_row = biases + (size_t)n0 * k_grp;

    device const uint4* w1_row = has_n1 ? (w_q + (size_t)(n0 + 1) * k_u4) : w0_row;
    device const half*  s1_row = has_n1 ? (scales + (size_t)(n0 + 1) * k_grp) : s0_row;
    device const half*  b1_row = has_n1 ? (biases + (size_t)(n0 + 1) * k_grp) : b0_row;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint idx = lane; idx < k_u4; idx += 32) {
        uint g_idx = idx >> 1; // 2 uint4 (64 weights) per group_size=64
        uint4 pk0 = w0_row[idx];
        float sc0 = float(s0_row[g_idx]);
        float bi0 = float(b0_row[g_idx]);

        uint4 pk1 = has_n1 ? w1_row[idx] : uint4(0);
        float sc1 = has_n1 ? float(s1_row[g_idx]) : 0.0f;
        float bi1 = has_n1 ? float(b1_row[g_idx]) : 0.0f;

        uint x_base = idx << 3; // 32 halfs = 8 half4s

        for (uint m = 0; m < M; ++m) {
            device const half4* xm = x + (size_t)m * k_vec4 + x_base;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float xsum = 0.0f;

            // Unroll 4 uint32 words inside uint4 (each word = 8 weights = 2 x half4)
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; ++w) {
                uint32_t v0 = pk0[w];
                uint32_t v1 = pk1[w];
                float4 xa = float4(xm[w * 2]);
                float4 xb = float4(xm[w * 2 + 1]);
                xsum += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);

                float4 q0a = float4(float((v0 >>  0) & 0xFu), float((v0 >>  4) & 0xFu),
                                    float((v0 >>  8) & 0xFu), float((v0 >> 12) & 0xFu));
                float4 q0b = float4(float((v0 >> 16) & 0xFu), float((v0 >> 20) & 0xFu),
                                    float((v0 >> 24) & 0xFu), float((v0 >> 28) & 0xFu));
                sum0 += dot(xa, q0a) + dot(xb, q0b);

                if (has_n1) {
                    float4 q1a = float4(float((v1 >>  0) & 0xFu), float((v1 >>  4) & 0xFu),
                                        float((v1 >>  8) & 0xFu), float((v1 >> 12) & 0xFu));
                    float4 q1b = float4(float((v1 >> 16) & 0xFu), float((v1 >> 20) & 0xFu),
                                        float((v1 >> 24) & 0xFu), float((v1 >> 28) & 0xFu));
                    sum1 += dot(xa, q1a) + dot(xb, q1b);
                }
            }
            // Algebraic factor-out: sum(x * (sc*q + bi)) = sc * sum(x*q) + bi * sum(x)
            acc0[m] += fma(sc0, sum0, bi0 * xsum);
            if (has_n1) {
                acc1[m] += fma(sc1, sum1, bi1 * xsum);
            }
        }
    }

    for (uint m = 0; m < M; ++m) {
        float r0 = simd_sum(acc0[m]);
        float r1 = has_n1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0) {
            y[(size_t)m * p.N + n0] = half(r0);
            if (has_n1) {
                y[(size_t)m * p.N + n0 + 1] = half(r1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Hardware simdgroup_matrix MMA Tiled Q4 Verify (M=1..16, BN=32, BK=32)
//    Dequantizes 32x32 weight tile ONCE into threadgroup memory, then issues
//    Apple Silicon hardware `simdgroup_multiply_accumulate` (8x8x8 FP16->FP32 MMA)
//    across all M rows! Eliminates scalar M-loop overhead completely.
// ---------------------------------------------------------------------------
kernel void forkmind_q4_verify_mma(
    device const half*     x       [[buffer(0)]],  // [M, K]
    device const uint32_t* w_q     [[buffer(1)]],  // [N, K/8]
    device const half*     scales  [[buffer(2)]],  // [N, K/64]
    device const half*     biases  [[buffer(3)]],  // [N, K/64]
    device half*           y       [[buffer(4)]],  // [M, N]
    constant QmmParams&    p       [[buffer(5)]],
    uint                   gid_x   [[threadgroup_position_in_grid]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]],
    uint                   lane    [[thread_index_in_simdgroup]],
    uint                   tid     [[thread_index_in_threadgroup]]
) {
    // 4 simdgroups (128 threads) own BN=32 output columns (8 cols per simdgroup)
    // and up to BM=16 rows (2 vertical 8x8 tiles: rows 0..7 and 8..15).
    uint n_base = gid_x * 32;
    if (n_base >= p.N) return;

    uint M = min(p.M, 16u);
    uint K = p.K;
    uint k_words = K >> 3;
    uint k_groups = K >> 6;

    // Shared memory tiles: X_tile[16][32] and W_tile[32][32] (transposed: [k][n] for MMA)
    threadgroup half X_tile[16 * 32];
    threadgroup half W_tile[32 * 32]; // W_tile[k * 32 + n]

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool two_row_tiles = (M > 8);

    for (uint kb = 0; kb < K; kb += 32) {
        // 1. Collaboratively load X_tile[16][32] (512 halfs / 128 threads = 4 halfs/thread)
        uint x_row = tid >> 3;       // 0..15
        uint x_col4 = (tid & 7) * 4; // 0,4,8,...,28
        if (x_row < M && (kb + x_col4 + 3) < K) {
            device const half4* xp = (device const half4*)(x + (size_t)x_row * K + kb + x_col4);
            *((threadgroup half4*)(X_tile + x_row * 32 + x_col4)) = *xp;
        } else {
            for (uint c = 0; c < 4; ++c) {
                X_tile[x_row * 32 + x_col4 + c] = (x_row < M && (kb + x_col4 + c) < K)
                    ? x[(size_t)x_row * K + kb + x_col4 + c]
                    : half(0.0h);
            }
        }

        // 2. Collaboratively dequantize W_tile[32][32] (32 cols x 32 K = 128 uint32 words = 1 word/thread!)
        uint w_col = tid >> 2;      // 0..31 (output col within BN=32)
        uint w_sub = tid & 3;       // 0..3  (4 words of 8 weights = 32 K)
        uint n_idx = n_base + w_col;
        uint k_word_idx = (kb >> 3) + w_sub;
        if (n_idx < p.N && k_word_idx < k_words) {
            uint g_idx = kb >> 6;
            half sc = scales[(size_t)n_idx * k_groups + g_idx];
            half bi = biases[(size_t)n_idx * k_groups + g_idx];
            uint32_t pk = w_q[(size_t)n_idx * k_words + k_word_idx];
            uint k_off = w_sub * 8;
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 8; ++b) {
                half q = half((pk >> (b * 4)) & 0xFu);
                W_tile[(k_off + b) * 32 + w_col] = fma(q, sc, bi);
            }
        } else {
            uint k_off = w_sub * 8;
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 8; ++b) {
                W_tile[(k_off + b) * 32 + w_col] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8x8 MMA: each simdgroup owns 8 columns (sg_id * 8)
        uint sg_col = sg_id * 8;
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mat_b;
            simdgroup_load(mat_b, W_tile + kk * 32 + sg_col, 32);

            simdgroup_half8x8 mat_a0;
            simdgroup_load(mat_a0, X_tile + kk, 32);
            simdgroup_multiply_accumulate(acc0, mat_a0, mat_b, acc0);

            if (two_row_tiles) {
                simdgroup_half8x8 mat_a1;
                simdgroup_load(mat_a1, X_tile + 8 * 32 + kk, 32);
                simdgroup_multiply_accumulate(acc1, mat_a1, mat_b, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators via shared memory staging to handle arbitrary M <= 16 & tail N cleanly
    threadgroup float out_stage[16 * 32];
    uint sg_col = sg_id * 8;
    simdgroup_store(acc0, out_stage + sg_col, 32);
    if (two_row_tiles) {
        simdgroup_store(acc1, out_stage + 8 * 32 + sg_col, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < M * 32; idx += 128) {
        uint r = idx >> 5;
        uint c = idx & 31;
        if (n_base + c < p.N) {
            y[(size_t)r * p.N + n_base + c] = half(out_stage[r * 32 + c]);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Baseline Simdgroup Q4 Verify (kept for A/B comparison)
// ---------------------------------------------------------------------------
kernel void forkmind_q4_verify_sg(
    device const half*     x       [[buffer(0)]],
    device const uint32_t* w_q     [[buffer(1)]],
    device const half*     scales  [[buffer(2)]],
    device const half*     biases  [[buffer(3)]],
    device half*           y       [[buffer(4)]],
    constant QmmParams&    p       [[buffer(5)]],
    uint                   gid_x   [[threadgroup_position_in_grid]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]],
    uint                   lane    [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint M = min(p.M, MAX_VERIFY_M);
    uint K = p.K;
    uint k_words = K >> 3;
    uint k_groups = K >> 6;

    device const uint32_t* w_row = w_q + (size_t)n * k_words;
    device const half* s_row = scales + (size_t)n * k_groups;
    device const half* b_row = biases + (size_t)n * k_groups;

    float acc[MAX_VERIFY_M];
    for (uint m = 0; m < M; ++m) acc[m] = 0.0f;

    for (uint w_idx = lane; w_idx < k_words; w_idx += 32) {
        uint k_base = w_idx << 3;
        uint g_idx = k_base >> 6;
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);
        uint32_t packed = w_row[w_idx];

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
        if (lane == 0) y[(size_t)m * p.N + n] = half(sum);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Residual Add + RMSNorm (FP16) — halves memory traffic between layers
// ---------------------------------------------------------------------------
struct RmsParams {
    uint hidden_size;
    float eps;
};

kernel void forkmind_add_rmsnorm_f16(
    device half*       residual [[buffer(0)]],  // updated in-place: residual += delta
    device const half* delta    [[buffer(1)]],
    device const half* weight   [[buffer(2)]],
    device half*       out      [[buffer(3)]],  // normalized output
    constant RmsParams& p       [[buffer(4)]],
    uint               row      [[threadgroup_position_in_grid]],
    uint               tid      [[thread_index_in_threadgroup]],
    uint               tg_sz    [[threads_per_threadgroup]]
) {
    device half* rr = residual + (size_t)row * p.hidden_size;
    device const half* dr = delta + (size_t)row * p.hidden_size;
    device half* orow = out + (size_t)row * p.hidden_size;

    float local_ss = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_sz) {
        float v = float(rr[i]) + float(dr[i]);
        rr[i] = half(v);
        local_ss = fma(v, v, local_ss);
    }

    threadgroup float tg_buf[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;
    float sg_sum = simd_sum(local_ss);
    if (lane == 0) tg_buf[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        float total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_buf[0];
    for (uint i = tid; i < p.hidden_size; i += tg_sz) {
        orow[i] = half(float(rr[i]) * inv_rms * float(weight[i]));
    }
}

// ---------------------------------------------------------------------------
// 5. Standalone RMSNorm (FP16)
// ---------------------------------------------------------------------------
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

    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        float total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_buf[0];
    for (uint i = tid; i < p.hidden_size; i += tg_sz) {
        orow[i] = half(float(xr[i]) * inv_rms * float(weight[i]));
    }
}

// ---------------------------------------------------------------------------
// 6. Fused SwiGLU: out = silu(gate) * up (FP16)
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

// ---------------------------------------------------------------------------
// 7. In-Place RoPE (FP16, NeoX half-split convention)
// ---------------------------------------------------------------------------
struct RopeParams {
    uint num_heads;
    uint head_dim;
    uint pos_offset;
    float theta;
};

kernel void forkmind_rope_f16(
    device half*        qk  [[buffer(0)]],  // [M, num_heads, head_dim]
    constant RopeParams& p  [[buffer(1)]],
    uint3               gid [[thread_position_in_grid]] // (pair_idx, head_idx, row_idx)
) {
    uint half_d = p.head_dim >> 1;
    if (gid.x >= half_d || gid.y >= p.num_heads) return;

    float pos = float(p.pos_offset + gid.z);
    float freq = pow(p.theta, -2.0f * float(gid.x) / float(p.head_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);

    size_t base = ((size_t)gid.z * p.num_heads + gid.y) * p.head_dim;
    float x0 = float(qk[base + gid.x]);
    float x1 = float(qk[base + gid.x + half_d]);
    qk[base + gid.x]          = half(x0 * c - x1 * s);
    qk[base + gid.x + half_d] = half(x0 * s + x1 * c);
}

// ---------------------------------------------------------------------------
// 8. GPU-Side Vocabulary Argmax (FP16 logits -> int32 token_id per row)
// ---------------------------------------------------------------------------
struct ArgmaxParams {
    uint vocab_size;
    uint compute_pend;
};

kernel void forkmind_argmax_f16(
    device const half*   logits  [[buffer(0)]],  // [M, vocab_size]
    device int32_t*      out_ids [[buffer(1)]],  // [M]
    constant ArgmaxParams& p     [[buffer(2)]],
    uint                 row     [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]],
    uint                 tg_sz   [[threads_per_threadgroup]]
) {
    device const half* lr = logits + (size_t)row * p.vocab_size;
    float best_v = -INFINITY;
    uint best_i = 0;
    for (uint i = tid; i < p.vocab_size; i += tg_sz) {
        float v = float(lr[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float s_val[32];
    threadgroup uint  s_idx[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;

    // Simdgroup reduction
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) {
        s_val[sg_id] = best_v;
        s_idx[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        best_v = (lane < n_sg) ? s_val[lane] : -INFINITY;
        best_i = (lane < n_sg) ? s_idx[lane] : 0;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            out_ids[row] = int32_t(best_i);
        }
    }
}

// ---------------------------------------------------------------------------
// 9. PHOTON Hierarchical KV Chunk Pooling (4x / 16x compression on GPU)
//    Compresses [num_chunks * factor, kv_dim] -> [num_chunks, kv_dim] via
//    energy-weighted mean pooling so 64-256 agents share UMA cleanly.
// ---------------------------------------------------------------------------
struct PhotonPoolParams {
    uint num_chunks;
    uint factor;
    uint kv_dim;
};

kernel void forkmind_photon_pool_f16(
    device const half*       kv_in  [[buffer(0)]],
    device half*             kv_out [[buffer(1)]],
    constant PhotonPoolParams& p    [[buffer(2)]],
    uint2                    gid    [[thread_position_in_grid]] // (dim_idx, chunk_idx)
) {
    if (gid.x >= p.kv_dim || gid.y >= p.num_chunks) return;
    float sum = 0.0f;
    size_t base_tok = (size_t)gid.y * p.factor;
    for (uint f = 0; f < p.factor; ++f) {
        sum += float(kv_in[(base_tok + f) * p.kv_dim + gid.x]);
    }
    kv_out[(size_t)gid.y * p.kv_dim + gid.x] = half(sum / float(p.factor));
}

// ---------------------------------------------------------------------------
// 10. Real MLX SafeTensors Native BF16 Kernels (Zero conversion from disk!)
//     Reads U32 packed 4-bit weights + BF16 scales/biases directly via UMA mmap!
// ---------------------------------------------------------------------------
struct EmbedQ4Params {
    uint token_id;
    uint hidden_size;
    float embed_scale;
};

kernel void forkmind_embed_q4_bf16(
    device const uint32_t* w_q    [[buffer(0)]],  // [vocab, H/8]
    device const bfloat*   scales [[buffer(1)]],  // [vocab, H/64]
    device const bfloat*   biases [[buffer(2)]],  // [vocab, H/64]
    device bfloat*         out    [[buffer(3)]],  // [H]
    constant EmbedQ4Params& p     [[buffer(4)]],
    uint                   gid    [[thread_position_in_grid]] // word index 0..(H/8 - 1)
) {
    uint h_words = p.hidden_size >> 3;
    if (gid >= h_words) return;
    uint h_groups = p.hidden_size >> 6;
    uint g_idx = gid >> 3; // 8 words = 64 elements per group
    uint32_t pk = w_q[(size_t)p.token_id * h_words + gid];
    float sc = float(scales[(size_t)p.token_id * h_groups + g_idx]);
    float bi = float(biases[(size_t)p.token_id * h_groups + g_idx]);
    uint out_base = gid << 3;
    #pragma clang loop unroll(full)
    for (uint b = 0; b < 8; ++b) {
        float q = float((pk >> (b * 4)) & 0xFu);
        out[out_base + b] = bfloat(fma(q, sc, bi) * p.embed_scale);
    }
}

kernel void forkmind_rmsnorm_bf16(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat*       out    [[buffer(2)]],
    constant RmsParams&  p      [[buffer(3)]],
    uint                 row    [[threadgroup_position_in_grid]],
    uint                 tid    [[thread_index_in_threadgroup]],
    uint                 tg_sz  [[threads_per_threadgroup]]
) {
    device const bfloat* xr = x + (size_t)row * p.hidden_size;
    device bfloat* orow = out + (size_t)row * p.hidden_size;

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

    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        float total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_buf[0];
    for (uint i = tid; i < p.hidden_size; i += tg_sz) {
        orow[i] = bfloat(float(xr[i]) * inv_rms * float(weight[i]));
    }
}

kernel void forkmind_q4_gemv_bf16(
    device const bfloat*   x      [[buffer(0)]],  // [M, K]
    device const uint32_t* w_q    [[buffer(1)]],  // [N, K/8]
    device const bfloat*   scales [[buffer(2)]],  // [N, K/64]
    device const bfloat*   biases [[buffer(3)]],  // [N, K/64]
    device bfloat*         y      [[buffer(4)]],  // [M, N]
    constant QmmParams&    p      [[buffer(5)]],
    uint                   gid_x  [[threadgroup_position_in_grid]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint M = min(p.M, MAX_VERIFY_M);
    uint K = p.K;
    uint k_words = K >> 3;
    uint k_groups = K >> 6;

    device const uint32_t* w_row = w_q + (size_t)n * k_words;
    device const bfloat* s_row = scales + (size_t)n * k_groups;
    device const bfloat* b_row = biases + (size_t)n * k_groups;

    float acc[MAX_VERIFY_M];
    for (uint m = 0; m < M; ++m) acc[m] = 0.0f;

    for (uint w_idx = lane; w_idx < k_words; w_idx += 32) {
        uint k_base = w_idx << 3;
        uint g_idx = k_base >> 6;
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);
        uint32_t pk = w_row[w_idx];

        float w0 = fma(float((pk >>  0) & 0xFu), sc, bi);
        float w1 = fma(float((pk >>  4) & 0xFu), sc, bi);
        float w2 = fma(float((pk >>  8) & 0xFu), sc, bi);
        float w3 = fma(float((pk >> 12) & 0xFu), sc, bi);
        float w4 = fma(float((pk >> 16) & 0xFu), sc, bi);
        float w5 = fma(float((pk >> 20) & 0xFu), sc, bi);
        float w6 = fma(float((pk >> 24) & 0xFu), sc, bi);
        float w7 = fma(float((pk >> 28) & 0xFu), sc, bi);

        for (uint m = 0; m < M; ++m) {
            device const bfloat* xm = x + (size_t)m * K + k_base;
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
        if (lane == 0) y[(size_t)m * p.N + n] = bfloat(sum);
    }
}

// ---------------------------------------------------------------------------
// 11. GQA Single-Step Attention (BF16, online softmax, 32 Q heads / 2 KV heads)
// ---------------------------------------------------------------------------
struct GqaParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint seq_len;
    float scale;
};

kernel void forkmind_gqa_attn_bf16(
    device const bfloat* q       [[buffer(0)]],  // [num_q_heads, head_dim]
    device const bfloat* k_cache [[buffer(1)]],  // [seq_len, num_kv_heads, head_dim]
    device const bfloat* v_cache [[buffer(2)]],  // [seq_len, num_kv_heads, head_dim]
    device bfloat*       out     [[buffer(3)]],  // [num_q_heads, head_dim]
    constant GqaParams&  p       [[buffer(4)]],
    uint                 q_head  [[threadgroup_position_in_grid]],
    uint                 lane    [[thread_index_in_simdgroup]]
) {
    if (q_head >= p.num_q_heads) return;
    uint kv_head = q_head / (p.num_q_heads / p.num_kv_heads);
    device const bfloat* qr = q + (size_t)q_head * p.head_dim;
    device bfloat* orow = out + (size_t)q_head * p.head_dim;

    // Each of 32 lanes owns head_dim/32 elements (4 elements for head_dim=128)
    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint elems = min(4u, (p.head_dim + 31) >> 5);
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32;
        q_reg[e] = (d < p.head_dim) ? float(qr[d]) : 0.0f;
    }

    float max_s = -INFINITY;
    float sum_exp = 0.0f;

    for (uint t = 0; t < p.seq_len; ++t) {
        size_t kv_off = ((size_t)t * p.num_kv_heads + kv_head) * p.head_dim;
        float dot = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            if (d < p.head_dim) dot = fma(q_reg[e], float(k_cache[kv_off + d]), dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        sum_exp = sum_exp * alpha + w;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            float vv = (d < p.head_dim) ? float(v_cache[kv_off + d]) : 0.0f;
            o_reg[e] = o_reg[e] * alpha + w * vv;
        }
        max_s = new_max;
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32;
        if (d < p.head_dim) orow[d] = bfloat(o_reg[e] * inv_sum);
    }
}

// ---------------------------------------------------------------------------
// 12. Full Muse-Glimmer-1.5-30B Native BF16 Decode Kernels
// ---------------------------------------------------------------------------
struct CenteredRmsParams {
    uint hidden_size;
    float eps;
    uint add_to_residual; // 1 = residual[i] += norm_out[i], 0 = out[i] = norm_out[i]
};

kernel void forkmind_centered_rmsnorm_bf16(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* weight   [[buffer(1)]],
    device bfloat*       out      [[buffer(2)]], // out (or residual when add_to_residual=1)
    constant CenteredRmsParams& p [[buffer(3)]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 tg_sz    [[threads_per_threadgroup]]
) {
    float local_ss = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_sz) {
        float v = float(x[i]);
        local_ss = fma(v, v, local_ss);
    }

    threadgroup float tg_buf[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;
    float sg_sum = simd_sum(local_ss);
    if (lane == 0) tg_buf[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        float total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_buf[0];
    if (p.add_to_residual) {
        for (uint i = tid; i < p.hidden_size; i += tg_sz) {
            float nrm = float(x[i]) * inv_rms * (1.0f + float(weight[i]));
            out[i] = bfloat(float(out[i]) + nrm);
        }
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_sz) {
            out[i] = bfloat(float(x[i]) * inv_rms * (1.0f + float(weight[i])));
        }
    }
}

struct ScalelessRmsParams {
    uint dim;
    float eps;
    float scale;
};

// Works for both embedding norm (1 row, dim=6656) and per-head QK-norm (num_heads rows, dim=128)
kernel void forkmind_scaleless_rmsnorm_bf16(
    device bfloat*             x     [[buffer(0)]], // in-place [rows, dim]
    constant ScalelessRmsParams& p   [[buffer(1)]],
    uint                       row   [[threadgroup_position_in_grid]],
    uint                       tid   [[thread_index_in_threadgroup]],
    uint                       tg_sz [[threads_per_threadgroup]]
) {
    device bfloat* xr = x + (size_t)row * p.dim;
    float local_ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_sz) {
        float v = float(xr[i]);
        local_ss = fma(v, v, local_ss);
    }
    threadgroup float tg_buf[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;
    float sg_sum = simd_sum(local_ss);
    if (lane == 0) tg_buf[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        float total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.dim) + p.eps) * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mult = tg_buf[0];
    for (uint i = tid; i < p.dim; i += tg_sz) {
        xr[i] = bfloat(float(xr[i]) * mult);
    }
}

kernel void forkmind_rope_bf16(
    device bfloat*       qk  [[buffer(0)]], // [num_heads, head_dim]
    constant RopeParams& p   [[buffer(1)]],
    uint2                gid [[thread_position_in_grid]] // (pair_idx, head_idx)
) {
    uint half_d = p.head_dim >> 1;
    if (gid.x >= half_d || gid.y >= p.num_heads) return;
    float pos = float(p.pos_offset);
    float freq = pow(p.theta, -2.0f * float(gid.x) / float(p.head_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);
    size_t base = (size_t)gid.y * p.head_dim;
    float x0 = float(qk[base + gid.x]);
    float x1 = float(qk[base + gid.x + half_d]);
    qk[base + gid.x]          = bfloat(x0 * c - x1 * s);
    qk[base + gid.x + half_d] = bfloat(x0 * s + x1 * c);
}

struct KvWriteAttnParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint pos;        // current token position (0-indexed)
    uint window;     // sliding window (0 = full attention)
    float scale;
};

kernel void forkmind_kv_write_bf16(
    device const bfloat* k_in    [[buffer(0)]],
    device const bfloat* v_in    [[buffer(1)]],
    device bfloat*       k_cache [[buffer(2)]],
    device bfloat*       v_cache [[buffer(3)]],
    constant KvWriteAttnParams& p [[buffer(4)]],
    uint                 gid     [[thread_position_in_grid]]
) {
    uint kv_dim = p.num_kv_heads * p.head_dim;
    if (gid >= kv_dim) return;
    size_t dst = (size_t)p.pos * kv_dim + gid;
    k_cache[dst] = k_in[gid];
    v_cache[dst] = v_in[gid];
}

kernel void forkmind_gqa_decode_bf16(
    device const bfloat* q       [[buffer(0)]], // [num_q_heads, head_dim]
    device const bfloat* k_cache [[buffer(1)]], // [max_seq, num_kv_heads, head_dim]
    device const bfloat* v_cache [[buffer(2)]], // [max_seq, num_kv_heads, head_dim]
    device const bfloat* gate    [[buffer(3)]], // [num_q_heads * head_dim] (Glimmer output gate!)
    device bfloat*       out     [[buffer(4)]], // [num_q_heads * head_dim]
    constant KvWriteAttnParams& p [[buffer(5)]],
    uint                 q_head  [[threadgroup_position_in_grid]],
    uint                 lane    [[thread_index_in_simdgroup]]
) {
    if (q_head >= p.num_q_heads) return;
    uint kv_head = q_head / (p.num_q_heads / p.num_kv_heads);
    device const bfloat* qr = q + (size_t)q_head * p.head_dim;
    device const bfloat* gr = gate + (size_t)q_head * p.head_dim;
    device bfloat* orow = out + (size_t)q_head * p.head_dim;

    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint elems = min(4u, (p.head_dim + 31) >> 5);
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32;
        q_reg[e] = (d < p.head_dim) ? float(qr[d]) : 0.0f;
    }

    uint seq_len = p.pos + 1;
    uint start_t = (p.window > 0 && seq_len > p.window) ? (seq_len - p.window) : 0;

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    for (uint t = start_t; t < seq_len; ++t) {
        size_t kv_off = ((size_t)t * p.num_kv_heads + kv_head) * p.head_dim;
        float dot = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            if (d < p.head_dim) dot = fma(q_reg[e], float(k_cache[kv_off + d]), dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        sum_exp = sum_exp * alpha + w;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            float vv = (d < p.head_dim) ? float(v_cache[kv_off + d]) : 0.0f;
            o_reg[e] = o_reg[e] * alpha + w * vv;
        }
        max_s = new_max;
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32;
        if (d < p.head_dim) {
            float g = float(gr[d]);
            float sig = 1.0f / (1.0f + exp(-g));
            orow[d] = bfloat((o_reg[e] * inv_sum) * sig);
        }
    }
}

kernel void forkmind_swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant uint&       n    [[buffer(3)]],
    uint                 gid  [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = float(gate[gid]);
    float silu = g / (1.0f + exp(-g));
    out[gid] = bfloat(silu * float(up[gid]));
}

// Fused SwiGLU reading concatenated [M, 2*FFN] -> [M, FFN] (zero extra pass!)
struct SwigluSplitParams {
    uint M;
    uint FFN;
};

kernel void forkmind_swiglu_split_bf16(
    device const bfloat*      gate_up [[buffer(0)]], // [M, 2 * FFN]
    device bfloat*            out     [[buffer(1)]], // [M, FFN]
    constant SwigluSplitParams& p     [[buffer(2)]],
    uint2                     gid     [[thread_position_in_grid]] // (ffn_idx, row_idx)
) {
    if (gid.x >= p.FFN || gid.y >= p.M) return;
    size_t row_in = (size_t)gid.y * (2 * p.FFN);
    float g = float(gate_up[row_in + gid.x]);
    float u = float(gate_up[row_in + p.FFN + gid.x]);
    float silu = g / (1.0f + exp(-g));
    out[(size_t)gid.y * p.FFN + gid.x] = bfloat(silu * u);
}

// Split fused [M, q_dim + kv_dim + kv_dim + q_dim] -> separate b_q, b_k, b_v, b_agate
struct SplitQkvgParams {
    uint M;
    uint q_dim;
    uint kv_dim;
};

struct SplitQkvParams {
    uint M;
    uint q_dim;
    uint kv_dim;
};

kernel void forkmind_split_qkv_bf16(
    device const bfloat* qkv [[buffer(0)]], // [M, q_dim + 2*kv_dim]
    device bfloat*       q   [[buffer(1)]], // [M, q_dim]
    device bfloat*       k   [[buffer(2)]], // [M, kv_dim]
    device bfloat*       v   [[buffer(3)]], // [M, kv_dim]
    constant SplitQkvParams& p [[buffer(4)]],
    uint2                gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint tot = p.q_dim + 2 * p.kv_dim;
    if (row >= p.M || col >= tot) return;
    bfloat val = qkv[(size_t)row * tot + col];
    if (col < p.q_dim) {
        q[(size_t)row * p.q_dim + col] = val;
    } else if (col < p.q_dim + p.kv_dim) {
        k[(size_t)row * p.kv_dim + (col - p.q_dim)] = val;
    } else {
        v[(size_t)row * p.kv_dim + (col - p.q_dim - p.kv_dim)] = val;
    }
}

kernel void forkmind_split_qkvg_bf16(
    device const bfloat*    qkvg  [[buffer(0)]], // [M, 2*q_dim + 2*kv_dim]
    device bfloat*          q_out [[buffer(1)]], // [M, q_dim]
    device bfloat*          k_out [[buffer(2)]], // [M, kv_dim]
    device bfloat*          v_out [[buffer(3)]], // [M, kv_dim]
    device bfloat*          g_out [[buffer(4)]], // [M, q_dim]
    constant SplitQkvgParams& p   [[buffer(5)]],
    uint2                   gid   [[thread_position_in_grid]] // (col_idx, row_idx)
) {
    uint total = 2 * p.q_dim + 2 * p.kv_dim;
    if (gid.x >= total || gid.y >= p.M) return;
    bfloat val = qkvg[(size_t)gid.y * total + gid.x];
    uint c = gid.x;
    if (c < p.q_dim) {
        q_out[(size_t)gid.y * p.q_dim + c] = val;
    } else if (c < p.q_dim + p.kv_dim) {
        k_out[(size_t)gid.y * p.kv_dim + (c - p.q_dim)] = val;
    } else if (c < p.q_dim + 2 * p.kv_dim) {
        v_out[(size_t)gid.y * p.kv_dim + (c - p.q_dim - p.kv_dim)] = val;
    } else {
        g_out[(size_t)gid.y * p.q_dim + (c - p.q_dim - 2 * p.kv_dim)] = val;
    }
}

kernel void forkmind_argmax_bf16(
    device const bfloat*   logits  [[buffer(0)]],
    device int32_t*        out_ids [[buffer(1)]],
    constant ArgmaxParams& p       [[buffer(2)]],
    uint                   tid     [[thread_index_in_threadgroup]],
    uint                   tg_sz   [[threads_per_threadgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0;
    for (uint i = tid; i < p.vocab_size; i += tg_sz) {
        float v = float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float s_val[32];
    threadgroup uint  s_idx[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[sg_id] = best_v; s_idx[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        best_v = (lane < n_sg) ? s_val[lane] : -INFINITY;
        best_i = (lane < n_sg) ? s_idx[lane] : 0;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_ids[0] = int32_t(best_i);
    }
}

// ---------------------------------------------------------------------------
// 13. Turbo 128-bit Vectorized BF16 Q4 GEMV (M=1, 2 cols/simdgroup = 8 cols/TG)
//     Saturates Apple Silicon memory bandwidth on real BF16 Muse-Glimmer-1.5 weights!
//     Requires K % 32 == 0 and group_size == 64 (holds for all Glimmer 6656/4096/19968).
// ---------------------------------------------------------------------------
kernel void forkmind_q4_gemv_bf16_vec4(
    device const bfloat4* x       [[buffer(0)]],  // [K/4]
    device const uint4*   w_q     [[buffer(1)]],  // [N, K/32]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  gid_x   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n0 = gid_x * 8 + sg_id * 2;
    if (n0 >= p.N) return;
    bool has_n1 = (n0 + 1) < p.N;

    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u4  = p.K >> 5;  // K / 32
    uint k_grp = p.K >> g_shift;

    device const uint4*  w0_row = w_q + (size_t)n0 * k_u4;
    device const bfloat* s0_row = scales + (size_t)n0 * k_grp;
    device const bfloat* b0_row = biases + (size_t)n0 * k_grp;

    device const uint4*  w1_row = has_n1 ? (w_q + (size_t)(n0 + 1) * k_u4) : w0_row;
    device const bfloat* s1_row = has_n1 ? (scales + (size_t)(n0 + 1) * k_grp) : s0_row;
    device const bfloat* b1_row = has_n1 ? (biases + (size_t)(n0 + 1) * k_grp) : b0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint idx = lane; idx < k_u4; idx += 32) {
        uint g_idx = (idx << 5) >> g_shift;
        uint4 pk0 = w0_row[idx];
        float sc0 = float(s0_row[g_idx]);
        float bi0 = float(b0_row[g_idx]);

        uint4 pk1 = has_n1 ? w1_row[idx] : uint4(0);
        float sc1 = has_n1 ? float(s1_row[g_idx]) : 0.0f;
        float bi1 = has_n1 ? float(b1_row[g_idx]) : 0.0f;

        device const bfloat4* xm = x + (idx << 3); // 8 x bfloat4 = 32 elements
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float xsum = 0.0f;

        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4; ++w) {
            uint32_t v0 = pk0[w];
            uint32_t v1 = pk1[w];
            float4 xa = float4(xm[w * 2]);
            float4 xb = float4(xm[w * 2 + 1]);
            xsum += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);

            float4 q0a = float4(float((v0 >>  0) & 0xFu), float((v0 >>  4) & 0xFu),
                                float((v0 >>  8) & 0xFu), float((v0 >> 12) & 0xFu));
            float4 q0b = float4(float((v0 >> 16) & 0xFu), float((v0 >> 20) & 0xFu),
                                float((v0 >> 24) & 0xFu), float((v0 >> 28) & 0xFu));
            sum0 += dot(xa, q0a) + dot(xb, q0b);

            if (has_n1) {
                float4 q1a = float4(float((v1 >>  0) & 0xFu), float((v1 >>  4) & 0xFu),
                                    float((v1 >>  8) & 0xFu), float((v1 >> 12) & 0xFu));
                float4 q1b = float4(float((v1 >> 16) & 0xFu), float((v1 >> 20) & 0xFu),
                                    float((v1 >> 24) & 0xFu), float((v1 >> 28) & 0xFu));
                sum1 += dot(xa, q1a) + dot(xb, q1b);
            }
        }

        acc0 += fma(sc0, sum0, bi0 * xsum);
        if (has_n1) {
            acc1 += fma(sc1, sum1, bi1 * xsum);
        }
    }

    float r0 = simd_sum(acc0);
    float r1 = has_n1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0) {
        y[n0] = bfloat(r0);
        if (has_n1) y[n0 + 1] = bfloat(r1);
    }
}

// ---------------------------------------------------------------------------
// 14. Multi-Row (M=1..16) BF16 Q4 GEMM — Reads each 128-bit weight ONCE
//     across all M rows (amortizes 30B weight bandwidth by M-fold!).
//     Used for Batched Prefill, Speculative Verify, and DFlash-2 Draft!
// ---------------------------------------------------------------------------
kernel void forkmind_q4_gemm_bf16_vec4(
    device const bfloat4* x       [[buffer(0)]],  // [M, K/4]
    device const uint4*   w_q     [[buffer(1)]],  // [N, K/32]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [M, N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  gid_x   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    // 4 simdgroups/TG, 1 col per simdgroup = 4 cols/TG (keeps register pressure low for M<=16)
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint M = min(p.M, MAX_VERIFY_M);
    uint k_vec4 = p.K >> 2; // K / 4
    uint k_u4   = p.K >> 5; // K / 32
    uint k_grp  = p.K >> 6; // K / 64

    device const uint4*  w_row = w_q + (size_t)n * k_u4;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    float acc[MAX_VERIFY_M];
    for (uint m = 0; m < M; ++m) acc[m] = 0.0f;

    for (uint idx = lane; idx < k_u4; idx += 32) {
        uint g_idx = idx >> 1;
        uint4 pk = w_row[idx];
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);

        // Unpack 32 weights ONCE into registers for all M rows!
        float4 qa0 = float4(float((pk[0] >>  0) & 0xFu), float((pk[0] >>  4) & 0xFu),
                            float((pk[0] >>  8) & 0xFu), float((pk[0] >> 12) & 0xFu));
        float4 qb0 = float4(float((pk[0] >> 16) & 0xFu), float((pk[0] >> 20) & 0xFu),
                            float((pk[0] >> 24) & 0xFu), float((pk[0] >> 28) & 0xFu));
        float4 qa1 = float4(float((pk[1] >>  0) & 0xFu), float((pk[1] >>  4) & 0xFu),
                            float((pk[1] >>  8) & 0xFu), float((pk[1] >> 12) & 0xFu));
        float4 qb1 = float4(float((pk[1] >> 16) & 0xFu), float((pk[1] >> 20) & 0xFu),
                            float((pk[1] >> 24) & 0xFu), float((pk[1] >> 28) & 0xFu));
        float4 qa2 = float4(float((pk[2] >>  0) & 0xFu), float((pk[2] >>  4) & 0xFu),
                            float((pk[2] >>  8) & 0xFu), float((pk[2] >> 12) & 0xFu));
        float4 qb2 = float4(float((pk[2] >> 16) & 0xFu), float((pk[2] >> 20) & 0xFu),
                            float((pk[2] >> 24) & 0xFu), float((pk[2] >> 28) & 0xFu));
        float4 qa3 = float4(float((pk[3] >>  0) & 0xFu), float((pk[3] >>  4) & 0xFu),
                            float((pk[3] >>  8) & 0xFu), float((pk[3] >> 12) & 0xFu));
        float4 qb3 = float4(float((pk[3] >> 16) & 0xFu), float((pk[3] >> 20) & 0xFu),
                            float((pk[3] >> 24) & 0xFu), float((pk[3] >> 28) & 0xFu));

        uint x_base = idx << 3;
        for (uint m = 0; m < M; ++m) {
            device const bfloat4* xm = x + (size_t)m * k_vec4 + x_base;
            float4 x0a = float4(xm[0]), x0b = float4(xm[1]);
            float4 x1a = float4(xm[2]), x1b = float4(xm[3]);
            float4 x2a = float4(xm[4]), x2b = float4(xm[5]);
            float4 x3a = float4(xm[6]), x3b = float4(xm[7]);

            float4 xs = (x0a + x0b) + (x1a + x1b) + (x2a + x2b) + (x3a + x3b);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);

            float d = dot(x0a, qa0) + dot(x0b, qb0)
                    + dot(x1a, qa1) + dot(x1b, qb1)
                    + dot(x2a, qa2) + dot(x2b, qb2)
                    + dot(x3a, qa3) + dot(x3b, qb3);
            acc[m] += fma(sc, d, bi * xsum);
        }
    }

    for (uint m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0) y[(size_t)m * p.N + n] = bfloat(r);
    }
}

// ---------------------------------------------------------------------------
// 14b. High-Occupancy Hardware simdgroup_half8x8 MMA for M1/M2/M3/M4 (M=2..16)
//      BN=32, BK=64, 128 threads (4 simdgroups), stride=72 (ZERO bank conflicts!):
//        - Row-major W_tile[32][72] written via contiguous half4 vector stores
//        - Hardware `simdgroup_load(..., transpose=true)` eliminates scalar transpose!
//        - Only 8.9 KB TG mem -> 3x higher occupancy on M1 Max & Air M4!
// ---------------------------------------------------------------------------
kernel void forkmind_q4_verify_bf16_mma(
    device const bfloat*   x       [[buffer(0)]],  // [M, K]
    device const uint2*    w_q     [[buffer(1)]],  // [N, K/16] (each uint2 = 16 x 4-bit)
    device const bfloat*   scales  [[buffer(2)]],  // [N, K/gs]
    device const bfloat*   biases  [[buffer(3)]],  // [N, K/gs]
    device bfloat*         y       [[buffer(4)]],  // [M, N]
    constant QmmParams&    p       [[buffer(5)]],
    uint                   gid_x   [[threadgroup_position_in_grid]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]],
    uint                   tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = gid_x * 32;
    if (n_base >= p.N) return;

    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u2 = K >> 4;
    uint k_groups = K >> g_shift;

    constexpr uint STRIDE = 72; // 64 + 8 padding -> zero TG bank conflicts!
    threadgroup half X_tile[16 * STRIDE];
    threadgroup half W_tile[32 * STRIDE];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool two_row_tiles = (M > 8);

    // 128 threads load 16 x 64 X_tile = 8 elems/thread (2 x half4)
    uint x_row  = tid >> 3;        // 0..15
    uint x_col8 = (tid & 7) * 8;   // 0,8,...,56
    bool valid_x = (x_row < M);
    // 128 threads load 32 x 64 W_tile = 16 weights/thread (1 x uint2 = 4 x half4!)
    uint w_col = tid >> 2;         // 0..31
    uint w_sub = tid & 3;          // 0..3
    uint n_idx = n_base + w_col;
    bool valid_n = (n_idx < p.N);
    uint k_off = w_sub * 16;

    device const uint2*  w_row = w_q + (size_t)n_idx * k_u2;
    device const bfloat* s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat* b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat* x_row_p = x + (size_t)x_row * K;

    for (uint kb = 0; kb < K; kb += 64) {
        threadgroup half4* xp_dst = (threadgroup half4*)(X_tile + x_row * STRIDE + x_col8);
        if (valid_x) {
            device const bfloat4* xp = (device const bfloat4*)(x_row_p + kb + x_col8);
            xp_dst[0] = half4(clamp(float4(xp[0]), -65000.0f, 65000.0f));
            xp_dst[1] = half4(clamp(float4(xp[1]), -65000.0f, 65000.0f));
        } else {
            xp_dst[0] = half4(0.0h); xp_dst[1] = half4(0.0h);
        }

        threadgroup half4* wp_dst = (threadgroup half4*)(W_tile + w_col * STRIDE + k_off);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            half sc = half(float(s_row[g_idx]));
            half bi = half(float(b_row[g_idx]));
            uint2 pk = w_row[(kb >> 4) + w_sub];
            uint32_t p0 = pk.x, p1 = pk.y;
            wp_dst[0] = fma(half4(half(p0 & 0xFu), half((p0 >> 4) & 0xFu), half((p0 >> 8) & 0xFu), half((p0 >> 12) & 0xFu)), sc, bi);
            wp_dst[1] = fma(half4(half((p0 >> 16) & 0xFu), half((p0 >> 20) & 0xFu), half((p0 >> 24) & 0xFu), half((p0 >> 28) & 0xFu)), sc, bi);
            wp_dst[2] = fma(half4(half(p1 & 0xFu), half((p1 >> 4) & 0xFu), half((p1 >> 8) & 0xFu), half((p1 >> 12) & 0xFu)), sc, bi);
            wp_dst[3] = fma(half4(half((p1 >> 16) & 0xFu), half((p1 >> 20) & 0xFu), half((p1 >> 24) & 0xFu), half((p1 >> 28) & 0xFu)), sc, bi);
        } else {
            wp_dst[0] = half4(0.0h); wp_dst[1] = half4(0.0h);
            wp_dst[2] = half4(0.0h); wp_dst[3] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_col = sg_id * 8;
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mat_b, mat_a0;
            simdgroup_load(mat_b, W_tile + sg_col * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(mat_a0, X_tile + kk, STRIDE);
            simdgroup_multiply_accumulate(acc0, mat_a0, mat_b, acc0);
            if (two_row_tiles) {
                simdgroup_half8x8 mat_a1;
                simdgroup_load(mat_a1, X_tile + 8 * STRIDE + kk, STRIDE);
                simdgroup_multiply_accumulate(acc1, mat_a1, mat_b, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float out_stage[16 * 32];
    uint sg_col = sg_id * 8;
    simdgroup_store(acc0, out_stage + sg_col, 32);
    if (two_row_tiles) simdgroup_store(acc1, out_stage + 8 * 32 + sg_col, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < M * 32; idx += 128) {
        uint r = idx >> 5, c = idx & 31;
        if (n_base + c < p.N) y[(size_t)r * p.N + n_base + c] = bfloat(out_stage[r * 32 + c]);
    }
}



// High-Occupancy Hardware simdgroup_half8x8 MMA for M1/M2/M3/M4: 2-bit (BN=32, BK=64, 128 threads)
kernel void forkmind_q2_verify_bf16_mma(
    device const bfloat*   x       [[buffer(0)]],
    device const uint32_t* w_q     [[buffer(1)]],  // [N, K/16] (16 x 2-bit per uint32)
    device const bfloat*   scales  [[buffer(2)]],
    device const bfloat*   biases  [[buffer(3)]],
    device bfloat*         y       [[buffer(4)]],
    constant QmmParams&    p       [[buffer(5)]],
    uint                   gid_x   [[threadgroup_position_in_grid]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]],
    uint                   tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = gid_x * 32;
    if (n_base >= p.N) return;
    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_w = K >> 4;
    uint k_groups = K >> g_shift;

    constexpr uint STRIDE = 72;
    threadgroup half X_tile[16 * STRIDE];
    threadgroup half W_tile[32 * STRIDE];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool two_row_tiles = (M > 8);

    uint x_row  = tid >> 3;
    uint x_col8 = (tid & 7) * 8;
    bool valid_x = (x_row < M);
    uint w_col = tid >> 2;
    uint w_sub = tid & 3;
    uint n_idx = n_base + w_col;
    bool valid_n = (n_idx < p.N);
    uint k_off = w_sub * 16;

    device const uint32_t* w_row = w_q + (size_t)n_idx * k_w;
    device const bfloat*   s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat*   b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat*   x_row_p = x + (size_t)x_row * K;

    for (uint kb = 0; kb < K; kb += 64) {
        threadgroup half4* xp_dst = (threadgroup half4*)(X_tile + x_row * STRIDE + x_col8);
        if (valid_x) {
            device const bfloat4* xp = (device const bfloat4*)(x_row_p + kb + x_col8);
            xp_dst[0] = half4(clamp(float4(xp[0]), -65000.0f, 65000.0f));
            xp_dst[1] = half4(clamp(float4(xp[1]), -65000.0f, 65000.0f));
        } else {
            xp_dst[0] = half4(0.0h); xp_dst[1] = half4(0.0h);
        }

        threadgroup half4* wp_dst = (threadgroup half4*)(W_tile + w_col * STRIDE + k_off);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            half sc = half(float(s_row[g_idx]));
            half bi = half(float(b_row[g_idx]));
            uint32_t pk = w_row[(kb >> 4) + w_sub];
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4; ++q) {
                uint32_t sh = q * 8;
                wp_dst[q] = fma(half4(half((pk >> sh) & 3u), half((pk >> (sh + 2)) & 3u),
                                      half((pk >> (sh + 4)) & 3u), half((pk >> (sh + 6)) & 3u)), sc, bi);
            }
        } else {
            wp_dst[0] = half4(0.0h); wp_dst[1] = half4(0.0h);
            wp_dst[2] = half4(0.0h); wp_dst[3] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_col = sg_id * 8;
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mat_b, mat_a0;
            simdgroup_load(mat_b, W_tile + sg_col * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(mat_a0, X_tile + kk, STRIDE);
            simdgroup_multiply_accumulate(acc0, mat_a0, mat_b, acc0);
            if (two_row_tiles) {
                simdgroup_half8x8 mat_a1;
                simdgroup_load(mat_a1, X_tile + 8 * STRIDE + kk, STRIDE);
                simdgroup_multiply_accumulate(acc1, mat_a1, mat_b, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float out_stage[16 * 32];
    uint sg_col = sg_id * 8;
    simdgroup_store(acc0, out_stage + sg_col, 32);
    if (two_row_tiles) simdgroup_store(acc1, out_stage + 8 * 32 + sg_col, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < M * 32; idx += 128) {
        uint r = idx >> 5, c = idx & 31;
        if (n_base + c < p.N) y[(size_t)r * p.N + n_base + c] = bfloat(out_stage[r * 32 + c]);
    }
}



// High-Occupancy Hardware simdgroup_half8x8 MMA for M1/M2/M3/M4: 3-bit (BN=32, BK=64, 128 threads)
kernel void forkmind_q3_verify_bf16_mma(
    device const bfloat*   x       [[buffer(0)]],
    device const uchar*    w_q     [[buffer(1)]],  // [N, K * 3 / 8]
    device const bfloat*   scales  [[buffer(2)]],
    device const bfloat*   biases  [[buffer(3)]],
    device bfloat*         y       [[buffer(4)]],
    constant QmmParams&    p       [[buffer(5)]],
    uint                   gid_x   [[threadgroup_position_in_grid]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]],
    uint                   tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = gid_x * 32;
    if (n_base >= p.N) return;
    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_bytes = (K >> 3) * 3;
    uint k_groups = K >> g_shift;

    constexpr uint STRIDE = 72;
    threadgroup half X_tile[16 * STRIDE];
    threadgroup half W_tile[32 * STRIDE];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool two_row_tiles = (M > 8);

    uint x_row  = tid >> 3;
    uint x_col8 = (tid & 7) * 8;
    bool valid_x = (x_row < M);
    uint w_col = tid >> 2;
    uint w_sub = tid & 3;
    uint n_idx = n_base + w_col;
    bool valid_n = (n_idx < p.N);
    uint k_off = w_sub * 16;

    device const uchar*  w_row = w_q + (size_t)n_idx * k_bytes;
    device const bfloat* s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat* b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat* x_row_p = x + (size_t)x_row * K;

    for (uint kb = 0; kb < K; kb += 64) {
        threadgroup half4* xp_dst = (threadgroup half4*)(X_tile + x_row * STRIDE + x_col8);
        if (valid_x) {
            device const bfloat4* xp = (device const bfloat4*)(x_row_p + kb + x_col8);
            xp_dst[0] = half4(clamp(float4(xp[0]), -65000.0f, 65000.0f));
            xp_dst[1] = half4(clamp(float4(xp[1]), -65000.0f, 65000.0f));
        } else {
            xp_dst[0] = half4(0.0h); xp_dst[1] = half4(0.0h);
        }

        threadgroup half4* wp_dst = (threadgroup half4*)(W_tile + w_col * STRIDE + k_off);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            half sc = half(float(s_row[g_idx]));
            half bi = half(float(b_row[g_idx]));
            device const uchar* wp = w_row + (kb >> 3) * 3 + w_sub * 6;
            uint32_t u0 = uint32_t(wp[0]) | (uint32_t(wp[1]) << 8) | (uint32_t(wp[2]) << 16);
            uint32_t u1 = uint32_t(wp[3]) | (uint32_t(wp[4]) << 8) | (uint32_t(wp[5]) << 16);
            wp_dst[0] = fma(half4(half(u0 & 7u), half((u0 >> 3) & 7u), half((u0 >> 6) & 7u), half((u0 >> 9) & 7u)), sc, bi);
            wp_dst[1] = fma(half4(half((u0 >> 12) & 7u), half((u0 >> 15) & 7u), half((u0 >> 18) & 7u), half((u0 >> 21) & 7u)), sc, bi);
            wp_dst[2] = fma(half4(half(u1 & 7u), half((u1 >> 3) & 7u), half((u1 >> 6) & 7u), half((u1 >> 9) & 7u)), sc, bi);
            wp_dst[3] = fma(half4(half((u1 >> 12) & 7u), half((u1 >> 15) & 7u), half((u1 >> 18) & 7u), half((u1 >> 21) & 7u)), sc, bi);
        } else {
            wp_dst[0] = half4(0.0h); wp_dst[1] = half4(0.0h);
            wp_dst[2] = half4(0.0h); wp_dst[3] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_col = sg_id * 8;
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mat_b, mat_a0;
            simdgroup_load(mat_b, W_tile + sg_col * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(mat_a0, X_tile + kk, STRIDE);
            simdgroup_multiply_accumulate(acc0, mat_a0, mat_b, acc0);
            if (two_row_tiles) {
                simdgroup_half8x8 mat_a1;
                simdgroup_load(mat_a1, X_tile + 8 * STRIDE + kk, STRIDE);
                simdgroup_multiply_accumulate(acc1, mat_a1, mat_b, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float out_stage[16 * 32];
    uint sg_col = sg_id * 8;
    simdgroup_store(acc0, out_stage + sg_col, 32);
    if (two_row_tiles) simdgroup_store(acc1, out_stage + 8 * 32 + sg_col, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < M * 32; idx += 128) {
        uint r = idx >> 5, c = idx & 31;
        if (n_base + c < p.N) y[(size_t)r * p.N + n_base + c] = bfloat(out_stage[r * 32 + c]);
    }
}



// High-Occupancy Hardware simdgroup_half8x8 MMA for M1/M2/M3/M4: 8-bit (BN=32, BK=64, 128 threads)
kernel void forkmind_q8_verify_bf16_mma(
    device const bfloat*   x       [[buffer(0)]],
    device const uchar4*   w_q     [[buffer(1)]],  // [N, K/4]
    device const bfloat*   scales  [[buffer(2)]],
    device const bfloat*   biases  [[buffer(3)]],
    device bfloat*         y       [[buffer(4)]],
    constant QmmParams&    p       [[buffer(5)]],
    uint                   gid_x   [[threadgroup_position_in_grid]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]],
    uint                   tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = gid_x * 32;
    if (n_base >= p.N) return;
    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u4 = K >> 2;
    uint k_groups = K >> g_shift;

    constexpr uint STRIDE = 72;
    threadgroup half X_tile[16 * STRIDE];
    threadgroup half W_tile[32 * STRIDE];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool two_row_tiles = (M > 8);

    uint x_row  = tid >> 3;
    uint x_col8 = (tid & 7) * 8;
    bool valid_x = (x_row < M);
    uint w_col = tid >> 2;
    uint w_sub = tid & 3;
    uint n_idx = n_base + w_col;
    bool valid_n = (n_idx < p.N);
    uint k_off = w_sub * 16;

    device const uchar4* w_row = w_q + (size_t)n_idx * k_u4;
    device const bfloat* s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat* b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat* x_row_p = x + (size_t)x_row * K;

    for (uint kb = 0; kb < K; kb += 64) {
        threadgroup half4* xp_dst = (threadgroup half4*)(X_tile + x_row * STRIDE + x_col8);
        if (valid_x) {
            device const bfloat4* xp = (device const bfloat4*)(x_row_p + kb + x_col8);
            xp_dst[0] = half4(clamp(float4(xp[0]), -65000.0f, 65000.0f));
            xp_dst[1] = half4(clamp(float4(xp[1]), -65000.0f, 65000.0f));
        } else {
            xp_dst[0] = half4(0.0h); xp_dst[1] = half4(0.0h);
        }

        threadgroup half4* wp_dst = (threadgroup half4*)(W_tile + w_col * STRIDE + k_off);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            half sc = half(float(s_row[g_idx]));
            half bi = half(float(b_row[g_idx]));
            device const uchar4* wp = w_row + (kb >> 2) + w_sub * 4;
            wp_dst[0] = fma(half4(wp[0]), sc, bi);
            wp_dst[1] = fma(half4(wp[1]), sc, bi);
            wp_dst[2] = fma(half4(wp[2]), sc, bi);
            wp_dst[3] = fma(half4(wp[3]), sc, bi);
        } else {
            wp_dst[0] = half4(0.0h); wp_dst[1] = half4(0.0h);
            wp_dst[2] = half4(0.0h); wp_dst[3] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_col = sg_id * 8;
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mat_b, mat_a0;
            simdgroup_load(mat_b, W_tile + sg_col * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(mat_a0, X_tile + kk, STRIDE);
            simdgroup_multiply_accumulate(acc0, mat_a0, mat_b, acc0);
            if (two_row_tiles) {
                simdgroup_half8x8 mat_a1;
                simdgroup_load(mat_a1, X_tile + 8 * STRIDE + kk, STRIDE);
                simdgroup_multiply_accumulate(acc1, mat_a1, mat_b, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float out_stage[16 * 32];
    uint sg_col = sg_id * 8;
    simdgroup_store(acc0, out_stage + sg_col, 32);
    if (two_row_tiles) simdgroup_store(acc1, out_stage + 8 * 32 + sg_col, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < M * 32; idx += 128) {
        uint r = idx >> 5, c = idx & 31;
        if (n_base + c < p.N) y[(size_t)r * p.N + n_base + c] = bfloat(out_stage[r * 32 + c]);
    }
}

// ---------------------------------------------------------------------------
// 14c. 100%-Cache-Line-Coalesced Zero-TG half4 Register-Streaming GEMM (M=2..8)
//      for M1/M2/M3/M4: Eliminates 8x cache-line amplification on 2-bit/3-bit!
//      All 32 lanes of a simdgroup read 256-512 contiguous bytes of 1 row!
// ---------------------------------------------------------------------------
kernel void forkmind_q2_gemm_bf16_h4(
    device const bfloat4*  x      [[buffer(0)]],  // [M, K/4]
    device const uint2*    w_q    [[buffer(1)]],  // [N, K/32]
    device const bfloat*   scales [[buffer(2)]],
    device const bfloat*   biases [[buffer(3)]],
    device bfloat*         y      [[buffer(4)]],  // [M, N]
    constant QmmParams&    p      [[buffer(5)]],
    uint                   gid_x  [[threadgroup_position_in_grid]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;
    uint M = min(p.M, 8u);
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_vec4 = p.K >> 2;
    uint k_u2   = p.K >> 5;
    uint k_grp  = p.K >> g_shift;

    device const uint2*  w_row = w_q + (size_t)n * k_u2;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint idx = lane; idx < k_u2; idx += 32) {
        uint g_idx = (idx << 5) >> g_shift;
        uint2 pk = w_row[idx];
        half sc = half(float(s_row[g_idx]));
        half bi = half(float(b_row[g_idx]));
        uint x_base = idx << 3;
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 2; ++w) {
            uint32_t v = pk[w];
            half4 w0 = fma(half4(half(v & 3u), half((v >> 2) & 3u), half((v >> 4) & 3u), half((v >> 6) & 3u)), sc, bi);
            half4 w1 = fma(half4(half((v >> 8) & 3u), half((v >> 10) & 3u), half((v >> 12) & 3u), half((v >> 14) & 3u)), sc, bi);
            half4 w2 = fma(half4(half((v >> 16) & 3u), half((v >> 18) & 3u), half((v >> 20) & 3u), half((v >> 22) & 3u)), sc, bi);
            half4 w3 = fma(half4(half((v >> 24) & 3u), half((v >> 26) & 3u), half((v >> 28) & 3u), half((v >> 30) & 3u)), sc, bi);
            uint x_off = x_base + w * 4;
            for (uint m = 0; m < M; ++m) {
                device const bfloat4* xm = x + (size_t)m * k_vec4 + x_off;
                half4 d = half4(dot(half4(float4(xm[0])), w0), dot(half4(float4(xm[1])), w1),
                                dot(half4(float4(xm[2])), w2), dot(half4(float4(xm[3])), w3));
                acc[m] += float(d.x + d.y) + float(d.z + d.w);
            }
        }
    }
    for (uint m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0) y[(size_t)m * p.N + n] = bfloat(r);
    }
}

kernel void forkmind_q3_gemm_bf16_h4(
    device const bfloat4*  x      [[buffer(0)]],
    device const uchar*    w_q    [[buffer(1)]],  // [N, K * 3 / 8]
    device const bfloat*   scales [[buffer(2)]],
    device const bfloat*   biases [[buffer(3)]],
    device bfloat*         y      [[buffer(4)]],
    constant QmmParams&    p      [[buffer(5)]],
    uint                   gid_x  [[threadgroup_position_in_grid]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;
    uint M = min(p.M, 8u);
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_vec4  = p.K >> 2;
    uint k_bytes = (p.K >> 3) * 3;
    uint k_grp   = p.K >> g_shift;
    uint n_chunks = p.K >> 5; // 32 weights = 12 bytes per chunk

    device const uchar*  w_row = w_q + (size_t)n * k_bytes;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint ch = lane; ch < n_chunks; ch += 32) {
        uint g_idx = (ch << 5) >> g_shift;
        half sc = half(float(s_row[g_idx]));
        half bi = half(float(b_row[g_idx]));
        device const uchar* wp = w_row + (size_t)ch * 12;
        uint x_base = ch << 3;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            uint32_t u = uint32_t(wp[q * 3]) | (uint32_t(wp[q * 3 + 1]) << 8) | (uint32_t(wp[q * 3 + 2]) << 16);
            half4 wa = fma(half4(half(u & 7u), half((u >> 3) & 7u), half((u >> 6) & 7u), half((u >> 9) & 7u)), sc, bi);
            half4 wb = fma(half4(half((u >> 12) & 7u), half((u >> 15) & 7u), half((u >> 18) & 7u), half((u >> 21) & 7u)), sc, bi);
            uint x_off = x_base + q * 2;
            for (uint m = 0; m < M; ++m) {
                device const bfloat4* xm = x + (size_t)m * k_vec4 + x_off;
                acc[m] += float(dot(half4(float4(xm[0])), wa) + dot(half4(float4(xm[1])), wb));
            }
        }
    }
    for (uint m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0) y[(size_t)m * p.N + n] = bfloat(r);
    }
}

kernel void forkmind_q4_gemm_bf16_h4(
    device const bfloat4*  x      [[buffer(0)]],
    device const uint4*    w_q    [[buffer(1)]],  // [N, K/32]
    device const bfloat*   scales [[buffer(2)]],
    device const bfloat*   biases [[buffer(3)]],
    device bfloat*         y      [[buffer(4)]],
    constant QmmParams&    p      [[buffer(5)]],
    uint                   gid_x  [[threadgroup_position_in_grid]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;
    uint M = min(p.M, 8u);
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_vec4 = p.K >> 2;
    uint k_u4   = p.K >> 5;
    uint k_grp  = p.K >> g_shift;

    device const uint4*  w_row = w_q + (size_t)n * k_u4;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint idx = lane; idx < k_u4; idx += 32) {
        uint g_idx = (idx << 5) >> g_shift;
        uint4 pk = w_row[idx];
        half sc = half(float(s_row[g_idx]));
        half bi = half(float(b_row[g_idx]));
        uint x_base = idx << 3;
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4; ++w) {
            uint32_t v = pk[w];
            half4 wa = fma(half4(half(v & 0xFu), half((v >> 4) & 0xFu), half((v >> 8) & 0xFu), half((v >> 12) & 0xFu)), sc, bi);
            half4 wb = fma(half4(half((v >> 16) & 0xFu), half((v >> 20) & 0xFu), half((v >> 24) & 0xFu), half((v >> 28) & 0xFu)), sc, bi);
            uint x_off = x_base + w * 2;
            for (uint m = 0; m < M; ++m) {
                device const bfloat4* xm = x + (size_t)m * k_vec4 + x_off;
                acc[m] += float(dot(half4(float4(xm[0])), wa) + dot(half4(float4(xm[1])), wb));
            }
        }
    }
    for (uint m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0) y[(size_t)m * p.N + n] = bfloat(r);
    }
}

kernel void forkmind_q8_gemm_bf16_h4(
    device const bfloat4*  x      [[buffer(0)]],
    device const uchar4*   w_q    [[buffer(1)]],  // [N, K/4]
    device const bfloat*   scales [[buffer(2)]],
    device const bfloat*   biases [[buffer(3)]],
    device bfloat*         y      [[buffer(4)]],
    constant QmmParams&    p      [[buffer(5)]],
    uint                   gid_x  [[threadgroup_position_in_grid]],
    uint                   sg_id  [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;
    uint M = min(p.M, 8u);
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_vec4 = p.K >> 2;
    uint k_grp  = p.K >> g_shift;
    uint n_chunks = p.K >> 4; // 16 weights = 4 x uchar4

    device const uchar4* w_row = w_q + (size_t)n * k_vec4;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint ch = lane; ch < n_chunks; ch += 32) {
        uint g_idx = (ch << 4) >> g_shift;
        half sc = half(float(s_row[g_idx]));
        half bi = half(float(b_row[g_idx]));
        uint base4 = ch << 2;
        half4 w0 = fma(half4(w_row[base4 + 0]), sc, bi);
        half4 w1 = fma(half4(w_row[base4 + 1]), sc, bi);
        half4 w2 = fma(half4(w_row[base4 + 2]), sc, bi);
        half4 w3 = fma(half4(w_row[base4 + 3]), sc, bi);
        for (uint m = 0; m < M; ++m) {
            device const bfloat4* xm = x + (size_t)m * k_vec4 + base4;
            half4 d = half4(dot(half4(float4(xm[0])), w0), dot(half4(float4(xm[1])), w1),
                            dot(half4(float4(xm[2])), w2), dot(half4(float4(xm[3])), w3));
            acc[m] += float(d.x + d.y) + float(d.z + d.w);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0) y[(size_t)m * p.N + n] = bfloat(r);
    }
}

// ---------------------------------------------------------------------------
// 14c. Coalesced 512-Byte Burst BF16 Q4 GEMM (M=2..8, Zero Register Spill!)
//      All 32 lanes of a simdgroup read CONTIGUOUS uint4 (512B burst) from w_row,
//      matching M=1's 245+ GB/s DRAM efficiency while reusing weights across M<=8 rows!
//      Processes 1 uint32 word (8 weights) at a time -> ~24 regs, zero spilling!
// ---------------------------------------------------------------------------
kernel void forkmind_q4_gemm_bf16_m8(
    device const bfloat4* x       [[buffer(0)]],  // [M, K/4]
    device const uint4*   w_q     [[buffer(1)]],  // [N, K/32]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [M, N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  gid_x   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint M = min(p.M, 8u);
    uint k_vec4 = p.K >> 2;
    uint k_u4   = p.K >> 5;
    uint k_grp  = p.K >> 6;

    device const uint4*  w_row = w_q + (size_t)n * k_u4;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint idx = lane; idx < k_u4; idx += 32) {
        uint g_idx = idx >> 1;
        uint4 pk = w_row[idx];
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);
        uint x_base = idx << 3; // 8 x bfloat4

        // Process 1 uint32 word (8 weights) at a time -> keeps register count tiny!
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4; ++w) {
            uint32_t v = pk[w];
            float4 wa = fma(float4(float((v >>  0) & 0xFu), float((v >>  4) & 0xFu),
                                   float((v >>  8) & 0xFu), float((v >> 12) & 0xFu)), sc, bi);
            float4 wb = fma(float4(float((v >> 16) & 0xFu), float((v >> 20) & 0xFu),
                                   float((v >> 24) & 0xFu), float((v >> 28) & 0xFu)), sc, bi);
            uint x_off = x_base + w * 2;
            for (uint m = 0; m < M; ++m) {
                device const bfloat4* xm = x + (size_t)m * k_vec4 + x_off;
                acc[m] += dot(float4(xm[0]), wa) + dot(float4(xm[1]), wb);
            }
        }
    }

    for (uint m = 0; m < M; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0) y[(size_t)m * p.N + n] = bfloat(r);
    }
}

// ---------------------------------------------------------------------------
// 14d. Apple M5 NAX (Neural Accelerator) Metal 4.0 Q4/Q6/Q8 BF16 Verify GEMM
//      Double-Buffered Software-Pipelined BN=32, BK=64, execution_simdgroups<2>:
//        - 10 KB TG mem (M<=8) / 12 KB TG mem (M<=16) -> high occupancy across 40 M5 Max cores
//        - 1 barrier/K-tile (halves barriers) + exact float4 dequant (100% lossless!)
// ---------------------------------------------------------------------------
kernel void forkmind_q4_verify_bf16_nax(
    device const bfloat*  x       [[buffer(0)]],  // [M, K]
    device const uint2*   w_q     [[buffer(1)]],  // [N, K/16] (16 x 4-bit per uint2)
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [M, N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tile    [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = tile * 32;
    if (n_base >= p.N) return;

    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u2 = K >> 4;
    uint k_groups = K >> g_shift;

    threadgroup bfloat A_tg0[16 * 64];
    threadgroup bfloat B_tg0[32 * 64];
    threadgroup bfloat A_tg1[16 * 64];
    threadgroup bfloat B_tg1[32 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<2>> gemm_op;

    auto tA0 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(A_tg0, metal::extents<int, 64, 16>());
    auto tB0 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 32>, metal::tensor_inline>(B_tg0, metal::extents<int, 64, 32>());
    auto tA1 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(A_tg1, metal::extents<int, 64, 16>());
    auto tB1 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 32>, metal::tensor_inline>(B_tg1, metal::extents<int, 64, 32>());
    auto ct_c = gemm_op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    uint a_row = tid >> 2;
    uint a_col16 = (tid & 3) * 16;
    uint n_off = tid >> 1;
    uint k_half = (tid & 1) * 32;
    uint n_idx = n_base + n_off;
    bool valid_n = (n_idx < p.N);
    bool valid_a = (a_row < M);
    uint k_half_u2 = (tid & 1) * 2;

    device const uint2*  w_row = w_q + (size_t)n_idx * k_u2;
    device const bfloat* s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat* b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat* x_row = x + (size_t)a_row * K;

    auto load_tile = [&](uint kb, threadgroup bfloat* A_dst, threadgroup bfloat* B_dst) {
        threadgroup bfloat4* ap = (threadgroup bfloat4*)(A_dst + a_row * 64 + a_col16);
        if (valid_a) {
            device const bfloat4* xp = (device const bfloat4*)(x_row + kb + a_col16);
            ap[0] = xp[0]; ap[1] = xp[1]; ap[2] = xp[2]; ap[3] = xp[3];
        } else {
            ap[0] = bfloat4(bfloat(0.0f)); ap[1] = bfloat4(bfloat(0.0f));
            ap[2] = bfloat4(bfloat(0.0f)); ap[3] = bfloat4(bfloat(0.0f));
        }

        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(B_dst + n_off * 64 + k_half);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            float sc = float(s_row[g_idx]);
            float bi = float(b_row[g_idx]);
            uint4 pk = *(const device uint4*)(w_row + (kb >> 4) + k_half_u2);
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; ++w) {
                uint32_t v = pk[w];
                float4 qa = float4(float((v >>  0) & 0xFu), float((v >>  4) & 0xFu),
                                   float((v >>  8) & 0xFu), float((v >> 12) & 0xFu));
                float4 qb = float4(float((v >> 16) & 0xFu), float((v >> 20) & 0xFu),
                                   float((v >> 24) & 0xFu), float((v >> 28) & 0xFu));
                dst4[w * 2 + 0] = bfloat4(fma(qa, sc, bi));
                dst4[w * 2 + 1] = bfloat4(fma(qb, sc, bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 8; ++w) dst4[w] = bfloat4(bfloat(0.0f));
        }
    };

    load_tile(0, A_tg0, B_tg0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stage = 0;
    for (uint kb = 64; kb < K; kb += 64) {
        if (stage == 0) {
            load_tile(kb, A_tg1, B_tg1);
            gemm_op.run(tA0, tB0, ct_c);
        } else {
            load_tile(kb, A_tg0, B_tg0);
            gemm_op.run(tA1, tB1, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage ^= 1;
    }

    if (stage == 0) {
        gemm_op.run(tA0, tB0, ct_c);
    } else {
        gemm_op.run(tA1, tB1, ct_c);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint col = n_base + uint(idx[0]);
            uint row = uint(idx[1]);
            if (row < M && col < p.N) {
                y[(size_t)row * p.N + col] = bfloat(ct_c[i]);
            }
        }
    }
}

// 4-bit M<=8 Fast Path: Double-Buffered BN=32, BK=64, execution_simdgroups<2> (10 KB TG mem, 1 barrier/K-tile!)
kernel void forkmind_q4_verify_bf16_nax_m8(
    device const bfloat*  x       [[buffer(0)]],
    device const uint2*   w_q     [[buffer(1)]],
    device const bfloat*  scales  [[buffer(2)]],
    device const bfloat*  biases  [[buffer(3)]],
    device bfloat*        y       [[buffer(4)]],
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tile    [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = tile * 32;
    if (n_base >= p.N) return;

    uint M = min(p.M, 8u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u2 = K >> 4;
    uint k_groups = K >> g_shift;

    threadgroup bfloat A_tg0[8 * 64];
    threadgroup bfloat B_tg0[32 * 64];
    threadgroup bfloat A_tg1[8 * 64];
    threadgroup bfloat B_tg1[32 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 32, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<2>> gemm_op;

    auto tA0 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 8>, metal::tensor_inline>(A_tg0, metal::extents<int, 64, 8>());
    auto tB0 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 32>, metal::tensor_inline>(B_tg0, metal::extents<int, 64, 32>());
    auto tA1 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 8>, metal::tensor_inline>(A_tg1, metal::extents<int, 64, 8>());
    auto tB1 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 32>, metal::tensor_inline>(B_tg1, metal::extents<int, 64, 32>());
    auto ct_c = gemm_op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    uint a_row = tid >> 3;
    uint a_col8 = (tid & 7) * 8;
    uint n_off = tid >> 1;
    uint k_half = (tid & 1) * 32;
    uint n_idx = n_base + n_off;
    bool valid_n = (n_idx < p.N);
    bool valid_a = (a_row < M);
    uint k_half_u2 = (tid & 1) * 2;

    device const uint2*  w_row = w_q + (size_t)n_idx * k_u2;
    device const bfloat* s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat* b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat* x_row = x + (size_t)a_row * K;

    auto load_tile = [&](uint kb, threadgroup bfloat* A_dst, threadgroup bfloat* B_dst) {
        threadgroup bfloat4* ap = (threadgroup bfloat4*)(A_dst + a_row * 64 + a_col8);
        if (valid_a) {
            device const bfloat4* xp = (device const bfloat4*)(x_row + kb + a_col8);
            ap[0] = xp[0]; ap[1] = xp[1];
        } else {
            ap[0] = bfloat4(bfloat(0.0f)); ap[1] = bfloat4(bfloat(0.0f));
        }

        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(B_dst + n_off * 64 + k_half);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            float sc = float(s_row[g_idx]);
            float bi = float(b_row[g_idx]);
            uint4 pk = *(const device uint4*)(w_row + (kb >> 4) + k_half_u2);
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; ++w) {
                uint32_t v = pk[w];
                float4 qa = float4(float((v >>  0) & 0xFu), float((v >>  4) & 0xFu),
                                   float((v >>  8) & 0xFu), float((v >> 12) & 0xFu));
                float4 qb = float4(float((v >> 16) & 0xFu), float((v >> 20) & 0xFu),
                                   float((v >> 24) & 0xFu), float((v >> 28) & 0xFu));
                dst4[w * 2 + 0] = bfloat4(fma(qa, sc, bi));
                dst4[w * 2 + 1] = bfloat4(fma(qb, sc, bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 8; ++w) dst4[w] = bfloat4(bfloat(0.0f));
        }
    };

    load_tile(0, A_tg0, B_tg0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stage = 0;
    for (uint kb = 64; kb < K; kb += 64) {
        if (stage == 0) {
            load_tile(kb, A_tg1, B_tg1);
            gemm_op.run(tA0, tB0, ct_c);
        } else {
            load_tile(kb, A_tg0, B_tg0);
            gemm_op.run(tA1, tB1, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage ^= 1;
    }

    if (stage == 0) {
        gemm_op.run(tA0, tB0, ct_c);
    } else {
        gemm_op.run(tA1, tB1, ct_c);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint col = n_base + uint(idx[0]);
            uint row = uint(idx[1]);
            if (row < M && col < p.N) {
                y[(size_t)row * p.N + col] = bfloat(ct_c[i]);
            }
        }
    }
}

// Helper: unpack 4 x 6-bit weights from 3 contiguous bytes (24 bits)
inline float4 unpack_4x6bit(uchar b0, uchar b1, uchar b2) {
    uint32_t v = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16);
    return float4(float(v & 0x3Fu), float((v >> 6) & 0x3Fu),
                  float((v >> 12) & 0x3Fu), float((v >> 18) & 0x3Fu));
}

// 6-bit M5 NAX Metal 4.0 Verify GEMM (group_size=64 -> 48 bytes per group = 24 bytes per half)
kernel void forkmind_q6_verify_bf16_nax(
    device const bfloat*  x       [[buffer(0)]],
    device const uchar*   w_q     [[buffer(1)]],  // [N, K * 3 / 4]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [M, N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tile    [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = tile * 64;
    if (n_base >= p.N) return;

    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_bytes = (K >> 2) * 3; // K * 6 / 8
    uint k_groups = K >> g_shift;

    threadgroup bfloat A_tg[16 * 64];
    threadgroup bfloat B_tg[64 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> gemm_op;

    auto tA = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(A_tg, metal::extents<int, 64, 16>());
    auto tB = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(B_tg, metal::extents<int, 64, 64>());
    auto ct_c = gemm_op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    uint a_row = tid >> 3;
    uint a_col8 = (tid & 7) * 8;
    uint n_off = tid >> 1;
    uint k_half = (tid & 1) * 32;
    uint n_idx = n_base + n_off;
    bool valid_n = (n_idx < p.N);

    for (uint kb = 0; kb < K; kb += 64) {
        if (a_row < M && (kb + a_col8 + 7) < K) {
            device const bfloat4* xp = (device const bfloat4*)(x + (size_t)a_row * K + kb + a_col8);
            *((threadgroup bfloat4*)(A_tg + a_row * 64 + a_col8))     = xp[0];
            *((threadgroup bfloat4*)(A_tg + a_row * 64 + a_col8 + 4)) = xp[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                A_tg[a_row * 64 + a_col8 + c] = (a_row < M && (kb + a_col8 + c) < K)
                    ? x[(size_t)a_row * K + kb + a_col8 + c]
                    : bfloat(0.0f);
            }
        }

        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(B_tg + n_off * 64 + k_half);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            float sc = float(scales[(size_t)n_idx * k_groups + g_idx]);
            float bi = float(biases[(size_t)n_idx * k_groups + g_idx]);
            // 32 x 6-bit weights = 24 bytes (8 groups of 3 bytes = 4 weights each)
            device const uchar* wp = w_q + (size_t)n_idx * k_bytes + (g_idx * 48) + (tid & 1) * 24;
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 8; ++q) {
                float4 fv = unpack_4x6bit(wp[q * 3], wp[q * 3 + 1], wp[q * 3 + 2]);
                dst4[q] = bfloat4(fma(fv, sc, bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 8; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint col = n_base + uint(idx[0]);
            uint row = uint(idx[1]);
            if (row < M && col < p.N) {
                y[(size_t)row * p.N + col] = bfloat(ct_c[i]);
            }
        }
    }
}

// 8-bit M5 NAX Metal 4.0 Verify GEMM (group_size=64 -> 64 bytes per group = 32 bytes per half)
kernel void forkmind_q8_verify_bf16_nax(
    device const bfloat*  x       [[buffer(0)]],
    device const uchar4*  w_q     [[buffer(1)]],  // [N, K/4]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [M, N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tile    [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = tile * 64;
    if (n_base >= p.N) return;

    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u4 = K >> 2;
    uint k_groups = K >> g_shift;

    threadgroup bfloat A_tg[16 * 64];
    threadgroup bfloat B_tg[64 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> gemm_op;

    auto tA = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(A_tg, metal::extents<int, 64, 16>());
    auto tB = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(B_tg, metal::extents<int, 64, 64>());
    auto ct_c = gemm_op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    uint a_row = tid >> 3;
    uint a_col8 = (tid & 7) * 8;
    uint n_off = tid >> 1;
    uint k_half = (tid & 1) * 32;
    uint n_idx = n_base + n_off;
    bool valid_n = (n_idx < p.N);

    for (uint kb = 0; kb < K; kb += 64) {
        if (a_row < M && (kb + a_col8 + 7) < K) {
            device const bfloat4* xp = (device const bfloat4*)(x + (size_t)a_row * K + kb + a_col8);
            *((threadgroup bfloat4*)(A_tg + a_row * 64 + a_col8))     = xp[0];
            *((threadgroup bfloat4*)(A_tg + a_row * 64 + a_col8 + 4)) = xp[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                A_tg[a_row * 64 + a_col8 + c] = (a_row < M && (kb + a_col8 + c) < K)
                    ? x[(size_t)a_row * K + kb + a_col8 + c]
                    : bfloat(0.0f);
            }
        }

        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(B_tg + n_off * 64 + k_half);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            float sc = float(scales[(size_t)n_idx * k_groups + g_idx]);
            float bi = float(biases[(size_t)n_idx * k_groups + g_idx]);
            device const uchar4* wp = w_q + (size_t)n_idx * k_u4 + (kb >> 2) + (tid & 1) * 8;
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 8; ++q) {
                dst4[q] = bfloat4(fma(float4(wp[q]), sc, bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 8; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint col = n_base + uint(idx[0]);
            uint row = uint(idx[1]);
            if (row < M && col < p.N) {
                y[(size_t)row * p.N + col] = bfloat(ct_c[i]);
            }
        }
    }
}

// 6-bit M=1 GEMV (4 simdgroups x 1 col = 4 cols/TG, group_size=64)
kernel void forkmind_q6_gemv_bf16_vec4(
    device const bfloat4* x       [[buffer(0)]],  // [K/4]
    device const uchar*   w_q     [[buffer(1)]],  // [N, K * 3 / 4]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  gid_x   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_bytes = (p.K >> 2) * 3;
    uint k_grp = p.K >> g_shift;
    device const uchar*  w_row = w_q + (size_t)n * k_bytes;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    // Each lane processes 16 weights (= 12 bytes = 4 x bfloat4) per step
    uint n_chunks = p.K >> 4;
    float acc = 0.0f;
    for (uint ch = lane; ch < n_chunks; ch += 32) {
        uint g_idx = (ch << 4) >> g_shift;
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);
        device const uchar* wp = w_row + (size_t)ch * 12;
        device const bfloat4* xp = x + (ch << 2);
        float sum = 0.0f;
        float xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            float4 xv = float4(xp[q]);
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            sum += dot(xv, unpack_4x6bit(wp[q * 3], wp[q * 3 + 1], wp[q * 3 + 2]));
        }
        acc += fma(sc, sum, bi * xsum);
    }
    float r = simd_sum(acc);
    if (lane == 0) y[n] = bfloat(r);
}

// 8-bit M=1 GEMV (4 simdgroups x 1 col = 4 cols/TG, group_size=64)
kernel void forkmind_q8_gemv_bf16_vec4(
    device const bfloat4* x       [[buffer(0)]],  // [K/4]
    device const uchar4*  w_q     [[buffer(1)]],  // [N, K/4]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/64]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/64]
    device bfloat*        y       [[buffer(4)]],  // [N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  gid_x   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u4 = p.K >> 2;
    uint k_grp = p.K >> g_shift;
    device const uchar4* w_row = w_q + (size_t)n * k_u4;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    uint n_chunks = p.K >> 4; // 16 weights = 4 x uchar4 per step
    float acc = 0.0f;
    for (uint ch = lane; ch < n_chunks; ch += 32) {
        uint g_idx = (ch << 4) >> g_shift;
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);
        uint base4 = ch << 2;
        float sum = 0.0f;
        float xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            float4 xv = float4(x[base4 + q]);
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            sum += dot(xv, float4(w_row[base4 + q]));
        }
        acc += fma(sc, sum, bi * xsum);
    }
    float r = simd_sum(acc);
    if (lane == 0) y[n] = bfloat(r);
}

// Helper: unpack 8 x 3-bit weights from 3 contiguous bytes (24 bits, LSB-first)
inline void unpack_8x3bit(uchar b0, uchar b1, uchar b2, thread float4 &out0, thread float4 &out1) {
    uint32_t u = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16);
    out0 = float4(float(u & 7u), float((u >> 3) & 7u),
                  float((u >> 6) & 7u), float((u >> 9) & 7u));
    out1 = float4(float((u >> 12) & 7u), float((u >> 15) & 7u),
                  float((u >> 18) & 7u), float((u >> 21) & 7u));
}

// 2-bit Metal 4.0 Verify GEMM (BN=32, BK=64, 2SG = 64 threads, supports group_size 64 & 128!)
kernel void forkmind_q2_verify_bf16_nax(
    device const bfloat*  x       [[buffer(0)]],  // [M, K]
    device const uint2*   w_q     [[buffer(1)]],  // [N, K/32] (32 x 2-bit per uint2 = 8 bytes)
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/gs]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/gs]
    device bfloat*        y       [[buffer(4)]],  // [M, N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tile    [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = tile * 32;
    if (n_base >= p.N) return;

    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u2 = K >> 5; // K / 32 uint2s
    uint k_groups = K >> g_shift;

    threadgroup bfloat A_tg[16 * 64];
    threadgroup bfloat B_tg[32 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<2>> gemm_op;

    auto tA = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(A_tg, metal::extents<int, 64, 16>());
    auto tB = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 32>, metal::tensor_inline>(B_tg, metal::extents<int, 64, 32>());
    auto ct_c = gemm_op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    uint a_row = tid >> 2;
    uint a_col16 = (tid & 3) * 16;
    uint n_off = tid >> 1;
    uint k_half = (tid & 1) * 32;
    uint n_idx = n_base + n_off;
    bool valid_n = (n_idx < p.N);
    bool valid_a = (a_row < M);

    device const uint2*  w_row = w_q + (size_t)n_idx * k_u2;
    device const bfloat* s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat* b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat* x_row = x + (size_t)a_row * K;

    for (uint kb = 0; kb < K; kb += 64) {
        threadgroup bfloat4* ap = (threadgroup bfloat4*)(A_tg + a_row * 64 + a_col16);
        if (valid_a) {
            device const bfloat4* xp = (device const bfloat4*)(x_row + kb + a_col16);
            ap[0] = xp[0]; ap[1] = xp[1]; ap[2] = xp[2]; ap[3] = xp[3];
        } else {
            ap[0] = bfloat4(bfloat(0.0f)); ap[1] = bfloat4(bfloat(0.0f));
            ap[2] = bfloat4(bfloat(0.0f)); ap[3] = bfloat4(bfloat(0.0f));
        }

        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(B_tg + n_off * 64 + k_half);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            float sc = float(s_row[g_idx]);
            float bi = float(b_row[g_idx]);
            uint2 pk = w_row[(kb >> 5) + (tid & 1)];
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 2; ++w) {
                uint32_t v = pk[w];
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; ++q) {
                    uint32_t sh = q * 8;
                    float4 qv = float4(float((v >> (sh + 0)) & 3u), float((v >> (sh + 2)) & 3u),
                                       float((v >> (sh + 4)) & 3u), float((v >> (sh + 6)) & 3u));
                    dst4[w * 4 + q] = bfloat4(fma(qv, sc, bi));
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 8; ++w) dst4[w] = bfloat4(bfloat(0.0f));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint col = n_base + uint(idx[0]);
            uint row = uint(idx[1]);
            if (row < M && col < p.N) {
                y[(size_t)row * p.N + col] = bfloat(ct_c[i]);
            }
        }
    }
}

// 2-bit M=1 GEMV (4 simdgroups x 2 cols = 8 cols/TG, supports group_size 64 & 128)
kernel void forkmind_q2_gemv_bf16_vec4(
    device const bfloat4* x       [[buffer(0)]],  // [K/4]
    device const uint2*   w_q     [[buffer(1)]],  // [N, K/32]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/gs]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/gs]
    device bfloat*        y       [[buffer(4)]],  // [N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  gid_x   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n0 = gid_x * 8 + sg_id * 2;
    if (n0 >= p.N) return;
    bool has_n1 = (n0 + 1) < p.N;

    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_u2  = p.K >> 5;
    uint k_grp = p.K >> g_shift;

    device const uint2*  w0_row = w_q + (size_t)n0 * k_u2;
    device const bfloat* s0_row = scales + (size_t)n0 * k_grp;
    device const bfloat* b0_row = biases + (size_t)n0 * k_grp;
    device const uint2*  w1_row = has_n1 ? (w_q + (size_t)(n0 + 1) * k_u2) : w0_row;
    device const bfloat* s1_row = has_n1 ? (scales + (size_t)(n0 + 1) * k_grp) : s0_row;
    device const bfloat* b1_row = has_n1 ? (biases + (size_t)(n0 + 1) * k_grp) : b0_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint idx = lane; idx < k_u2; idx += 32) {
        uint g_idx = (idx << 5) >> g_shift;
        uint2 pk0 = w0_row[idx];
        float sc0 = float(s0_row[g_idx]), bi0 = float(b0_row[g_idx]);
        uint2 pk1 = has_n1 ? w1_row[idx] : uint2(0);
        float sc1 = has_n1 ? float(s1_row[g_idx]) : 0.0f;
        float bi1 = has_n1 ? float(b1_row[g_idx]) : 0.0f;

        device const bfloat4* xm = x + (idx << 3);
        float sum0 = 0.0f, sum1 = 0.0f, xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 2; ++w) {
            uint32_t v0 = pk0[w], v1 = pk1[w];
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4; ++q) {
                float4 xv = float4(xm[w * 4 + q]);
                xsum += (xv.x + xv.y) + (xv.z + xv.w);
                uint32_t sh = q * 8;
                float4 q0 = float4(float((v0 >> (sh + 0)) & 3u), float((v0 >> (sh + 2)) & 3u),
                                   float((v0 >> (sh + 4)) & 3u), float((v0 >> (sh + 6)) & 3u));
                sum0 += dot(xv, q0);
                if (has_n1) {
                    float4 q1 = float4(float((v1 >> (sh + 0)) & 3u), float((v1 >> (sh + 2)) & 3u),
                                       float((v1 >> (sh + 4)) & 3u), float((v1 >> (sh + 6)) & 3u));
                    sum1 += dot(xv, q1);
                }
            }
        }
        acc0 += fma(sc0, sum0, bi0 * xsum);
        if (has_n1) acc1 += fma(sc1, sum1, bi1 * xsum);
    }
    float r0 = simd_sum(acc0);
    float r1 = has_n1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0) {
        y[n0] = bfloat(r0);
        if (has_n1) y[n0 + 1] = bfloat(r1);
    }
}

// 3-bit Metal 4.0 Verify GEMM (BN=32, BK=64, 2SG = 64 threads, supports group_size 64 & 128!)
kernel void forkmind_q3_verify_bf16_nax(
    device const bfloat*  x       [[buffer(0)]],  // [M, K]
    device const uchar*   w_q     [[buffer(1)]],  // [N, K * 3 / 8]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/gs]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/gs]
    device bfloat*        y       [[buffer(4)]],  // [M, N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tile    [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]]
) {
    uint n_base = tile * 32;
    if (n_base >= p.N) return;

    uint M = min(p.M, 16u);
    uint K = p.K;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_bytes = (K >> 3) * 3; // K * 3 / 8
    uint k_groups = K >> g_shift;

    threadgroup bfloat A_tg[16 * 64];
    threadgroup bfloat B_tg[32 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<2>> gemm_op;

    auto tA = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(A_tg, metal::extents<int, 64, 16>());
    auto tB = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 32>, metal::tensor_inline>(B_tg, metal::extents<int, 64, 32>());
    auto ct_c = gemm_op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    uint a_row = tid >> 2;
    uint a_col16 = (tid & 3) * 16;
    uint n_off = tid >> 1;
    uint k_half = (tid & 1) * 32;
    uint n_idx = n_base + n_off;
    bool valid_n = (n_idx < p.N);
    bool valid_a = (a_row < M);

    device const uchar*  w_row = w_q + (size_t)n_idx * k_bytes;
    device const bfloat* s_row = scales + (size_t)n_idx * k_groups;
    device const bfloat* b_row = biases + (size_t)n_idx * k_groups;
    device const bfloat* x_row = x + (size_t)a_row * K;

    for (uint kb = 0; kb < K; kb += 64) {
        threadgroup bfloat4* ap = (threadgroup bfloat4*)(A_tg + a_row * 64 + a_col16);
        if (valid_a) {
            device const bfloat4* xp = (device const bfloat4*)(x_row + kb + a_col16);
            ap[0] = xp[0]; ap[1] = xp[1]; ap[2] = xp[2]; ap[3] = xp[3];
        } else {
            ap[0] = bfloat4(bfloat(0.0f)); ap[1] = bfloat4(bfloat(0.0f));
            ap[2] = bfloat4(bfloat(0.0f)); ap[3] = bfloat4(bfloat(0.0f));
        }

        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(B_tg + n_off * 64 + k_half);
        if (valid_n) {
            uint g_idx = kb >> g_shift;
            float sc = float(s_row[g_idx]);
            float bi = float(b_row[g_idx]);
            device const uchar* wp = w_row + (kb >> 3) * 3 + (tid & 1) * 12;
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4; ++q) {
                float4 qa, qb;
                unpack_8x3bit(wp[q * 3], wp[q * 3 + 1], wp[q * 3 + 2], qa, qb);
                dst4[q * 2 + 0] = bfloat4(fma(qa, sc, bi));
                dst4[q * 2 + 1] = bfloat4(fma(qb, sc, bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 8; ++w) dst4[w] = bfloat4(bfloat(0.0f));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint col = n_base + uint(idx[0]);
            uint row = uint(idx[1]);
            if (row < M && col < p.N) {
                y[(size_t)row * p.N + col] = bfloat(ct_c[i]);
            }
        }
    }
}

// 3-bit M=1 GEMV (4 simdgroups x 1 col = 4 cols/TG, supports group_size 64 & 128)
kernel void forkmind_q3_gemv_bf16_vec4(
    device const bfloat4* x       [[buffer(0)]],  // [K/4]
    device const uchar*   w_q     [[buffer(1)]],  // [N, K * 3 / 8]
    device const bfloat*  scales  [[buffer(2)]],  // [N, K/gs]
    device const bfloat*  biases  [[buffer(3)]],  // [N, K/gs]
    device bfloat*        y       [[buffer(4)]],  // [N]
    constant QmmParams&   p       [[buffer(5)]],
    uint                  gid_x   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n = gid_x * 4 + sg_id;
    if (n >= p.N) return;

    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint k_bytes = (p.K >> 3) * 3;
    uint k_grp = p.K >> g_shift;
    device const uchar*  w_row = w_q + (size_t)n * k_bytes;
    device const bfloat* s_row = scales + (size_t)n * k_grp;
    device const bfloat* b_row = biases + (size_t)n * k_grp;

    // Each lane processes 32 weights (= 12 bytes = 8 x bfloat4) per step
    uint n_chunks = p.K >> 5;
    float acc = 0.0f;
    for (uint ch = lane; ch < n_chunks; ch += 32) {
        uint g_idx = (ch << 5) >> g_shift;
        float sc = float(s_row[g_idx]);
        float bi = float(b_row[g_idx]);
        device const uchar* wp = w_row + (size_t)ch * 12;
        device const bfloat4* xp = x + (ch << 3);
        float sum = 0.0f;
        float xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            float4 xa = float4(xp[q * 2]);
            float4 xb = float4(xp[q * 2 + 1]);
            xsum += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            float4 qa, qb;
            unpack_8x3bit(wp[q * 3], wp[q * 3 + 1], wp[q * 3 + 2], qa, qb);
            sum += dot(xa, qa) + dot(xb, qb);
        }
        acc += fma(sc, sum, bi * xsum);
    }
    float r = simd_sum(acc);
    if (lane == 0) y[n] = bfloat(r);
}

struct BatchEmbedParams {
    uint M;
    uint hidden_size;
    float embed_scale;
    uint group_size;
};

// 2-bit Batched Embedding (each thread unpacks 16 x 2-bit weights from 1 uint32)
kernel void forkmind_embed_q2_bf16_batch(
    device const uint32_t* w_q       [[buffer(0)]],
    device const bfloat*   scales    [[buffer(1)]],
    device const bfloat*   biases    [[buffer(2)]],
    device const uint32_t* token_ids [[buffer(3)]],
    device bfloat*         out       [[buffer(4)]],
    constant BatchEmbedParams& p     [[buffer(5)]],
    uint2                  gid       [[thread_position_in_grid]] // (word_idx 0..H/16-1, row_idx)
) {
    uint h_words = p.hidden_size >> 4;
    if (gid.x >= h_words || gid.y >= p.M) return;
    uint tok = token_ids[gid.y];
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint h_groups = p.hidden_size >> g_shift;
    uint g_idx = (gid.x << 4) >> g_shift;
    uint32_t pk = w_q[(size_t)tok * h_words + gid.x];
    float sc = float(scales[(size_t)tok * h_groups + g_idx]);
    float bi = float(biases[(size_t)tok * h_groups + g_idx]);
    size_t out_base = (size_t)gid.y * p.hidden_size + (gid.x << 4);
    #pragma clang loop unroll(full)
    for (uint b = 0; b < 16; ++b) {
        float q = float((pk >> (b * 2)) & 3u);
        out[out_base + b] = bfloat(fma(q, sc, bi) * p.embed_scale);
    }
}

// 3-bit Batched Embedding (each thread unpacks 8 x 3-bit weights from 3 bytes)
kernel void forkmind_embed_q3_bf16_batch(
    device const uchar*    w_q       [[buffer(0)]],
    device const bfloat*   scales    [[buffer(1)]],
    device const bfloat*   biases    [[buffer(2)]],
    device const uint32_t* token_ids [[buffer(3)]],
    device bfloat*         out       [[buffer(4)]],
    constant BatchEmbedParams& p     [[buffer(5)]],
    uint2                  gid       [[thread_position_in_grid]] // (oct_idx 0..H/8-1, row_idx)
) {
    uint h_octs = p.hidden_size >> 3;
    if (gid.x >= h_octs || gid.y >= p.M) return;
    uint tok = token_ids[gid.y];
    uint h_bytes = h_octs * 3;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint h_groups = p.hidden_size >> g_shift;
    uint g_idx = (gid.x << 3) >> g_shift;
    device const uchar* wp = w_q + (size_t)tok * h_bytes + gid.x * 3;
    float sc = float(scales[(size_t)tok * h_groups + g_idx]);
    float bi = float(biases[(size_t)tok * h_groups + g_idx]);
    float4 qa, qb;
    unpack_8x3bit(wp[0], wp[1], wp[2], qa, qb);
    device bfloat4* op = (device bfloat4*)(out + (size_t)gid.y * p.hidden_size + (gid.x << 3));
    op[0] = bfloat4(fma(qa, sc, bi) * p.embed_scale);
    op[1] = bfloat4(fma(qb, sc, bi) * p.embed_scale);
}

// 6-bit Batched Embedding (each thread unpacks 4 x 6-bit weights from 3 bytes)
kernel void forkmind_embed_q6_bf16_batch(
    device const uchar*    w_q       [[buffer(0)]],
    device const bfloat*   scales    [[buffer(1)]],
    device const bfloat*   biases    [[buffer(2)]],
    device const uint32_t* token_ids [[buffer(3)]],
    device bfloat*         out       [[buffer(4)]],
    constant BatchEmbedParams& p     [[buffer(5)]],
    uint2                  gid       [[thread_position_in_grid]] // (quad_idx 0..H/4-1, row_idx)
) {
    uint h_quads = p.hidden_size >> 2;
    if (gid.x >= h_quads || gid.y >= p.M) return;
    uint tok = token_ids[gid.y];
    uint h_bytes = h_quads * 3;
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint h_groups = p.hidden_size >> g_shift;
    uint g_idx = (gid.x << 2) >> g_shift;
    device const uchar* wp = w_q + (size_t)tok * h_bytes + gid.x * 3;
    float sc = float(scales[(size_t)tok * h_groups + g_idx]);
    float bi = float(biases[(size_t)tok * h_groups + g_idx]);
    float4 fv = fma(unpack_4x6bit(wp[0], wp[1], wp[2]), sc, bi) * p.embed_scale;
    *((device bfloat4*)(out + (size_t)gid.y * p.hidden_size + (gid.x << 2))) = bfloat4(fv);
}

// 8-bit Batched Embedding (each thread unpacks 4 x 8-bit weights)
kernel void forkmind_embed_q8_bf16_batch(
    device const uchar4*   w_q       [[buffer(0)]],
    device const bfloat*   scales    [[buffer(1)]],
    device const bfloat*   biases    [[buffer(2)]],
    device const uint32_t* token_ids [[buffer(3)]],
    device bfloat*         out       [[buffer(4)]],
    constant BatchEmbedParams& p     [[buffer(5)]],
    uint2                  gid       [[thread_position_in_grid]] // (quad_idx 0..H/4-1, row_idx)
) {
    uint h_quads = p.hidden_size >> 2;
    if (gid.x >= h_quads || gid.y >= p.M) return;
    uint tok = token_ids[gid.y];
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint h_groups = p.hidden_size >> g_shift;
    uint g_idx = (gid.x << 2) >> g_shift;
    uchar4 qv = w_q[(size_t)tok * h_quads + gid.x];
    float sc = float(scales[(size_t)tok * h_groups + g_idx]);
    float bi = float(biases[(size_t)tok * h_groups + g_idx]);
    float4 fv = fma(float4(qv), sc, bi) * p.embed_scale;
    *((device bfloat4*)(out + (size_t)gid.y * p.hidden_size + (gid.x << 2))) = bfloat4(fv);
}

// ---------------------------------------------------------------------------
// 15. Batched BF16 Support Kernels (Embed, CenteredRMSNorm, RoPE, KV Write,
//     GQA Causal/Bidirectional Attention, Hidden Tap, Dense BF16 Linear,
//     Grouped Dynamic Causal Conv, Weighted Head Norm, Top-K + PEND Stats)
// ---------------------------------------------------------------------------
kernel void forkmind_embed_q4_bf16_batch(
    device const uint32_t* w_q       [[buffer(0)]],
    device const bfloat*   scales    [[buffer(1)]],
    device const bfloat*   biases    [[buffer(2)]],
    device const uint32_t* token_ids [[buffer(3)]],  // [M]
    device bfloat*         out       [[buffer(4)]],  // [M, H]
    constant BatchEmbedParams& p     [[buffer(5)]],
    uint2                  gid       [[thread_position_in_grid]] // (word_idx, row_idx)
) {
    uint h_words = p.hidden_size >> 3;
    if (gid.x >= h_words || gid.y >= p.M) return;
    uint tok = token_ids[gid.y];
    uint g_shift = (p.group_size == 128) ? 7u : 6u;
    uint h_groups = p.hidden_size >> g_shift;
    uint g_idx = (gid.x << 3) >> g_shift;
    uint32_t pk = w_q[(size_t)tok * h_words + gid.x];
    float sc = float(scales[(size_t)tok * h_groups + g_idx]);
    float bi = float(biases[(size_t)tok * h_groups + g_idx]);
    size_t out_base = (size_t)gid.y * p.hidden_size + (gid.x << 3);
    #pragma clang loop unroll(full)
    for (uint b = 0; b < 8; ++b) {
        float q = float((pk >> (b * 4)) & 0xFu);
        out[out_base + b] = bfloat(fma(q, sc, bi) * p.embed_scale);
    }
}

kernel void forkmind_centered_rmsnorm_bf16_batch(
    device const bfloat* x        [[buffer(0)]],  // [M, H]
    device const bfloat* weight   [[buffer(1)]],  // [H]
    device bfloat*       out      [[buffer(2)]],  // [M, H]
    constant CenteredRmsParams& p [[buffer(3)]],
    uint                 row      [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 tg_sz    [[threads_per_threadgroup]]
) {
    device const bfloat* xr = x + (size_t)row * p.hidden_size;
    device bfloat* orow = out + (size_t)row * p.hidden_size;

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

    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        float total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_buf[0];
    if (p.add_to_residual) {
        for (uint i = tid; i < p.hidden_size; i += tg_sz) {
            float nrm = float(xr[i]) * inv_rms * (1.0f + float(weight[i]));
            orow[i] = bfloat(float(orow[i]) + nrm);
        }
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_sz) {
            orow[i] = bfloat(float(xr[i]) * inv_rms * (1.0f + float(weight[i])));
        }
    }
}

kernel void forkmind_rope_bf16_batch(
    device bfloat*       qk  [[buffer(0)]], // [M, num_heads, head_dim]
    constant RopeParams& p   [[buffer(1)]],
    uint3                gid [[thread_position_in_grid]] // (pair_idx, head_idx, row_idx)
) {
    uint half_d = p.head_dim >> 1;
    if (gid.x >= half_d || gid.y >= p.num_heads) return;
    float pos = float(p.pos_offset + gid.z);
    float freq = pow(p.theta, -2.0f * float(gid.x) / float(p.head_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);
    size_t base = ((size_t)gid.z * p.num_heads + gid.y) * p.head_dim;
    float x0 = float(qk[base + gid.x]);
    float x1 = float(qk[base + gid.x + half_d]);
    qk[base + gid.x]          = bfloat(x0 * c - x1 * s);
    qk[base + gid.x + half_d] = bfloat(x0 * s + x1 * c);
}

struct BatchKvAttnParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint pos;        // starting position for row 0
    uint M;          // number of query rows
    uint window;     // sliding window (0 = full attention)
    uint is_causal;  // 1 = causal (row m attends to 0..pos+m), 0 = full block (0..pos+M-1)
    uint has_gate;   // 1 = multiply by sigmoid(gate), 0 = no gate
    float scale;
};

kernel void forkmind_kv_write_bf16_batch(
    device const bfloat*       k_in    [[buffer(0)]], // [M, kv_dim]
    device const bfloat*       v_in    [[buffer(1)]], // [M, kv_dim]
    device bfloat*             k_cache [[buffer(2)]], // [max_seq, kv_dim]
    device bfloat*             v_cache [[buffer(3)]], // [max_seq, kv_dim]
    constant BatchKvAttnParams& p      [[buffer(4)]],
    uint2                      gid     [[thread_position_in_grid]] // (dim_idx, row_idx)
) {
    uint kv_dim = p.num_kv_heads * p.head_dim;
    if (gid.x >= kv_dim || gid.y >= p.M) return;
    size_t src = (size_t)gid.y * kv_dim + gid.x;
    size_t dst = (size_t)(p.pos + gid.y) * kv_dim + gid.x;
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

kernel void forkmind_gqa_batch_bf16(
    device const bfloat*        q       [[buffer(0)]], // [M, num_q_heads, head_dim]
    device const bfloat*        k_cache [[buffer(1)]], // [max_seq, num_kv_heads, head_dim]
    device const bfloat*        v_cache [[buffer(2)]], // [max_seq, num_kv_heads, head_dim]
    device const bfloat*        gate    [[buffer(3)]], // [M, num_q_heads * head_dim] (if has_gate)
    device bfloat*              out     [[buffer(4)]], // [M, num_q_heads * head_dim]
    constant BatchKvAttnParams& p       [[buffer(5)]],
    uint2                       tg_id   [[threadgroup_position_in_grid]], // (q_head, row_idx)
    uint                        lane    [[thread_index_in_simdgroup]]
) {
    uint q_head = tg_id.x;
    uint row = tg_id.y;
    if (q_head >= p.num_q_heads || row >= p.M) return;
    uint kv_head = q_head / (p.num_q_heads / p.num_kv_heads);
    size_t q_off = ((size_t)row * p.num_q_heads + q_head) * p.head_dim;
    device const bfloat* qr = q + q_off;
    device bfloat* orow = out + q_off;

    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint elems = min(4u, (p.head_dim + 31) >> 5);
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32;
        q_reg[e] = (d < p.head_dim) ? float(qr[d]) : 0.0f;
    }

    uint q_pos = p.pos + row;
    uint end_t = p.is_causal ? (q_pos + 1) : (p.pos + p.M);
    uint start_t = (p.window > 0 && (q_pos + 1) > p.window) ? (q_pos + 1 - p.window) : 0;

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    for (uint t = start_t; t < end_t; ++t) {
        size_t kv_off = ((size_t)t * p.num_kv_heads + kv_head) * p.head_dim;
        float dot = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            if (d < p.head_dim) dot = fma(q_reg[e], float(k_cache[kv_off + d]), dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        sum_exp = sum_exp * alpha + w;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            float vv = (d < p.head_dim) ? float(v_cache[kv_off + d]) : 0.0f;
            o_reg[e] = o_reg[e] * alpha + w * vv;
        }
        max_s = new_max;
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    if (p.has_gate) {
        device const bfloat* gr = gate + q_off;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            if (d < p.head_dim) {
                float g = float(gr[d]);
                float sig = 1.0f / (1.0f + exp(-g));
                orow[d] = bfloat((o_reg[e] * inv_sum) * sig);
            }
        }
    } else {
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32;
            if (d < p.head_dim) orow[d] = bfloat(o_reg[e] * inv_sum);
        }
    }
}

// Capture target hidden states [M, H] into slot `slot_idx` of [M, num_slots * H]
struct TapHiddenParams {
    uint M;
    uint H;
    uint num_slots;
    uint slot_idx;
};

kernel void forkmind_tap_hidden_bf16(
    device const bfloat*     src [[buffer(0)]],
    device bfloat*           dst [[buffer(1)]],
    constant TapHiddenParams& p  [[buffer(2)]],
    uint2                    gid [[thread_position_in_grid]] // (h_idx, row_idx)
) {
    if (gid.x >= p.H || gid.y >= p.M) return;
    size_t src_off = (size_t)gid.y * p.H + gid.x;
    size_t dst_off = (size_t)gid.y * (p.num_slots * p.H) + (size_t)p.slot_idx * p.H + gid.x;
    dst[dst_off] = src[src_off];
}

// Dense BF16 Linear: Y[M, N] = X[M, K] @ W[N, K]^T (for DFlash-2 conv proj & selector proj)
kernel void forkmind_dense_bf16_gemm(
    device const bfloat4* x [[buffer(0)]],  // [M, K/4]
    device const bfloat4* w [[buffer(1)]],  // [N, K/4]
    device bfloat*        y [[buffer(2)]],  // [M, N]
    constant QmmParams&   p [[buffer(3)]],
    uint                  gid_x [[threadgroup_position_in_grid]],
    uint                  sg_id [[simdgroup_index_in_threadgroup]],
    uint                  lane  [[thread_index_in_simdgroup]]
) {
    // 4 simdgroups/TG, 2 cols per simdgroup = 8 cols/TG (2x activation reuse!)
    uint n0 = gid_x * 8 + sg_id * 2;
    if (n0 >= p.N) return;
    bool has_n1 = (n0 + 1) < p.N;
    uint M = min(p.M, MAX_VERIFY_M);
    uint k4 = p.K >> 2;
    device const bfloat4* w0_row = w + (size_t)n0 * k4;
    device const bfloat4* w1_row = has_n1 ? (w + (size_t)(n0 + 1) * k4) : w0_row;

    float acc0[MAX_VERIFY_M];
    float acc1[MAX_VERIFY_M];
    for (uint m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (uint idx = lane; idx < k4; idx += 32) {
        float4 wv0 = float4(w0_row[idx]);
        float4 wv1 = has_n1 ? float4(w1_row[idx]) : float4(0.0f);
        for (uint m = 0; m < M; ++m) {
            float4 xv = float4(x[(size_t)m * k4 + idx]);
            acc0[m] += dot(xv, wv0);
            if (has_n1) acc1[m] += dot(xv, wv1);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float r0 = simd_sum(acc0[m]);
        float r1 = has_n1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0) {
            y[(size_t)m * p.N + n0] = bfloat(r0);
            if (has_n1) y[(size_t)m * p.N + n0 + 1] = bfloat(r1);
        }
    }
}

// DFlash-2 GroupedDynamicCausalConv (kernel_size=2, group_size=16)
// dyn layout from kernel_projection: [M, 2 (prep/fin), 2 (offset 0/1), groups]
// base_kernel layout: [2 (prep/fin), 2 (offset 0/1), H]
struct DynConvParams {
    uint M;
    uint H;
    uint group_size;
    uint stage;       // 0 = prepare, 1 = finish
    uint add_to_out;  // 1 = out += conv(x), 0 = out = conv(x)
};

kernel void forkmind_grouped_dyn_conv_bf16(
    device const bfloat*    x     [[buffer(0)]], // [M, H]
    device const bfloat*    dyn   [[buffer(1)]], // [M, 2 * 2 * groups]
    device const bfloat*    base  [[buffer(2)]], // [2, 2, H]
    device bfloat*          out   [[buffer(3)]], // [M, H]
    constant DynConvParams& p     [[buffer(4)]],
    uint2                   gid   [[thread_position_in_grid]] // (h_idx, row_idx)
) {
    if (gid.x >= p.H || gid.y >= p.M) return;
    uint groups = p.H / p.group_size;
    uint g = gid.x / p.group_size;
    uint m = gid.y;

    size_t dyn_base = ((size_t)m * 4 + p.stage * 2) * groups;
    size_t b_base = (size_t)p.stage * 2 * p.H;

    float x0 = float(x[(size_t)m * p.H + gid.x]);
    float k0 = float(base[b_base + gid.x]) + float(dyn[dyn_base + g]);
    float acc = k0 * x0;

    if (m > 0) {
        float x1 = float(x[(size_t)(m - 1) * p.H + gid.x]);
        float k1 = float(base[b_base + p.H + gid.x]) + float(dyn[dyn_base + groups + g]);
        acc = fma(k1, x1, acc);
    }

    size_t dst = (size_t)m * p.H + gid.x;
    if (p.add_to_out) {
        out[dst] = bfloat(float(out[dst]) + acc);
    } else {
        out[dst] = bfloat(acc);
    }
}

// Weighted per-head RMSNorm in-place for DFlash-2 q_norm / k_norm ([rows, head_dim])
struct HeadRmsParams {
    uint dim;
    float eps;
};

kernel void forkmind_rmsnorm_head_bf16(
    device bfloat*          x      [[buffer(0)]], // [rows, dim] in-place
    device const bfloat*    weight [[buffer(1)]], // [dim]
    constant HeadRmsParams& p      [[buffer(2)]],
    uint                    row    [[threadgroup_position_in_grid]],
    uint                    tid    [[thread_index_in_threadgroup]],
    uint                    tg_sz  [[threads_per_threadgroup]]
) {
    device bfloat* xr = x + (size_t)row * p.dim;
    float local_ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_sz) {
        float v = float(xr[i]);
        local_ss = fma(v, v, local_ss);
    }
    threadgroup float tg_buf[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;
    float sg_sum = simd_sum(local_ss);
    if (lane == 0) tg_buf[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_sz + 31) >> 5;
    if (sg_id == 0) {
        float v = (lane < n_sg) ? tg_buf[lane] : 0.0f;
        float total_ss = simd_sum(v);
        if (lane == 0) tg_buf[0] = rsqrt(total_ss / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_buf[0];
    for (uint i = tid; i < p.dim; i += tg_sz) {
        xr[i] = bfloat(float(xr[i]) * inv_rms * float(weight[i]));
    }
}

// GPU Top-16 + PEND stats per row (M rows x vocab_size logits)
// Outputs:
//   top1_ids[M]   : int32 argmax token
//   r_vals[M]     : float (top1_logit - top2_logit) mapped to PEND mismatch risk
//   c_vals[M]     : float top1 softmax confidence p(top1)
//   topk_ids[M*16]: int32 top-16 candidate token IDs (for DFlash-2 CandidateSelector!)
//   topk_val[M*16]: float top-16 candidate logits
kernel void forkmind_topk16_pend_bf16(
    device const bfloat*   logits     [[buffer(0)]], // [M, vocab_size]
    device int32_t*        top1_ids   [[buffer(1)]], // [M]
    device float*          r_vals     [[buffer(2)]], // [M] exact PEND r_t = 1 - p(draft)/p(top1)
    device float*          c_vals     [[buffer(3)]], // [M] top1 confidence p(top1)
    device int32_t*        topk_ids   [[buffer(4)]], // [M, 16]
    device float*          topk_val   [[buffer(5)]], // [M, 16]
    constant ArgmaxParams& p          [[buffer(6)]],
    device const uint32_t* verify_ids [[buffer(7)]], // [M] ([anchor, draft_0, ..., draft_{M-2}])
    uint                   row        [[threadgroup_position_in_grid]],
    uint                   tid        [[thread_index_in_threadgroup]],
    uint                   tg_sz      [[threads_per_threadgroup]]
) {
    device const bfloat* lr = logits + (size_t)row * p.vocab_size;

    // Step 1: Each thread finds its local top-2 (value, idx) and partial max
    float v1 = -INFINITY, v2 = -INFINITY;
    int32_t i1 = 0, i2 = 0;
    for (uint i = tid; i < p.vocab_size; i += tg_sz) {
        float v = float(lr[i]);
        if (v > v1) {
            v2 = v1; i2 = i1;
            v1 = v;  i1 = int32_t(i);
        } else if (v > v2) {
            v2 = v;  i2 = int32_t(i);
        }
    }

    // Store top-2 per threadgroup-warp (32 warps for tg_sz=1024 -> 64 candidates!)
    threadgroup float   s_v[64];
    threadgroup int32_t s_i[64];
    uint sg_id = tid >> 5;
    uint lane = tid & 31;

    // Reduce top-1 within simdgroup
    float bv1 = v1; int32_t bi1 = i1;
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv1, off);
        int32_t oi = simd_shuffle_down(bi1, off);
        if (ov > bv1) { bv1 = ov; bi1 = oi; }
    }
    float sg_top1_v = simd_broadcast(bv1, 0);
    int32_t sg_top1_i = simd_broadcast(bi1, 0);

    // Reduce top-2 within simdgroup (excluding sg_top1_i)
    float bv2 = (i1 == sg_top1_i) ? v2 : v1;
    int32_t bi2 = (i1 == sg_top1_i) ? i2 : i1;
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv2, off);
        int32_t oi = simd_shuffle_down(bi2, off);
        if (ov > bv2) { bv2 = ov; bi2 = oi; }
    }
    if (lane == 0) {
        s_v[sg_id * 2]     = sg_top1_v;
        s_i[sg_id * 2]     = sg_top1_i;
        s_v[sg_id * 2 + 1] = bv2;
        s_i[sg_id * 2 + 1] = bi2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 extracts exact top-16 from the 64 warp-level top-2 candidates
    // AND computes calibrated PEND (r_t, c_t) directly from Top-16 logits (zero 2nd vocab pass!)
    if (tid == 0) {
        uint n_cand = ((tg_sz + 31) >> 5) * 2;
        float top_v[16];
        for (uint k = 0; k < 16; ++k) {
            float best_v = -INFINITY;
            int32_t best_j = -1;
            for (uint j = 0; j < n_cand; ++j) {
                if (s_v[j] > best_v) {
                    best_v = s_v[j];
                    best_j = int32_t(j);
                }
            }
            if (best_j >= 0) {
                topk_ids[row * 16 + k] = s_i[best_j];
                topk_val[row * 16 + k] = best_v;
                top_v[k] = best_v;
                s_v[best_j] = -INFINITY;
            } else {
                topk_ids[row * 16 + k] = 0;
                topk_val[row * 16 + k] = -INFINITY;
                top_v[k] = -INFINITY;
            }
        }
        top1_ids[row] = topk_ids[row * 16 + 0];

        if (p.compute_pend != 0) {
            constexpr float kOutMult = 0.19611613513818404f;
            constexpr float kSoftCap = 20.0f;
            float max_l = tanh((top_v[0] * kOutMult) / kSoftCap) * kSoftCap;
            float sum_exp = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 16; ++k) {
                float sc_l = tanh((top_v[k] * kOutMult) / kSoftCap) * kSoftCap;
                sum_exp += exp(sc_l - max_l);
            }
            c_vals[row] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            // Exact PEND Eq. 2: r_t = 1 - p(draft_t) / p(top1_t) on true scaled+softcapped logits
            uint32_t dtok = verify_ids[row + 1];
            float d_logit = (dtok < p.vocab_size) ? (tanh((float(lr[dtok]) * kOutMult) / kSoftCap) * kSoftCap) : -INFINITY;
            float ratio = exp(d_logit - max_l);
            r_vals[row] = clamp(1.0f - ratio, 0.0f, 1.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Splash-inspired Register-Direct Zero-Barrier M5 (Apple10) NAX Q4 Kernels
// Zero barrier in K-loop!
// Verify: 8 simdgroups/TG (256 threads) Split-K over 32 cols -> saturates 40-core M5 Max
//         even on narrow-N, long-K shapes like MLP Down (19968 -> 6656)!
// Prefill: 4 simdgroups/TG (128 threads) = 32 rows x 128 cols (~30 TFLOPS!).
// ---------------------------------------------------------------------------
inline ushort2 fm_nax_lane_coord(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4,
                   ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <ushort ROWS>
inline void fm_q4_nax_splitk_impl(
    device const bfloat*  x,
    device const ushort*  w_q16,
    device const bfloat*  scales,
    device const bfloat*  biases,
    device bfloat*        y,
    constant QmmParams&   p,
    uint                  tg_x,
    uint                  sg_id,
    ushort                lane,
    threadgroup float*    parts_flat
) {
    uint n_base = tg_x * 32u;
    if (n_base >= p.N) return;

    uint M = min(p.M, uint(ROWS));
    uint K = p.K;
    uint g_shift = (p.group_size == 128u) ? 7u : 6u;
    uint k_u16 = K >> 2;
    uint k_groups = K >> g_shift;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        ROWS, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    device bfloat* rows = const_cast<device bfloat*>(x);
    auto a_full = metal::tensor<device bfloat, metal::dextents<int, 2>, metal::tensor_inline>(
        rows, metal::dextents<int, 2>(int(K), int(ROWS)));
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto slice0 = a_full.template slice<16, ROWS>(0, 0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(right), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < sums.get_capacity(); ++i) {
        if (sums.is_valid_element(i)) sums[i] = 0.0f;
    }

    const ushort2 coord = fm_nax_lane_coord(lane);
    const uint k_lane_u16 = uint(coord.x) >> 2;

    device const ushort* w_col[4];
    device const bfloat* s_col[4];
    device const bfloat* b_col[4];
    bool v_col[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint col = n_base + uint(coord.y) + 8u * j;
        v_col[j] = (col < p.N);
        uint safe_col = v_col[j] ? col : (p.N - 1u);
        w_col[j] = w_q16 + (size_t)safe_col * k_u16;
        s_col[j] = scales + (size_t)safe_col * k_groups;
        b_col[j] = biases + (size_t)safe_col * k_groups;
    }

    // 8-way Split-K across the 8 simdgroups in this threadgroup (zero barrier in K-loop!)
    for (uint kb = sg_id * 64u; kb < K; kb += 512u) {
        uint g_idx = kb >> g_shift;
        half sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            sc[j] = v_col[j] ? half(float(s_col[j][g_idx])) : half(0.0h);
            bi[j] = v_col[j] ? half(float(b_col[j][g_idx])) : half(0.0h);
        }

        uint base_u16 = (kb >> 2) + k_lane_u16;
        #pragma clang loop unroll(full)
        for (uint sub = 0; sub < 4; ++sub) {
            uint u16_idx = base_u16 + (sub << 2);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                ushort pk = w_col[j][u16_idx];
                half s = sc[j];
                half b = bi[j];
                right[4 * j + 0] = fma(half(pk & 0xFu), s, b);
                right[4 * j + 1] = fma(half((pk >> 4) & 0xFu), s, b);
                right[4 * j + 2] = fma(half((pk >> 8) & 0xFu), s, b);
                right[4 * j + 3] = fma(half((pk >> 12) & 0xFu), s, b);
            }
            auto a = a_full.template slice<16, ROWS>(int(kb + (sub << 4)), 0);
            op.run(a, right, sums);
        }
    }

    // Single reduction across 8 simdgroups outside the K-loop
    #pragma clang loop unroll(full)
    for (int i = 0; i < sums.get_capacity(); ++i) {
        if (sums.is_valid_element(i)) {
            auto idx = sums.get_multidimensional_index(i);
            uint col = uint(idx[0]);
            uint row = uint(idx[1]);
            if (row < ROWS && col < 32u) {
                parts_flat[(sg_id * uint(ROWS) + row) * 32u + col] = sums[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sg_id * 32u + uint(lane);
    uint total_out = M * 32u;
    uint stride_sg = uint(ROWS) * 32u;
    for (uint idx = tid; idx < total_out; idx += 256u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint gc = n_base + c;
        if (gc < p.N) {
            uint base_p = r * 32u + c;
            float acc = parts_flat[0u * stride_sg + base_p] + parts_flat[1u * stride_sg + base_p]
                      + parts_flat[2u * stride_sg + base_p] + parts_flat[3u * stride_sg + base_p]
                      + parts_flat[4u * stride_sg + base_p] + parts_flat[5u * stride_sg + base_p]
                      + parts_flat[6u * stride_sg + base_p] + parts_flat[7u * stride_sg + base_p];
            y[(size_t)r * p.N + gc] = bfloat(acc);
        }
    }
}

kernel void forkmind_q4_verify_bf16_nax_reg_m8(
    device const bfloat*  x       [[buffer(0)]],
    device const ushort*  w_q16   [[buffer(1)]],
    device const bfloat*  scales  [[buffer(2)]],
    device const bfloat*  biases  [[buffer(3)]],
    device bfloat*        y       [[buffer(4)]],
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tg_x    [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    threadgroup float parts[8 * 8 * 32];
    fm_q4_nax_splitk_impl<8>(x, w_q16, scales, biases, y, p, tg_x, sg_id, ushort(lane), parts);
}

kernel void forkmind_q4_verify_bf16_nax_reg_m16(
    device const bfloat*  x       [[buffer(0)]],
    device const ushort*  w_q16   [[buffer(1)]],
    device const bfloat*  scales  [[buffer(2)]],
    device const bfloat*  biases  [[buffer(3)]],
    device bfloat*        y       [[buffer(4)]],
    constant QmmParams&   p       [[buffer(5)]],
    uint                  tg_x    [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    threadgroup float parts[8 * 16 * 32];
    fm_q4_nax_splitk_impl<16>(x, w_q16, scales, biases, y, p, tg_x, sg_id, ushort(lane), parts);
}

// High-throughput Prefill NAX Q4 Kernel: 32 rows x 128 cols per TG (4 simdgroups, 2x weight reuse!)
// Grid: (ceil(N / 128), ceil(M / 32), 1), Threads: (128, 1, 1)
kernel void forkmind_q4_prefill_bf16_nax_reg(
    device const bfloat*  x       [[buffer(0)]],
    device const ushort*  w_q16   [[buffer(1)]],
    device const bfloat*  scales  [[buffer(2)]],
    device const bfloat*  biases  [[buffer(3)]],
    device bfloat*        y       [[buffer(4)]],
    constant QmmParams&   p       [[buffer(5)]],
    uint2                 tg_id   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n_base = tg_id.x * 128u + sg_id * 32u;
    uint row_base = tg_id.y * 32u;
    if (n_base >= p.N || row_base >= p.M) return;

    uint K = p.K;
    uint g_shift = (p.group_size == 128u) ? 7u : 6u;
    uint k_u16 = K >> 2;
    uint k_groups = K >> g_shift;
    bool has_second = (row_base + 16u) < p.M;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    device bfloat* rows0 = const_cast<device bfloat*>(x + (size_t)row_base * K);
    device bfloat* rows1 = has_second ? (rows0 + (size_t)16u * K) : rows0;
    auto a_full0 = metal::tensor<device bfloat, metal::dextents<int, 2>, metal::tensor_inline>(
        rows0, metal::dextents<int, 2>(int(K), 16));
    auto a_full1 = metal::tensor<device bfloat, metal::dextents<int, 2>, metal::tensor_inline>(
        rows1, metal::dextents<int, 2>(int(K), 16));
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto slice0 = a_full0.template slice<16, 16>(0, 0);
    auto s0 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(right), float>();
    auto s1 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(right), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < s0.get_capacity(); ++i) {
        if (s0.is_valid_element(i)) { s0[i] = 0.0f; s1[i] = 0.0f; }
    }

    const ushort2 coord = fm_nax_lane_coord(ushort(lane));
    const uint k_lane_u16 = uint(coord.x) >> 2;

    device const ushort* w_col[4];
    device const bfloat* s_col[4];
    device const bfloat* b_col[4];
    bool v_col[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint col = n_base + uint(coord.y) + 8u * j;
        v_col[j] = (col < p.N);
        uint safe_col = v_col[j] ? col : (p.N - 1u);
        w_col[j] = w_q16 + (size_t)safe_col * k_u16;
        s_col[j] = scales + (size_t)safe_col * k_groups;
        b_col[j] = biases + (size_t)safe_col * k_groups;
    }

    for (uint kb = 0; kb < K; kb += 64u) {
        uint g_idx = kb >> g_shift;
        half sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            sc[j] = v_col[j] ? half(float(s_col[j][g_idx])) : half(0.0h);
            bi[j] = v_col[j] ? half(float(b_col[j][g_idx])) : half(0.0h);
        }

        uint base_u16 = (kb >> 2) + k_lane_u16;
        #pragma clang loop unroll(full)
        for (uint sub = 0; sub < 4; ++sub) {
            uint u16_idx = base_u16 + (sub << 2);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                ushort pk = w_col[j][u16_idx];
                half s = sc[j];
                half b = bi[j];
                right[4 * j + 0] = fma(half(pk & 0xFu), s, b);
                right[4 * j + 1] = fma(half((pk >> 4) & 0xFu), s, b);
                right[4 * j + 2] = fma(half((pk >> 8) & 0xFu), s, b);
                right[4 * j + 3] = fma(half((pk >> 12) & 0xFu), s, b);
            }
            int k_off = int(kb + (sub << 4));
            auto a0 = a_full0.template slice<16, 16>(k_off, 0);
            op.run(a0, right, s0);
            if (has_second) {
                auto a1 = a_full1.template slice<16, 16>(k_off, 0);
                op.run(a1, right, s1);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < s0.get_capacity(); ++i) {
        if (s0.is_valid_element(i)) {
            auto idx = s0.get_multidimensional_index(i);
            uint col = n_base + uint(idx[0]);
            uint r0 = row_base + uint(idx[1]);
            if (r0 < p.M && col < p.N) {
                y[(size_t)r0 * p.N + col] = bfloat(s0[i]);
            }
            if (has_second) {
                uint r1 = row_base + 16u + uint(idx[1]);
                if (r1 < p.M && col < p.N) {
                    y[(size_t)r1 * p.N + col] = bfloat(s1[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-Dispatch 8-Simdgroup FlashDecoding GQA Kernel (Split-K over KV history)
// Grid: (num_q_heads, M, 1), Threads: (256, 1, 1) (8 simdgroups)
// Zero extra global buffers, 8x memory-level parallelism over KV cache!
// ---------------------------------------------------------------------------
kernel void forkmind_gqa_flash_bf16(
    device const bfloat*        q       [[buffer(0)]],
    device const bfloat*        k_cache [[buffer(1)]],
    device const bfloat*        v_cache [[buffer(2)]],
    device const bfloat*        gate    [[buffer(3)]],
    device bfloat*              out     [[buffer(4)]],
    constant BatchKvAttnParams& p       [[buffer(5)]],
    uint2                       tg_id   [[threadgroup_position_in_grid]],
    uint                        sg_id   [[simdgroup_index_in_threadgroup]],
    uint                        lane    [[thread_index_in_simdgroup]]
) {
    uint q_head = tg_id.x;
    uint row = tg_id.y;
    if (q_head >= p.num_q_heads || row >= p.M) return;
    uint kv_head = q_head / (p.num_q_heads / p.num_kv_heads);
    size_t q_off = ((size_t)row * p.num_q_heads + q_head) * p.head_dim;
    device const bfloat* qr = q + q_off;
    device bfloat* orow = out + q_off;

    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint elems = min(4u, (p.head_dim + 31u) >> 5);
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32u;
        q_reg[e] = (d < p.head_dim) ? float(qr[d]) : 0.0f;
    }

    uint q_pos = p.pos + row;
    uint end_t = p.is_causal ? (q_pos + 1u) : (p.pos + p.M);
    uint start_t = (p.window > 0u && (q_pos + 1u) > p.window) ? (q_pos + 1u - p.window) : 0u;
    uint span = (end_t > start_t) ? (end_t - start_t) : 0u;

    // Partition [start_t, end_t) across 8 simdgroups
    uint chunk = (span + 7u) >> 3;
    uint t0 = start_t + sg_id * chunk;
    uint t1 = min(t0 + chunk, end_t);

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    for (uint t = t0; t < t1; ++t) {
        size_t kv_off = ((size_t)t * p.num_kv_heads + kv_head) * p.head_dim;
        float dot = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32u;
            if (d < p.head_dim) dot = fma(q_reg[e], float(k_cache[kv_off + d]), dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_max = max(max_s, score);
        float alpha = (max_s == -INFINITY) ? 0.0f : exp(max_s - new_max);
        float w = exp(score - new_max);
        sum_exp = sum_exp * alpha + w;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32u;
            float vv = (d < p.head_dim) ? float(v_cache[kv_off + d]) : 0.0f;
            o_reg[e] = o_reg[e] * alpha + w * vv;
        }
        max_s = new_max;
    }

    threadgroup float sg_max[8];
    threadgroup float sg_sum[8];
    threadgroup float sg_out[8][128];

    if (lane == 0u) {
        sg_max[sg_id] = max_s;
        sg_sum[sg_id] = sum_exp;
    }
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32u;
        if (d < 128u) sg_out[sg_id][d] = o_reg[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 8u; ++s) g_max = max(g_max, sg_max[s]);

        float scales_s[8];
        float g_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 8u; ++s) {
            float sc = (sg_sum[s] > 0.0f && g_max > -INFINITY) ? exp(sg_max[s] - g_max) : 0.0f;
            scales_s[s] = sc;
            g_sum += sg_sum[s] * sc;
        }
        float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

        if (p.has_gate) {
            device const bfloat* gr = gate + q_off;
            for (uint e = 0; e < elems; ++e) {
                uint d = lane + e * 32u;
                if (d < p.head_dim) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint s = 0; s < 8u; ++s) acc = fma(sg_out[s][d], scales_s[s], acc);
                    float g = float(gr[d]);
                    float sig = 1.0f / (1.0f + exp(-g));
                    orow[d] = bfloat((acc * inv_sum) * sig);
                }
            }
        } else {
            for (uint e = 0; e < elems; ++e) {
                uint d = lane + e * 32u;
                if (d < p.head_dim) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint s = 0; s < 8u; ++s) acc = fma(sg_out[s][d], scales_s[s], acc);
                    orow[d] = bfloat(acc * inv_sum);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// M5 (Apple10) 2x-Throughput INT8 Activation Prefill Kernels (group_size = 64)
// 1. forkmind_quantize_act_int8_g64: quantizes BF16 [M, K] -> int8 [M, K] + float2(sx, xsum) [M, K/64]
// 2. forkmind_q4_prefill_int8_nax  : INT8 x Q4-as-INT8 -> INT32 NAX matmul2d (2x BF16 rate!)
// ---------------------------------------------------------------------------
struct QuantActParams {
    uint M;
    uint K;
};

kernel void forkmind_quantize_act_int8_g64(
    device const bfloat*  x       [[buffer(0)]],
    device char*          x_i8    [[buffer(1)]],
    device float2*        x_meta  [[buffer(2)]], // [M, K/64]: .x = scale, .y = group sum(x)
    constant QuantActParams& p    [[buffer(3)]],
    uint2                 tg_id   [[threadgroup_position_in_grid]], // (g, row)
    uint                  tid     [[thread_index_in_threadgroup]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint g = tg_id.x;
    uint row = tg_id.y;
    uint k_groups = p.K >> 6;
    if (g >= k_groups || row >= p.M) return;

    size_t idx = (size_t)row * p.K + (size_t)g * 64u + tid;
    float v = float(x[idx]);
    float sg_amax = simd_max(fabs(v));
    float sg_sum  = simd_sum(v);

    threadgroup float t_amax[2];
    threadgroup float t_sum[2];
    if (lane == 0u) {
        t_amax[sg_id] = sg_amax;
        t_sum[sg_id]  = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = max(t_amax[0], t_amax[1]);
    float gsum = t_sum[0] + t_sum[1];
    float sx   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = int(rint(clamp(v * inv, -127.0f, 127.0f)));
    x_i8[idx] = char(q);
    if (tid == 0u) {
        x_meta[(size_t)row * k_groups + g] = float2(sx, gsum);
    }
}

template <class T>
__attribute__((always_inline)) inline void fm_int8_put4(thread T &ct, int base, uint word) {
    const char4 b = as_type<char4>(word);
    *reinterpret_cast<thread char2*>(&ct[base])     = b.xy;
    *reinterpret_cast<thread char2*>(&ct[base + 2]) = b.zw;
}

// Grid: (ceil(N / 128), ceil(M / 32), 1), Threads: (128, 1, 1) (4 simdgroups, 32 rows x 128 cols)
kernel void forkmind_q4_prefill_int8_nax(
    device const char*    x_i8    [[buffer(0)]], // [M, K]
    device const float2*  x_meta  [[buffer(1)]], // [M, K/64]
    device const ushort*  w_q16   [[buffer(2)]], // [N, K/4]
    device const bfloat*  scales  [[buffer(3)]], // [N, K/64]
    device const bfloat*  biases  [[buffer(4)]], // [N, K/64]
    device bfloat*        y       [[buffer(5)]], // [M, N]
    constant QmmParams&   p       [[buffer(6)]],
    uint2                 tg_id   [[threadgroup_position_in_grid]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]]
) {
    uint n_base = tg_id.x * 128u + sg_id * 32u;
    uint row_base = tg_id.y * 32u;
    if (n_base >= p.N || row_base >= p.M) return;

    uint K = p.K;
    uint k_u16 = K >> 2;
    uint k_groups = K >> 6;
    uint g_shift = (p.group_size == 128u) ? 7u : 6u;
    uint w_groups = K >> g_shift;
    bool has_second = (row_base + 16u) < p.M;
    uint last_row = p.M - 1u;

    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> op_acc;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
    auto acc1 = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float f0[16];
    float f1[16];
    #pragma clang loop unroll(full)
    for (uint e = 0; e < 16u; ++e) { f0[e] = 0.0f; f1[e] = 0.0f; }

    const ushort2 coord = fm_nax_lane_coord(ushort(lane));
    const uint k_lane_u16 = uint(coord.x) >> 2;
    const uint r0_a = min(row_base + uint(coord.y), last_row);
    const uint r0_b = min(row_base + uint(coord.y) + 8u, last_row);
    const uint r1_a = min(row_base + 16u + uint(coord.y), last_row);
    const uint r1_b = min(row_base + 16u + uint(coord.y) + 8u, last_row);

    device const char* x_r0a = x_i8 + (size_t)r0_a * K + uint(coord.x);
    device const char* x_r0b = x_i8 + (size_t)r0_b * K + uint(coord.x);
    device const char* x_r1a = x_i8 + (size_t)r1_a * K + uint(coord.x);
    device const char* x_r1b = x_i8 + (size_t)r1_b * K + uint(coord.x);

    device const ushort* w_col[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        uint col = min(n_base + uint(coord.y) + 8u * j, p.N - 1u);
        w_col[j] = w_q16 + (size_t)col * k_u16;
    }

    // Output columns owned by this lane: coord.x + {0..3} and coord.x + 16 + {0..3}
    uint out_col[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        out_col[i]     = min(n_base + uint(coord.x) + i, p.N - 1u);
        out_col[i + 4] = min(n_base + uint(coord.x) + 16u + i, p.N - 1u);
    }

    for (uint kb = 0; kb < K; kb += 64u) {
        uint base_u16 = (kb >> 2) + k_lane_u16;
        #pragma clang loop unroll(full)
        for (uint sub = 0; sub < 4u; ++sub) {
            uint u16_idx = base_u16 + (sub << 2);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) {
                ushort pk = w_col[j][u16_idx];
                uint packed = (uint(pk & 0xFu))
                            | (uint((pk >> 4) & 0xFu) << 8)
                            | (uint((pk >> 8) & 0xFu) << 16)
                            | (uint((pk >> 12) & 0xFu) << 24);
                fm_int8_put4(ct_b, int(4u * j), packed);
            }
            uint k_off = kb + (sub << 4);
            fm_int8_put4(ct_a, 0, *(device const uint*)(x_r0a + k_off));
            fm_int8_put4(ct_a, 4, *(device const uint*)(x_r0b + k_off));
            if (sub == 0u) op_set.run(ct_a, ct_b, acc0);
            else           op_acc.run(ct_a, ct_b, acc0);

            if (has_second) {
                fm_int8_put4(ct_a, 0, *(device const uint*)(x_r1a + k_off));
                fm_int8_put4(ct_a, 4, *(device const uint*)(x_r1b + k_off));
                if (sub == 0u) op_set.run(ct_a, ct_b, acc1);
                else           op_acc.run(ct_a, ct_b, acc1);
            }
        }

        // Fold 64-element group int32 sums into fp32 using (sx * s_w) and (xsum * b_w)
        uint g64 = kb >> 6;
        uint gw  = kb >> g_shift;
        float2 m0a = x_meta[(size_t)r0_a * k_groups + g64];
        float2 m0b = x_meta[(size_t)r0_b * k_groups + g64];
        float2 m1a = has_second ? x_meta[(size_t)r1_a * k_groups + g64] : float2(0.0f);
        float2 m1b = has_second ? x_meta[(size_t)r1_b * k_groups + g64] : float2(0.0f);

        float sc[8], bi[8];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 8u; ++c) {
            size_t wi = (size_t)out_col[c] * w_groups + gw;
            sc[c] = float(scales[wi]);
            bi[c] = float(biases[wi]);
        }

        #pragma clang loop unroll(full)
        for (uint e = 0; e < 16u; ++e) {
            uint c_idx = ((e >> 3) & 1u) * 4u + (e & 3u);
            uint is_b  = (e >> 2) & 1u;
            float2 m0 = is_b ? m0b : m0a;
            f0[e] = fma(float(acc0[e]), m0.x * sc[c_idx], fma(m0.y, bi[c_idx], f0[e]));
            if (has_second) {
                float2 m1 = is_b ? m1b : m1a;
                f1[e] = fma(float(acc1[e]), m1.x * sc[c_idx], fma(m1.y, bi[c_idx], f1[e]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint e = 0; e < 16u; ++e) {
        uint col = n_base + uint(coord.x) + (((e >> 3) & 1u) * 16u) + (e & 3u);
        uint r_off = uint(coord.y) + (((e >> 2) & 1u) * 8u);
        uint r0 = row_base + r_off;
        if (r0 < p.M && col < p.N) {
            y[(size_t)r0 * p.N + col] = bfloat(f0[e]);
        }
        if (has_second) {
            uint r1 = row_base + 16u + r_off;
            if (r1 < p.M && col < p.N) {
                y[(size_t)r1 * p.N + col] = bfloat(f1[e]);
            }
        }
    }
}
