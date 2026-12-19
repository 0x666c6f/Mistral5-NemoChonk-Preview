// SPDX-License-Identifier: Apache-2.0
// Adapted from sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark (q2head/screen.cu, Apache-2.0),
// following the 2-bit screen-and-rescore idea from ZackO2o/NemoChonk-Nano-95B-DGXSpark.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ unsigned dequant(unsigned pair, half2 scale, half2 offset) {
    const unsigned bits = 0x64006400u | (pair & 3u) | ((pair & 12u) << 14u);
    const half2 code = __hsub2(half2(__half2_raw{static_cast<unsigned short>(bits),
                                                static_cast<unsigned short>(bits >> 16)}),
                               half2(__half2_raw{0x6400, 0x6400}));
    const __half2_raw values = __hfma2(code, scale, offset);
    return values.x | (static_cast<unsigned>(values.y) << 16);
}

template<int Warps, int Stage>
__global__ __launch_bounds__(Warps * 32) void screen(
    const half* __restrict__ hidden, const unsigned* __restrict__ codes,
    const half2* __restrict__ scales, float* __restrict__ logits, int rows) {
    constexpr int width = 3072, vocab = 262144, groups = width / 64;
    constexpr int pitch = Stage + 8;
    __shared__ __align__(16) half activations[8][pitch];
    const int tid = threadIdx.x, lane = tid % 32;
    const int row = lane / 4, pair = lane % 4;
    const int tile = blockIdx.x * Warps + tid / 32;
    const unsigned* packed = codes + tile * groups * 64 + lane;
    const half2* params = scales + tile * groups * 16 + row;
    float acc[4] = {};
    for (int step = 0; step < width / Stage; ++step) {
        for (int item = tid; item < 8 * Stage / 8; item += Warps * 32) {
            const int sample = item / (Stage / 8), col = (item % (Stage / 8)) * 8;
            const uint4 values = sample < rows ? *reinterpret_cast<const uint4*>(
                hidden + sample * width + step * Stage + col) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&activations[sample][col]) = values;
        }
        __syncthreads();
        #pragma unroll
        for (int group = 0; group < Stage / 64; ++group) {
            const int index = step * (Stage / 64) + group;
            const half2 low = __ldcs(params + index * 16);
            const half2 high = __ldcs(params + index * 16 + 8);
            const half2 scales_lo = __low2half2(low), offsets_lo = __high2half2(low);
            const half2 scales_hi = __low2half2(high), offsets_hi = __high2half2(high);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const unsigned word = __ldcs(packed + index * 64 + sub * 32);
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const unsigned bits = word >> (part * 16);
                    const unsigned a0 = dequant(bits, scales_lo, offsets_lo);
                    const unsigned a1 = dequant(bits >> 4, scales_hi, offsets_hi);
                    const unsigned a2 = dequant(bits >> 8, scales_lo, offsets_lo);
                    const unsigned a3 = dequant(bits >> 12, scales_hi, offsets_hi);
                    const int col = group * 64 + sub * 32 + part * 16 + 2 * pair;
                    const unsigned b0 = *reinterpret_cast<unsigned*>(&activations[row][col]);
                    const unsigned b1 = *reinterpret_cast<unsigned*>(&activations[row][col + 8]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }
    const int token = tile * 16 + row;
    if (2 * pair < rows) {
        logits[2 * pair * vocab + token] = acc[0];
        logits[2 * pair * vocab + token + 8] = acc[2];
    }
    if (2 * pair + 1 < rows) {
        logits[(2 * pair + 1) * vocab + token] = acc[1];
        logits[(2 * pair + 1) * vocab + token + 8] = acc[3];
    }
}

template<int Warps, int Stage>
__global__ __launch_bounds__(Warps * 32) void screen16(
    const half* __restrict__ hidden, const unsigned* __restrict__ codes,
    const half2* __restrict__ scales, float* __restrict__ logits, int rows) {
    constexpr int width = 3072, vocab = 262144, groups = width / 64;
    constexpr int pitch = Stage + 8;
    __shared__ __align__(16) half activations[16][pitch];
    const int tid = threadIdx.x, lane = tid % 32;
    const int row = lane / 4, pair = lane % 4;
    const int tile = blockIdx.x * Warps + tid / 32;
    const unsigned* packed = codes + tile * groups * 64 + lane;
    const half2* params = scales + tile * groups * 16 + row;
    float acc0[4] = {};
    float acc1[4] = {};
    for (int step = 0; step < width / Stage; ++step) {
        for (int item = tid; item < 16 * Stage / 8; item += Warps * 32) {
            const int sample = item / (Stage / 8), col = (item % (Stage / 8)) * 8;
            const uint4 values = sample < rows ? *reinterpret_cast<const uint4*>(
                hidden + sample * width + step * Stage + col) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&activations[sample][col]) = values;
        }
        __syncthreads();
        #pragma unroll
        for (int group = 0; group < Stage / 64; ++group) {
            const int index = step * (Stage / 64) + group;
            const half2 low = __ldcs(params + index * 16);
            const half2 high = __ldcs(params + index * 16 + 8);
            const half2 scales_lo = __low2half2(low), offsets_lo = __high2half2(low);
            const half2 scales_hi = __low2half2(high), offsets_hi = __high2half2(high);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const unsigned word = __ldcs(packed + index * 64 + sub * 32);
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const unsigned bits = word >> (part * 16);
                    const unsigned a0 = dequant(bits, scales_lo, offsets_lo);
                    const unsigned a1 = dequant(bits >> 4, scales_hi, offsets_hi);
                    const unsigned a2 = dequant(bits >> 8, scales_lo, offsets_lo);
                    const unsigned a3 = dequant(bits >> 12, scales_hi, offsets_hi);
                    const int col = group * 64 + sub * 32 + part * 16 + 2 * pair;
                    const unsigned b0_lo = *reinterpret_cast<unsigned*>(&activations[row][col]);
                    const unsigned b1_lo = *reinterpret_cast<unsigned*>(&activations[row][col + 8]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
                    const unsigned b0_hi = *reinterpret_cast<unsigned*>(&activations[8 + row][col]);
                    const unsigned b1_hi = *reinterpret_cast<unsigned*>(&activations[8 + row][col + 8]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
                }
            }
        }
        __syncthreads();
    }
    const int token = tile * 16 + row;
    if (2 * pair < rows) {
        logits[2 * pair * vocab + token] = acc0[0];
        logits[2 * pair * vocab + token + 8] = acc0[2];
    }
    if (2 * pair + 1 < rows) {
        logits[(2 * pair + 1) * vocab + token] = acc0[1];
        logits[(2 * pair + 1) * vocab + token + 8] = acc0[3];
    }
    const int r_hi0 = 8 + 2 * pair;
    if (r_hi0 < rows) {
        logits[r_hi0 * vocab + token] = acc1[0];
        logits[r_hi0 * vocab + token + 8] = acc1[2];
    }
    const int r_hi1 = 8 + 2 * pair + 1;
    if (r_hi1 < rows) {
        logits[r_hi1 * vocab + token] = acc1[1];
        logits[r_hi1 * vocab + token + 8] = acc1[3];
    }
}

extern "C" int launch_screen(const half* hidden, const unsigned* codes, const half2* scales,
                             float* logits, int rows, cudaStream_t stream) {
    if (rows <= 8) {
        screen<4, 512><<<4096, 128, 0, stream>>>(hidden, codes, scales, logits, rows);
    } else if (rows <= 16) {
        screen16<4, 512><<<4096, 128, 0, stream>>>(hidden, codes, scales, logits, rows);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
