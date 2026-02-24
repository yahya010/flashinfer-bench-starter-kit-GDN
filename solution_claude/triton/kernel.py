"""
GDN decode kernel - solution_cuda_claude.py

Key optimizations vs solution_yahya.py:
  1. FP32 state with float4 vectorized loads (same as yahya – the key win over opus_2).
  2. Overlap g/beta transcendental computation with Q/K global-memory loads.
     tid == KDIM (the first thread not involved in Q/K loading) computes g and beta
     concurrently with tids 0..KDIM-1 fetching Q/K from HBM.  This hides expf /
     log1pf / sigmoid latency behind memory latency.
  3. Vectorized float4 reads of Q/K from shared memory (4 elements in one load).
  4. --use_fast_math compile flag for faster transcendentals on all paths.
  5. 8 warps / 256 threads (kept from yahya) for better SM occupancy.
"""

import math
import torch
from torch.utils.cpp_extension import load_inline

_QH = 4
_KH = 4
_VH = 8
_KDIM = 128
_VDIM = 128

_cpp_src = r"""
#include <torch/extension.h>

void launch_gated_delta_decode_claude(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor state,
    torch::Tensor A_log,
    torch::Tensor a,
    torch::Tensor dt_bias,
    torch::Tensor b,
    torch::Tensor out,
    torch::Tensor new_state,
    double scale);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>

constexpr int QH = 4;
constexpr int KH = 4;
constexpr int VH = 8;
constexpr int KDIM = 128;
constexpr int VDIM = 128;

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 8;
constexpr int THREADS = WARPS_PER_BLOCK * WARP;    // 256
constexpr int CHUNKS = VDIM / WARPS_PER_BLOCK;     // 16

struct alignas(16) F4 { float x, y, z, w; };

__device__ __forceinline__ float b2f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2b(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float softplus_precise(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_precise(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// Optimization: smem layout places warp_qk[] immediately after Q/K arrays,
// followed by scal[3].  Using a single flat array avoids pointer arithmetic.
//
// Layout (floats):  sQ[128] | sK[128] | warp_qk[4] | scal[3]
// Total: 263 floats = 1052 bytes

extern "C" __global__ __launch_bounds__(THREADS, 2)
void gated_delta_decode_claude_kernel(
    const __nv_bfloat16* __restrict__ q,        // [B,1,QH,K] bf16
    const __nv_bfloat16* __restrict__ k_in,     // [B,1,KH,K] bf16
    const __nv_bfloat16* __restrict__ v_in,     // [B,1,VH,V] bf16
    const float*         __restrict__ state,    // [B,VH,V,K] fp32
    const float*         __restrict__ A_log,    // [VH] fp32
    const __nv_bfloat16* __restrict__ a,        // [B,1,VH] bf16
    const float*         __restrict__ dt_bias,  // [VH] fp32
    const __nv_bfloat16* __restrict__ b_param,  // [B,1,VH] bf16
    __nv_bfloat16*       __restrict__ out,      // [B,1,VH,V] bf16
    float*               __restrict__ new_state,// [B,VH,V,K] fp32
    int B,
    float scale
) {
    const int idx   = (int)blockIdx.x;
    const int chunk = idx & (CHUNKS - 1);
    const int bh    = idx >> 4;
    const int h     = bh & (VH - 1);
    const int b     = bh >> 3;
    if (b >= B) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int row = chunk * WARPS_PER_BLOCK + warp;
    if (row >= VDIM) return;

    const int qh = h >> 1;
    const int kh = h >> 1;

    const long q_off  = ((long)b * (long)QH + (long)qh) * (long)KDIM;
    const long k_off  = ((long)b * (long)KH + (long)kh) * (long)KDIM;
    const long v_base = (((long)b) * (long)VH + (long)h) * (long)VDIM;
    const long out_idx = v_base + (long)row;
    const long s_base = ((long)b * (long)VH + (long)h) * (long)VDIM * (long)KDIM;
    const long s_row  = s_base + (long)row * (long)KDIM;

    const int k4    = lane * 4;
    const long s_off = s_row + (long)k4;

    // Preload this lane's 4 state elements as a float4 (16-byte vectorized).
    const float4 packed_state = __ldg((const float4*)(state + s_off));

    // Shared memory layout: sQ[KDIM] | sK[KDIM] | warp_qk[4] | scal[3]
    extern __shared__ float smem[];
    float* sQ       = smem;
    float* sK       = sQ + KDIM;
    float* warp_qk  = sK + KDIM;
    float* scal     = warp_qk + 4;     // scal[0]=g, scal[1]=beta, scal[2]=qk

    // -----------------------------------------------------------------
    // Phase 1 (parallel):
    //   tids 0..KDIM-1 : load Q and K into smem; compute qk warp partials.
    //   tid == KDIM     : load scalar parameters and compute g, beta.
    //                     Runs concurrently with the Q/K HBM loads above.
    // -----------------------------------------------------------------
    float qv = 0.0f, kv = 0.0f;
    if (tid < KDIM) {
        qv = b2f(q[q_off + tid]);
        kv = b2f(k_in[k_off + tid]);
        sQ[tid] = qv;
        sK[tid] = kv;
    }

    // qk partial: first 4 warps (tids 0..127) each accumulate 32 products.
    const float part = (tid < KDIM) ? (qv * kv) : 0.0f;
    const float wsum = warp_sum(part);
    if (lane == 0 && warp < 4) warp_qk[warp] = wsum;

    // Overlap: tid == KDIM computes g and beta while other threads fetch Q/K.
    // These writes (scal[0], scal[1]) are visible to all threads after __syncthreads.
    if (tid == KDIM) {
        const long p = ((long)b) * (long)VH + (long)h;
        const float Aval = A_log[h];             // fp32 directly
        const float aval = b2f(a[p]);
        const float dtv  = dt_bias[h];           // fp32 directly
        const float bv   = b2f(b_param[p]);

        const float x  = aval + dtv;
        const float sp = softplus_precise(x);
        scal[0] = expf(-expf(Aval) * sp);        // g
        scal[1] = sigmoid_precise(bv);           // beta
    }

    __syncthreads();

    // -----------------------------------------------------------------
    // Phase 2: thread 0 sums the 4 warp_qk entries and writes qk.
    //          g and beta are already in scal[0], scal[1].
    // -----------------------------------------------------------------
    if (tid == 0) {
        scal[2] = warp_qk[0] + warp_qk[1] + warp_qk[2] + warp_qk[3];
    }

    __syncthreads();

    const float g    = scal[0];
    const float beta = scal[1];
    const float qk   = scal[2];

    // State (fp32, already loaded).
    const float s0 = packed_state.x;
    const float s1 = packed_state.y;
    const float s2 = packed_state.z;
    const float s3 = packed_state.w;

    // Vectorized float4 reads of Q/K from shared memory.
    const float4 fQ = *(const float4*)(sQ + k4);
    const float4 fK = *(const float4*)(sK + k4);
    const float q0 = fQ.x, q1 = fQ.y, q2 = fQ.z, q3 = fQ.w;
    const float k0 = fK.x, k1 = fK.y, k2 = fK.z, k3 = fK.w;

    // Per-row dot products with warp reduction.
    float dotk = (s0*k0 + s1*k1) + (s2*k2 + s3*k3);
    float dotq = (s0*q0 + s1*q1) + (s2*q2 + s3*q3);
    dotk = warp_sum(dotk);
    dotq = warp_sum(dotq);

    float diff = 0.0f;
    if (lane == 0) {
        const float vv    = b2f(v_in[out_idx]);
        const float old_v = g * dotk;
        diff = beta * (vv - old_v);
        out[out_idx] = f2b(scale * (g * dotq + diff * qk));
    }
    diff = __shfl_sync(0xffffffff, diff, 0);

    // Write new state: g*s + diff*k (FMA).
    F4 ns;
    ns.x = fmaf(k0, diff, g * s0);
    ns.y = fmaf(k1, diff, g * s1);
    ns.z = fmaf(k2, diff, g * s2);
    ns.w = fmaf(k3, diff, g * s3);
    *(reinterpret_cast<F4*>(new_state + s_off)) = ns;
}

void launch_gated_delta_decode_claude(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor state,
    torch::Tensor A_log,
    torch::Tensor a,
    torch::Tensor dt_bias,
    torch::Tensor b,
    torch::Tensor out,
    torch::Tensor new_state,
    double scale
) {
    const at::cuda::CUDAGuard device_guard(q.device());

    const int Bsz   = (int)q.size(0);
    const int blocks = Bsz * VH * CHUNKS;

    dim3 grid((unsigned)blocks, 1, 1);
    dim3 block(THREADS, 1, 1);

    // sQ(128) + sK(128) + warp_qk(4) + scal(3) = 263 floats
    const size_t shmem = (2 * KDIM + 4 + 3) * sizeof(float);

    gated_delta_decode_claude_kernel<<<grid, block, shmem>>>(
        (const __nv_bfloat16*)q.data_ptr<at::BFloat16>(),
        (const __nv_bfloat16*)k.data_ptr<at::BFloat16>(),
        (const __nv_bfloat16*)v.data_ptr<at::BFloat16>(),
        state.data_ptr<float>(),
        A_log.data_ptr<float>(),
        (const __nv_bfloat16*)a.data_ptr<at::BFloat16>(),
        dt_bias.data_ptr<float>(),
        (const __nv_bfloat16*)b.data_ptr<at::BFloat16>(),
        (__nv_bfloat16*)out.data_ptr<at::BFloat16>(),
        new_state.data_ptr<float>(),
        Bsz,
        (float)scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_ext = None

def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="gated_delta_decode_claude",
            cpp_sources=_cpp_src,
            cuda_sources=_cuda_src,
            functions=["launch_gated_delta_decode_claude"],
            with_cuda=True,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _ext


def run(q, k, v, state, A_log, a, dt_bias, b, scale, output, new_state):
    q_c   = q.contiguous()
    k_c   = k.contiguous()
    v_c   = v.contiguous()
    a_c   = a.contiguous()
    b_c   = b.contiguous()
    A_c   = A_log.float().contiguous()
    dt_c  = dt_bias.float().contiguous()

    B = q_c.size(0)

    if state is None:
        state_c = torch.zeros(
            (B, _VH, _VDIM, _KDIM), device=q_c.device, dtype=torch.float32
        )
    else:
        state_c = state.float().contiguous()

    if isinstance(scale, torch.Tensor):
        scale_val = scale.item()
    else:
        scale_val = float(scale) if scale else (1.0 / math.sqrt(_KDIM))

    ext = _get_ext()
    ext.launch_gated_delta_decode_claude(
        q_c, k_c, v_c, state_c, A_c, a_c, dt_c, b_c,
        output, new_state, float(scale_val),
    )