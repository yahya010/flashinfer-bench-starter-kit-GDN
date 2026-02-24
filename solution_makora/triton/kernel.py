"""
Makora's GDN decode kernel adapted for 4/4/8 heads.
Compiled via torch.utils.cpp_extension.load_inline to avoid TVM-FFI build issues.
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

void launch_gated_delta_decode(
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

extern "C" __global__ __launch_bounds__(THREADS, 2)
void gated_delta_decode_kernel(
    const __nv_bfloat16* __restrict__ q,       // [B,1,QH,K] bf16
    const __nv_bfloat16* __restrict__ k_in,    // [B,1,KH,K] bf16
    const __nv_bfloat16* __restrict__ v_in,    // [B,1,VH,V] bf16
    const float* __restrict__ state,           // [B,VH,V,K] fp32
    const float* __restrict__ A_log,           // [VH] fp32
    const __nv_bfloat16* __restrict__ a,       // [B,1,VH] bf16
    const float* __restrict__ dt_bias,         // [VH] fp32
    const __nv_bfloat16* __restrict__ b_param, // [B,1,VH] bf16
    __nv_bfloat16* __restrict__ out,           // [B,1,VH,V] bf16
    float* __restrict__ new_state,             // [B,VH,V,K] fp32
    int B,
    float scale
) {
    int idx = (int)blockIdx.x;
    int chunk = idx & (CHUNKS - 1);
    int bh = idx >> 4;
    int h = bh & (VH - 1);
    int b = bh >> 3;
    if (b >= B) return;

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    int row = chunk * WARPS_PER_BLOCK + warp;
    if (row >= VDIM) return;

    int qh = h >> 1;
    int kh = h >> 1;

    long q_off = ((long)b * (long)QH + (long)qh) * (long)KDIM;
    long k_off = ((long)b * (long)KH + (long)kh) * (long)KDIM;

    long v_base = (((long)b * 1L + 0L) * (long)VH + (long)h) * (long)VDIM;
    long out_idx = v_base + (long)row;

    long s_base = ((long)b * (long)VH + (long)h) * (long)VDIM * (long)KDIM;
    long s_row = s_base + (long)row * (long)KDIM;

    int k4 = lane * 4;
    long s_off = s_row + (long)k4;

    // Preload state as float32 (vectorized float4 = 16 bytes)
    float4 packed_state = *(const float4*)(state + s_off);

    extern __shared__ float smem[];
    float* sQ = smem;
    float* sK = sQ + KDIM;
    float* scal = sK + KDIM;
    float* warp_qk = scal + 3;

    float qv = 0.0f, kv = 0.0f;
    if (tid < KDIM) {
        qv = b2f(q[q_off + tid]);
        kv = b2f(k_in[k_off + tid]);
        sQ[tid] = qv;
        sK[tid] = kv;
    }

    float part = (tid < KDIM) ? (qv * kv) : 0.0f;
    float wsum = warp_sum(part);
    if (lane == 0 && warp < 4) warp_qk[warp] = wsum;

    __syncthreads();

    if (tid == 0) {
        float qk = warp_qk[0] + warp_qk[1] + warp_qk[2] + warp_qk[3];
        long p = ((long)b * 1L + 0L) * (long)VH + (long)h;

        float Aval = A_log[h];           // fp32 directly
        float aval = b2f(a[p]);
        float dtv  = dt_bias[h];         // fp32 directly
        float bv   = b2f(b_param[p]);

        float x = aval + dtv;
        float sp = softplus_precise(x);
        float g = expf(-expf(Aval) * sp);
        float beta = sigmoid_precise(bv);

        scal[0] = g;
        scal[1] = beta;
        scal[2] = qk;
    }

    __syncthreads();

    float g = scal[0];
    float beta = scal[1];
    float qk = scal[2];

    // State already in fp32
    float s0 = packed_state.x;
    float s1 = packed_state.y;
    float s2 = packed_state.z;
    float s3 = packed_state.w;

    float q0 = sQ[k4 + 0];
    float q1 = sQ[k4 + 1];
    float q2 = sQ[k4 + 2];
    float q3 = sQ[k4 + 3];

    float k0 = sK[k4 + 0];
    float k1 = sK[k4 + 1];
    float k2 = sK[k4 + 2];
    float k3 = sK[k4 + 3];

    float dotk = (s0*k0 + s1*k1) + (s2*k2 + s3*k3);
    float dotq = (s0*q0 + s1*q1) + (s2*q2 + s3*q3);
    dotk = warp_sum(dotk);
    dotq = warp_sum(dotq);

    float diff = 0.0f;
    if (lane == 0) {
        float vv = b2f(v_in[out_idx]);
        float old_v = g * dotk;
        diff = beta * (vv - old_v);
        float outv = scale * (g * dotq + diff * qk);
        out[out_idx] = f2b(outv);
    }
    diff = __shfl_sync(0xffffffff, diff, 0);

    F4 ns;
    ns.x = fmaf(k0, diff, g * s0);
    ns.y = fmaf(k1, diff, g * s1);
    ns.z = fmaf(k2, diff, g * s2);
    ns.w = fmaf(k3, diff, g * s3);

    *(reinterpret_cast<F4*>(new_state + s_off)) = ns;
}

void launch_gated_delta_decode(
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

    int Bsz = (int)q.size(0);
    int blocks = Bsz * VH * CHUNKS;

    dim3 grid((unsigned)blocks, 1, 1);
    dim3 block(THREADS, 1, 1);

    size_t shmem = (2 * KDIM + 3 + 4) * sizeof(float);

    gated_delta_decode_kernel<<<grid, block, shmem>>>(
        (const __nv_bfloat16*)q.data_ptr<at::BFloat16>(),
        (const __nv_bfloat16*)k.data_ptr<at::BFloat16>(),
        (const __nv_bfloat16*)v.data_ptr<at::BFloat16>(),
        state.data_ptr<float>(),                            // fp32
        A_log.data_ptr<float>(),                            // fp32
        (const __nv_bfloat16*)a.data_ptr<at::BFloat16>(),
        dt_bias.data_ptr<float>(),                          // fp32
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
            name="gated_delta_decode_4_4_8",
            cpp_sources=_cpp_src,
            cuda_sources=_cuda_src,
            functions=["launch_gated_delta_decode"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _ext


def run(q, k, v, state, A_log, a, dt_bias, b, scale, output, new_state):
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    a_c = a.contiguous()
    b_c = b.contiguous()
    A_c = A_log.float().contiguous()
    dt_c = dt_bias.float().contiguous()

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
    ext.launch_gated_delta_decode(
        q_c, k_c, v_c, state_c, A_c, a_c, dt_c, b_c,
        output, new_state, float(scale_val),
    )
