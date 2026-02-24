"""
Leaderboard GDN decode kernel (4/4/8 heads).
3D grid, 128 threads, 2 rows/warp ILP, no shared memory.
Wrapped for flashinfer-bench DPS interface.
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

void launch_gdn_decode_leaderboard(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor state, torch::Tensor A_log,
    torch::Tensor a, torch::Tensor dt_bias, torch::Tensor b,
    torch::Tensor out, torch::Tensor new_state,
    double scale);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define WARP_SIZE 32

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplusf_stable(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return __expf(x);
    return log1pf(__expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float4 bf16_4_to_float4(int2 v) {
    float4 f;
    __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&v);
    f.x = __bfloat162float(b[0]);
    f.y = __bfloat162float(b[1]);
    f.z = __bfloat162float(b[2]);
    f.w = __bfloat162float(b[3]);
    return f;
}

__global__ void gdn_decode_kernel_opt(
    const __nv_bfloat16* __restrict__ q_base,
    const __nv_bfloat16* __restrict__ k_base,
    const __nv_bfloat16* __restrict__ v_base,
    const float* __restrict__ state_base,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ a_base,
    const float* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ b_base,
    __nv_bfloat16* __restrict__ out_base,
    float* __restrict__ new_state_base,
    float scale)
{
    int h = blockIdx.x;
    int v_tile = blockIdx.y;
    int b_idx = blockIdx.z;
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;

    int v_start = v_tile * 8 + warp_id * 2;
    int v0 = v_start;
    int v1 = v_start + 1;

    int h_qk = h / 2;

    long qk_offset = (long)b_idx * 512 + h_qk * 128;
    const int2* q_ptr = (const int2*)(q_base + qk_offset);
    const int2* k_ptr = (const int2*)(k_base + qk_offset);

    long g_offset = (long)b_idx * 8 + h;

    float g, beta, om_beta;
    if (lane == 0) {
        float a_val = __bfloat162float(a_base[g_offset]);
        float b_val = __bfloat162float(b_base[g_offset]);
        float dt = dt_bias_ptr[h];
        float A = A_log_ptr[h];
        float x = a_val + dt;
        g = __expf(-__expf(A) * softplusf_stable(x));
        beta = sigmoidf_fast(b_val);
        om_beta = 1.0f - beta;
    }
    g = __shfl_sync(0xffffffff, g, 0);
    beta = __shfl_sync(0xffffffff, beta, 0);
    om_beta = __shfl_sync(0xffffffff, om_beta, 0);

    int2 q_int = q_ptr[lane];
    int2 k_int = k_ptr[lane];
    float4 q_vec = bf16_4_to_float4(q_int);
    float4 k_vec = bf16_4_to_float4(k_int);

    float d_qk_local = q_vec.x * k_vec.x + q_vec.y * k_vec.y + q_vec.z * k_vec.z + q_vec.w * k_vec.w;
    float D_qk = warp_reduce_sum(d_qk_local);

    long state_head_offset = (long)b_idx * 131072 + h * 16384;
    long s0_offset = state_head_offset + v0 * 128;
    long s1_offset = state_head_offset + v1 * 128;

    const float4* s0_ptr = (const float4*)(state_base + s0_offset);
    const float4* s1_ptr = (const float4*)(state_base + s1_offset);
    float4* ns0_ptr = (float4*)(new_state_base + s0_offset);
    float4* ns1_ptr = (float4*)(new_state_base + s1_offset);

    float4 s0 = s0_ptr[lane];
    float4 s1 = s1_ptr[lane];

    float dk0 = k_vec.x * s0.x + k_vec.y * s0.y + k_vec.z * s0.z + k_vec.w * s0.w;
    float dq0 = q_vec.x * s0.x + q_vec.y * s0.y + q_vec.z * s0.z + q_vec.w * s0.w;

    float dk1 = k_vec.x * s1.x + k_vec.y * s1.y + k_vec.z * s1.z + k_vec.w * s1.w;
    float dq1 = q_vec.x * s1.x + q_vec.y * s1.y + q_vec.z * s1.z + q_vec.w * s1.w;

    float S_ks0 = warp_reduce_sum(dk0);
    float S_qs0 = warp_reduce_sum(dq0);
    float S_ks1 = warp_reduce_sum(dk1);
    float S_qs1 = warp_reduce_sum(dq1);

    float delta0, delta1;
    if (lane == 0) {
        long v_head_offset = (long)b_idx * 1024 + h * 128;
        float v_val0 = __bfloat162float(v_base[v_head_offset + v0]);
        float v_val1 = __bfloat162float(v_base[v_head_offset + v1]);

        float old_v0 = g * S_ks0;
        float new_v0 = beta * v_val0 + om_beta * old_v0;
        delta0 = new_v0 - old_v0;

        float old_v1 = g * S_ks1;
        float new_v1 = beta * v_val1 + om_beta * old_v1;
        delta1 = new_v1 - old_v1;

        float out0 = scale * (g * S_qs0 + delta0 * D_qk);
        float out1 = scale * (g * S_qs1 + delta1 * D_qk);

        out_base[v_head_offset + v0] = __float2bfloat16(out0);
        out_base[v_head_offset + v1] = __float2bfloat16(out1);
    }

    delta0 = __shfl_sync(0xffffffff, delta0, 0);
    delta1 = __shfl_sync(0xffffffff, delta1, 0);

    s0.x = g * s0.x + delta0 * k_vec.x;
    s0.y = g * s0.y + delta0 * k_vec.y;
    s0.z = g * s0.z + delta0 * k_vec.z;
    s0.w = g * s0.w + delta0 * k_vec.w;

    s1.x = g * s1.x + delta1 * k_vec.x;
    s1.y = g * s1.y + delta1 * k_vec.y;
    s1.z = g * s1.z + delta1 * k_vec.z;
    s1.w = g * s1.w + delta1 * k_vec.w;

    ns0_ptr[lane] = s0;
    ns1_ptr[lane] = s1;
}

void launch_gdn_decode_leaderboard(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor state, torch::Tensor A_log,
    torch::Tensor a, torch::Tensor dt_bias, torch::Tensor b,
    torch::Tensor out, torch::Tensor new_state,
    double scale)
{
    int B = (int)q.size(0);

    dim3 grid(8, 16, B);
    dim3 block(32, 4);

    gdn_decode_kernel_opt<<<grid, block>>>(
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
        (float)scale
    );
}
"""

_ext = None

def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="gdn_decode_leaderboard",
            cpp_sources=_cpp_src,
            cuda_sources=_cuda_src,
            functions=["launch_gdn_decode_leaderboard"],
            with_cuda=True,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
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
    ext.launch_gdn_decode_leaderboard(
        q_c, k_c, v_c, state_c, A_c, a_c, dt_c, b_c,
        output, new_state, float(scale_val),
    )
