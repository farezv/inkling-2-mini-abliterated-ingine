// Architecture shims for the sm_86 (Ampere, RTX 3090) port. See native/AMPERE.md.
//
// sm_120a has thread-block clusters (barrier.cluster, distributed shared memory, mbarrier complete_tx),
// programmatic dependent launch (griddepcontrol) and hardware FP4/FP8 conversions; sm_86 has none of them.
// * INGINE_SM90: 1 in device code compiled for sm_90+ and in host code, 0 in sm_86 device code. Kernels
//   keep their Blackwell path under `#if INGINE_SM90` and take the Ampere path otherwise.
// * device_has_sm90(): host-side run-time check of the current device (cluster / PDL launch attributes are
//   only set when it is true, so one fat binary can serve both).
// * group_barrier(): a barrier over `n` co-resident CTAs through a monotonic global counter (replaces a
//   cluster barrier). Exchanged data goes through global memory (written with plain/st.cg stores, read with
//   ld.cg after the barrier: L1 is not coherent between SMs). The CTAs must be co-resident: the grids that
//   use it are small (<= 128 CTAs of <= 256 threads) and the decode step runs its kernels one after the
//   other on one stream (no PDL on sm_86), so the whole GPU is free when they start.
// * Exact software decodes of E4M3 and E2M1 pairs (replacing cvt.rn.{f16,bf16}x2.{e4m3,e2m1}x2).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#define INGINE_SM90 0
#else
#define INGINE_SM90 1
#endif

namespace ingine::kernels {

// Host: true when the current device supports clusters and programmatic dependent launch (CC >= 9.0).
inline bool device_has_sm90() {
  static const bool v = [] {
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return major >= 9;
  }();
  return v;
}

// Host: whether `blocks` CTAs of `kernel` (block threads, smem dynamic bytes) can all be resident at once.
inline bool co_resident(const void* kernel, unsigned blocks, int block, std::size_t smem) {
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return static_cast<long long>(per_sm) * sms >= blocks;
}

// Barrier over the `n` CTAs that share `ctr` (each calls it once per round; the counter only grows, and a
// round's target is the next multiple of n, so no reset is needed; n must divide 2^32). Publishes every
// global write made before it by the calling CTAs (device-scope fence before the arrive, acquire after).
__device__ __forceinline__ void group_barrier(unsigned* ctr, unsigned n) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned old = atomicAdd(ctr, 1u);
    const unsigned target = old - old % n + n;
    unsigned v;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory");
    } while (static_cast<int>(v - target) < 0);
    __threadfence();
  }
  __syncthreads();
}

// 2 E4M3 (low 16 bits of u, element 0 in the low byte) -> f16x2, exact. Sign and the 7 magnitude bits are
// placed at the top of each f16 (exponent field = E4M3 exponent, mantissa = its 3 bits), which is the
// value times 2^-8 for normals and subnormals alike; one exact f16x2 multiply by 2^8 restores it.
// (NaN codes are not preserved: weights, scales and caches never hold them.)
__device__ __forceinline__ uint32_t sw_e4m3x2_to_f16x2(uint32_t u) {
  const uint32_t t = ((u & 0xff00u) << 8) | (u & 0xffu);
  const uint32_t r = ((t & 0x007f007fu) << 7) | ((t & 0x00800080u) << 8);
  __half2 h = *reinterpret_cast<const __half2*>(&r);
  h = __hmul2(h, __half2(__ushort_as_half(0x5c00), __ushort_as_half(0x5c00)));  // 256
  return *reinterpret_cast<const uint32_t*>(&h);
}

// 2 E4M3 -> bf16x2, exact (through f16 and f32: every E4M3 value is an f16 and a bf16).
__device__ __forceinline__ uint32_t sw_e4m3x2_to_bf16x2(uint32_t u) {
  const uint32_t h = sw_e4m3x2_to_f16x2(u);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&b);
}

// 2 E2M1 (one byte b, element 0 in the low nibble) -> f16x2, exact: s ee m placed at f16 bits 15 | 11..9
// is the value times 2^-14 (normals and the subnormal 0.5 alike); one f16x2 multiply by 2^14.
__device__ __forceinline__ uint32_t sw_e2m1x2_to_f16x2(uint32_t b) {
  const uint32_t t = ((b & 0xf0u) << 12) | (b & 0x0fu);  // nibbles at bits 0 and 16
  const uint32_t r = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
  __half2 h = *reinterpret_cast<const __half2*>(&r);
  h = __hmul2(h, __half2(__ushort_as_half(0x7400), __ushort_as_half(0x7400)));  // 16384
  return *reinterpret_cast<const uint32_t*>(&h);
}

// E4M3 pair -> f16x2 / bf16x2: the cuda_fp8.hpp intrinsic (one cvt) on sm_90+, the bit-level decode on sm_86
// (the header's own sm_86 fallback converts element by element with special-case branches: ~4x the
// instructions, which made the FP8 GEMVs instruction-bound).
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t u) {
#if INGINE_SM90
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u & 0xffffu), __NV_E4M3);
  return uint32_t(h.x) | (uint32_t(h.y) << 16);
#else
  return sw_e4m3x2_to_f16x2(u & 0xffffu);
#endif
}
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t u) {
#if INGINE_SM90
  const __nv_bfloat162_raw b = __nv_cvt_fp8x2_to_bf162raw(static_cast<__nv_fp8x2_storage_t>(u & 0xffffu), __NV_E4M3);
  return uint32_t(b.x) | (uint32_t(b.y) << 16);
#else
  return sw_e4m3x2_to_bf16x2(u & 0xffffu);
#endif
}

}  // namespace ingine::kernels
