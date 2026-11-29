#pragma once

// The dee7568 timing kernel with only the diagnostic SM receipt after the sink.

template <int FRAME_U32, bool SERIAL_CHAIN>
__global__ void spill_l1_local_kernel(uint32_t* __restrict__ sink,
                                            int reload_count,
                                            int stride_u32,
                                            int steps, uint32_t* sm_ids) {
  // Runtime-indexed local array forces real .local frame allocation (LDL/STL).
  // All 32 lanes of a warp use the SAME frame offset (warp-uniform), matching
  // ptxas register spill reloads (LDL [R1 + imm]) which coalesce to 128 B/warp.
  uint32_t loc[FRAME_U32];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t mask = static_cast<uint32_t>(FRAME_U32 - 1);

  for (int i = 0; i < FRAME_U32; ++i) {
    loc[i] = static_cast<uint32_t>((i + stride_u32) & mask);
  }

  // Warp-uniform starting offset (identical across all 32 lanes of the warp).
  uint32_t idx = (warp_id * 7u) & mask;
  float dep = 1.0f + static_cast<float>(warp_id & 7u) * 0.01f;

  for (int s = 0; s < steps; ++s) {
    // Guarantee warp-uniform index at iteration boundary.
    idx = __shfl_sync(0xffffffffu, idx, 0);
    uint32_t r_acc = 0u;
    if constexpr (SERIAL_CHAIN) {
      // Each local reload feeds the next reload's warp-uniform frame offset.
      for (int k = 0; k < reload_count; ++k) {
        uint32_t v = loc[idx];
        r_acc ^= v;
        idx = v & mask;
      }
    } else {
      // All reloads issued as a coalesced warp-uniform batch before dependent compute.
      uint32_t base_idx = idx;
      for (int k = 0; k < reload_count; ++k) {
        r_acc ^= loc[(base_idx + static_cast<uint32_t>(k * stride_u32)) & mask];
      }
      idx = (base_idx + static_cast<uint32_t>(reload_count * stride_u32) + (r_acc & 1u)) & mask;
    }

    // Small dependent FP32 compute chain consuming warp-uniform r_acc.
    dep = dep * 0.9999f + static_cast<float>(r_acc & 15u) * 0.001f;
    #pragma unroll
    for (int f = 0; f < 8; ++f) {
      dep = fmaf(dep, 1.0001f, 0.0001f);
    }
    idx = (idx + (dep < -1e9f ? 1u : 0u)) & mask;
  }

  if (dep == -999999.0f) {
    sink[blockIdx.x * blockDim.x + tid] = static_cast<uint32_t>(dep);
  }
  if (tid == 0) sm_ids[blockIdx.x] = read_smid();
}
