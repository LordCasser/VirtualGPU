#pragma once

// The S control instantiates this unchanged dee7568 kernel with Tag=3.

template <int Tag>
__global__ void carveout_probe_chase_kernel(const uint32_t* __restrict__ next_idx,
                                            uint32_t* __restrict__ sink, int smem_bytes,
                                            int warmup_steps, int timed_steps,
                                            double* __restrict__ out_cycles) {
  // The pointer chase of l1_carveout_pchase_kernel, one instantiation per launch shape.
  extern __shared__ uint32_t cp_smem[];
  if (threadIdx.x == 0) {
    uint32_t smem_touch = 0u;
    if (smem_bytes >= 4) {
      cp_smem[0] = 1u;
      smem_touch = cp_smem[0];
    }
    uint32_t cur = 0u;
    for (int i = 0; i < warmup_steps; ++i) {
      asm volatile("ld.global.ca.u32 %0, [%1];\n" : "=r"(cur) : "l"(next_idx + cur));
    }
    uint64_t t0 = static_cast<uint64_t>(clock64());
    for (int i = 0; i < timed_steps; ++i) {
      asm volatile("ld.global.ca.u32 %0, [%1];\n" : "=r"(cur) : "l"(next_idx + cur));
    }
    uint64_t t1 = static_cast<uint64_t>(clock64());
    *out_cycles = static_cast<double>(t1 - t0) / static_cast<double>(timed_steps);
    if ((cur ^ smem_touch) == 0xdeadbeefu) sink[0] = cur;
  }
}
