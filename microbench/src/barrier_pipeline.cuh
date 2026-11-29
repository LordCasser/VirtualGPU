// barrier-pipeline: pipelined loop steps with B barriers each, the test points of the per-barrier
// sync charge (diagnostic, not part of a profile). Registration:
// docs/results/analysis/v0.3-barrier-sync-form-registration.md.
//
// The sync-loop hot-L2 step with cp.async stages (`sync_stage_loop_kernel`, cp.async path): the
// stage is copied with cp.async and waited for, then the first `bar.sync`, then ldmatrix and the
// four MMA chains, then the other B - 1 `bar.sync`. B = 2 follows the hot-L2 cp.async
// step of sync_stage_loop_kernel. This kernel explicitly disables step-loop unrolling so
// validation/barrier_sync.py can check B BAR.SYNC per step. The reference has no such pragma.

template <int B, int STAGE_BYTES, int NUM_WARPS>
__global__ void barrier_pipeline_kernel(const uint4* __restrict__ src, float* __restrict__ sink,
                                        size_t buf_mask, int steps, int mma_iters) {
  extern __shared__ uint4 smem[];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  constexpr size_t STAGE_U4 = static_cast<size_t>(STAGE_BYTES) / sizeof(uint4);
  constexpr int VECS = STAGE_BYTES / (NUM_WARPS * 32 * 16);
  constexpr int LD_N = STAGE_BYTES / (NUM_WARPS * 512);
  const size_t grid_stage_u4 = static_cast<size_t>(gridDim.x) * STAGE_U4;
  size_t base = (static_cast<size_t>(blockIdx.x) * STAGE_U4) & buf_mask;

  uint32_t a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
  uint32_t b0 = 0x3c003c00u, b1 = 0x3c003c00u;
  uint32_t live_acc = 0u;
  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
  float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;

  #pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
      size_t off = static_cast<size_t>(v) * (NUM_WARPS * 32) + tid;
      uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + off));
      const void* gptr = src + ((base + off) & buf_mask);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gptr) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    if constexpr (B >= 1) asm volatile("bar.sync 0;\n" ::: "memory");

    #pragma unroll
    for (int r = 0; r < LD_N; ++r) {
      size_t off_u4 = (static_cast<size_t>(r) * NUM_WARPS + warp_id) * 32ULL + lane;
      uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + off_u4));
      uint32_t r0, r1, r2, r3;
      asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr) : "memory");
      live_acc ^= (r0 ^ r1 ^ r2 ^ r3);
      if constexpr (LD_N == 1) {
        a0 = r0; a1 = r1; a2 = r2; a3 = r3;
        b0 = r0; b1 = r1;
      } else {
        if (r == LD_N - 2) {
          b0 = r0; b1 = r1;
        } else if (r == LD_N - 1) {
          a0 = r0; a1 = r1; a2 = r2; a3 = r3;
        }
      }
    }

    for (int m = 0; m < mma_iters; ++m) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(c20), "+f"(c21), "+f"(c22), "+f"(c23)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(c30), "+f"(c31), "+f"(c32), "+f"(c33)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    #pragma unroll
    for (int j = 1; j < B; ++j) asm volatile("bar.sync 0;\n" ::: "memory");
    base = (base + grid_stage_u4) & buf_mask;
  }

  const float sum = c00 + c01 + c02 + c03 + c10 + c11 + c12 + c13 +
              c20 + c21 + c22 + c23 + c30 + c31 + c32 + c33 + static_cast<float>(live_acc & 1u);
  if (sum == -999999.0f) {
    sink[blockIdx.x * blockDim.x + tid] = sum;
  }
}

template <int B, int NUM_WARPS>
static auto barrier_pipeline_by_bytes(int stage_bytes) {
  return stage_bytes == 4096 ? barrier_pipeline_kernel<B, 4096, NUM_WARPS>
                             : barrier_pipeline_kernel<B, 16384, NUM_WARPS>;
}

template <int B>
static auto barrier_pipeline_by_warps(int warps, int stage_bytes) {
  return warps == 4 ? barrier_pipeline_by_bytes<B, 4>(stage_bytes)
                    : barrier_pipeline_by_bytes<B, 8>(stage_bytes);
}

static auto barrier_pipeline_instance(int barriers, int warps, int stage_bytes) {
  switch (barriers) {
    case 0: return barrier_pipeline_by_warps<0>(warps, stage_bytes);
    case 1: return barrier_pipeline_by_warps<1>(warps, stage_bytes);
    case 2: return barrier_pipeline_by_warps<2>(warps, stage_bytes);
    case 4: return barrier_pipeline_by_warps<4>(warps, stage_bytes);
    case 8: return barrier_pipeline_by_warps<8>(warps, stage_bytes);
    default: return barrier_pipeline_by_warps<14>(warps, stage_bytes);
  }
}

static int run_barrier_pipeline(int device, int samples, int warmup, LaunchSchedule* schedule) {
  if (!schedule) {
    std::fprintf(stderr, "barrier-pipeline runs only under a launch schedule (pilot or frozen)\n");
    return 2;
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  const int sm_count = prop.multiProcessorCount;
  const size_t l2_bytes = 4ULL << 20;  // hot L2, as the sync-loop l2 points
  const size_t mask = l2_bytes / sizeof(uint4) - 1ULL;
  uint4* buf = nullptr;
  float* sink = nullptr;
  CUDA_CHECK(cudaMalloc(&buf, l2_bytes));
  CUDA_CHECK(cudaMemset(buf, 0x3c, l2_bytes));
  CUDA_CHECK(cudaMalloc(&sink, static_cast<size_t>(sm_count) * 2 * 256 * sizeof(float)));
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  std::printf("{\n  \"samples\": %d,\n  \"sm_count\": %d,\n  \"barrier_pipeline\": [", samples, sm_count);
  bool first = true;
  for (int warps : {4, 8}) {
    for (int stage_bytes : {4096, 16384}) {
      for (int mma_chain_len : {0, 16}) {
        for (int cps : {1, 2}) {
          for (int barriers : {0, 1, 2, 4, 8, 14}) {
            auto kernel = barrier_pipeline_instance(barriers, warps, stage_bytes);
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, stage_bytes));
            int fit = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, kernel, warps * 32, stage_bytes));
            const int grid = sm_count * cps;
            const int mma_iters = mma_chain_len / 4;  // four independent MMAs per iteration
            std::printf("%s\n    {\"barriers_per_step\": %d, \"num_warps\": %d, \"stage_bytes\": %d, "
                        "\"mma_chain_len\": %d, \"ctas_per_sm\": %d, \"ctas_per_sm_fit\": %d, \"grid\": %d",
                        first ? "" : ",", barriers, warps, stage_bytes, mma_chain_len, cps, fit, grid);
            first = false;
            auto timed = schedule->time_point(
                256, 1, 1 << 24, warmup, samples, start, stop, [] {},
                [&](int steps) {
                  kernel<<<grid, warps * 32, stage_bytes>>>(buf, sink, mask, steps, mma_iters);
                });
            std::printf(", \"ns_per_step_samples\": [");
            for (size_t k = 0; k < timed.launch_ns.size(); ++k) {
              std::printf("%s%.4f", k ? ", " : "", timed.launch_ns[k] / timed.length);
            }
            std::printf("]}");
          }
        }
      }
    }
  }
  std::printf("\n  ]\n}\n");
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(buf));
  CUDA_CHECK(cudaFree(sink));
  return 0;
}
