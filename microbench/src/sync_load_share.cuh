// Registered R1 measurement points. The timed loop is shared with sync-load-reuse.
namespace sync_load_reuse {

enum Sharing { None, AOnly, Full };

template <bool CG>
__global__ void share_kernel(const uint4* __restrict__ src, float* __restrict__ sink,
                            int* __restrict__ smid_out, size_t region_u4,
                            int steps_per_region, Sharing sharing, int steps) {
  extern __shared__ uint4 smem[];
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  if (threadIdx.x == 0) smid_out[blockIdx.x] = static_cast<int>(smid);
  const uint4* cta = src + static_cast<size_t>(blockIdx.x) * region_u4;
  const uint4* sm = src + static_cast<size_t>(smid) * region_u4;
  stage_loop<CG>(sharing == None ? cta : sm, sharing == Full ? sm : cta,
                 smem, sink, steps_per_region, steps);
}

}  // namespace sync_load_reuse

static int run_sync_load_share(int device, int samples, int warmup, LaunchSchedule* schedule) {
  namespace slr = sync_load_reuse;
  constexpr int carveout = 102400, reserved = 1024, granularity = 128;
  constexpr size_t l2_region = 64 * 1024, dram_region = 4 * LaunchSchedule::MiB;
  if (!schedule || samples < 1 || warmup < 1) {
    std::fprintf(stderr, "sync-load-share requires a schedule, samples and warmup\n");
    return 2;
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  const int capability = prop.major * 10 + prop.minor;
  const bool include_dram = capability == 121;
  if (!include_dram && capability != 89) {
    std::fprintf(stderr, "sync-load-share requires a registered target architecture\n");
    return 2;
  }
  if (prop.sharedMemPerMultiprocessor != carveout || prop.reservedSharedMemPerBlock != reserved ||
      prop.sharedMemPerBlockOptin < carveout - reserved) {
    std::fprintf(stderr, "sync-load-share requires the registered shared-memory geometry\n");
    return 2;
  }
  const int sms = prop.multiProcessorCount;
  const int max_grid = 4 * sms;
  const size_t flush_bytes = 4 * static_cast<size_t>(prop.l2CacheSize);
  const int smid_slots = slr::query_smid_slots(sms);
  slr::PlacementTrace placement(schedule->is_pilot(), samples, warmup, max_grid);
  uint4 *src = nullptr, *flush = nullptr, *flush_sink = nullptr;
  float* sink = nullptr;
  // %smid identifiers can be sparse. Size the shared arm by %nsmid, not by SM count.
  const size_t src_bytes = include_dram ? std::max(2 * sms, smid_slots) * dram_region
                                        : std::max(max_grid, smid_slots) * l2_region;
  CUDA_CHECK(cudaMalloc(&src, src_bytes));
  CUDA_CHECK(cudaMemset(src, 0x3c, src_bytes));
  if (include_dram) {
    CUDA_CHECK(cudaMalloc(&flush, flush_bytes));
    CUDA_CHECK(cudaMemset(flush, 0, flush_bytes));
    CUDA_CHECK(cudaMalloc(&flush_sink, 1024 * sizeof(uint4)));
  }
  CUDA_CHECK(cudaMalloc(&sink, static_cast<size_t>(max_grid) * slr::kThreads * sizeof(float)));
  for (auto kernel : {slr::share_kernel<false>, slr::share_kernel<true>}) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    carveout - reserved));
  }
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  std::printf("{\n  \"samples\": %d, \"warmup\": %d, \"sm_count\": %d, \"smid_slots\": %d, "
              "\"compute_capability\": %d, \"shared_mem_per_sm_bytes\": %d, "
              "\"reserved_shared_mem_per_cta_bytes\": %d, \"points\": [",
              schedule->is_pilot() ? 3 : samples, warmup, sms, smid_slots, capability, carveout, reserved);
  bool first = true;
  auto measure = [&](bool dram, int ctas, slr::Sharing sharing) {
    const size_t region = dram ? dram_region : l2_region;
    const int grid = ctas * sms;
    const int request = (carveout / ctas - reserved) / granularity * granularity;
    const char* sharing_name = sharing == slr::None ? "none" : sharing == slr::AOnly ? "a_only" : "full";
    for (bool cg : {false, true}) {
      auto kernel = cg ? slr::share_kernel<true> : slr::share_kernel<false>;
      int fit = 0;
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, kernel, slr::kThreads, request));
      std::printf("%s\n    {\"level\": \"%s\", \"ctas_per_sm\": %d, \"sharing\": \"%s\", "
                  "\"load\": \"%s\", \"region_bytes\": %zu, \"dynamic_smem_bytes\": %d, "
                  "\"ctas_per_sm_fit\": %d", first ? "" : ",", dram ? "dram" : "l2", ctas,
                  sharing_name, cg ? "cg" : "default", region, request, fit);
      first = false;
      placement.reset(grid);
      auto prepare = [&] {
        if (dram) l2_read_cg_kernel<<<sms * 4, 256>>>(flush, flush_sink, flush_bytes / sizeof(uint4), 1);
      };
      auto launch = [&](int steps) {
        kernel<<<grid, slr::kThreads, request>>>(src, sink, placement.next(grid),
                                                region / sizeof(uint4), region / 16384, sharing, steps);
      };
      const auto timed = schedule->time_point(1024, 1, 1 << 28, warmup, samples, start, stop,
                                              prepare, launch);
      const size_t count = timed.launch_ns.size();
      placement.print(grid);
      std::printf(", \"ns_per_step_samples\": [");
      for (size_t sample = 0; sample < count; ++sample) {
        std::printf("%s%.4f", sample ? ", " : "", timed.launch_ns[sample] / timed.length);
      }
      std::printf("]}");
    }
  };
  measure(false, 1, slr::None);
  for (int ctas : {2, 3, 4}) {
    for (auto sharing : {slr::None, slr::AOnly, slr::Full}) measure(false, ctas, sharing);
  }
  if (include_dram) {
    for (auto sharing : {slr::None, slr::Full}) measure(true, 2, sharing);
  }
  std::printf("\n  ]\n}\n");
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(src));
  CUDA_CHECK(cudaFree(flush));
  CUDA_CHECK(cudaFree(flush_sink));
  CUDA_CHECK(cudaFree(sink));
  placement.release();
  return 0;
}
