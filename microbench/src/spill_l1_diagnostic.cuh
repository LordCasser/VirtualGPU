#pragma once

// Standalone GB10 diagnostic. It is neither a profile mode nor a spill scorer.
#include <cstring>

#include "spill_l1_chase.cuh"
#include "spill_l1_local.cuh"

namespace spill_l1 {

constexpr int kSms = 48, kLoads = 128, kContexts = 5;
constexpr double kPilotNs = 2500000.0;
constexpr int kFrames[] = {4096, 512, 128};

enum Arm { LB, GD, LD, GB };

static const char* arm_name(Arm arm) {
  constexpr const char* names[] = {"LB", "GD", "LD", "GB"};
  return names[arm];
}

template <int Words>
__device__ __forceinline__ size_t mirror_offset(uint32_t word) {
  return (static_cast<size_t>(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u)) * Words +
         word * 32u + (threadIdx.x & 31u);
}

template <int Words>
__device__ __forceinline__ uint32_t mirror_load(const uint32_t* memory, uint32_t word) {
  uint32_t value;
  asm volatile("ld.global.ca.u32 %0, [%1];\n" : "=r"(value)
               : "l"(memory + mirror_offset<Words>(word)) : "memory");
  return value;
}

template <int Words, bool Serial>
__global__ void spill_l1_global_kernel(uint32_t* __restrict__ memory,
                                        uint32_t* __restrict__ sink,
                                        int reload_count, int stride_u32, int steps,
                                        uint32_t* sm_ids) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t mask = Words - 1;
  // Match the local arm's per-lane initialization. The CUDA events include it.
  for (int i = 0; i < Words; ++i) {
    memory[mirror_offset<Words>(i)] = static_cast<uint32_t>((i + stride_u32) & mask);
  }

  uint32_t idx = (warp_id * 7u) & mask;
  float dep = 1.0f + static_cast<float>(warp_id & 7u) * 0.01f;
  for (int s = 0; s < steps; ++s) {
    idx = __shfl_sync(0xffffffffu, idx, 0);
    uint32_t r_acc = 0u;
    if constexpr (Serial) {
      for (int k = 0; k < reload_count; ++k) {
        uint32_t v = mirror_load<Words>(memory, idx);
        r_acc ^= v;
        idx = v & mask;
      }
    } else {
      uint32_t base_idx = idx;
      for (int k = 0; k < reload_count; ++k) {
        r_acc ^= mirror_load<Words>(
            memory, (base_idx + static_cast<uint32_t>(k * stride_u32)) & mask);
      }
      idx = (base_idx + static_cast<uint32_t>(reload_count * stride_u32) + (r_acc & 1u)) & mask;
    }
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

template <class T>
static void print_list(const std::vector<T>& values) {
  std::printf("[");
  for (size_t i = 0; i < values.size(); ++i) {
    std::printf("%s%.6f", i ? ", " : "", static_cast<double>(values[i]));
  }
  std::printf("]");
}

static int require_gb10(int device) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  if (std::strcmp(prop.name, "NVIDIA GB10") != 0 || !prop.integrated ||
      prop.major != 12 || prop.minor != 1 || prop.multiProcessorCount != kSms ||
      prop.warpSize != 32) {
    std::fprintf(stderr, "spill-l1-diagnostic requires the registered GB10 device\n");
    return 2;
  }
  return 0;
}

static double run_s(LaunchSchedule& schedule, int samples, int warmup) {
  constexpr int stride = 32;
  std::vector<int> working_sets = {16, 32, 64};
  for (int kb = 96; kb <= 160; kb += 4) working_sets.push_back(kb);
  for (int kb : {192, 224, 256, 320}) working_sets.push_back(kb);
  std::vector<uint32_t> ring(320 * 1024 / sizeof(uint32_t), 0u);
  uint32_t *d_ring = nullptr, *sink = nullptr;
  double* output = nullptr;
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaMalloc(&d_ring, ring.size() * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&sink, 1024 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&output, sizeof(double)));
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  if (schedule.clock_probe) {
    schedule.clock_probe = [&]() { return 1e3 * measure_cycles_per_ns(start, stop); };
  }
  const double cycles_per_ns = measure_cycles_per_ns(start, stop);
  for (size_t i = 0; i < working_sets.size(); ++i) {
    const int ws_bytes = working_sets[i] * 1024;
    const int lines = ws_bytes / 128;
    for (int line = 0; line < lines; ++line) {
      ring[line * stride] = static_cast<uint32_t>(((line + 1) % lines) * stride);
    }
    CUDA_CHECK(cudaMemcpy(d_ring, ring.data(), ws_bytes, cudaMemcpyHostToDevice));
    std::printf("%s\n{\"config\":\"S\",\"threads\":128,\"grid\":1,\"smem_request_bytes\":0,"
                "\"stride_words\":32,\"ws_bytes\":%d", i ? "," : "", ws_bytes);
    int current = 0;
    auto timed = schedule.time_point(
        std::max(lines * 4, 2048), 1, 1 << 26, warmup, samples, start, stop, [] {},
        [&](int length) {
          current = length;
          carveout_probe_chase_kernel<3><<<1, 128>>>(d_ring, sink, 0, lines * 3, length, output);
        },
        [&]() {
          double cycles = 0.0;
          CUDA_CHECK(cudaMemcpy(&cycles, output, sizeof(double), cudaMemcpyDeviceToHost));
          return cycles * current / cycles_per_ns;
        });
    std::printf(",\"window_ns_samples\":");
    print_list(timed.observed);
    std::printf(",\"latency_ns_samples\":[");
    for (size_t sample = 0; sample < timed.observed.size(); ++sample) {
      std::printf("%s%.4f", sample ? ", " : "", timed.observed[sample] / timed.length);
    }
    std::printf("]");
    std::printf("}");
  }
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_ring));
  CUDA_CHECK(cudaFree(sink));
  CUDA_CHECK(cudaFree(output));
  return cycles_per_ns;
}

template <int Words, bool Local, bool Serial>
static void run_reload(
    LaunchSchedule& schedule, int context, Arm arm, int warps, int samples, int warmup,
    cudaEvent_t start, cudaEvent_t stop, uint32_t* mirror, uint32_t* sink, uint32_t* ids) {
  // Size and schedule whole units so every candidate is rounded before timing.
  constexpr int steps_per_unit = Words > kLoads ? Words / kLoads : 1;
  const int threads = 32 * warps;
  int residency = 0;
  cudaFuncAttributes resources{};
  if constexpr (Local) {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &residency, spill_l1_local_kernel<Words, Serial>, threads, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&resources, spill_l1_local_kernel<Words, Serial>));
  } else {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &residency, spill_l1_global_kernel<Words, Serial>, threads, 0));
    CUDA_CHECK(cudaFuncGetAttributes(&resources, spill_l1_global_kernel<Words, Serial>));
  }
  std::printf("{\"context\":%d,\"arm\":\"%s\",\"warps\":%d,\"frame_bytes_per_thread\":%d,"
              "\"grid\":48,\"threads\":%d,\"smem_request_bytes\":0,\"reload_count\":128,\"stride_words\":1,"
              "\"active_ctas_per_sm\":%d,\"registers_per_thread\":%d,\"local_bytes\":%zu,"
              "\"static_shared_bytes\":%zu,\"max_threads_per_block\":%d,"
              "\"steps_per_schedule_unit\":%d",
              context, arm_name(arm), warps, Words * 4, threads, residency,
              resources.numRegs, resources.localSizeBytes, resources.sharedSizeBytes,
              resources.maxThreadsPerBlock, steps_per_unit);
  if constexpr (Local && !Serial) {
    int original_residency = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &original_residency, spill_reload_latency_kernel<Words, false>, threads, 0));
    std::printf(",\"original_lb_active_ctas_per_sm\":%d", original_residency);
  }
  std::vector<std::vector<uint32_t>> placements;
  const auto timed = schedule.time_point(
      256 / steps_per_unit, 1, (1 << 24) / steps_per_unit, warmup, samples, start, stop,
      [&]() { CUDA_CHECK(cudaMemset(ids, 0xff, kSms * sizeof(uint32_t))); },
      [&](int units) {
        const int steps = units * steps_per_unit;
        if constexpr (Local) {
          spill_l1_local_kernel<Words, Serial><<<kSms, threads>>>(sink, kLoads, 1, steps, ids);
        } else {
          spill_l1_global_kernel<Words, Serial><<<kSms, threads>>>(mirror, sink, kLoads, 1, steps, ids);
        }
      },
      [&]() {
        placements.emplace_back(kSms);
        CUDA_CHECK(cudaMemcpy(placements.back().data(), ids, kSms * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return static_cast<double>(ms) * 1e6;
      });
  std::printf(",\"kernel_steps\":%d,\"sm_ids\":[", timed.length * steps_per_unit);
  for (size_t i = 0; i < placements.size(); ++i) {
    std::printf("%s[", i ? "," : "");
    for (int cta = 0; cta < kSms; ++cta) {
      std::printf("%s%u", cta ? "," : "", placements[i][cta]);
    }
    std::printf("]");
  }
  std::printf("]}");
}

template <int Words>
static void reload_arm(LaunchSchedule& schedule, int context, Arm arm, int warps, int samples,
                       int warmup, cudaEvent_t start, cudaEvent_t stop, uint32_t* mirror,
                       uint32_t* sink, uint32_t* ids) {
  switch (arm) {
    case LB: run_reload<Words, true, false>(schedule, context, arm, warps, samples, warmup, start, stop, mirror, sink, ids); break;
    case LD: run_reload<Words, true, true>(schedule, context, arm, warps, samples, warmup, start, stop, mirror, sink, ids); break;
    case GB: run_reload<Words, false, false>(schedule, context, arm, warps, samples, warmup, start, stop, mirror, sink, ids); break;
    case GD: run_reload<Words, false, true>(schedule, context, arm, warps, samples, warmup, start, stop, mirror, sink, ids); break;
  }
}

static int run(int device, int samples, int warmup, LaunchSchedule& schedule) {
  if (require_gb10(device)) return 2;
  if (samples != (schedule.is_pilot() ? 3 : 15) || warmup != (schedule.is_pilot() ? 1 : 3)) {
    std::fprintf(stderr, "spill-l1-diagnostic sample or warmup count differs from registration\n");
    return 2;
  }
  const bool probe = static_cast<bool>(schedule.clock_probe);
  schedule.observed_target_ns = kPilotNs;
  std::printf("{\"samples\":%d,\"warmup\":%d,\"s\":[", samples, warmup);
  const double s_cycles_per_ns = run_s(schedule, samples, warmup);
  std::printf("\n],\"s_cycles_per_ns\":%.6f,\"reload\":[\n", s_cycles_per_ns);
  bool first = true;
  std::vector<size_t> stack_limits;
  for (int context = 1; context <= kContexts; ++context) {
    CUDA_CHECK(cudaDeviceReset());
    CUDA_CHECK(cudaSetDevice(device));
    size_t stack_limit = 0;
    CUDA_CHECK(cudaDeviceGetLimit(&stack_limit, cudaLimitStackSize));
    stack_limits.push_back(stack_limit);

    uint32_t *mirror = nullptr, *sink = nullptr, *ids = nullptr;
    CUDA_CHECK(cudaMalloc(&mirror, kSms * 320 * 4096ULL));
    if (reinterpret_cast<uintptr_t>(mirror) % 128) {
      std::fprintf(stderr, "Global mirror is not 128 B aligned\n");
      return 2;
    }
    CUDA_CHECK(cudaMalloc(&sink, kSms * 320 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ids, kSms * sizeof(uint32_t)));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    if (probe) schedule.clock_probe = [&]() { return 1e3 * measure_cycles_per_ns(start, stop); };
    for (int warps = 6; warps <= 10; ++warps) {
      for (int frame : kFrames) {
        for (int arm_index = 0; arm_index < 4; ++arm_index) {
          const auto arm = static_cast<Arm>((arm_index + context - 1) % 4);
          if (!first) std::printf(",\n");
          first = false;
          switch (frame) {
            case 4096: reload_arm<1024>(schedule, context, arm, warps, samples, warmup, start, stop, mirror, sink, ids); break;
            case 512: reload_arm<128>(schedule, context, arm, warps, samples, warmup, start, stop, mirror, sink, ids); break;
            case 128: reload_arm<32>(schedule, context, arm, warps, samples, warmup, start, stop, mirror, sink, ids); break;
          }
        }
      }
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(mirror));
    CUDA_CHECK(cudaFree(sink));
    CUDA_CHECK(cudaFree(ids));
  }
  schedule.clock_probe = nullptr;
  std::printf("\n],\"stack_limits\":[");
  for (size_t i = 0; i < stack_limits.size(); ++i) {
    std::printf("%s%zu", i ? "," : "", stack_limits[i]);
  }
  std::printf("]}\n");
  return 0;
}

// Untimed validation visits the same offsets using a materialized successor table.
// It reports every lane's final index and offset mismatches to the host.
template <int Words, bool Local, bool Serial>
__global__ void coverage_kernel(uint32_t* mirror, uint32_t* final, uint32_t* failures) {
  constexpr int steps = Words > kLoads ? Words / kLoads : 1;
  constexpr uint32_t mask = Words - 1;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t seed = ((tid >> 5) * 7u) & mask;
  uint32_t idx = seed;
  uint32_t bad = 0;
  volatile uint32_t loc[Local ? Words : 1];
  for (int i = 0; i < Words; ++i) {
    if constexpr (Local) loc[i] = (i + 1u) & mask;
    else mirror[mirror_offset<Words>(i)] = (i + 1u) & mask;
  }
  for (int s = 0; s < steps; ++s) {
    idx = __shfl_sync(0xffffffffu, idx, 0);
    const uint32_t base = idx;
    uint32_t accum = 0;
    for (int k = 0; k < kLoads; ++k) {
      const uint32_t word = Serial ? idx : (base + k) & mask;
      const uint32_t expected = (seed + s * kLoads + k) & mask;
      bad += word != expected;
      uint32_t value;
      if constexpr (Local) {
        value = loc[word];
      } else {
        const size_t offset = mirror_offset<Words>(word);
        const size_t expected_offset =
            (static_cast<size_t>(blockIdx.x) * blockDim.x + (tid / 32) * 32) * Words +
            expected * 32u + lane;
        bad += offset != expected_offset;
        value = mirror_load<Words>(mirror, word);
      }
      bad += value != ((expected + 1u) & mask);
      accum ^= value;
      if constexpr (Serial) idx = value & mask;
    }
    if constexpr (!Serial) idx = (base + kLoads + (accum & 1u)) & mask;
  }
  const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
  final[slot] = idx;
  failures[slot] = bad;
}

template <int Words>
static void coverage_frame(Arm arm, int threads, uint32_t* mirror,
                          uint32_t* final, uint32_t* failures) {
  switch (arm) {
    case LB: coverage_kernel<Words, true, false><<<kSms, threads>>>(mirror, final, failures); break;
    case LD: coverage_kernel<Words, true, true><<<kSms, threads>>>(mirror, final, failures); break;
    case GB: coverage_kernel<Words, false, false><<<kSms, threads>>>(mirror, final, failures); break;
    case GD: coverage_kernel<Words, false, true><<<kSms, threads>>>(mirror, final, failures); break;
  }
}

static int coverage(int device) {
  if (require_gb10(device)) return 2;
  uint32_t *mirror = nullptr, *final = nullptr, *failures = nullptr;
  CUDA_CHECK(cudaMalloc(&mirror, kSms * 320 * 4096ULL));
  CUDA_CHECK(cudaMalloc(&final, kSms * 320 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&failures, kSms * 320 * sizeof(uint32_t)));
  std::printf("{\"global_base_alignment_bytes\":%d,\"grid\":48,\"points\":[",
              reinterpret_cast<uintptr_t>(mirror) % 128 == 0 ? 128 : 0);
  bool first = true;
  for (int warps = 6; warps <= 10; ++warps) {
    const int threads = warps * 32;
    std::vector<uint32_t> indices(kSms * threads), errors(kSms * threads);
    for (int frame : kFrames) {
      for (Arm arm : {LB, GD, LD, GB}) {
        switch (frame) {
          case 4096: coverage_frame<1024>(arm, threads, mirror, final, failures); break;
          case 512: coverage_frame<128>(arm, threads, mirror, final, failures); break;
          case 128: coverage_frame<32>(arm, threads, mirror, final, failures); break;
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(indices.data(), final, indices.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(errors.data(), failures, errors.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        unsigned mismatches = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
          mismatches += errors[i];
          mismatches += indices[i] != ((i % threads / 32) * 7u) % (frame / 4);
        }
        std::printf("%s{\"arm\":\"%s\",\"warps\":%d,\"frame_bytes_per_thread\":%d,"
                    "\"threads_checked\":%zu,\"steps\":%d,\"mismatches\":%u,\"final_indices\":[",
                    first ? "" : ",", arm_name(arm), warps, frame, indices.size(),
                    frame == 4096 ? 8 : 1, mismatches);
        first = false;
        for (int warp = 0; warp < warps; ++warp) {
          std::printf("%s%u", warp ? "," : "", indices[warp * 32]);
        }
        std::printf("]}");
      }
    }
  }
  CUDA_CHECK(cudaFree(mirror));
  CUDA_CHECK(cudaFree(final));
  CUDA_CHECK(cudaFree(failures));
  std::printf("]}\n");
  return 0;
}

}  // namespace spill_l1
