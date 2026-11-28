// The SM clock measured inside a kernel (decision U3 of phase 08): clock64() against %globaltimer.
// %globaltimer has no intrinsic, hence the only inline PTX of the project (asm volatile).
#pragma once

#include "gpu/bench/bench_kernels.hpp"

namespace sbmc::gpu::bench {

__device__ __forceinline__ unsigned long long global_timer_ns() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}

// Thread 0 of the block reads the timer, then the clock.
struct ClockProbe {
  long long clock_begin = 0;
  unsigned long long ns_begin = 0;

  __device__ __forceinline__ void begin() {
    if (threadIdx.x == 0) {
      ns_begin = global_timer_ns();
      clock_begin = clock64();
    }
  }

  // After every thread of the block: the clock, then the timer, written to clocks[blockIdx.x].
  __device__ __forceinline__ void end(BlockClock* clocks) const {
    __syncthreads();
    if (threadIdx.x == 0) {
      const long long clock_end = clock64();
      const unsigned long long ns_end = global_timer_ns();
      clocks[blockIdx.x] = BlockClock{clock_begin, clock_end, ns_begin, ns_end};
    }
  }
};

}  // namespace sbmc::gpu::bench
