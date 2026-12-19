// G9 planning and tuning. The engine supplies checked parameters and the selected device.
#include "gpu/sb_bmma.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <string>
#include <string_view>

#include <sbmc/error.hpp>

#include "gpu/check.hpp"

namespace sbmc::gpu {
namespace {

[[noreturn]] void reject(const std::string& reason) {
  throw InvalidArgument(std::string(BmmaProduct::kRun) + ": " + reason);
}

int loaded_version() {
  return detail::sb_bmma_loaded_version();
}

}  // namespace

std::vector<int> sb_bmma_candidates(int replicas, int sass_version) {
  if (replicas < 1) {
    throw InvalidArgument("sb_bmma_candidates: replicas = " + std::to_string(replicas) +
                          " must be at least 1");
  }
  std::vector<int> result;
  for (int k = 0; k < kSbBmmaConfigCount; ++k) {
    if (kSbBmmaConfigs[k].form == BmmaForm::k128 || sass_version >= 80) {
      result.push_back(k);
    }
  }
  return result;
}

void BmmaProduct::check_options(const SbGpuOptions& options, const SbParams&) {
  const int k = options.bmma_config;
  if (k < -1 || k >= kSbBmmaConfigCount) {
    reject("bmma_config = " + std::to_string(k) + " is outside [-1, 3]");
  }
}

BmmaProduct::Plan BmmaProduct::check_instance(const Instance& inst, const SbGpuOptions& options) {
  // G4 already checks weights before completeness and needs no additional total_weight.
  SbGpuOptions one;
  one.bit_encoding = SbBitEncoding::one_bit;
  try {
    BitsProduct::check_instance(inst, one);
  } catch (const InvalidArgument& error) {
    reject(std::string(error.what()).substr(std::string_view(BitsProduct::kRun).size() + 2));
  }
  return {options.device, options.bmma_config};
}

void BmmaProduct::check_device(int device) {
  int major = 0, minor = 0;
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  if (major * 10 + minor < 75) {
    reject("BMMA kernels need compute capability 7.5 or newer; device " + std::to_string(device) +
           " has compute capability " + std::to_string(major) + "." + std::to_string(minor));
  }
}

std::int64_t BmmaProduct::device_bytes(const Plan& plan, std::int64_t n_pad, int replicas,
                                       int steps) {
  // Finish (h1) here: the engine has made plan.device current under its guard. This
  // is the first hook with both the plan and the correct binary, before the size check.
  if (plan.config >= 0 && kSbBmmaConfigs[plan.config].form == BmmaForm::k256) {
    const int sass = loaded_version();
    if (sass < 80) {
      reject(std::string("bmma_config ") + kSbBmmaConfigs[plan.config].name +
             " needs sm_80 or newer code; device " + std::to_string(plan.device) + " runs sm_" +
             std::to_string(sass) + " code");
    }
  }
  return sb_bits_device_bytes(n_pad, replicas, steps, SbBitEncoding::one_bit);
}

BmmaProduct::BmmaProduct(const Instance& inst, const Plan& plan, std::int64_t n_pad, int replicas,
                         const SbGpuOptions&, std::span<const std::int8_t> dense_rows,
                         cudaStream_t stream)
    : j_(upload_bits_j(inst, n_pad, SbBitEncoding::one_bit, dense_rows)),
      bits_(static_cast<std::size_t>(replicas) * static_cast<std::size_t>(n_pad / 32)),
      stream_(stream),
      replicas_(replicas),
      forced_(plan.config),
      sass_(loaded_version()) {}

void BmmaProduct::prepare(const S* s, F* f) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  chosen_ = forced_;
  if (forced_ < 0) {
    const auto choices = sb_bmma_candidates(replicas_, sass_);
    candidates_ = static_cast<int>(choices.size());
    EventTimer timer;
    double best = std::numeric_limits<double>::infinity();
    int selected = choices.front();
    for (int k : choices) {
      chosen_ = k;
      run(s, f);
      for (int rep = 0; rep < 3; ++rep) {
        timer.start(stream_);
        run(s, f);
        timer.stop(stream_);
        const double elapsed = timer.elapsed_ms();
        if (elapsed < best) {
          best = elapsed;
          selected = k;
        }
      }
    }
    chosen_ = selected;
  }
  tuning_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void BmmaProduct::run(const S* s, F* f) const {
  detail::launch_sb_bits_pack(s, bits_.data(), j_.n_pad, replicas_, stream_);
  detail::launch_sb_bmma_field(chosen_, sass_, j_, bits_.data(), f, replicas_, stream_);
}

SbGpuReport BmmaProduct::report() const {
  return {"bmma_b1", kSbBmmaConfigs[chosen_].name, candidates_, chosen_, tuning_ms_};
}

}  // namespace sbmc::gpu
