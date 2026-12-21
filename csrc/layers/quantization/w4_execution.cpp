#include "w4_execution.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include "w4_marlin_adapter.hpp"
#include <stdexcept>
#include <cstdlib>
#include <infini/rt/device_guard.h>
#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace infinilm::quantization {
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;
using infinilm::runtime::DataType;
namespace {
void require(bool ok, const char *msg) {
    if (!ok) {
        throw std::invalid_argument(msg);
    }
}
} // namespace
W4Execution::W4Execution(Runtime &runtime, const ParamsMap &raw, const ParamsMap &prepared,
                         size_t k, size_t n, int scheme, int group, bool full)
    : owner_(runtime.shared_from_this()), raw_leases_(raw), weight_(prepared.at("qweight")),
      scales_(prepared.at("scales")), zeros_(prepared.at("qzeros")), gidx_(prepared.at("g_idx")),
      perm_(prepared.at("perm")), bias_(prepared.count("bias") ? prepared.at("bias") : Tensor()),
      empty_bias_(prepared.at("empty_bias")), k_(k), n_(n), scheme_(scheme), group_(group), full_(full) {}
std::shared_ptr<const W4Execution> W4Execution::prepare(Runtime &runtime, const ParamsMap &raw,
                                                        const nlohmann::json &config, int split_dim, bool retained_global_scale_table,
                                                        std::optional<int64_t> expected_non_desc_group_offset) {
    // Adapter completes its final stream fence before returning. All map copies,
    // pointer binding and allocation below are still private and may throw.
    if (runtime.device().type() == infinilm::runtime::Device::Type::kMetax) {
        const auto meta = w4_detail::validate_metadata(runtime, raw, config, split_dim, retained_global_scale_table);
        require(meta.scheme == 1 && !meta.desc && meta.full &&
                    raw.at("scales")->dtype() == DataType::kFloat16,
                "MetaX initial binding requires canonical FP16 GPTQ without activation order");
        require(split_dim != 1 || !expected_non_desc_group_offset || *expected_non_desc_group_offset == 0,
                "MetaX initial GPTQ binding does not support row tensor parallelism");
        std::vector<int32_t> ids(meta.k);
        auto index = w4_detail::contiguous(runtime, raw.at("g_idx"));
        try {
            runtime.memcpyD2H(ids.data(), index->data(), ids.size() * sizeof(int32_t));
            runtime.syncStream();
        } catch (...) {
            w4_detail::drain_or_terminate(runtime);
            throw;
        }
        for (size_t i = 0; i < ids.size(); ++i)
            require(ids[i] == int32_t(meta.group == -1 ? 0 : i / meta.group),
                    "MetaX initial GPTQ binding requires canonical local g_idx");
        ParamsMap prepared;
        for (const auto &entry : raw) prepared[entry.first] = w4_detail::contiguous(runtime, entry.second);
        prepared["perm"] = Tensor::empty(runtime, {0}, DataType::kInt32);
        prepared["empty_bias"] = Tensor::empty(runtime, {0}, DataType::kFloat16);
        runtime.syncStream();
        return std::shared_ptr<const W4Execution>(new W4Execution(runtime, raw, prepared,
            meta.k, meta.n, meta.scheme, meta.group, meta.full));
    }
    auto result = prepare_w4_marlin(runtime, raw, config, split_dim, retained_global_scale_table, expected_non_desc_group_offset);
    return std::shared_ptr<const W4Execution>(new W4Execution(runtime, raw, result.params,
                                                              result.k, result.n, result.scheme, result.group, result.full));
}
Tensor W4Execution::forward(Runtime &runtime, const Tensor &input, bool has_bias, float alpha) const {
    runtime.assertOwnerThread();
    auto owner = owner_.lock();
    require(owner && owner.get() == &runtime, "W4 binding belongs to a different or expired Runtime");
    require(input && input->ndim() > 0 && input->shape().back() == k_ && input->device() == runtime.device() && input->dtype() == scales_->dtype(), "W4 input differs from fixed binding");
    require(!has_bias || bool(bias_), "W4 binding has no bias");
    if (runtime.device().type() == infinilm::runtime::Device::Type::kMetax)
        require(runtime.graphCaptureState() == infinilm::execution::graph::GraphManager::CaptureState::kInactive,
                "MetaX initial W4 binding is eager-only");
    Tensor a, output;
    try {
        a = w4_detail::contiguous(runtime, input);
        auto shape = a->shape();
        shape.back() = n_;
        output = Tensor::empty(runtime, shape, a->dtype());
        const size_t m = a->numel() / k_;
        const auto out_view = output->view({m, n_});
        const auto a_view = a->view({m, k_});
        if (runtime.device().type() == infinilm::runtime::Device::Type::kMetax) {
            require(runtime.graphCaptureState() == infinilm::execution::graph::GraphManager::CaptureState::kInactive,
                    "MetaX initial W4 binding is eager-only");
            using Kernel = int (*)(const void *, const void *, const void *, const void *, const void *,
                                   void *, int, int, int, int, float, void *);
            static const Kernel kernel = [] {
#ifdef _WIN32
                throw std::runtime_error("MetaX GPTQ plugin requires a POSIX runtime");
                return Kernel{};
#else
                const auto *path = std::getenv("INFINILM_METAX_GPTQ_LIBRARY");
                if (!path) throw std::runtime_error("INFINILM_METAX_GPTQ_LIBRARY is required");
                void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
                if (!library) throw std::runtime_error(dlerror());
                auto fn = reinterpret_cast<Kernel>(dlsym(library, "infinilm_metax_gptq_v1"));
                if (!fn) throw std::runtime_error("MetaX GPTQ plugin ABI is missing");
                return fn;
#endif
            }();
            require(m && m <= INT32_MAX && k_ <= INT32_MAX && n_ <= INT32_MAX &&
                        m <= INT32_MAX / k_ && m <= INT32_MAX / n_ &&
                        k_ / 8 <= INT32_MAX / n_, "MetaX GPTQ shape overflow");
            infini::rt::DeviceGuard device_guard{runtime.device().type(), runtime.device().index()};
            const int status = kernel(a->data(), weight_->data(), zeros_->data(), scales_->data(),
                has_bias ? bias_->data() : nullptr, output->data(), int(m), int(k_), int(n_),
                group_ == -1 ? int(k_) : group_, alpha, reinterpret_cast<void *>(runtime.stream()));
            if (status) throw std::runtime_error("MetaX GPTQ kernel launch failed: " + std::to_string(status));
            return output;
        }
        infinilm::execution::submit<infini::ops::W4MarlinGemm>(
            runtime, infinilm::execution::RecordingPolicy::HostOnly,
            infini::ops::Config::Automatic(), a_view, weight_, scales_, zeros_,
            gidx_, perm_, has_bias ? bias_ : empty_bias_,
            static_cast<int64_t>(scheme_), static_cast<int64_t>(group_), full_, alpha, out_view);
        return output;
    } catch (...) {
        w4_detail::drain_or_terminate(runtime);
        throw;
    }
}
Tensor W4Execution::forward_allreduce(Runtime &runtime, const Tensor &input, bool has_bias,
                                      infinicclComm_t communicator, float alpha) const {
    runtime.assertOwnerThread();
    auto owner = owner_.lock();
    require(owner && owner.get() == &runtime, "W4 binding belongs to a different or expired Runtime");
    require(!has_bias || bool(bias_), "W4 binding has no bias");
    Tensor output;
    try {
        output = forward(runtime, input, false, alpha);
        infinilm::engine::distributed::allreduce_(runtime, output, output, infinicclSum, communicator);
        if (has_bias) {
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), output, bias_, output);
            INFINILM_TRACE_OP(Add, output);
        }
        return output;
    } catch (...) {
        w4_detail::drain_or_terminate(runtime);
        throw;
    }
}
} // namespace infinilm::quantization
