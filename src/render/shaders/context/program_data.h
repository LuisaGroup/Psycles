#pragma once

#include "scene_image.h"
#include "../../../platform/dsl.h"
#include "../../schedule/memory/vt/udim_image.h"

#include <psycles/compiler/svm/scene.h>
#include <psycles/compiler/svm/object_scene.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {

template <typename T>
struct BankedSvmBuffer {
    using element_type = T;
    Buffer<T> primary;
    std::vector<Buffer<T>> additional;

    BankedSvmBuffer() = default;
    BankedSvmBuffer(Buffer<T> &&buffer) noexcept : primary{std::move(buffer)} {}
    BankedSvmBuffer &operator=(Buffer<T> &&buffer) noexcept {
        primary = std::move(buffer);
        additional.clear();
        return *this;
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return static_cast<bool>(primary);
    }
    [[nodiscard]] const Buffer<T> *contiguous() const noexcept {
        return additional.empty() ? &primary : nullptr;
    }
    [[nodiscard]] std::size_t total_size() const noexcept {
        std::size_t n = primary ? primary.size() : 0u;
        for (const auto &part : additional) { n += part.size(); }
        return n;
    }
    [[nodiscard]] std::size_t size_bytes() const noexcept {
        return total_size() * sizeof(T);
    }
    [[nodiscard]] auto read(Expr<luisa::uint> index) const noexcept {
        if (additional.empty()) { return primary->read(index); }
        using Result = decltype(primary->read(index));
        Result result;
        const auto capacity = primary.size();
        const auto cap_u = static_cast<luisa::uint>(capacity);
        $if (index < cap_u) {
            result = primary->read(index);
        };
        for (std::size_t i = 0u; i < additional.size(); ++i) {
            const auto &part = additional[i];
            const UInt local = index - static_cast<luisa::uint>((i + 1u) * capacity);
            $if (local < static_cast<luisa::uint>(part.size())) {
                result = part->read(local);
            };
        }
        return result;
    }
};

// Transactional host/device image of Cycles' native scene-wide SVM program.
// `material_shader_indices` is required only for renderer-authored scenes that
// lack Blender's source index; Blender bundles preserve their exact
// Scene::shaders identity. Resources remain typed and separately indexed just
// as in Cycles DeviceScene.
struct CyclesSvmGeometryRuntime {
    CyclesSvmGeometrySceneImage image;
    BankedSvmBuffer<compiler::cycles_svm::AttributeMap> attribute_map_buffer;
    BankedSvmBuffer<float> attribute_float_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float2> attribute_float2_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float3> attribute_float3_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float4> attribute_float4_buffer;
    BankedSvmBuffer<compiler::cycles_svm::uchar4> attribute_uchar4_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_normal> attribute_normal_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float3> triangle_vertex_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float4> curve_key_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float4> point_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_uint3> triangle_index_buffer;
    BankedSvmBuffer<luisa::uint> triangle_shader_buffer;
    BankedSvmBuffer<compiler::cycles_svm::KernelCurve> curve_buffer;
    BankedSvmBuffer<CyclesSvmVolumeGridGpu> volume_grid_buffer;
    BankedSvmBuffer<float> volume_voxel_buffer;
    // Immutable geometry initialized directly in mapped host memory.
    std::uint64_t host_backed_bytes{};
    std::uint64_t host_backing_credit{};
    std::uint64_t host_mapped_tables{};
};

struct CyclesSvmObjectRuntime {
    using Record = compiler::cycles_svm::KernelObject;
    CyclesSvmObjectSceneImage image;
    Buffer<Record> object_buffer;
    std::vector<Buffer<Record>> additional_object_buffers;
    Buffer<luisa::uint> object_flag_buffer;

    [[nodiscard]] const Buffer<Record> *contiguous_objects() const noexcept {
        return additional_object_buffers.empty() ? &object_buffer : nullptr;
    }
    // Keep the 32-bit Cycles object index (including holes and OBJECT_NONE)
    // unchanged outside the read itself. Single-buffer programs use the
    // original direct load, including the lazy attribute/transform callables.
    template<typename F>
    [[nodiscard]] auto with_object(Expr<luisa::uint> index, F &&load) const noexcept {
        if (additional_object_buffers.empty()) { return load(object_buffer, index); }
        using Result = decltype(load(object_buffer, index));
        Result result;
        const auto capacity = static_cast<luisa::uint>(object_buffer.size());
        $if ((index < capacity) | (index == ~luisa::uint{0u})) {
            result = load(object_buffer, index);
        };
        for (std::size_t i = 0u; i < additional_object_buffers.size(); ++i) {
            const auto &part = additional_object_buffers[i];
            const UInt local = index - static_cast<luisa::uint>((i + 1u) * capacity);
            $if (local < static_cast<luisa::uint>(part.size())) {
                result = load(part, local);
            };
        }
        return result;
    }
    [[nodiscard]] Var<Record> read_object(Expr<luisa::uint> index) const noexcept;
    void upload_objects(Stream &stream, std::uint64_t &queued_bytes) noexcept;
    void update_objects(Stream &stream) noexcept;
};

struct CyclesSvmNishitaImageRuntime {
    compiler::cycles_svm::NishitaImageBinding parameters;
    std::uint32_t texture_slot{};
};

struct CyclesSvmRuntime {
    compiler::cycles_svm::CompiledShaderTable compilation;
    // Exact Cycles Scene::dscene.data.kernel_features projection consumed as
    // a host/JIT specialization constant. Shader features are known at
    // compilation; geometry features are added transactionally at finalization.
    std::uint32_t kernel_features{};
    compiler::cycles_svm::ObjectIdentityPlan object_identities;
    compiler::cycles_svm::ParticleTableImage particles;
    std::map<contract::MaterialId, std::uint32_t>
        material_shader_indices;
    luisa::vector<CyclesSvmImageBindingGpu> image_bindings;
    UdimImageLayout udim;
    std::optional<Buffer<luisa::uint2>> udim_lookup;
    // Cycles SkyLoader resources occupy the same logical image-handle table
    // as exported images, but are generated from immutable node parameters.
    // Their bindless slots are assigned once during scene construction and
    // never alias a scene ImageId.
    std::vector<CyclesSvmNishitaImageRuntime> nishita_images;
    luisa::vector<CyclesSvmParticleGpu> particle_records;
    std::optional<Buffer<luisa::uint>> word_buffer;
    std::deque<Buffer<luisa::uint>> jit_lut_buffers;
    std::optional<Buffer<compiler::cycles_svm::KernelShader>>
        kernel_shader_buffer;
    std::vector<luisa::uint> shadow_only_skip;
    std::optional<Buffer<luisa::uint>> shadow_only_skip_buffer;
    std::optional<Buffer<float>> ies_buffer;
    std::optional<Buffer<CyclesSvmImageBindingGpu>>
        image_binding_buffer;
    std::optional<Buffer<CyclesSvmParticleGpu>> particle_buffer;
    bool has_dispersive_materials{false};
    std::vector<float> dispersion_abbe_values;
    std::optional<Buffer<float>> dispersion_abbe_buffer;
    // Null is the only pre-finalization state. The complete typed image is
    // installed atomically after displacement has fixed the final geometry.
    std::unique_ptr<CyclesSvmGeometryRuntime> geometry;
    std::unique_ptr<CyclesSvmObjectRuntime> objects;
};

}// namespace psycles::luisa_backend::detail
