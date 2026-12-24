#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/volumes/volume_stack.h> through the Psycles::luisa target."
#endif

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/local.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend {

inline constexpr std::uint32_t invalid_volume_identity =
    ~std::uint32_t{0u};
inline constexpr std::uint32_t maximum_volume_stack_size = 32u;
inline constexpr std::uint32_t volume_sample_none = 0u;
inline constexpr std::uint32_t volume_sample_distance =
    1u << 0u;
inline constexpr std::uint32_t volume_sample_equiangular =
    1u << 1u;
inline constexpr std::uint32_t volume_sample_mis =
    volume_sample_distance | volume_sample_equiangular;
inline constexpr luisa::float3 camera_volume_probe_direction{
    0.0f, 0.0f, 1.0f};

struct VolumeStackEntry {
    luisa::compute::UInt object;
    luisa::compute::UInt shader;
    luisa::compute::UInt surface_tag;
    luisa::compute::UInt parameter_block;
    luisa::compute::UInt instance_id;
    luisa::compute::UInt sample_method;
    luisa::compute::Bool valid;

    [[nodiscard]] static VolumeStackEntry none() noexcept;
};

// Device-local path state with Cycles' volume-stack transition semantics.
// storage_size includes the mandatory SHADER_NONE terminator, so at most
// storage_size - 1 media can be active.
class VolumeStack {

  public:
    using EntryPredicate = std::function<
        luisa::compute::Bool(const VolumeStackEntry &)>;

  private:
    std::size_t _storage_size;
    // Small stacks keep every slot in SSA registers and leave the Local<T>
    // optionals disengaged so XIR never emits a zero-initialized local alloca.
    // Larger stacks retain the dynamically indexed Local<T> arrays.
    std::optional<luisa::compute::Local<luisa::uint4>> _identity;
    std::optional<luisa::compute::Local<luisa::uint>> _instances;
    std::optional<luisa::compute::Local<luisa::uint>> _sample_methods;
    luisa::vector<luisa::compute::UInt4> _ssa_identity;
    luisa::vector<luisa::compute::UInt> _ssa_instances;
    luisa::vector<luisa::compute::UInt> _ssa_sample_methods;
    luisa::compute::UInt _count;

    [[nodiscard]] bool _ssa_mode() const noexcept {
        return !_ssa_identity.empty();
    }
    void _write(
        luisa::compute::UInt index,
        const VolumeStackEntry &entry) noexcept;
    [[nodiscard]] VolumeStackEntry _read(
        luisa::compute::UInt index) const noexcept;
    [[nodiscard]] luisa::compute::UInt4 _read_identity(
        luisa::compute::UInt index) const noexcept;
    [[nodiscard]] luisa::compute::UInt _read_object(
        luisa::compute::UInt index) const noexcept;
    [[nodiscard]] luisa::compute::UInt _read_instance_id(
        luisa::compute::UInt index) const noexcept;
    [[nodiscard]] luisa::compute::UInt _read_sample_method(
        luisa::compute::UInt index) const noexcept;
    [[nodiscard]] luisa::compute::Bool _contains_pair(
        luisa::compute::UInt object,
        luisa::compute::UInt shader) const noexcept;
    [[nodiscard]] luisa::compute::Bool _contains_object(
        luisa::compute::UInt object) const noexcept;
    void _append(
        const VolumeStackEntry &entry,
        luisa::compute::Bool active,
        luisa::compute::Bool duplicate) noexcept;
    void _exit(
        luisa::compute::UInt object,
        luisa::compute::UInt shader,
        luisa::compute::Bool active) noexcept;

    friend class VolumeStackCameraInitializer;

  public:
    explicit VolumeStack(std::size_t storage_size) noexcept;

    VolumeStack(const VolumeStack &) = delete;
    VolumeStack(VolumeStack &&) = delete;
    VolumeStack &operator=(const VolumeStack &) = delete;
    VolumeStack &operator=(VolumeStack &&) = delete;

    [[nodiscard]] std::size_t storage_size() const noexcept;
    [[nodiscard]] std::size_t maximum_entries() const noexcept;
    [[nodiscard]] luisa::compute::UInt count() const noexcept;
    [[nodiscard]] luisa::compute::Bool empty() const noexcept;
    // Exact Cycles volume_stack_sample_method reduction. The method is a
    // two-bit set of available estimators, so heterogeneous authored policies
    // compose without depending on stack order.
    [[nodiscard]] luisa::compute::UInt
    sample_method() const noexcept;
    [[nodiscard]] VolumeStackEntry entry(
        luisa::compute::UInt index) const noexcept;
    // Device-side existential reduction over active entries. The host stack
    // capacity affects local-storage size only; it must never clone the
    // predicate body once per possible entry into the shader AST.
    [[nodiscard]] luisa::compute::Bool any(
        const EntryPredicate &predicate) const noexcept;

    void clear() noexcept;
    void initialize_background(
        const VolumeStackEntry &entry,
        luisa::compute::Bool active) noexcept;
    // A miss may retain only the world entry. Object volumes are closed
    // manifolds; keeping leaked object entries to infinity creates the same
    // artifacts that Cycles' volume_stack_clean() explicitly prevents.
    void clean_for_background(
        bool keep_background) noexcept;
    // The selected material describes one medium on the negative side
    // of the interface. An ordinary non-boundary surface inherits the
    // incoming medium, even when the material itself has no volume.
    void assign_medium(const VolumeStackEntry &entry,
                       luisa::compute::Bool has_boundary,
                       luisa::compute::Bool negative_side) noexcept;
    void cross_boundary(
        const VolumeStackEntry &entry,
        luisa::compute::Bool back_facing,
        luisa::compute::Bool has_volume,
        luisa::compute::Bool transmitted) noexcept;
    void copy_from(const VolumeStack &source) noexcept;
};

// Camera rays require a one-time +Z probe to discover enclosing media.
// Front-facing hits mark objects entered by the probe; a back-facing hit with
// no preceding front hit means that the camera started inside that object.
class VolumeStackCameraInitializer {

  private:
    VolumeStack &_stack;
    std::size_t _enclosed_storage_size;
    std::optional<luisa::compute::Local<luisa::uint>> _enclosed_objects;
    luisa::vector<luisa::compute::UInt> _ssa_enclosed_objects;
    luisa::compute::UInt _enclosed_count;

    [[nodiscard]] bool _ssa_mode() const noexcept {
        return !_ssa_enclosed_objects.empty();
    }
    [[nodiscard]] luisa::compute::UInt _read_enclosed_object(
        luisa::compute::UInt index) const noexcept;
    void _write_enclosed_object(
        luisa::compute::UInt index,
        luisa::compute::UInt value) noexcept;
    [[nodiscard]] luisa::compute::Bool _was_entered(
        luisa::compute::UInt object) const noexcept;

  public:
    explicit VolumeStackCameraInitializer(
        VolumeStack &stack,
        std::size_t enclosed_storage_size =
            maximum_volume_stack_size) noexcept;

    VolumeStackCameraInitializer(
        const VolumeStackCameraInitializer &) = delete;
    VolumeStackCameraInitializer(
        VolumeStackCameraInitializer &&) = delete;
    VolumeStackCameraInitializer &operator=(
        const VolumeStackCameraInitializer &) = delete;
    VolumeStackCameraInitializer &operator=(
        VolumeStackCameraInitializer &&) = delete;

    [[nodiscard]] luisa::compute::UInt
    enclosed_count() const noexcept;
    [[nodiscard]] luisa::compute::Bool can_continue(
        luisa::compute::UInt step) const noexcept;
    void observe(
        const VolumeStackEntry &entry,
        luisa::compute::Bool back_facing,
        luisa::compute::Bool has_volume) noexcept;
};

}// namespace psycles::luisa_backend
