#include <psycles/render/volumes/volume_stack.h>

#include <algorithm>
#include <cstdlib>

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

// Default threshold keeps up to 2 active entries (3 storage slots including
// the mandatory terminator) in registers. 0 disables SSA mode for A/B tests.
[[nodiscard]] std::uint32_t parse_volume_stack_ssa_max_entries() noexcept {
    const auto *raw = std::getenv("PSYCLES_VOLUME_STACK_SSA_MAX_ENTRIES");
    if (raw == nullptr || *raw < '0' || *raw > '9') {
        return 2u;
    }
    char *end = nullptr;
    const auto parsed = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0') {
        return 2u;
    }
    return parsed > 4ul ? 4u : static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] std::uint32_t volume_stack_ssa_max_entries() noexcept {
    static const auto limit = parse_volume_stack_ssa_max_entries();
    return limit;
}

}// namespace

VolumeStackEntry VolumeStackEntry::none() noexcept {
    return {
        .object = invalid_volume_identity,
        .shader = invalid_volume_identity,
        .surface_tag = invalid_volume_identity,
        .parameter_block = 0u,
        .instance_id = invalid_volume_identity,
        .sample_method = volume_sample_none,
        .valid = false};
}

VolumeStack::VolumeStack(
    std::size_t storage_size) noexcept
    : _storage_size{
          std::clamp(
              storage_size,
              std::size_t{1u},
              static_cast<std::size_t>(
                  maximum_volume_stack_size))},
      _count{0u} {
    const auto ssa_limit = volume_stack_ssa_max_entries();
    if (ssa_limit != 0u && maximum_entries() <= ssa_limit) {
        const auto slots = std::max<std::size_t>(1u, maximum_entries());
        _ssa_identity.reserve(slots);
        _ssa_instances.reserve(slots);
        _ssa_sample_methods.reserve(slots);
        for (std::size_t i = 0u; i < slots; ++i) {
            _ssa_identity.emplace_back(make_uint4(
                invalid_volume_identity,
                invalid_volume_identity,
                invalid_volume_identity,
                0u));
            _ssa_instances.emplace_back(invalid_volume_identity);
            _ssa_sample_methods.emplace_back(volume_sample_none);
        }
        return;
    }
    _identity.emplace(_storage_size);
    _instances.emplace(_storage_size);
    _sample_methods.emplace(_storage_size);
    _write(0u, VolumeStackEntry::none());
}

std::size_t VolumeStack::storage_size() const noexcept {
    return _storage_size;
}

std::size_t VolumeStack::maximum_entries() const noexcept {
    return _storage_size - 1u;
}

UInt VolumeStack::count() const noexcept {
    return _count;
}

Bool VolumeStack::empty() const noexcept {
    return _count == 0u;
}

UInt4 VolumeStack::_read_identity(UInt index) const noexcept {
    if (_ssa_mode()) {
        if (_ssa_identity.size() == 1u) {
            return _ssa_identity[0u];
        }
        UInt4 result = _ssa_identity[0u];
        for (std::size_t s = 1u; s < _ssa_identity.size(); ++s) {
            result = select(
                result,
                _ssa_identity[s],
                index == static_cast<std::uint32_t>(s));
        }
        return result;
    }
    return (*_identity).read(index);
}

UInt VolumeStack::_read_instance_id(UInt index) const noexcept {
    if (_ssa_mode()) {
        if (_ssa_instances.size() == 1u) {
            return _ssa_instances[0u];
        }
        UInt result = _ssa_instances[0u];
        for (std::size_t s = 1u; s < _ssa_instances.size(); ++s) {
            result = select(
                result,
                _ssa_instances[s],
                index == static_cast<std::uint32_t>(s));
        }
        return result;
    }
    return (*_instances).read(index);
}

UInt VolumeStack::_read_object(UInt index) const noexcept {
    if (_ssa_mode()) {
        if (_ssa_identity.size() == 1u) {
            return _ssa_identity[0u].x;
        }
        UInt result = _ssa_identity[0u].x;
        for (std::size_t s = 1u; s < _ssa_identity.size(); ++s) {
            result = select(
                result,
                _ssa_identity[s].x,
                index == static_cast<std::uint32_t>(s));
        }
        return result;
    }
    return (*_identity).read(index).x;
}

UInt VolumeStack::_read_sample_method(UInt index) const noexcept {
    if (_ssa_mode()) {
        if (_ssa_sample_methods.size() == 1u) {
            return _ssa_sample_methods[0u];
        }
        UInt result = _ssa_sample_methods[0u];
        for (std::size_t s = 1u; s < _ssa_sample_methods.size(); ++s) {
            result = select(
                result,
                _ssa_sample_methods[s],
                index == static_cast<std::uint32_t>(s));
        }
        return result;
    }
    return (*_sample_methods).read(index);
}

void VolumeStack::_write(
    UInt index,
    const VolumeStackEntry &entry) noexcept {
    if (_ssa_mode()) {
        const auto identity = make_uint4(
            entry.object,
            entry.shader,
            entry.surface_tag,
            entry.parameter_block);
        if (_ssa_identity.size() == 1u) {
            _ssa_identity[0u] = identity;
            _ssa_instances[0u] = entry.instance_id;
            _ssa_sample_methods[0u] = entry.sample_method;
            return;
        }
        for (std::size_t s = 0u; s < _ssa_identity.size(); ++s) {
            const auto mask =
                index == static_cast<std::uint32_t>(s);
            _ssa_identity[s] =
                select(_ssa_identity[s], identity, mask);
            _ssa_instances[s] =
                select(_ssa_instances[s], entry.instance_id, mask);
            _ssa_sample_methods[s] =
                select(_ssa_sample_methods[s], entry.sample_method, mask);
        }
        return;
    }
    (*_identity).write(
        index,
        make_uint4(
            entry.object,
            entry.shader,
            entry.surface_tag,
            entry.parameter_block));
    (*_instances).write(index, entry.instance_id);
    (*_sample_methods).write(index, entry.sample_method);
}

VolumeStackEntry VolumeStack::_read(
    UInt index) const noexcept {
    const auto identity = _read_identity(index);
    return {
        .object = identity.x,
        .shader = identity.y,
        .surface_tag = identity.z,
        .parameter_block = identity.w,
        .instance_id = _read_instance_id(index),
        .sample_method =
            _read_sample_method(index),
        .valid =
            identity.y != invalid_volume_identity};
}

VolumeStackEntry VolumeStack::entry(
    UInt index) const noexcept {
    const auto valid = index < _count;
    const auto safe_index =
        select(0u, index, valid);
    const auto value = _read(safe_index);
    const auto none = VolumeStackEntry::none();
    return {
        .object =
            select(none.object, value.object, valid),
        .shader =
            select(none.shader, value.shader, valid),
        .surface_tag = select(
            none.surface_tag,
            value.surface_tag,
            valid),
        .parameter_block = select(
            none.parameter_block,
            value.parameter_block,
            valid),
        .instance_id = select(
            none.instance_id,
            value.instance_id,
            valid),
        .sample_method = select(
            none.sample_method,
            value.sample_method,
            valid),
        .valid = valid & value.valid};
}

Bool VolumeStack::any(
    const EntryPredicate &predicate) const noexcept {
    Bool result = false;
    UInt index = 0u;
    $while((index < _count) & !result) {
        result |= predicate(_read(index));
        index += 1u;
    };
    return result;
}

UInt VolumeStack::sample_method() const noexcept {
    UInt method = volume_sample_none;
    UInt index = 0u;
    $while(index < _count) {
        const auto entry_method =
            _read_sample_method(index);
        method |= entry_method;
        index += 1u;
    };
    return method;
}

Bool VolumeStack::_contains_pair(
    UInt object,
    UInt shader) const noexcept {
    Bool found = false;
    UInt index = 0u;
    $while((index < _count) & !found) {
        const auto identity = _read_identity(index);
        found =
            (identity.x == object) &
            (identity.y == shader);
        index += 1u;
    };
    return found;
}

Bool VolumeStack::_contains_object(
    UInt object) const noexcept {
    Bool found = false;
    UInt index = 0u;
    $while((index < _count) & !found) {
        found = _read_object(index) == object;
        index += 1u;
    };
    return found;
}

void VolumeStack::_append(
    const VolumeStackEntry &entry,
    Bool active,
    Bool duplicate) noexcept {
    const auto has_space =
        _count <
        static_cast<std::uint32_t>(
            maximum_entries());
    $if(active &
        entry.valid &
        !duplicate &
        has_space) {
        _write(_count, entry);
        _count += 1u;
        // The terminator slot is never observed past _count; SSA mode keeps
        // exactly maximum_entries() slots and skips terminator writes.
        if (!_ssa_mode()) {
            _write(_count, VolumeStackEntry::none());
        }
    };
}

void VolumeStack::_exit(
    UInt object,
    UInt shader,
    Bool active) noexcept {
    Bool found = false;
    UInt exit_index = 0u;
    UInt index = 0u;
    $while((index < _count) & !found) {
        const auto candidate = _read_identity(index);
        const auto matches =
            (candidate.x == object) &
            (candidate.y == shader);
        exit_index =
            select(exit_index, index, matches);
        found = found | matches;
        index += 1u;
    };
    $if(active & found) {
        const auto last_index = _count - 1u;
        $if(exit_index != last_index) {
            _write(
                exit_index,
                _read(last_index));
        };
        _count -= 1u;
        if (!_ssa_mode()) {
            _write(_count, VolumeStackEntry::none());
        }
    };
}

void VolumeStack::clear() noexcept {
    _count = 0u;
    if (!_ssa_mode()) {
        _write(0u, VolumeStackEntry::none());
    }
}

void VolumeStack::initialize_background(
    const VolumeStackEntry &entry,
    Bool active) noexcept {
    _append(
        entry,
        active,
        _contains_pair(entry.object, entry.shader));
}

void VolumeStack::clean_for_background(
    bool keep_background) noexcept {
    if (keep_background) {
        _count = min(_count, 1u);
        if (!_ssa_mode()) {
            _write(
                _count,
                VolumeStackEntry::none());
        }
    } else {
        clear();
    }
}

void VolumeStack::assign_medium(
    const VolumeStackEntry &entry,
    Bool has_boundary,
    Bool negative_side) noexcept {
    $if(has_boundary) {
        clear();
        _append(entry, negative_side & entry.valid, false);
    };
}

void VolumeStack::cross_boundary(
    const VolumeStackEntry &entry,
    Bool back_facing,
    Bool has_volume,
    Bool transmitted) noexcept {
    const auto active =
        has_volume & transmitted & entry.valid;
    $if(back_facing) {
        _exit(
            entry.object,
            entry.shader,
            active);
    }
    $else {
        _append(
            entry,
            active,
            _contains_pair(
                entry.object,
                entry.shader));
    };
}

void VolumeStack::copy_from(
    const VolumeStack &source) noexcept {
    const auto copied_count =
        min(
            source._count,
            static_cast<std::uint32_t>(
                maximum_entries()));
    UInt index = 0u;
    $while(index < copied_count) {
        _write(index, source._read(index));
        index += 1u;
    };
    _count = copied_count;
    if (!_ssa_mode()) {
        _write(_count, VolumeStackEntry::none());
    }
}

VolumeStackCameraInitializer::
    VolumeStackCameraInitializer(
        VolumeStack &stack,
        std::size_t enclosed_storage_size) noexcept
    : _stack{stack},
      _enclosed_storage_size{
          std::clamp(
              enclosed_storage_size,
              std::size_t{1u},
              static_cast<std::size_t>(
                  maximum_volume_stack_size))},
      _enclosed_count{0u} {
    const auto maximum_enclosed =
        _enclosed_storage_size - 1u;
    const auto ssa_limit = volume_stack_ssa_max_entries();
    if (ssa_limit != 0u && maximum_enclosed <= ssa_limit) {
        const auto slots =
            std::max<std::size_t>(1u, maximum_enclosed);
        _ssa_enclosed_objects.reserve(slots);
        for (std::size_t i = 0u; i < slots; ++i) {
            _ssa_enclosed_objects.emplace_back(
                invalid_volume_identity);
        }
        return;
    }
    _enclosed_objects.emplace(_enclosed_storage_size);
    _enclosed_objects->write(
        0u, invalid_volume_identity);
}

UInt VolumeStackCameraInitializer::
    enclosed_count() const noexcept {
    return _enclosed_count;
}

UInt VolumeStackCameraInitializer::_read_enclosed_object(
    UInt index) const noexcept {
    if (_ssa_mode()) {
        if (_ssa_enclosed_objects.size() == 1u) {
            return _ssa_enclosed_objects[0u];
        }
        UInt result = _ssa_enclosed_objects[0u];
        for (std::size_t s = 1u;
             s < _ssa_enclosed_objects.size(); ++s) {
            result = select(
                result,
                _ssa_enclosed_objects[s],
                index == static_cast<std::uint32_t>(s));
        }
        return result;
    }
    return _enclosed_objects->read(index);
}

void VolumeStackCameraInitializer::_write_enclosed_object(
    UInt index,
    UInt value) noexcept {
    if (_ssa_mode()) {
        if (_ssa_enclosed_objects.size() == 1u) {
            _ssa_enclosed_objects[0u] = value;
            return;
        }
        for (std::size_t s = 0u;
             s < _ssa_enclosed_objects.size(); ++s) {
            auto &dst = _ssa_enclosed_objects[s];
            dst = select(
                dst,
                value,
                index == static_cast<std::uint32_t>(s));
        }
        return;
    }
    _enclosed_objects->write(index, value);
}

Bool VolumeStackCameraInitializer::_was_entered(
    UInt object) const noexcept {
    Bool found = false;
    UInt index = 0u;
    $while((index < _enclosed_count) & !found) {
        found =
            _read_enclosed_object(index) == object;
        index += 1u;
    };
    return found;
}

Bool VolumeStackCameraInitializer::can_continue(
    UInt step) const noexcept {
    return (
        _stack._count <
        static_cast<std::uint32_t>(
            _stack.maximum_entries())) &
           (_enclosed_count <
            static_cast<std::uint32_t>(
                _enclosed_storage_size - 1u)) &
           (step <
            static_cast<std::uint32_t>(
                2u * _stack.storage_size()));
}

void VolumeStackCameraInitializer::observe(
    const VolumeStackEntry &entry,
    Bool back_facing,
    Bool has_volume) noexcept {
    const auto active =
        entry.valid & has_volume;
    const auto was_entered =
        _was_entered(entry.object);
    $if(active & back_facing) {
        const auto duplicate =
            was_entered |
            _stack._contains_object(entry.object);
        _stack._append(
            entry,
            true,
            duplicate);
    }
    $elif(active) {
        const auto has_space =
            _enclosed_count <
            static_cast<std::uint32_t>(
                _enclosed_storage_size - 1u);
        $if(has_space) {
            _write_enclosed_object(
                _enclosed_count,
                entry.object);
            _enclosed_count += 1u;
            if (!_ssa_mode()) {
                _write_enclosed_object(
                    _enclosed_count,
                    invalid_volume_identity);
            }
        };
    };
}

}// namespace psycles::luisa_backend
