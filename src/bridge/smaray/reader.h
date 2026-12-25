#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace psycles::adapter::smaray::detail {

// SMS v3 stores little-endian scalars, 64-bit container sizes and padded
// vectors, without aligning the next field. Never cast file data to structs.
class Reader {
    std::ifstream _input;
    std::uint64_t _size{};
    std::uint64_t _position{};

public:
    explicit Reader(const std::filesystem::path &path)
        : _input{path, std::ios::binary | std::ios::ate} {
        if constexpr (std::endian::native != std::endian::little) {
            throw std::runtime_error{"SMS requires a little-endian host"};
        }
        const auto end = _input.tellg();
        if (!_input || end < 0) { fail("cannot open SMS file"); }
        _size = static_cast<std::uint64_t>(end);
        seek(0u);
    }

    [[nodiscard]] std::uint64_t position() const noexcept { return _position; }
    [[nodiscard]] std::uint64_t size() const noexcept { return _size; }
    [[nodiscard]] std::uint64_t remaining() const noexcept { return _size - _position; }

    [[noreturn]] void fail(std::string_view reason) const {
        throw std::runtime_error{"SMS byte " + std::to_string(_position) + " " + std::string{reason}};
    }

    void seek(std::uint64_t offset) {
        if (offset > _size ||
            !_input.seekg(static_cast<std::streamoff>(offset), std::ios::beg)) {
            fail("invalid stream offset");
        }
        _position = offset;
    }

    void skip(std::uint64_t bytes) {
        if (bytes > remaining()) { fail("truncated payload"); }
        seek(_position + bytes);
    }

    void read(void *dst, std::size_t bytes) {
        if (bytes == 0u) { return; }
        if (bytes > remaining() ||
            bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
            !_input.read(static_cast<char *>(dst), static_cast<std::streamsize>(bytes))) {
            fail("short read");
        }
        _position += bytes;
    }

    template<typename T>
    [[nodiscard]] T scalar() {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_same_v<T, bool>);
        T value;
        read(&value, sizeof(value));
        return value;
    }

    [[nodiscard]] std::uint8_t u8() { return scalar<std::uint8_t>(); }
    [[nodiscard]] std::uint32_t u32() { return scalar<std::uint32_t>(); }
    [[nodiscard]] float f32() { return scalar<float>(); }
    [[nodiscard]] bool flag() {
        const auto b = u8();
        if (b > 1u) { fail("invalid boolean"); }
        return b != 0u;
    }

    [[nodiscard]] std::size_t count(std::size_t stride,
                                    std::uint64_t limit = UINT32_MAX) {
        const auto n = scalar<std::uint64_t>();
        if (!stride || n > limit || n > remaining() / stride ||
            n > std::numeric_limits<std::size_t>::max() / stride) {
            fail("invalid container length");
        }
        return static_cast<std::size_t>(n);
    }

    [[nodiscard]] std::string string() {
        const auto n = count(1u, 64u << 20u);
        std::string value(n, '\0');
        read(value.data(), n);
        return value;
    }

    template<typename T>
    [[nodiscard]] std::vector<T> array() {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_same_v<T, bool>);
        const auto n = count(sizeof(T));
        std::vector<T> result(n);
        read(result.data(), n * sizeof(T));
        return result;
    }
};

} // namespace psycles::adapter::smaray::detail
