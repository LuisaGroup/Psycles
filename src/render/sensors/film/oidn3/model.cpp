// TZA 3.0 and folded quantization follow RenderKit/oidn b5a6e467, training/export.py.
// Copyright 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "model.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

namespace psycles::render::detail::oidn3 {
namespace {

void require(bool ok) {
    if (!ok) throw std::runtime_error{"Expected OIDN 3.0.0-alpha rtvsd_col_alb_nrm_i8.tza (weights 8dbb37d7)"};
}

// This reader intentionally supports only the uncompressed spatial archive.
// Check the published bytes before interpreting offsets, ranks or element counts.
class Archive {
    struct Entry {
        std::vector<unsigned> shape;
        std::string layout;
        char type;
        std::uint64_t offset, bytes;
    };
    std::vector<unsigned char> data;
    std::map<std::string, Entry> entries;
    std::size_t cursor{};

    template<class T>
    T read() {
        require(cursor <= data.size() && sizeof(T) <= data.size() - cursor);
        T x;
        std::memcpy(&x, data.data() + cursor, sizeof(T));
        cursor += sizeof(T);
        return x;
    }

    std::string text(std::size_t n) {
        require(cursor <= data.size() && n <= data.size() - cursor);
        cursor += n;
        return {reinterpret_cast<const char *>(data.data() + cursor - n), n};
    }

public:
    explicit Archive(const std::filesystem::path &path) : data(1851660u) {
        static_assert(std::endian::native == std::endian::little);
        std::ifstream file{path, std::ios::binary};
        if (!file) throw std::runtime_error{"Cannot open OIDN 3 spatial weights: " + path.string()};
        file.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size()));
        require(file && file.peek() == std::char_traits<char>::eof());
        std::uint64_t fingerprint = 14695981039346656037ull;
        for (auto byte : data) fingerprint = (fingerprint ^ byte) * 1099511628211ull;
        require(fingerprint == 0x90527dfb4cddaf68ull && read<unsigned>() == 0x000341d7u);
        const auto index = read<std::uint64_t>();
        require(index < data.size());
        cursor = index;
        const auto count = read<unsigned>();
        require(count == 109u);
        for (unsigned i = 0; i < count; ++i) {
            auto name = text(read<std::uint16_t>());
            const auto rank = read<unsigned char>();
            require(rank == 1 || rank == 4);
            Entry e{};
            for (unsigned d = 0; d < rank; ++d) e.shape.push_back(read<unsigned>());
            e.layout = text(rank);
            e.type = read<char>();
            require(read<char>() == 0);
            e.offset = read<std::uint64_t>();
            e.bytes = read<std::uint64_t>();
            require(e.offset <= index && e.bytes <= index - e.offset);
            require(entries.emplace(name, std::move(e)).second);
        }
    }

    template<class T>
    std::vector<T> get(const std::string &name, std::vector<unsigned> shape) const {
        const auto &entry = entries.at(name);
        const char type = sizeof(T) == 1 ? 'b' : sizeof(T) == 2 ? 'h' : 'f';
        require(entry.shape == shape && entry.type == type &&
                entry.layout == (shape.size() == 1 ? "x" : "oihw"));
        std::size_t n = 1;
        for (auto d : shape) n *= d;
        require(n * sizeof(T) == entry.bytes);
        std::vector<T> result(n);
        std::memcpy(result.data(), data.data() + entry.offset, n * sizeof(T));
        return result;
    }
};

void pack_embedding(const Archive &src, Model &dst) {
    const auto a = src.get<luisa::half>("embed.conv_a.weight", {64, 9, 1, 1});
    const auto b = src.get<luisa::half>("embed.conv_b.weight", {32, 64, 1, 1});
    const auto bias_a = src.get<float>("embed.conv_a.bias", {64});
    const auto bias_b = src.get<float>("embed.conv_b.bias", {32});
    for (unsigned i = 0; i < 64; ++i) {
        const auto w = [&](unsigned c) { return static_cast<float>(a[i * 9 + c]); };
        dst.params.emplace_back(w(0), w(1), w(2), bias_a[i]);
        dst.params.emplace_back(w(3), w(4), w(5), 0.f);
        dst.params.emplace_back(w(6), w(7), w(8), 0.f);
    }
    for (unsigned i = 0; i <= 64; ++i) {
        for (unsigned c = 0; c < 32; c += 4) {
            const auto w = [&](unsigned j) {
                return i == 64 ? bias_b[c + j] : static_cast<float>(b[(c + j) * 64 + i]);
            };
            dst.params.emplace_back(w(0), w(1), w(2), w(3));
        }
    }
}

Layer pack(const Archive &src, Model &dst, const std::string &name, unsigned in,
           unsigned out, unsigned k, bool residual = false) {
    const auto raw = src.get<std::int8_t>(name + ".weight", {out, in, k, k});
    const auto scale = src.get<float>(name + ".scale", {out});
    const auto bias = src.get<float>(name + ".bias", {out});
    Layer layer{in, out, static_cast<unsigned>(dst.weights.size()),
                static_cast<unsigned>(dst.params.size())};
    if (residual) layer.residual = src.get<float>(name + ".residual_scale", {1})[0];
    std::vector<int> sums(out);
    for (unsigned tap = 0; tap < k * k; ++tap) {
        for (unsigned ic = 0; ic < in; ic += 4) {
            for (unsigned oc = 0; oc < out; oc += 4) {
                luisa::uint4 word{};
                for (unsigned j = 0; j < 4; ++j) {
                    for (unsigned i = 0; i < 4; ++i) {
                        const auto value = raw[((oc + j) * in + ic + i) * k * k + tap];
                        sums[oc + j] += value;
                        word[j] |= static_cast<unsigned>(static_cast<std::uint8_t>(value)) << (8 * i);
                    }
                }
                dst.weights.push_back(word);
            }
        }
    }
    for (unsigned oc = 0; oc < out; oc += 4) {
        const auto append = [&](const auto &v, float factor) {
            luisa::float4 x{};
            for (unsigned j = 0; j < 4; ++j) x[j] = static_cast<float>(v[oc + j]) * factor;
            dst.params.push_back(x);
        };
        append(scale, 1.f);
        append(bias, 1.f);
        // Signed DP4A sees (activation - 128), including zero padding.
        append(sums, 128.f);
    }
    return layer;
}
} // namespace

Model load_model(const std::filesystem::path &path) {
    Archive src{path};
    Model dst;
    dst.params.reserve(model_size.params);
    dst.weights.reserve(model_size.weights);
    pack_embedding(src, dst);
    constexpr const char *names[]{"enc0", "enc1", "enc2", "enc3", "enc4a",
                                  "enc4b", "dec3", "dec2", "dec1", "dec0"};
    for (unsigned i = 0; i < dst.layers.size(); ++i) {
        const std::string name{names[i]};
        const auto b = blocks[i];
        auto &l = dst.layers[i];
        l.spatial = pack(src, dst, name + ".spat_conv", b.input, b.spatial, 3);
        if (b.expand) {
            l.expansion = pack(src, dst, name + ".expd_conv", b.spatial, 2 * b.spatial, 1);
            if (b.output != 2 * b.spatial)
                l.projection = pack(src, dst, name + ".proj_conv", 2 * b.spatial, b.output, 1, true);
        }
        if (b.head) l.head = pack(src, dst, name + ".fe_conv", b.output, b.head, 1);
        if (i >= 6) {
            const auto add = "dec_add" + std::to_string(9 - i);
            require(src.get<float>(add + ".up_scale", {1})[0] == 1.f &&
                    src.get<float>(add + ".skip_scale", {1})[0] == 1.f);
        }
    }
    require(dst.weights.size() == model_size.weights && dst.params.size() == model_size.params);
    return dst;
}
} // namespace psycles::render::detail::oidn3
