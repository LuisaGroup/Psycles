#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/shaders/nodes/color_nodes.h> through the Psycles::luisa target."
#endif

#include <array>
#include <vector>

#include <cstdint>
#include <psycles/platform/device_types.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::color {

using namespace platform::device_types;

// Blender 5.2.1 Cycles tables from intern/cycles/kernel/tables.h. These are
// deliberately device constants in the Luisa AST, not host-evaluated shader
// values, so linked Temperature/Wavelength inputs remain fully dynamic.
inline constexpr std::array<luisa::float3, 7u> blackbody_r{{
    {1.61919106e+03f, -2.05010916e-03f, 5.02995757e+00f},
    {2.48845471e+03f, -1.11330907e-03f, 3.22621544e+00f},
    {3.34143193e+03f, -4.86551192e-04f, 1.76486769e+00f},
    {4.09461742e+03f, -1.27446582e-04f, 7.25731635e-01f},
    {4.67028036e+03f, 2.91258199e-05f, 1.26703442e-01f},
    {4.59509185e+03f, 2.87495649e-05f, 1.50345020e-01f},
    {3.78717450e+03f, 9.35907826e-06f, 3.99075871e-01f},
}};

inline constexpr std::array<luisa::float3, 7u> blackbody_g{{
    {-4.88999748e+02f, 6.04330754e-04f, -7.55807526e-02f},
    {-7.55994277e+02f, 3.16730098e-04f, 4.78306139e-01f},
    {-1.02363977e+03f, 1.20223470e-04f, 9.36662319e-01f},
    {-1.26571316e+03f, 4.87340896e-06f, 1.27054498e+00f},
    {-1.42529332e+03f, -4.01150431e-05f, 1.43972784e+00f},
    {-1.17554822e+03f, -2.16378048e-05f, 1.30408023e+00f},
    {-5.00799571e+02f, -4.59832026e-06f, 1.09098763e+00f},
}};

inline constexpr std::array<luisa::float4, 7u> blackbody_b{{
    {5.96945309e-11f, -4.85742887e-08f, -9.70622247e-05f,
     -4.07936148e-03f},
    {2.40430366e-11f, 5.55021075e-08f, -1.98503712e-04f,
     2.89312858e-02f},
    {-1.40949732e-11f, 1.89878968e-07f, -3.56632824e-04f,
     9.10767778e-02f},
    {-3.61460868e-11f, 2.84822009e-07f, -4.93211319e-04f,
     1.56723440e-01f},
    {-1.97075738e-11f, 1.75359352e-07f, -2.50542825e-04f,
     -2.22783266e-02f},
    {-1.61997957e-13f, -1.64216008e-08f, 3.86216271e-04f,
     -7.38077418e-01f},
    {6.72650283e-13f, -2.73078809e-08f, 4.24098264e-04f,
     -7.52335691e-01f},
}};

inline constexpr std::array<luisa::float3, 81u> cie_color_match{{
    {0.0014f, 0.0000f, 0.0065f},
    {0.0022f, 0.0001f, 0.0105f},
    {0.0042f, 0.0001f, 0.0201f},
    {0.0076f, 0.0002f, 0.0362f},
    {0.0143f, 0.0004f, 0.0679f},
    {0.0232f, 0.0006f, 0.1102f},
    {0.0435f, 0.0012f, 0.2074f},
    {0.0776f, 0.0022f, 0.3713f},
    {0.1344f, 0.0040f, 0.6456f},
    {0.2148f, 0.0073f, 1.0391f},
    {0.2839f, 0.0116f, 1.3856f},
    {0.3285f, 0.0168f, 1.6230f},
    {0.3483f, 0.0230f, 1.7471f},
    {0.3481f, 0.0298f, 1.7826f},
    {0.3362f, 0.0380f, 1.7721f},
    {0.3187f, 0.0480f, 1.7441f},
    {0.2908f, 0.0600f, 1.6692f},
    {0.2511f, 0.0739f, 1.5281f},
    {0.1954f, 0.0910f, 1.2876f},
    {0.1421f, 0.1126f, 1.0419f},
    {0.0956f, 0.1390f, 0.8130f},
    {0.0580f, 0.1693f, 0.6162f},
    {0.0320f, 0.2080f, 0.4652f},
    {0.0147f, 0.2586f, 0.3533f},
    {0.0049f, 0.3230f, 0.2720f},
    {0.0024f, 0.4073f, 0.2123f},
    {0.0093f, 0.5030f, 0.1582f},
    {0.0291f, 0.6082f, 0.1117f},
    {0.0633f, 0.7100f, 0.0782f},
    {0.1096f, 0.7932f, 0.0573f},
    {0.1655f, 0.8620f, 0.0422f},
    {0.2257f, 0.9149f, 0.0298f},
    {0.2904f, 0.9540f, 0.0203f},
    {0.3597f, 0.9803f, 0.0134f},
    {0.4334f, 0.9950f, 0.0087f},
    {0.5121f, 1.0000f, 0.0057f},
    {0.5945f, 0.9950f, 0.0039f},
    {0.6784f, 0.9786f, 0.0027f},
    {0.7621f, 0.9520f, 0.0021f},
    {0.8425f, 0.9154f, 0.0018f},
    {0.9163f, 0.8700f, 0.0017f},
    {0.9786f, 0.8163f, 0.0014f},
    {1.0263f, 0.7570f, 0.0011f},
    {1.0567f, 0.6949f, 0.0010f},
    {1.0622f, 0.6310f, 0.0008f},
    {1.0456f, 0.5668f, 0.0006f},
    {1.0026f, 0.5030f, 0.0003f},
    {0.9384f, 0.4412f, 0.0002f},
    {0.8544f, 0.3810f, 0.0002f},
    {0.7514f, 0.3210f, 0.0001f},
    {0.6424f, 0.2650f, 0.0000f},
    {0.5419f, 0.2170f, 0.0000f},
    {0.4479f, 0.1750f, 0.0000f},
    {0.3608f, 0.1382f, 0.0000f},
    {0.2835f, 0.1070f, 0.0000f},
    {0.2187f, 0.0816f, 0.0000f},
    {0.1649f, 0.0610f, 0.0000f},
    {0.1212f, 0.0446f, 0.0000f},
    {0.0874f, 0.0320f, 0.0000f},
    {0.0636f, 0.0232f, 0.0000f},
    {0.0468f, 0.0170f, 0.0000f},
    {0.0329f, 0.0119f, 0.0000f},
    {0.0227f, 0.0082f, 0.0000f},
    {0.0158f, 0.0057f, 0.0000f},
    {0.0114f, 0.0041f, 0.0000f},
    {0.0081f, 0.0029f, 0.0000f},
    {0.0058f, 0.0021f, 0.0000f},
    {0.0041f, 0.0015f, 0.0000f},
    {0.0029f, 0.0010f, 0.0000f},
    {0.0020f, 0.0007f, 0.0000f},
    {0.0014f, 0.0005f, 0.0000f},
    {0.0010f, 0.0004f, 0.0000f},
    {0.0007f, 0.0002f, 0.0000f},
    {0.0005f, 0.0002f, 0.0000f},
    {0.0003f, 0.0001f, 0.0000f},
    {0.0002f, 0.0001f, 0.0000f},
    {0.0002f, 0.0001f, 0.0000f},
    {0.0001f, 0.0000f, 0.0000f},
    {0.0001f, 0.0000f, 0.0000f},
    {0.0001f, 0.0000f, 0.0000f},
    {0.0000f, 0.0000f, 0.0000f},
}};

inline constexpr std::uint32_t color_table_blackbody_r_offset = 0u;
inline constexpr std::uint32_t color_table_blackbody_g_offset = 7u;
inline constexpr std::uint32_t color_table_blackbody_b_offset = 14u;
inline constexpr std::uint32_t color_table_cie_offset = 21u;
inline constexpr std::uint32_t color_table_entry_count = 102u;

[[nodiscard]] inline std::vector<luisa::float4>
build_color_table_host() noexcept {
    std::vector<luisa::float4> table;
    table.reserve(color_table_entry_count);
    for (const auto &v : blackbody_r) {
        table.emplace_back(v.x, v.y, v.z, 0.0f);
    }
    for (const auto &v : blackbody_g) {
        table.emplace_back(v.x, v.y, v.z, 0.0f);
    }
    for (const auto &v : blackbody_b) {
        table.emplace_back(v);
    }
    for (const auto &v : cie_color_match) {
        table.emplace_back(v.x, v.y, v.z, 0.0f);
    }
    return table;
}

[[nodiscard]] inline Float3 blackbody_rec709(Float temperature) noexcept {
    Float3 color;
    $if (temperature >= 12000.0f) {
        color = make_float3(
            0.8262954810464208f,
            0.9945080501520986f,
            1.566307710274283f);
    }
    $elif (temperature < 800.0f) {
        color = make_float3(
            5.413294490189271f,
            -0.20319390035873933f,
            -0.0822535242887164f);
    }
    $else {
        luisa::compute::Int segment = 0;
        $if (temperature >= 6365.0f) { segment = 6; }
        $elif (temperature >= 3315.0f) { segment = 5; }
        $elif (temperature >= 1902.0f) { segment = 4; }
        $elif (temperature >= 1449.0f) { segment = 3; }
        $elif (temperature >= 1167.0f) { segment = 2; }
        $elif (temperature >= 965.0f) { segment = 1; };

        std::vector<luisa::float3> r_values{
            blackbody_r.begin(), blackbody_r.end()};
        std::vector<luisa::float3> g_values{
            blackbody_g.begin(), blackbody_g.end()};
        std::vector<luisa::float4> b_values{
            blackbody_b.begin(), blackbody_b.end()};
        luisa::compute::Constant<luisa::float3> r_table{r_values};
        luisa::compute::Constant<luisa::float3> g_table{g_values};
        luisa::compute::Constant<luisa::float4> b_table{b_values};
        const auto index = segment.cast<luisa::uint>();
        const Float3 r = r_table.read(index);
        const Float3 g = g_table.read(index);
        const Float4 b = b_table.read(index);
        const Float inverse_temperature = 1.0f / temperature;
        color = make_float3(
            r.x * inverse_temperature + r.y * temperature + r.z,
            g.x * inverse_temperature + g.y * temperature + g.z,
            ((b.x * temperature + b.y) * temperature + b.z) *
                    temperature +
                b.w);
    };
    return color;
}

[[nodiscard]] inline Float3 wavelength_xyz(Float wavelength) noexcept {
    std::vector<luisa::float3> samples{
        cie_color_match.begin(), cie_color_match.end()};
    luisa::compute::Constant<luisa::float3> table{samples};

        // 5 nm bins from 380 nm, truncated toward zero like Cycles.
        auto scaled = (wavelength - 380.0f) * 0.2f;
      // Cycles bins the CIE table in 5 nm steps from 380 nm and truncates
      // toward zero, so the table edge at 375 nm is decided by the last bit of
      // `(wavelength - 380.0f) * 0.2f`. DX contracts that expression into
      // `fma(wavelength, 0.2f, -76.0f)`, which turns the exact -1.0 boundary
      // value into -0.99999888 and silently selects bin 0 instead of rejecting
      // the sample. Snap a value that sits within float noise of a bin edge
      // onto that edge so bin membership cannot depend on the contraction;
      // in-range interpolation weights are unaffected.
      const auto nearest_bin = round(scaled);
      const auto snapped_scaled =
          select(scaled, nearest_bin, abs(scaled - nearest_bin) < 1.0e-5f);
      auto index = cast<int>(snapped_scaled);
      auto valid = (index >= 0) & (index < 80);
      auto safe_index =
          max(min(index, 79), 0);
      auto table_index = cast<luisa::uint>(safe_index);
      auto xyz = lerp(
          table.read(table_index),
          table.read(table_index + 1u),
          snapped_scaled - cast<float>(index));
      return select(make_float3(0.0f), xyz, valid);
}

[[nodiscard]] inline Float3 blackbody_rec709(
    Float temperature,
    Expr<luisa::compute::Buffer<luisa::float4>> table) noexcept {
    Float3 color;
    $if (temperature >= 12000.0f) {
        color = make_float3(
            0.8262954810464208f,
            0.9945080501520986f,
            1.566307710274283f);
    }
    $elif (temperature < 800.0f) {
        color = make_float3(
            5.413294490189271f,
            -0.20319390035873933f,
            -0.0822535242887164f);
    }
    $else {
        luisa::compute::Int segment = 0;
        $if (temperature >= 6365.0f) { segment = 6; }
        $elif (temperature >= 3315.0f) { segment = 5; }
        $elif (temperature >= 1902.0f) { segment = 4; }
        $elif (temperature >= 1449.0f) { segment = 3; }
        $elif (temperature >= 1167.0f) { segment = 2; }
        $elif (temperature >= 965.0f) { segment = 1; };
        const auto index = segment.cast<luisa::uint>();
        const Float4 r = table.read(color_table_blackbody_r_offset + index);
        const Float4 g = table.read(color_table_blackbody_g_offset + index);
        const Float4 b = table.read(color_table_blackbody_b_offset + index);
        const Float inverse_temperature = 1.0f / temperature;
        color = make_float3(
            r.x * inverse_temperature + r.y * temperature + r.z,
            g.x * inverse_temperature + g.y * temperature + g.z,
            ((b.x * temperature + b.y) * temperature + b.z) *
                    temperature +
                b.w);
    };
    return color;
}

[[nodiscard]] inline Float3 wavelength_xyz(
    Float wavelength,
    Expr<luisa::compute::Buffer<luisa::float4>> table) noexcept {
    auto scaled = (wavelength - 380.0f) * 0.2f;
    const auto nearest_bin = round(scaled);
    const auto snapped_scaled =
        select(scaled, nearest_bin, abs(scaled - nearest_bin) < 1.0e-5f);
    auto index = cast<int>(snapped_scaled);
    auto valid = (index >= 0) & (index < 80);
    auto safe_index = max(min(index, 79), 0);
    auto table_index = cast<luisa::uint>(safe_index);
    auto xyz = lerp(
        table.read(color_table_cie_offset + table_index).xyz(),
        table.read(color_table_cie_offset + table_index + 1u).xyz(),
        snapped_scaled - cast<float>(index));
    return select(make_float3(0.0f), xyz, valid);
}

}// namespace psycles::render::shaders::color
