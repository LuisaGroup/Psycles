#include "aged_glaze_material.h"
#include "ceramic_materials.h"
#include "../common/device.h"

#include <psycles/core/math.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/phasetree.h>
#include <psycles/scene/scene.h>

#include <luisa/runtime/rhi/device_memory_info.h>
#include <yyjson.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace psycles;
using namespace psycles::scene;
using namespace psycles::render;
using namespace psycles::apps::hf;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

struct CliOptions {
    fs::path scene_path;
    fs::path out_dir{"."};
    std::string stem{"n1_hat"};
    std::string mode{"beauty"}; // "beauty" or "clay"
    std::string camera_name;
    apps::RenderDeviceOptions devices;
    std::optional<std::uint32_t> width;
    std::optional<std::uint32_t> height;
    std::optional<std::array<std::uint32_t, 4u>> crop_tl; // top-left x,y,w,h
    std::optional<std::array<float, 2u>> pixel_shift_px;  // subpixel sensor shift dx,dy
    std::vector<float> turntable_angles_deg;              // optional batch turntable angles
    std::vector<float> light_sweep_angles_deg;            // optional fixed-camera light-sweep angles
    std::vector<float> focus_sweep_m;                     // optional rack-focus distances (m)
    std::optional<std::uint32_t> spp;
    std::optional<std::uint32_t> chunk_spp;
    std::optional<std::uint32_t> seed;
    std::optional<std::uint32_t> max_bounces;
    bool skip_phase_pass{false};
    bool minimal_passes{false};
    std::optional<float> step_relax;
    std::optional<std::uint32_t> max_steps;
    std::optional<std::uint32_t> refine_steps;
};

template<typename T>
T parse_num(std::string_view str) {
    T val{};
    const auto end = str.data() + str.size();
    const auto res = std::from_chars(str.data(), end, val);
    if (res.ec != std::errc{} || res.ptr != end) {
        throw std::runtime_error{"invalid numeric argument: " + std::string{str}};
    }
    return val;
}

CliOptions parse_cli(int argc, char **argv) {
    CliOptions o;
    auto parse_csv = [](std::string_view sv, std::vector<float> &dst) {
        for (std::size_t pos = 0u; pos < sv.size();) {
            const std::size_t next = sv.find(',', pos);
            const auto tok = (next == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, next - pos);
            if (!tok.empty()) { dst.push_back(std::stof(std::string{tok})); }
            if (next == std::string_view::npos) { break; }
            pos = next + 1u;
        }
    };
    auto parse_range = [](std::string_view sv, std::vector<float> &dst, const char *flag) {
        const std::size_t c1 = sv.find(',');
        const std::size_t c2 = (c1 == std::string_view::npos) ? std::string_view::npos : sv.find(',', c1 + 1u);
        if (c1 == std::string_view::npos || c2 == std::string_view::npos) {
            throw std::runtime_error{std::string{flag} + " expects START,STEP,COUNT"};
        }
        const float s = std::stof(std::string{sv.substr(0u, c1)});
        const float d = std::stof(std::string{sv.substr(c1 + 1u, c2 - c1 - 1u)});
        const auto n = parse_num<std::uint32_t>(sv.substr(c2 + 1u));
        for (std::uint32_t k = 0u; k < n; ++k) { dst.push_back(s + d * static_cast<float>(k)); }
    };
    for (int i = 1; i < argc; ++i) {
        const auto dev = o.devices.parse(i, argc, argv);
        if (dev == apps::RenderDeviceOptions::Parse::handled) { continue; }
        if (dev == apps::RenderDeviceOptions::Parse::invalid) {
            throw std::runtime_error{"invalid device option"};
        }
        const std::string_view key{argv[i]};
        auto arg = [&]() -> std::string_view {
            if (++i == argc) {
                throw std::runtime_error{"missing value for " + std::string{key}};
            }
            return argv[i];
        };
        if (key == "--help" || key == "-h") {
            std::cout << "psycles_render_hf_scene --scene FILE.hf_scene.json [options]\n"
                         "  --backend cuda|vk       Luisa backend (default: cuda)\n"
                         "  --mode beauty|clay      Material mode (default: beauty)\n"
                         "  --camera NAME           Override camera from Scene IR cameras map\n"
                         "  --width N --height N    Override render resolution\n"
                         "  --crop X,Y,W,H          Render pixel-exact top-left sub-window without moving camera\n"
                         "  --pixel-shift DX,DY     Apply exact optical sensor shift in pixels (e.g. 0.5,0.5)\n"
                         "  --turntable-angles A,.. Render batch of object-Y yaw offsets (deg) in one warm session\n"
                         "  --turntable-range S,D,N Render N turntable frames starting at S deg stepping by D deg\n"
                         "  --minimal-passes        Write only combined (+ phase_id if enabled) for fast batch renders\n"
                         "  --spp N --seed N        Override samples per pixel / RNG seed\n"
                         "  --max-bounces N         Override path max bounces\n"
                         "  --out-dir DIR           Output directory for PFM passes + receipt JSON\n"
                         "  --stem NAME             Output file stem (default: n1_hat)\n"
                         "  --skip-phase-pass       Skip 1-spp box-filtered phase_id diagnostic pass\n"
                      << apps::device_help;
            std::exit(0);
        } else if (key == "--scene") { o.scene_path = fs::path{arg()}; }
        else if (key == "--out-dir") { o.out_dir = fs::path{arg()}; }
        else if (key == "--stem") { o.stem = std::string{arg()}; }
        else if (key == "--mode") { o.mode = std::string{arg()}; }
        else if (key == "--camera") { o.camera_name = std::string{arg()}; }
        else if (key == "--width") { o.width = parse_num<std::uint32_t>(arg()); }
        else if (key == "--height") { o.height = parse_num<std::uint32_t>(arg()); }
        else if (key == "--crop") {
            const auto sv = arg();
            std::array<std::uint32_t, 4u> vals{};
            std::size_t pos = 0u;
            for (std::size_t idx = 0u; idx < 4u; ++idx) {
                const std::size_t next = (idx < 3u) ? sv.find(',', pos) : std::string_view::npos;
                if (idx < 3u && next == std::string_view::npos) {
                    throw std::runtime_error{"--crop expects X,Y,W,H (4 comma-separated uints)"};
                }
                const auto tok = (next == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, next - pos);
                vals[idx] = parse_num<std::uint32_t>(tok);
                pos = (next == std::string_view::npos) ? sv.size() : next + 1u;
            }
            o.crop_tl = vals;
        }
        else if (key == "--pixel-shift") {
            const auto sv = arg();
            const std::size_t comma = sv.find(',');
            if (comma == std::string_view::npos) {
                throw std::runtime_error{"--pixel-shift expects DX,DY"};
            }
            const float dx = std::stof(std::string{sv.substr(0u, comma)});
            const float dy = std::stof(std::string{sv.substr(comma + 1u)});
            o.pixel_shift_px = std::array<float, 2u>{dx, dy};
        }
        else if (key == "--turntable-angles") { parse_csv(arg(), o.turntable_angles_deg); }
        else if (key == "--turntable-range") { parse_range(arg(), o.turntable_angles_deg, "--turntable-range"); }
        else if (key == "--light-sweep-angles") { parse_csv(arg(), o.light_sweep_angles_deg); }
        else if (key == "--light-sweep-range") { parse_range(arg(), o.light_sweep_angles_deg, "--light-sweep-range"); }
        else if (key == "--focus-sweep-m") { parse_csv(arg(), o.focus_sweep_m); }
        else if (key == "--minimal-passes") { o.minimal_passes = true; }
        else if (key == "--spp") { o.spp = parse_num<std::uint32_t>(arg()); }
        else if (key == "--chunk-spp") { o.chunk_spp = parse_num<std::uint32_t>(arg()); }
        else if (key == "--seed") { o.seed = parse_num<std::uint32_t>(arg()); }
        else if (key == "--max-bounces") { o.max_bounces = parse_num<std::uint32_t>(arg()); }
        else if (key == "--step-relax") { o.step_relax = std::stof(std::string{arg()}); }
        else if (key == "--max-steps") { o.max_steps = parse_num<std::uint32_t>(arg()); }
        else if (key == "--refine-steps") { o.refine_steps = parse_num<std::uint32_t>(arg()); }
        else if (key == "--skip-phase-pass") { o.skip_phase_pass = true; }
        else { throw std::runtime_error{"unknown option: " + std::string{key}}; }
    }
    if (o.devices.backend.empty()) { o.devices.backend = "cuda"; }
    if (o.devices.list_devices) { return o; }
    if (o.scene_path.empty()) {
        throw std::runtime_error{"--scene FILE.hf_scene.json is required"};
    }
    if (o.mode != "beauty" && o.mode != "clay" &&
        o.mode != "roughness" && o.mode != "fields_env" && o.mode != "fields_wear" &&
        o.mode != "glaze06_bsdf" && o.mode != "glaze06_zones") {
        throw std::runtime_error{"--mode must be beauty|clay|roughness|fields_env|fields_wear|glaze06_bsdf|glaze06_zones"};
    }
    return o;
}

// --- Math helpers (HF Y-up -> Psycles Z-up via rigid Rx(+90 deg)) ---

[[nodiscard]] Vec3f yup_to_zup(Vec3f p) noexcept {
    return {p.x, -p.z, p.y};
}
[[nodiscard]] Vec3f sub3(Vec3f a, Vec3f b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] Vec3f cross3(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] float dot3(Vec3f a, Vec3f b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] Vec3f norm3(Vec3f v) noexcept {
    const float l = std::sqrt(dot3(v, v));
    return l > 1.0e-12f ? Vec3f{v.x / l, v.y / l, v.z / l} : Vec3f{0.0f, 0.0f, 1.0f};
}

[[nodiscard]] Mat4f mul_mat4(const Mat4f &a, const Mat4f &b) noexcept {
    Mat4f out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                s += a.elements[k * 4 + row] * b.elements[col * 4 + k];
            }
            out.elements[col * 4 + row] = s;
        }
    }
    return out;
}

[[nodiscard]] Mat4f make_yup_to_zup_mat4() noexcept {
    Mat4f m{};
    for (auto &e : m.elements) { e = 0.0f; }
    // col0 = (1, 0, 0, 0), col1 = (0, 0, 1, 0), col2 = (0, -1, 0, 0), col3 = (0, 0, 0, 1)
    m.elements[0u] = 1.0f;
    m.elements[6u] = 1.0f;
    m.elements[9u] = -1.0f;
    m.elements[15u] = 1.0f;
    return m;
}

[[nodiscard]] Mat4f make_rot_z_mat4(float rad) noexcept {
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    Mat4f m{};
    for (auto &e : m.elements) { e = 0.0f; }
    m.elements[0u] = c;  m.elements[1u] = s;
    m.elements[4u] = -s; m.elements[5u] = c;
    m.elements[10u] = 1.0f;
    m.elements[15u] = 1.0f;
    return m;
}

// Matches HF hf_scene_manager.cpp `make_mat34_trs`: R = Rz * Ry * Rx, column-major
[[nodiscard]] Mat4f make_hf_trs(Vec3f pos, Vec3f rot_deg, Vec3f scale) noexcept {
    const float rx = rot_deg.x * kDeg2Rad;
    const float ry = rot_deg.y * kDeg2Rad;
    const float rz = rot_deg.z * kDeg2Rad;
    const float cx = std::cos(rx), sx = std::sin(rx);
    const float cy = std::cos(ry), sy = std::sin(ry);
    const float cz = std::cos(rz), sz = std::sin(rz);

    Mat4f m{};
    // Row 0
    m.elements[0u] = (cz * cy) * scale.x;
    m.elements[4u] = (cz * sy * sx - sz * cx) * scale.y;
    m.elements[8u] = (cz * sy * cx + sz * sx) * scale.z;
    m.elements[12u] = pos.x;
    // Row 1
    m.elements[1u] = (sz * cy) * scale.x;
    m.elements[5u] = (sz * sy * sx + cz * cx) * scale.y;
    m.elements[9u] = (sz * sy * cx - cz * sx) * scale.z;
    m.elements[13u] = pos.y;
    // Row 2
    m.elements[2u] = (-sy) * scale.x;
    m.elements[6u] = (cy * sx) * scale.y;
    m.elements[10u] = (cy * cx) * scale.z;
    m.elements[14u] = pos.z;
    // Row 3
    m.elements[3u] = 0.0f;
    m.elements[7u] = 0.0f;
    m.elements[11u] = 0.0f;
    m.elements[15u] = 1.0f;
    return m;
}

// Camera-to-world (col0=right, col1=up, col2=-fwd, col3=eye)
[[nodiscard]] Mat4f make_camera_transform(Vec3f eye, Vec3f target, Vec3f up_hint) noexcept {
    const Vec3f fwd = norm3(sub3(target, eye));
    Vec3f right = cross3(fwd, up_hint);
    if (dot3(right, right) < 1.0e-8f) {
        right = cross3(fwd, {0.0f, 1.0f, 0.0f});
    }
    right = norm3(right);
    const Vec3f up = cross3(right, fwd);
    Mat4f m{};
    m.elements[0u] = right.x; m.elements[1u] = right.y; m.elements[2u] = right.z; m.elements[3u] = 0.0f;
    m.elements[4u] = up.x;    m.elements[5u] = up.y;    m.elements[6u] = up.z;    m.elements[7u] = 0.0f;
    m.elements[8u] = -fwd.x;  m.elements[9u] = -fwd.y;  m.elements[10u] = -fwd.z; m.elements[11u] = 0.0f;
    m.elements[12u] = eye.x;  m.elements[13u] = eye.y;  m.elements[14u] = eye.z;  m.elements[15u] = 1.0f;
    return m;
}

// Area light transform: emits along -axis_z (col2 = -emit_dir)
[[nodiscard]] Mat4f make_area_light_transform(Vec3f pos, Vec3f target) noexcept {
    const Vec3f emit_dir = norm3(sub3(target, pos));
    const Vec3f axis_z{-emit_dir.x, -emit_dir.y, -emit_dir.z};
    Vec3f up_ref = std::fabs(axis_z.z) < 0.92f ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{0.0f, 1.0f, 0.0f};
    const Vec3f axis_x = norm3(cross3(up_ref, axis_z));
    const Vec3f axis_y = cross3(axis_z, axis_x);
    Mat4f m{};
    m.elements[0u] = axis_x.x; m.elements[1u] = axis_x.y; m.elements[2u] = axis_x.z; m.elements[3u] = 0.0f;
    m.elements[4u] = axis_y.x; m.elements[5u] = axis_y.y; m.elements[6u] = axis_y.z; m.elements[7u] = 0.0f;
    m.elements[8u] = axis_z.x; m.elements[9u] = axis_z.y; m.elements[10u] = axis_z.z; m.elements[11u] = 0.0f;
    m.elements[12u] = pos.x;   m.elements[13u] = pos.y;   m.elements[14u] = pos.z;   m.elements[15u] = 1.0f;
    return m;
}

// --- Strict yyjson helpers ---

[[nodiscard]] std::string upper_ascii(std::string_view s) {
    std::string out{s};
    for (char &c : out) { c = static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }
    return out;
}

[[nodiscard]] yyjson_val *req_obj(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_obj(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required object field '" + key + "'"};
    }
    return v;
}

[[nodiscard]] yyjson_val *req_arr(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_arr(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required array field '" + key + "'"};
    }
    return v;
}

[[nodiscard]] std::string req_str(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_str(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required string field '" + key + "'"};
    }
    return std::string{yyjson_get_str(v)};
}

[[nodiscard]] float req_float(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_num(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required numeric field '" + key + "'"};
    }
    return static_cast<float>(yyjson_get_num(v));
}

[[nodiscard]] float opt_float(yyjson_val *parent, const char *key, float fallback) noexcept {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_num(v)) ? static_cast<float>(yyjson_get_num(v)) : fallback;
}

[[nodiscard]] int opt_int(yyjson_val *parent, const char *key, int fallback) noexcept {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_num(v)) ? static_cast<int>(yyjson_get_num(v)) : fallback;
}

[[nodiscard]] bool opt_bool(yyjson_val *parent, const char *key, bool fallback) noexcept {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_bool(v)) ? yyjson_get_bool(v) : fallback;
}

[[nodiscard]] std::string opt_str(yyjson_val *parent, const char *key, std::string_view fallback = {}) {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_str(v)) ? std::string{yyjson_get_str(v)} : std::string{fallback};
}

[[nodiscard]] Vec3f req_vec3(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *a = req_arr(parent, key, ctx);
    if (yyjson_arr_size(a) < 3u) {
        throw std::runtime_error{std::string{ctx} + ": array '" + key + "' needs 3 numbers"};
    }
    return {
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 0u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 1u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 2u)))};
}

[[nodiscard]] Vec3f opt_vec3(yyjson_val *parent, const char *key, Vec3f fallback) noexcept {
    yyjson_val *a = parent ? yyjson_obj_get(parent, key) : nullptr;
    if (!a || !yyjson_is_arr(a) || yyjson_arr_size(a) < 3u) { return fallback; }
    return {
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 0u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 1u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 2u)))};
}

void read_vec3_into(yyjson_val *arr, float dst[3], float d0 = 0.0f, float d1 = 0.0f, float d2 = 0.0f) noexcept {
    dst[0] = d0; dst[1] = d1; dst[2] = d2;
    if (arr && yyjson_is_arr(arr) && yyjson_arr_size(arr) >= 3u) {
        dst[0] = static_cast<float>(yyjson_get_num(yyjson_arr_get(arr, 0u)));
        dst[1] = static_cast<float>(yyjson_get_num(yyjson_arr_get(arr, 1u)));
        dst[2] = static_cast<float>(yyjson_get_num(yyjson_arr_get(arr, 2u)));
    }
}

[[nodiscard]] std::uint32_t parse_op_code(std::string_view name) {
    const auto s = upper_ascii(name);
    using Op = PhaseTreeOpCode;
    if (s == "SPHERE") return static_cast<std::uint32_t>(Op::sphere);
    if (s == "ELLIPSOID") return static_cast<std::uint32_t>(Op::ellipsoid);
    if (s == "CAPSULE") return static_cast<std::uint32_t>(Op::capsule);
    if (s == "ROUNDED_CONE" || s == "CONE" || s == "CAPPED_CONE") return static_cast<std::uint32_t>(Op::rounded_cone);
    if (s == "ROUNDED_BOX" || s == "BOX") return static_cast<std::uint32_t>(Op::rounded_box);
    if (s == "TORUS") return static_cast<std::uint32_t>(Op::torus);
    if (s == "HEX_PRISM" || s == "HEX") return static_cast<std::uint32_t>(Op::hex_prism);
    if (s == "GEAR_WHEEL" || s == "GEAR") return static_cast<std::uint32_t>(Op::gear_wheel);
    if (s == "SPLINE_TUBE" || s == "SPLINE" || s == "TUBE") return static_cast<std::uint32_t>(Op::spline_tube);
    if (s == "SPLINE_RIBBON" || s == "RIBBON") return static_cast<std::uint32_t>(Op::spline_ribbon);
    if (s == "ARCH_VAULT" || s == "ARCH" || s == "VAULT") return static_cast<std::uint32_t>(Op::arch_vault);
    if (s == "CYLINDER" || s == "CYL") return static_cast<std::uint32_t>(Op::cylinder);
    if (s == "HOLLOW_BELL" || s == "BELL_SKIRT" || s == "ROBE_BELL" || s == "BELL") return static_cast<std::uint32_t>(Op::hollow_bell);
    if (s == "ASYM_WARP" || s == "WARP") return static_cast<std::uint32_t>(Op::asym_warp);
    if (s == "THUMB_INDENT" || s == "INDENT") return static_cast<std::uint32_t>(Op::thumb_indent);
    if (s == "CLAY_ROUND" || s == "ROUND") return static_cast<std::uint32_t>(Op::clay_round);
    if (s == "SHELL_OFFSET" || s == "SHELL") return static_cast<std::uint32_t>(Op::shell_offset);
    if (s == "SYMMETRY_MIRROR" || s == "MIRROR") return static_cast<std::uint32_t>(Op::symmetry_mirror);
    if (s == "POLAR_REPEAT" || s == "POLAR") return static_cast<std::uint32_t>(Op::polar_repeat);
    if (s == "LOCAL_XFORM" || s == "XFORM" || s == "TRANSFORM") return static_cast<std::uint32_t>(Op::local_xform);
    if (s == "SCULPT_PRESS" || s == "PRESS") return static_cast<std::uint32_t>(Op::sculpt_press);
    if (s == "SCULPT_BRIM_GESTURE" || s == "BRIM_GESTURE") return static_cast<std::uint32_t>(Op::sculpt_brim_gesture);
    if (s == "SCULPT_GROOVE_RING" || s == "GROOVE_RING") return static_cast<std::uint32_t>(Op::sculpt_groove_ring);
    if (s == "SCULPT_GLAZE_FRACTURE" || s == "GLAZE_FRACTURE") return static_cast<std::uint32_t>(Op::sculpt_glaze_fracture);
    if (s == "SCULPT_PAINT_PATCH" || s == "PAINT_PATCH") return static_cast<std::uint32_t>(Op::sculpt_paint_patch);
    if (s == "PT_LAYERED" || s == "LAYERED") return static_cast<std::uint32_t>(Op::pt_layered);
    if (s == "PT_SMOOTH_LAYERED" || s == "SMOOTH_LAYERED") return static_cast<std::uint32_t>(Op::pt_smooth_layered);
    if (s == "PT_SHRINK" || s == "SHRINK") return static_cast<std::uint32_t>(Op::pt_shrink);
    if (s == "PT_REMOVE" || s == "REMOVE_PHASE") return static_cast<std::uint32_t>(Op::pt_remove);
    if (s == "PT_INTERFACE" || s == "INTERFACE") return static_cast<std::uint32_t>(Op::pt_interface);
    if (s == "PT_PUSH" || s == "PUSH_PHASE") return static_cast<std::uint32_t>(Op::pt_push);
    if (s == "PT_POP_OVER" || s == "POP_OVER") return static_cast<std::uint32_t>(Op::pt_pop_over);
    if (s == "PT_POP_UNDER" || s == "POP_UNDER") return static_cast<std::uint32_t>(Op::pt_pop_under);
    if (s == "PT_VORONOI_CHIP" || s == "VORONOI_CHIP" || s == "PT_KINTSUGI_VEINS" || s == "PT_GLAZE_FLAKE") return static_cast<std::uint32_t>(Op::pt_voronoi_chip);
    if (s == "PT_DRIP_MASK" || s == "DRIP_MASK") return static_cast<std::uint32_t>(Op::pt_drip_mask);
    if (s == "PT_BOUND_SKIP" || s == "BOUND_SKIP") return static_cast<std::uint32_t>(Op::pt_bound_skip);
    throw std::runtime_error{"Unsupported PhaseTree op: " + std::string{name}};
}

[[nodiscard]] std::uint32_t parse_combine_op(std::string_view name) {
    const auto s = upper_ascii(name);
    using C = PhaseTreeCombineOp;
    if (s == "UNION" || s == "ADD") return static_cast<std::uint32_t>(C::csg_union);
    if (s == "SUBTRACT" || s == "SUB" || s == "PT_SUBTRACT" || s == "PT_DIFF") return static_cast<std::uint32_t>(C::csg_subtract);
    if (s == "INTERSECT" || s == "PT_INTERSECT") return static_cast<std::uint32_t>(C::csg_intersect);
    if (s == "SMIN" || s == "SMOOTH_UNION") return static_cast<std::uint32_t>(C::csg_smin);
    if (s == "SMAX" || s == "SMOOTH_SUBTRACT" || s == "SSUB") return static_cast<std::uint32_t>(C::csg_smax);
    if (s == "CHAMFER_UNION" || s == "CHAMFER") return static_cast<std::uint32_t>(C::csg_chamfer_union);
    if (s == "SINTERSECT" || s == "SMOOTH_INTERSECT") return static_cast<std::uint32_t>(C::csg_sintersect);
    if (s == "PT_OVER" || s == "OVER") return static_cast<std::uint32_t>(C::pt_over);
    if (s == "PT_UNDER" || s == "UNDER") return static_cast<std::uint32_t>(C::pt_under);
    if (s == "PT_PHASE_SMOOTH_OVER" || s == "PHASE_SMOOTH_OVER" || s == "SMOOTH_OVER") return static_cast<std::uint32_t>(C::pt_phase_smooth_over);
    if (s == "PT_CONTACT_SMOOTH" || s == "CONTACT_SMOOTH") return static_cast<std::uint32_t>(C::pt_contact_smooth);
    if (s == "PT_PHASE_DIFF" || s == "PHASE_DIFF" || s == "PHASE_DIFFERENCE") return static_cast<std::uint32_t>(C::pt_phase_diff);
    if (s == "PT_CHANGE" || s == "CHANGE") return static_cast<std::uint32_t>(C::pt_change);
    if (s == "PT_PHASE_INTERSECT" || s == "PHASE_INTERSECT") return static_cast<std::uint32_t>(C::pt_phase_intersect);
    if (s == "PT_THIN_SHELL" || s == "THIN_SHELL") return static_cast<std::uint32_t>(C::pt_thin_shell);
    return static_cast<std::uint32_t>(C::csg_union);
}

// Bit-exact match to HF `hf_luisa_renderer.cpp` JSON-to-op packing
[[nodiscard]] PhaseTreeOpDesc parse_phasetree_op(yyjson_val *od) {
    if (!yyjson_is_obj(od)) {
        throw std::runtime_error{"PhaseTree op entry must be an object"};
    }
    PhaseTreeOpDesc op{};
    op.op_code = parse_op_code(req_str(od, "op", "phasetree.op"));

    const auto comb_str = opt_str(od, "combine", opt_str(od, "csg", opt_str(od, "pt_op", "")));
    if (!comb_str.empty()) {
        op.combine_op = parse_combine_op(comb_str);
    }

    // Phase encoding in aux (bits 0..3 = phase, bits 4..7 = phase2, bits 8..15 = extra)
    std::uint32_t ph = 0u, ph2 = 0u;
    if (yyjson_obj_get(od, "phase")) {
        ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
    } else if (yyjson_obj_get(od, "target_phase")) {
        ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "target_phase", 0), 0, 7));
    } else if (yyjson_obj_get(od, "from_phase")) {
        ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "from_phase", 0), 0, 7));
    }
    if (yyjson_obj_get(od, "to_phase")) {
        ph2 = static_cast<std::uint32_t>(std::clamp(opt_int(od, "to_phase", 0), 0, 7));
    } else if (yyjson_obj_get(od, "phase2")) {
        ph2 = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase2", 0), 0, 7));
    } else if (yyjson_obj_get(od, "inner_phase")) {
        const int iph = opt_int(od, "inner_phase", -1);
        ph2 = iph < 0 ? 8u : static_cast<std::uint32_t>(std::clamp(iph, 0, 7));
    }
    op.aux = (ph & 0xFu) | ((ph2 & 0xFu) << 4u);
    if (yyjson_obj_get(od, "contact_c")) {
        const auto cq = static_cast<std::uint32_t>(
            std::clamp(static_cast<int>(std::round(opt_float(od, "contact_c", 0.5f) * 255.0f)), 1, 255));
        op.aux |= (cq << 8u);
    } else if (yyjson_obj_get(od, "thickness") &&
               op.combine_op == static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_thin_shell)) {
        const auto tq = static_cast<std::uint32_t>(
            std::clamp(static_cast<int>(std::round(opt_float(od, "thickness", 0.012f) / 0.002f)), 1, 255));
        op.aux |= (tq << 8u);
    }

    if (yyjson_obj_get(od, "k")) { op.p2[3] = opt_float(od, "k", 0.0f); }
    else if (yyjson_obj_get(od, "smooth_k")) { op.p2[3] = opt_float(od, "smooth_k", 0.0f); }
    else if (yyjson_obj_get(od, "bevel")) { op.p2[3] = opt_float(od, "bevel", 0.0f); }

    using Op = PhaseTreeOpCode;
    switch (static_cast<Op>(op.op_code)) {
        case Op::sphere:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.1f));
            break;
        case Op::ellipsoid:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "radii") ? yyjson_obj_get(od, "radii") : yyjson_obj_get(od, "size"),
                           op.p1.data(), 0.25f, 0.25f, 0.25f);
            break;
        case Op::capsule:
            read_vec3_into(yyjson_obj_get(od, "a") ? yyjson_obj_get(od, "a") : yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b") ? yyjson_obj_get(od, "b") : yyjson_obj_get(od, "pos_b"), op.p1.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.05f));
            break;
        case Op::rounded_cone:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "h", opt_float(od, "half_height", 0.1f));
            op.p1[0] = opt_float(od, "r1", opt_float(od, "r_bottom", 0.1f));
            op.p1[1] = opt_float(od, "r2", opt_float(od, "r_top", 0.1f));
            op.p1[3] = opt_float(od, "round", opt_float(od, "r_round", 0.01f));
            break;
        case Op::rounded_box:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "size") ? yyjson_obj_get(od, "size") : yyjson_obj_get(od, "half_extents"),
                           op.p1.data(), 0.25f, 0.25f, 0.25f);
            op.p1[3] = opt_float(od, "round", opt_float(od, "r", 0.01f));
            break;
        case Op::torus:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "major_r", opt_float(od, "R", 0.15f));
            op.p1[0] = opt_float(od, "minor_r", opt_float(od, "r", 0.015f));
            break;
        case Op::hex_prism:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.02f));
            op.p1[0] = opt_float(od, "h", opt_float(od, "half_height", 0.02f));
            op.p1[3] = opt_float(od, "round", 0.001f);
            break;
        case Op::cylinder:
            read_vec3_into(yyjson_obj_get(od, "a") ? yyjson_obj_get(od, "a") : yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b"), op.p1.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.05f));
            op.p1[3] = opt_float(od, "round", 0.0f);
            break;
        case Op::spline_tube:
            read_vec3_into(yyjson_obj_get(od, "a"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b"), op.p1.data());
            read_vec3_into(yyjson_obj_get(od, "c"), op.p2.data());
            op.p0[3] = opt_float(od, "r0", opt_float(od, "r", 0.02f));
            op.p1[3] = opt_float(od, "r1", 0.0f);
            break;
        case Op::spline_ribbon: {
            read_vec3_into(yyjson_obj_get(od, "a"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b"), op.p1.data());
            read_vec3_into(yyjson_obj_get(od, "c"), op.p2.data());
            const float w0 = opt_float(od, "w0", opt_float(od, "width", 0.045f));
            op.p0[3] = w0;
            op.p1[3] = opt_float(od, "t0", opt_float(od, "thickness", 0.012f));
            const float w1_r = std::clamp(opt_float(od, "w1", w0) / std::max(w0, 0.002f), 0.05f, 2.0f);
            const auto w1_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round(w1_r * 127.5f)), 1, 255));
            const float tw = yyjson_obj_get(od, "twist_deg") ? opt_float(od, "twist_deg", 0.0f) * kDeg2Rad : opt_float(od, "twist_rad", 0.0f);
            const auto tw_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round((tw / 6.2831853f + 0.5f) * 255.0f)), 1, 255));
            op.aux = (op.aux & 0xFFFFu) | (w1_q << 16u) | (tw_q << 24u);
        } break;
        case Op::symmetry_mirror: {
            read_vec3_into(yyjson_obj_get(od, "pivot") ? yyjson_obj_get(od, "pivot") : yyjson_obj_get(od, "pos"), op.p0.data());
            yyjson_val *ax = yyjson_obj_get(od, "axes");
            std::uint32_t m = 0u;
            if (ax && yyjson_is_str(ax)) {
                const auto s = upper_ascii(yyjson_get_str(ax));
                if (s.find('X') != std::string::npos) { m |= 1u; }
                if (s.find('Y') != std::string::npos) { m |= 2u; }
                if (s.find('Z') != std::string::npos) { m |= 4u; }
            } else if (ax) { m = static_cast<std::uint32_t>(std::max(opt_int(od, "axes", 0), 0)); }
            op.aux = m;
        } break;
        case Op::hollow_bell: {
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "h", opt_float(od, "half_height", 0.35f));
            op.p1 = {opt_float(od, "r_bot", opt_float(od, "r1", 0.30f)), opt_float(od, "r_top", opt_float(od, "r2", 0.14f)), opt_float(od, "wall_t", opt_float(od, "thickness", 0.0f)), opt_float(od, "round", 0.012f)};
            op.p2[0] = opt_float(od, "flare_pow", 1.75f);
            op.p2[1] = opt_float(od, "pleat_amp", 0.0f);
            op.p2[2] = opt_float(od, "pleat_freq", 5.0f);
            const auto ez_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round(std::clamp(opt_float(od, "ellip_z", 1.0f), 0.35f, 2.0f) * 127.5f)), 1, 255));
            const auto hw_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round(std::clamp(opt_float(od, "hem_wave", 0.0f), 0.0f, 0.25f) * 1000.0f)), 0, 255));
            op.aux = (op.aux & 0xFFFFu) | (ez_q << 16u) | (hw_q << 24u);
        } break;
        case Op::pt_layered:
        case Op::pt_smooth_layered:
            op.p0[3] = opt_float(od, "thickness", opt_float(od, "t", 0.006f));
            op.p1[0] = opt_float(od, "depth_pool_ratio", 0.0f);
            op.p1[1] = opt_float(od, "max_pool_add", 0.0f);
            if (yyjson_obj_get(od, "r")) { op.p2[3] = opt_float(od, "r", 0.005f); }
            op.aux = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
            break;
        case Op::pt_shrink:
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.0f));
            break;
        case Op::pt_remove:
            op.aux = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
            break;
        case Op::pt_interface: {
            op.p0[3] = opt_float(od, "eps", 0.012f);
            const auto pa = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase_a", 0), 0, 7));
            const auto pb = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase_b", 1), 0, 7));
            op.aux = pa | (pb << 4u);
        } break;
        case Op::pt_voronoi_chip: {
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "radius", opt_float(od, "r", 0.0f));
            op.p1[0] = opt_float(od, "scale", opt_float(od, "chip_scale", 4.5f));
            op.p1[1] = opt_float(od, "thresh", opt_float(od, "vein_width", 0.14f));
            op.p1[2] = opt_float(od, "seed", 1.0f);
            const auto m = upper_ascii(opt_str(od, "mode", ""));
            if (m == "FLAKE_CHANGE" || m == "PATINA_FLAKE") { op.p1[3] = 3.0f; }
            else if (m == "FLAKE" || m == "GLAZE_FLAKE" || m == "FBM_CHIP") { op.p1[3] = 2.0f; }
            else if (m == "VEINS" || (m.empty() && yyjson_obj_get(od, "to_phase"))) { op.p1[3] = 1.0f; }
            else { op.p1[3] = 0.0f; }
            op.p2[0] = opt_float(od, "warp_amp", 0.0f);
            op.p2[1] = opt_float(od, "warp_freq", 2.3f);
            if (yyjson_obj_get(od, "y_min") && yyjson_obj_get(od, "y_max")) {
                op.p2[2] = opt_float(od, "y_min", 0.0f);
                op.p2[3] = opt_float(od, "y_max", 0.0f);
            }
        } break;
        case Op::pt_drip_mask:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "y_base", opt_float(od, "drip_y", 0.45f));
            op.p1[0] = opt_float(od, "amp", opt_float(od, "drip_amp", 0.12f));
            op.p1[1] = opt_float(od, "freq", opt_float(od, "drip_freq", 5.0f));
            op.p1[2] = opt_float(od, "seed", 0.0f);
            op.p1[3] = opt_bool(od, "keep_above", true) ? 1.0f : -1.0f;
            break;
        case Op::pt_bound_skip:
            read_vec3_into(yyjson_obj_get(od, "center") ? yyjson_obj_get(od, "center") : yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.5f));
            op.p1[0] = opt_float(od, "margin", opt_float(od, "pad", 0.08f));
            op.aux = static_cast<std::uint32_t>(std::max(opt_int(od, "skip_count", 0), 0));
            break;
        case Op::asym_warp: {
            op.p0[3] = opt_float(od, "seed", 0.0f);
            yyjson_val *av = yyjson_obj_get(od, "amp");
            if (av && yyjson_is_num(av)) {
                const float a = static_cast<float>(yyjson_get_num(av));
                op.p1[0] = a; op.p1[1] = a * 0.65f; op.p1[2] = a * 0.40f;
            } else {
                read_vec3_into(av, op.p1.data(), 0.01f, 0.008f, 0.005f);
            }
            op.p1[3] = opt_float(od, "freq", 5.0f);
        } break;
        case Op::thumb_indent:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.05f));
            op.combine_op = static_cast<std::uint32_t>(PhaseTreeCombineOp::csg_smax);
            break;
        case Op::clay_round:
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.0f));
            break;
        case Op::sculpt_press: {
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.012f));
            float n[3]{0.0f, 1.0f, 0.0f};
            read_vec3_into(yyjson_obj_get(od, "normal"), n, 0.0f, 1.0f, 0.0f);
            const float nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            op.p1 = (nl > 1.0e-6f) ? std::array<float, 4>{n[0] / nl, n[1] / nl, n[2] / nl, std::max(opt_float(od, "depth", 0.001f), 0.0f)}
                                   : std::array<float, 4>{0.0f, 1.0f, 0.0f, std::max(opt_float(od, "depth", 0.001f), 0.0f)};
            op.p2 = {opt_float(od, "h_flat", 0.018f), opt_float(od, "h_fall", 0.012f), opt_float(od, "rim_bulge", 0.0f), opt_float(od, "aspect", 1.0f)};
        } break;
        case Op::sculpt_brim_gesture: {
            bool active = !opt_bool(od, "reset", false);
            if (yyjson_obj_get(od, "active")) { active = opt_bool(od, "active", true); }
            op.aux = active ? 1u : 0u;
            const float th = yyjson_obj_get(od, "theta0_rad") ? opt_float(od, "theta0_rad", 0.0f) : opt_float(od, "theta0_deg", 0.0f) * kDeg2Rad;
            op.p0 = {opt_float(od, "r0", 0.2356f), opt_float(od, "r_in", 0.1956f), th, opt_float(od, "arc_radius", opt_float(od, "r", 0.035f))};
            op.p1 = {opt_float(od, "dip_y", 0.0f), opt_float(od, "lift_y", 0.0f), opt_float(od, "lift_center_u", 0.70f), opt_float(od, "lift_half_u", 0.30f)};
            op.p2 = {opt_float(od, "pinch_r", 0.0f), opt_float(od, "sign_s", 1.0f), opt_float(od, "lip_bound", 1.80f), 0.0f};
        } break;
        case Op::local_xform: {
            bool active = !opt_bool(od, "reset", false);
            if (yyjson_obj_get(od, "active")) { active = opt_bool(od, "active", true); }
            op.aux = active ? 1u : 0u;
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            float rd[3]{0.0f, 0.0f, 0.0f};
            read_vec3_into(yyjson_obj_get(od, "rot_deg"), rd);
            op.p1[0] = rd[0] * kDeg2Rad;
            op.p1[1] = rd[1] * kDeg2Rad;
            op.p1[2] = rd[2] * kDeg2Rad;
            read_vec3_into(yyjson_obj_get(od, "scale"), op.p2.data(), 1.0f, 1.0f, 1.0f);
        } break;
        default:
            break;
    }
    return op;
}

struct LoadedHfScene {
    SceneSnapshot beauty_scene;
    SceneSnapshot phase_diag_scene;
    SceneSnapshot sculpt_diag_scene;
    SceneSnapshot groove_diag_scene;
    bool has_groove_ring{false};
    float groove_ref_m{0.003f};
    bool has_primary_instance{false};
    InstanceId primary_instance_id{};
    Vec3f primary_pos{0.0f, 0.0f, 0.0f};
    Vec3f primary_rot_deg{0.0f, 0.0f, 0.0f};
    Vec3f primary_scale{1.0f, 1.0f, 1.0f};
    std::string scene_id;
    std::string camera_name;
    std::uint32_t default_width{1024u};
    std::uint32_t default_height{1024u};
    std::uint32_t default_spp{512u};
    std::uint32_t default_seed{20261228u};
    std::uint32_t default_max_bounces{8u};
    std::uint32_t default_diffuse_bounces{4u};
    std::uint32_t default_glossy_bounces{4u};
    std::uint32_t default_transmission_bounces{6u};
    float exposure_ev{0.0f};
};

[[nodiscard]] LoadedHfScene load_hf_scene_ir(
    const fs::path &path, const std::string &mode, const std::string &camera_override,
    std::optional<std::uint32_t> height_override) {
    std::ifstream ifs{path, std::ios::binary};
    if (!ifs) {
        throw std::runtime_error{"Failed to open Scene IR file: " + path.string()};
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string raw = ss.str();

    yyjson_read_err err{};
    yyjson_doc *doc = yyjson_read_opts(
        const_cast<char *>(raw.data()), raw.size(), 0, nullptr, &err);
    if (!doc) {
        throw std::runtime_error{
            "JSON parse error in " + path.string() + ": " + (err.msg ? err.msg : "unknown")};
    }
    struct DocGuard { yyjson_doc *d; ~DocGuard() { yyjson_doc_free(d); } } guard{doc};

    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::runtime_error{"Scene IR root must be a JSON object"};
    }

    // Strict schema & version contract check (art-ceiling-20261228.md Decision A)
    const std::string schema = req_str(root, "schema", "root");
    if (schema != "hf.scene_ir") {
        throw std::runtime_error{"Unsupported Scene IR schema '" + schema + "' (expected 'hf.scene_ir')"};
    }
    yyjson_val *ver_val = yyjson_obj_get(root, "version");
    if (!ver_val || !yyjson_is_int(ver_val) || yyjson_get_int(ver_val) != 1) {
        throw std::runtime_error{"Unsupported Scene IR version (expected integer 1)"};
    }
    const std::string units = req_str(root, "units", "root");
    if (units != "meters") {
        throw std::runtime_error{"Unsupported Scene IR units '" + units + "' (expected 'meters')"};
    }
    yyjson_val *cs = req_obj(root, "coordinate_system", "root");
    const std::string handedness = req_str(cs, "handedness", "coordinate_system");
    const std::string up_axis = req_str(cs, "up_axis", "coordinate_system");
    if (handedness != "right_handed" || up_axis != "y_up") {
        throw std::runtime_error{"Expected right_handed y_up coordinate_system"};
    }

    LoadedHfScene out;
    out.scene_id = opt_str(root, "scene_id", "hf_scene");
    if (yyjson_val *rd = yyjson_obj_get(root, "render_defaults"); rd && yyjson_is_obj(rd)) {
        out.default_width = static_cast<std::uint32_t>(std::max(opt_int(rd, "width", 1024), 1));
        out.default_height = static_cast<std::uint32_t>(std::max(opt_int(rd, "height", 1024), 1));
        out.default_spp = static_cast<std::uint32_t>(std::max(opt_int(rd, "spp", 512), 1));
        out.default_seed = static_cast<std::uint32_t>(std::max(opt_int(rd, "seed", 20261228), 0));
        out.default_max_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "max_bounces", 8), 0));
        out.default_diffuse_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "diffuse_bounces", 4), 0));
        out.default_glossy_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "glossy_bounces", 4), 0));
        out.default_transmission_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "transmission_bounces", 6), 0));
    }

    // Resolve active camera vertical FOV early so pixel footprint (pixel_rad) is exact for Exp 06
    yyjson_val *cam_val_early = req_obj(root, "camera", "root");
    if (!camera_override.empty()) {
        if (yyjson_val *cams = yyjson_obj_get(root, "cameras"); cams && yyjson_is_obj(cams)) {
            if (yyjson_val *found = yyjson_obj_get(cams, camera_override.c_str()); found && yyjson_is_obj(found)) {
                cam_val_early = found;
            }
        }
    }
    const float early_vfov_deg = req_float(cam_val_early, "vertical_fov_deg", "camera");
    const std::uint32_t eff_h = std::max(height_override.value_or(out.default_height), 1u);
    const float pixel_rad =
        (2.0f * std::tan(0.5f * early_vfov_deg * kDeg2Rad)) / static_cast<float>(eff_h);

    // Parse materials
    yyjson_val *mats_obj = req_obj(root, "materials", "root");
    std::map<std::string, CeramicMaterialParams> mat_params;
    std::map<std::string, AgedGlaze06Params> aged06_params;
    std::map<std::string, MaterialId> mat_ids;
    std::map<std::string, ImageId> craft_image_cache;
    std::uint64_t next_id = 1u;

    auto register_craft_png = [&](const std::string &raw_path) -> std::uint64_t {
        if (raw_path.empty()) { return 0u; }
        fs::path img_path{raw_path};
        if (img_path.is_relative()) {
            img_path = path.parent_path() / img_path;
        }
        const std::string key = fs::weakly_canonical(img_path).string();
        if (const auto it = craft_image_cache.find(key); it != craft_image_cache.end()) {
            return it->second.value;
        }
        std::ifstream img_ifs{img_path, std::ios::binary | std::ios::ate};
        if (!img_ifs) {
            throw std::runtime_error{"Failed to open craft map PNG: " + img_path.string()};
        }
        const auto sz = img_ifs.tellg();
        if (sz <= 0) {
            throw std::runtime_error{"Craft map PNG is empty: " + img_path.string()};
        }
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
        img_ifs.seekg(0);
        if (!img_ifs.read(reinterpret_cast<char *>(bytes.data()), sz)) {
            throw std::runtime_error{"Failed reading craft map PNG: " + img_path.string()};
        }
        const ImageId iid{next_id++};
        ImageDesc desc{};
        desc.name = img_path.filename().string();
        desc.source_format = "png";
        desc.color_space = ImageColorSpace::data;
        desc.alpha_type = ImageAlphaType::channel_packed;
        desc.source_path = img_path.string();
        desc.encoded_data = std::move(bytes);
        desc.first_row_at_v_zero = true;
        out.beauty_scene.images.emplace(iid, std::move(desc));
        craft_image_cache.emplace(key, iid);
        return iid.value;
    };

    yyjson_obj_iter mat_it = yyjson_obj_iter_with(mats_obj);
    while (yyjson_val *k = yyjson_obj_iter_next(&mat_it)) {
        yyjson_val *mv = yyjson_obj_iter_get_val(k);
        if (!yyjson_is_obj(mv)) { continue; }
        CeramicMaterialParams p;
        p.name = yyjson_get_str(k);
        p.archetype = opt_str(mv, "archetype", "MAT_STONEWARE_BISQUE");
        p.base_color = opt_vec3(mv, "base_color_linear", p.base_color);
        p.secondary_color = opt_vec3(mv, "secondary_color_linear", p.base_color);
        p.pooling_color = opt_vec3(mv, "pooling_color_linear", p.pooling_color);
        p.edge_patina_color = opt_vec3(mv, "edge_patina_color_linear", p.edge_patina_color);
        p.roughness = opt_float(mv, "roughness", p.roughness);
        p.metallic = opt_float(mv, "metallic", p.metallic);
        p.ior = opt_float(mv, "ior", p.ior);
        p.specular_ior_level = opt_float(mv, "specular_ior_level", p.specular_ior_level);
        p.coat_weight = opt_float(mv, "coat_weight", p.coat_weight);
        p.coat_roughness = opt_float(mv, "coat_roughness", p.coat_roughness);
        p.coat_ior = opt_float(mv, "coat_ior", p.coat_ior);
        if (yyjson_val *craft = yyjson_obj_get(mv, "craft"); craft && yyjson_is_obj(craft)) {
            p.grain_scale = opt_float(craft, "grain_scale", p.grain_scale);
            p.grain_bump_strength = opt_float(craft, "grain_bump_strength", p.grain_bump_strength);
            p.grain_bump_distance = opt_float(craft, "grain_bump_distance", p.grain_bump_distance);
            p.speckle_scale = opt_float(craft, "speckle_scale", p.speckle_scale);
            p.speckle_strength = opt_float(craft, "speckle_strength", p.speckle_strength);
            p.crackle_scale = opt_float(craft, "crackle_scale", p.crackle_scale);
            p.crackle_width = opt_float(craft, "crackle_width", p.crackle_width);
            p.crackle_darken = opt_float(craft, "crackle_darken", p.crackle_darken);
            p.crackle_bump_strength = opt_float(craft, "crackle_bump_strength", p.crackle_bump_strength);
            p.brush_scale = opt_float(craft, "brush_scale", p.brush_scale);
            p.brush_strength = opt_float(craft, "brush_strength", p.brush_strength);
            p.brush_bump_strength = opt_float(craft, "brush_bump_strength", p.brush_bump_strength);
            p.brush_bump_distance = opt_float(craft, "brush_bump_distance", p.brush_bump_distance);
            p.pooling_strength = opt_float(craft, "pooling_strength", p.pooling_strength);
            p.edge_patina_width = opt_float(craft, "edge_patina_width", p.edge_patina_width);
            p.edge_patina_strength = opt_float(craft, "edge_patina_strength", p.edge_patina_strength);
            p.optical_pool_ratio = opt_float(craft, "optical_pool_ratio", p.optical_pool_ratio);
            p.optical_pool_ref_m = opt_float(craft, "optical_pool_ref_m", p.optical_pool_ref_m);
            p.optical_pool_tau_rgb = opt_vec3(craft, "optical_pool_tau_rgb", p.optical_pool_tau_rgb);
            p.optical_pool_force_eval = opt_bool(craft, "optical_pool_force_eval", p.optical_pool_force_eval);
            p.groove_pool_ref_m = opt_float(craft, "groove_pool_ref_m", p.groove_pool_ref_m);
            p.groove_pool_tau_rgb = opt_vec3(craft, "groove_pool_tau_rgb", p.groove_pool_tau_rgb);
            p.groove_pool_neutral_match_y = opt_bool(craft, "groove_pool_neutral_match_y", p.groove_pool_neutral_match_y);
            p.groove_pool_force_eval = opt_bool(craft, "groove_pool_force_eval", p.groove_pool_force_eval);
            if (p.groove_pool_ref_m > 1.0e-6f) {
                out.groove_ref_m = p.groove_pool_ref_m;
            }
            p.crack_map_image_id = register_craft_png(opt_str(craft, "crack_map_path", ""));
            p.fracture_attr_map_image_id = register_craft_png(opt_str(craft, "fracture_attr_map_path", ""));
            p.crown_map_eu = opt_vec3(craft, "crown_map_eu", p.crown_map_eu);
            p.crown_map_ev = opt_vec3(craft, "crown_map_ev", p.crown_map_ev);
            p.crown_map_extent_m = opt_float(craft, "crown_map_extent_m", p.crown_map_extent_m);
            p.crown_map_y_min = opt_float(craft, "crown_map_y_min", p.crown_map_y_min);
            p.crack_map_darken = opt_float(craft, "crack_map_darken", p.crack_map_darken);
            p.crack_map_bump_strength = opt_float(craft, "crack_map_bump_strength", p.crack_map_bump_strength);
            p.crack_map_coat_bump_strength = opt_float(craft, "crack_map_coat_bump_strength", p.crack_map_coat_bump_strength);
            p.fracture_age = opt_float(craft, "fracture_age", p.fracture_age);
            p.fracture_exposure = opt_float(craft, "fracture_exposure", p.fracture_exposure);
            p.fracture_abrasion = opt_float(craft, "fracture_abrasion", p.fracture_abrasion);
            p.fracture_deposition = opt_float(craft, "fracture_deposition", p.fracture_deposition);
            p.fracture_sidewall_rough_delta = opt_float(craft, "fracture_sidewall_rough_delta", p.fracture_sidewall_rough_delta);
            p.fracture_sidewall_coat_scale = opt_float(craft, "fracture_sidewall_coat_scale", p.fracture_sidewall_coat_scale);
            p.fracture_sidewall_tint = opt_float(craft, "fracture_sidewall_tint", p.fracture_sidewall_tint);
            p.fracture_clay_boundary_grit = opt_float(craft, "fracture_clay_boundary_grit", p.fracture_clay_boundary_grit);
            p.fracture_residual_thin_glaze = opt_float(craft, "fracture_residual_thin_glaze", p.fracture_residual_thin_glaze);
            p.fracture_crack_deposit = opt_float(craft, "fracture_crack_deposit", p.fracture_crack_deposit);
            p.weather_env_map_image_id = register_craft_png(opt_str(craft, "weather_env_map_path", ""));
            p.weather_wear_map_image_id = register_craft_png(opt_str(craft, "weather_wear_map_path", ""));
            p.weather_map_r_max_m = opt_float(craft, "weather_map_r_max_m", p.weather_map_r_max_m);
            p.weather_exposure_strength = opt_float(craft, "weather_exposure_strength", p.weather_exposure_strength);
            p.weather_runoff_strength = opt_float(craft, "weather_runoff_strength", p.weather_runoff_strength);
            p.weather_grip_strength = opt_float(craft, "weather_grip_strength", p.weather_grip_strength);
            p.weather_deposit_strength = opt_float(craft, "weather_deposit_strength", p.weather_deposit_strength);
            p.weather_mottle_strength = opt_float(craft, "weather_mottle_strength", p.weather_mottle_strength);
            p.weather_pinhole_strength = opt_float(craft, "weather_pinhole_strength", p.weather_pinhole_strength);
            p.paint_underside_color = opt_vec3(craft, "paint_underside_color_linear", p.paint_underside_color);
            p.paint_brush_strength = opt_float(craft, "paint_brush_strength", p.paint_brush_strength);
            p.paint_scratch_strength = opt_float(craft, "paint_scratch_strength", p.paint_scratch_strength);
            p.paint_edge_wear = opt_float(craft, "paint_edge_wear", p.paint_edge_wear);
        }
        AgedGlaze06Params a6{};
        a6.name = p.name;
        a6.archetype = p.archetype;
        a6.base_color = p.base_color;
        a6.roughness = p.roughness;
        a6.metallic = p.metallic;
        a6.ior = p.ior;
        a6.specular_ior_level = p.specular_ior_level;
        a6.coat_weight = p.coat_weight;
        a6.coat_roughness = p.coat_roughness;
        a6.coat_ior = p.coat_ior;
        a6.pixel_rad = pixel_rad;
        a6.a0_brush_scale = p.brush_scale;
        a6.a0_edge_patina_width = p.edge_patina_width;
        a6.a0_edge_patina_strength = p.edge_patina_strength;
        if (yyjson_val *g6 = yyjson_obj_get(mv, "glaze06"); g6 && yyjson_is_obj(g6)) {
            a6.coat_tint = opt_vec3(g6, "coat_tint", a6.coat_tint);
            a6.body_rough_spread = opt_float(g6, "body_rough_spread", a6.body_rough_spread);
            a6.coat_rough_lo_mul = opt_float(g6, "coat_rough_lo_mul", a6.coat_rough_lo_mul);
            a6.coat_rough_hi_mul = opt_float(g6, "coat_rough_hi_mul", a6.coat_rough_hi_mul);
            a6.kiln_mottle_strength = opt_float(g6, "kiln_mottle_strength", a6.kiln_mottle_strength);
            a6.macro_body_bump_strength = opt_float(g6, "macro_body_bump_strength", a6.macro_body_bump_strength);
            a6.macro_coat_bump_strength = opt_float(g6, "macro_coat_bump_strength", a6.macro_coat_bump_strength);
            a6.macro_bump_distance = opt_float(g6, "macro_bump_distance", a6.macro_bump_distance);
            a6.iron_scale = opt_float(g6, "iron_scale", a6.iron_scale);
            a6.iron_strength = opt_float(g6, "iron_strength", a6.iron_strength);
            a6.iron_feature_m = opt_float(g6, "iron_feature_m", a6.iron_feature_m);
            a6.pinhole_scale = opt_float(g6, "pinhole_scale", a6.pinhole_scale);
            a6.pinhole_strength = opt_float(g6, "pinhole_strength", a6.pinhole_strength);
            a6.pinhole_bump_strength = opt_float(g6, "pinhole_bump_strength", a6.pinhole_bump_strength);
            a6.pinhole_feature_m = opt_float(g6, "pinhole_feature_m", a6.pinhole_feature_m);
            a6.peel_scale = opt_float(g6, "peel_scale", a6.peel_scale);
            a6.peel_coat_bump = opt_float(g6, "peel_coat_bump", a6.peel_coat_bump);
            a6.peel_body_bump = opt_float(g6, "peel_body_bump", a6.peel_body_bump);
            a6.peel_rough_var = opt_float(g6, "peel_rough_var", a6.peel_rough_var);
            a6.peel_feature_m = opt_float(g6, "peel_feature_m", a6.peel_feature_m);
            a6.pit_scale = opt_float(g6, "pit_scale", a6.pit_scale);
            a6.pit_cluster_scale = opt_float(g6, "pit_cluster_scale", a6.pit_cluster_scale);
            a6.pit_strength = opt_float(g6, "pit_strength", a6.pit_strength);
            a6.pit_coat_bump = opt_float(g6, "pit_coat_bump", a6.pit_coat_bump);
            a6.pit_rough_boost = opt_float(g6, "pit_rough_boost", a6.pit_rough_boost);
            a6.pit_feature_m = opt_float(g6, "pit_feature_m", a6.pit_feature_m);
            a6.fog_scale = opt_float(g6, "fog_scale", a6.fog_scale);
            a6.fog_strength = opt_float(g6, "fog_strength", a6.fog_strength);
            a6.footprint_filter_scale = opt_float(g6, "footprint_filter_scale", a6.footprint_filter_scale);
            a6.toksvig_peel_rough = opt_float(g6, "toksvig_peel_rough", a6.toksvig_peel_rough);
            a6.toksvig_pit_rough = opt_float(g6, "toksvig_pit_rough", a6.toksvig_pit_rough);
            a6.toksvig_pin_rough = opt_float(g6, "toksvig_pin_rough", a6.toksvig_pin_rough);
            a6.zone_map_image_id = register_craft_png(opt_str(g6, "zone_map_path", ""));
            a6.zone_u_bounds = opt_vec3(g6, "zone_u_bounds", a6.zone_u_bounds);
            a6.zone_v_bounds = opt_vec3(g6, "zone_v_bounds", a6.zone_v_bounds);
            a6.zone_exposure_strength = opt_float(g6, "zone_exposure_strength", a6.zone_exposure_strength);
            a6.zone_grip_strength = opt_float(g6, "zone_grip_strength", a6.zone_grip_strength);
            a6.zone_groove_strength = opt_float(g6, "zone_groove_strength", a6.zone_groove_strength);
            a6.zone_leeward_strength = opt_float(g6, "zone_leeward_strength", a6.zone_leeward_strength);
            a6.zone_grip_coat_rough = opt_float(g6, "zone_grip_coat_rough", a6.zone_grip_coat_rough);
            a6.zone_grip_coat_weight = opt_float(g6, "zone_grip_coat_weight", a6.zone_grip_coat_weight);
            a6.zone_groove_y_max = opt_float(g6, "zone_groove_y_max", a6.zone_groove_y_max);
            a6.zone_groove_tau_rgb = opt_vec3(g6, "zone_groove_tau_rgb", a6.zone_groove_tau_rgb);
            a6.hat07_runoff_strength = opt_float(g6, "hat07_runoff_strength", a6.hat07_runoff_strength);
            a6.hat07_deposit_strength = opt_float(g6, "hat07_deposit_strength", a6.hat07_deposit_strength);
            a6.hat07_rub_strength = opt_float(g6, "hat07_rub_strength", a6.hat07_rub_strength);
        }
        const MaterialId mid{next_id++};
        mat_params.emplace(p.name, p);
        aged06_params.emplace(p.name, a6);
        mat_ids.emplace(p.name, mid);
    }

    // Lazily emit Cycles shader graphs ONLY for materials actually referenced
    // by the floor or active PhaseTree phases (slashes PTX size & JIT time 4x!).
    std::map<std::string, bool> mat_emitted;
    const bool is_weather_debug = (mode == "roughness" || mode == "fields_env" || mode == "fields_wear");
    auto ensure_material = [&](const std::string &mname) -> MaterialId {
        const auto mit = mat_ids.find(mname);
        if (mit == mat_ids.end()) {
            throw std::runtime_error{"Scene IR references unknown material: " + mname};
        }
        if (!mat_emitted[mname]) {
            const auto &mp = mat_params.at(mname);
            const auto &a6 = aged06_params.at(mname);
            const bool is_g06_07 = (mp.archetype == "MAT_AGED_GLAZE_06" || mp.archetype == "MAT_GOLDEN_GLAZE_07");
            ShaderGraph sg = (mode == "glaze06_bsdf")
                ? build_aged_glaze_06_bsdf_diag_graph(a6, !is_g06_07, &mp)
                : (mode == "glaze06_zones")
                    ? build_aged_glaze_06_zones_diag_graph(a6, &mp)
                    : is_weather_debug
                        ? build_weathering_debug_graph(mp, mode)
                        : (is_g06_07
                               ? build_aged_glaze_06_graph(a6, &mp)
                               : build_ceramic_material_graph(mp));
            out.beauty_scene.materials.emplace(
                mit->second,
                MaterialDesc{.name = mname, .shader = std::move(sg)});
            mat_emitted[mname] = true;
        }
        return mit->second;
    };

    MaterialId clay_mat_id{};
    if (auto it = mat_ids.find("grey_clay_override"); it != mat_ids.end()) {
        clay_mat_id = it->second;
    } else {
        CeramicMaterialParams clay_p;
        clay_p.name = "grey_clay_override";
        clay_p.archetype = "MAT_GREY_CLAY";
        clay_p.base_color = {0.42f, 0.41f, 0.39f};
        clay_p.roughness = 0.72f;
        clay_mat_id = MaterialId{next_id++};
        mat_params.emplace(clay_p.name, clay_p);
        aged06_params.emplace(clay_p.name, AgedGlaze06Params{.name = clay_p.name, .archetype = clay_p.archetype});
        mat_ids.emplace(clay_p.name, clay_mat_id);
    }
    if (mode == "clay") {
        ensure_material("grey_clay_override");
    }

    // Environment & World dome
    yyjson_val *env = req_obj(root, "environment", "root");
    const Vec3f dome_col = req_vec3(env, "dome_color_linear", "environment");
    const float dome_str = req_float(env, "dome_strength", "environment");
    const MaterialId world_mat_id{next_id++};
    out.beauty_scene.materials.emplace(
        world_mat_id, MaterialDesc{.name = "studio_world_dome", .shader = build_world_dome_graph(dome_col, dome_str)});
    out.beauty_scene.world_shader = world_mat_id;
    out.beauty_scene.world_sampling = WorldSampling::automatic;
    out.beauty_scene.revision = 1u;

    // Phase & Sculpt diagnostic scene materials
    const MaterialId diag_pt_mat{1u}, diag_bg_mat{2u};
    out.phase_diag_scene.revision = 1u;
    out.phase_diag_scene.materials.emplace(
        diag_pt_mat, MaterialDesc{.name = "diag_pt", .shader = build_phase_diagnostic_graph(true)});
    out.phase_diag_scene.materials.emplace(
        diag_bg_mat, MaterialDesc{.name = "diag_bg", .shader = build_phase_diagnostic_graph(false)});
    out.phase_diag_scene.world_shader = diag_bg_mat;

    out.sculpt_diag_scene.revision = 1u;
    out.sculpt_diag_scene.materials.emplace(
        diag_pt_mat, MaterialDesc{.name = "sculpt_diag_pt", .shader = build_sculpt_diagnostic_graph(true)});
    out.sculpt_diag_scene.materials.emplace(
        diag_bg_mat, MaterialDesc{.name = "sculpt_diag_bg", .shader = build_sculpt_diagnostic_graph(false)});
    out.sculpt_diag_scene.world_shader = diag_bg_mat;

    out.groove_diag_scene.revision = 1u;
    out.groove_diag_scene.materials.emplace(
        diag_pt_mat, MaterialDesc{.name = "groove_diag_pt", .shader = build_groove_diagnostic_graph(true, out.groove_ref_m)});
    out.groove_diag_scene.materials.emplace(
        diag_bg_mat, MaterialDesc{.name = "groove_diag_bg", .shader = build_groove_diagnostic_graph(false, out.groove_ref_m)});
    out.groove_diag_scene.world_shader = diag_bg_mat;

    // Studio floor quad (HF Y=y_m -> Psycles Z=y_m)
    yyjson_val *floor_obj = req_obj(env, "floor", "environment");
    if (opt_bool(floor_obj, "enabled", true)) {
        const float fy = opt_float(floor_obj, "y_m", 0.0f);
        const float half = opt_float(floor_obj, "half_extent_m", 6.0f);
        const std::string floor_mat_name = opt_str(floor_obj, "material", "studio_backdrop");
        const MaterialId floor_mid = ensure_material(floor_mat_name);
        TriangleMeshDesc floor_mesh;
        floor_mesh.name = "studio_floor";
        floor_mesh.positions = {
            {-half, -half, fy}, {half, -half, fy}, {half, half, fy}, {-half, half, fy}};
        floor_mesh.normals.values = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
        floor_mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
        floor_mesh.material_slots = {floor_mid};
        floor_mesh.triangle_material_slots = {0u, 0u};
        floor_mesh.triangle_smooth = {0u, 0u};

        const GeometryId floor_gid{next_id++};
        const InstanceId floor_iid{next_id++};
        out.beauty_scene.geometries.emplace(floor_gid, floor_mesh);
        out.beauty_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});

        floor_mesh.material_slots = {diag_bg_mat};
        out.phase_diag_scene.geometries.emplace(floor_gid, floor_mesh);
        out.phase_diag_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});
        out.sculpt_diag_scene.geometries.emplace(floor_gid, floor_mesh);
        out.sculpt_diag_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});
        out.groove_diag_scene.geometries.emplace(floor_gid, std::move(floor_mesh));
        out.groove_diag_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});
    }

    // Parse objects (PhaseTree)
    const Mat4f m_y2z = make_yup_to_zup_mat4();
    yyjson_val *objs = req_arr(root, "objects", "root");
    if (yyjson_arr_size(objs) == 0u) {
        throw std::runtime_error{"Scene IR 'objects' array must not be empty"};
    }
    yyjson_arr_iter obj_it = yyjson_arr_iter_with(objs);
    while (yyjson_val *ov = yyjson_arr_iter_next(&obj_it)) {
        const std::string name = req_str(ov, "name", "object");
        const std::string kind = req_str(ov, "kind", "object");
        if (kind != "phasetree") {
            throw std::runtime_error{"Unsupported object kind '" + kind + "' on '" + name + "'"};
        }
        const Vec3f bmin = req_vec3(ov, "bounds_min", name);
        const Vec3f bmax = req_vec3(ov, "bounds_max", name);
        yyjson_val *xf = req_obj(ov, "transform", name);
        const Vec3f pos = opt_vec3(xf, "pos", {0.0f, 0.0f, 0.0f});
        const Vec3f rot = opt_vec3(xf, "rot_deg", {0.0f, 0.0f, 0.0f});
        const Vec3f scl = opt_vec3(xf, "scale", {1.0f, 1.0f, 1.0f});

        yyjson_val *ph_mats = req_arr(ov, "phase_materials", name);
        std::vector<std::string> phase_mat_names;
        yyjson_arr_iter pm_it = yyjson_arr_iter_with(ph_mats);
        while (yyjson_val *pm = yyjson_arr_iter_next(&pm_it)) {
            if (!yyjson_is_str(pm)) {
                throw std::runtime_error{name + ": phase_materials entries must be strings"};
            }
            const std::string mname{yyjson_get_str(pm)};
            if (mat_ids.find(mname) == mat_ids.end()) {
                throw std::runtime_error{name + ": unknown phase material '" + mname + "'"};
            }
            phase_mat_names.push_back(mname);
        }

        yyjson_val *bp = req_obj(ov, "blueprint", name);
        yyjson_val *ops = req_arr(bp, "ops", name + ".blueprint");
        if (yyjson_arr_size(ops) == 0u) {
            throw std::runtime_error{name + ": blueprint.ops must not be empty"};
        }

        PhaseTreeGeometryDesc pt;
        pt.name = name;
        pt.bounds_min = bmin;
        pt.bounds_max = bmax;
        pt.surface_epsilon = 4.5e-5f;
        pt.normal_epsilon = 2.0e-4f;
        pt.max_steps = 384u;
        pt.refine_steps = 8u;
        pt.step_relaxation = 0.62f;

        std::array<bool, phasetree_max_phases> used_phases{};
        yyjson_arr_iter op_it = yyjson_arr_iter_with(ops);
        while (yyjson_val *od = yyjson_arr_iter_next(&op_it)) {
            const std::string op_name = upper_ascii(req_str(od, "op", "phasetree.op"));
            if (op_name == "SCULPT_GROOVE_RING" || op_name == "GROOVE_RING") {
                yyjson_val *knots = req_arr(od, "knots", "SCULPT_GROOVE_RING");
                const std::size_t n_knots = yyjson_arr_size(knots);
                const auto bisque_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "bisque_phase", 3), 0, 7));
                if (n_knots >= 3u) {
                    out.has_groove_ring = true;
                    const std::size_t n_ops = (n_knots + 2u) / 3u;
                    for (std::size_t chunk = 0u; chunk < n_ops; ++chunk) {
                        PhaseTreeOpDesc gop{};
                        gop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_groove_ring);
                        gop.mat_id = bisque_ph;
                        gop.aux = static_cast<std::uint32_t>(chunk * 3u) |
                                  (static_cast<std::uint32_t>(n_knots) << 16u);
                        for (std::size_t lane = 0u; lane < 3u; ++lane) {
                            const std::size_t ki = chunk * 3u + lane;
                            auto &dst = (lane == 0u) ? gop.p0 : ((lane == 1u) ? gop.p1 : gop.p2);
                            if (ki < n_knots) {
                                yyjson_val *kv = yyjson_arr_get(knots, ki);
                                if (kv && yyjson_is_arr(kv) && yyjson_arr_size(kv) >= 4u) {
                                    for (std::size_t c = 0u; c < 4u; ++c) {
                                        dst[c] = static_cast<float>(yyjson_get_num(yyjson_arr_get(kv, c)));
                                    }
                                } else {
                                    dst = {-1.0f, 0.0f, -1.0f, 0.0f};
                                }
                            } else {
                                dst = {-1.0f, 0.0f, -1.0f, 0.0f};
                            }
                        }
                        pt.ops.push_back(gop);
                    }
                }
                continue;
            }
            if (op_name == "SCULPT_GLAZE_FRACTURE" || op_name == "GLAZE_FRACTURE") {
                yyjson_val *win_arr = req_arr(od, "window", "SCULPT_GLAZE_FRACTURE");
                yyjson_val *poly_arr = req_arr(od, "polygon", "SCULPT_GLAZE_FRACTURE");
                yyjson_val *isl_arr = yyjson_obj_get(od, "island");
                const std::size_t n_win_v = yyjson_arr_size(win_arr);
                const std::size_t n_poly_v = yyjson_arr_size(poly_arr);
                const std::size_t n_isl_v = (isl_arr && yyjson_is_arr(isl_arr)) ? yyjson_arr_size(isl_arr) : 0u;
                if (n_win_v < 3u || n_win_v > 255u || n_poly_v < 3u || n_poly_v > 255u || n_isl_v > 255u) {
                    throw std::runtime_error{"SCULPT_GLAZE_FRACTURE vertex count out of range"};
                }
                const std::size_t n_win_ops = (n_win_v + 5u) / 6u;
                const std::size_t n_poly_ops = (n_poly_v + 2u) / 3u;
                const std::size_t n_isl_ops = (n_isl_v + 5u) / 6u;
                const std::size_t total_data_ops = 1u + n_win_ops + n_poly_ops + n_isl_ops;
                const auto bisque_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "bisque_phase", 3), 0, 7));

                const float blend_w = opt_float(od, "blend_w", 0.010f);
                const float z_knee = opt_float(od, "z_knee", 0.4f);
                const float chamfer_c = opt_float(od, "chamfer_c", 0.0f);
                const float y_min_gate = opt_float(od, "y_min_gate", 0.30f);

                float eu[3]{1.0f, 0.0f, 0.0f};
                float ev[3]{0.0f, 0.0f, 1.0f};
                read_vec3_into(yyjson_obj_get(od, "e_u"), eu, 1.0f, 0.0f, 0.0f);
                read_vec3_into(yyjson_obj_get(od, "e_v"), ev, 0.0f, 0.0f, 1.0f);

                float umin = 1.0e9f, umax = -1.0e9f, vmin = 1.0e9f, vmax = -1.0e9f;
                for (std::size_t k = 0u; k < n_win_v; ++k) {
                    yyjson_val *ptv = yyjson_arr_get(win_arr, k);
                    const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                    const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                    umin = std::min(umin, u); umax = std::max(umax, u);
                    vmin = std::min(vmin, v); vmax = std::max(vmax, v);
                }
                const float pad_bb = blend_w + 0.002f;

                PhaseTreeOpDesc hdr{};
                hdr.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                hdr.combine_op = static_cast<std::uint32_t>(total_data_ops);
                hdr.mat_id = bisque_ph |
                             (static_cast<std::uint32_t>(n_win_v) << 4u) |
                             (static_cast<std::uint32_t>(n_poly_v) << 12u) |
                             (static_cast<std::uint32_t>(n_isl_v) << 20u);
                hdr.aux = static_cast<std::uint32_t>(n_win_ops) |
                          (static_cast<std::uint32_t>(n_poly_ops) << 8u) |
                          (static_cast<std::uint32_t>(n_isl_ops) << 16u) |
                          (1u << 31u);
                hdr.p0 = {eu[0], eu[2], ev[0], ev[2]};
                hdr.p1 = {blend_w, z_knee, chamfer_c, y_min_gate};
                hdr.p2 = {umin - pad_bb, umax + pad_bb, vmin - pad_bb, vmax + pad_bb};
                pt.ops.push_back(hdr);

                PhaseTreeOpDesc scfg{};
                scfg.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                yyjson_val *isl_prof = yyjson_obj_get(od, "island_profile");
                if (isl_prof && yyjson_is_arr(isl_prof) && yyjson_arr_size(isl_prof) >= 2u) {
                    scfg.p2[0] = static_cast<float>(yyjson_get_num(yyjson_arr_get(isl_prof, 0u)));
                    scfg.p2[1] = static_cast<float>(yyjson_get_num(yyjson_arr_get(isl_prof, 1u)));
                }
                yyjson_val *spall = yyjson_obj_get(od, "spall");
                if (spall && yyjson_is_obj(spall) && opt_bool(spall, "enabled", true)) {
                    yyjson_val *sp0 = req_arr(spall, "p0", "spall");
                    yyjson_val *sp1 = req_arr(spall, "p1", "spall");
                    yyjson_val *sn = req_arr(spall, "normal", "spall");
                    scfg.p0 = {
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp0, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp0, 1u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp1, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp1, 1u)))};
                    scfg.p1 = {
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sn, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sn, 1u))),
                        opt_float(spall, "dx", 0.0014f),
                        opt_float(spall, "depth_z", 0.40f)};
                    scfg.p2[2] = opt_float(spall, "bw_at_zw", -0.0012f);
                    scfg.p2[3] = 1.0f;
                }
                pt.ops.push_back(scfg);

                auto emit_v6 = [&](yyjson_val *arr, std::size_t n_v, std::size_t n_ops) {
                    for (std::size_t c = 0u; c < n_ops; ++c) {
                        PhaseTreeOpDesc dop{};
                        dop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                        for (std::size_t l = 0u; l < 6u; ++l) {
                            const std::size_t vi = c * 6u + l;
                            if (vi >= n_v) { break; }
                            yyjson_val *ptv = yyjson_arr_get(arr, vi);
                            const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                            const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                            auto &dst = (l < 2u) ? dop.p0 : ((l < 4u) ? dop.p1 : dop.p2);
                            const std::size_t off = (l & 1u) * 2u;
                            dst[off] = u;
                            dst[off + 1u] = v;
                        }
                        pt.ops.push_back(dop);
                    }
                };
                emit_v6(win_arr, n_win_v, n_win_ops);
                for (std::size_t c = 0u; c < n_poly_ops; ++c) {
                    PhaseTreeOpDesc dop{};
                    dop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                    for (std::size_t l = 0u; l < 3u; ++l) {
                        const std::size_t vi = c * 3u + l;
                        if (vi >= n_poly_v) { break; }
                        yyjson_val *ptv = yyjson_arr_get(poly_arr, vi);
                        auto &dst = (l == 0u) ? dop.p0 : ((l == 1u) ? dop.p1 : dop.p2);
                        dst[0] = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                        dst[1] = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                        dst[2] = (yyjson_arr_size(ptv) >= 3u)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 2u)))
                                     : 0.0f;
                        dst[3] = (yyjson_arr_size(ptv) >= 4u)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 3u)))
                                     : 0.0f;
                    }
                    pt.ops.push_back(dop);
                }
                if (n_isl_v >= 3u) {
                    emit_v6(isl_arr, n_isl_v, n_isl_ops);
                }
                continue;
            }
            if (op_name == "SCULPT_PAINT_PATCH" || op_name == "PAINT_PATCH") {
                yyjson_val *poly_arr = req_arr(od, "polygon", "SCULPT_PAINT_PATCH");
                yyjson_val *flaps_arr = yyjson_obj_get(od, "flaps");
                const std::size_t n_poly_v = yyjson_arr_size(poly_arr);
                const std::size_t n_flaps = (flaps_arr && yyjson_is_arr(flaps_arr)) ? yyjson_arr_size(flaps_arr) : 0u;
                if (n_poly_v < 3u || n_poly_v > 255u || n_flaps > 8u) {
                    throw std::runtime_error{"SCULPT_PAINT_PATCH polygon/flap count out of range"};
                }
                const auto paint_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 1), 0, 7));
                used_phases[paint_ph] = true;
                const std::size_t n_poly_ops = (n_poly_v + 5u) / 6u;
                const std::size_t total_data_ops = n_flaps + n_poly_ops;

                float umin = 1.0e9f, umax = -1.0e9f, vmin = 1.0e9f, vmax = -1.0e9f;
                for (std::size_t k = 0u; k < n_poly_v; ++k) {
                    yyjson_val *ptv = yyjson_arr_get(poly_arr, k);
                    const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                    const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                    umin = std::min(umin, u); umax = std::max(umax, u);
                    vmin = std::min(vmin, v); vmax = std::max(vmax, v);
                }

                PhaseTreeOpDesc hdr{};
                hdr.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_paint_patch);
                hdr.combine_op = static_cast<std::uint32_t>(total_data_ops);
                hdr.aux = (1u << 31u) | paint_ph |
                          (static_cast<std::uint32_t>(n_poly_v) << 8u) |
                          (static_cast<std::uint32_t>(n_flaps) << 16u);
                hdr.p0 = {
                    opt_float(od, "az0_deg", 0.0f) * kDeg2Rad,
                    opt_float(od, "y0_m", 0.25f),
                    opt_float(od, "r_ref_m", 0.148f),
                    opt_float(od, "thickness_m", 0.0012f)};
                yyjson_val *bl = yyjson_obj_get(od, "blister");
                if (bl && yyjson_is_obj(bl)) {
                    hdr.p1 = {
                        opt_float(bl, "u", 0.0f),
                        opt_float(bl, "v", 0.0f),
                        opt_float(bl, "radius_m", 0.0f),
                        opt_float(bl, "height_m", 0.0f)};
                }
                hdr.p2 = {umin, umax, vmin, vmax};
                pt.ops.push_back(hdr);

                for (std::size_t fi = 0u; fi < n_flaps; ++fi) {
                    yyjson_val *fv = yyjson_arr_get(flaps_arr, fi);
                    PhaseTreeOpDesc fop{};
                    fop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_paint_patch);
                    yyjson_val *hp = req_arr(fv, "hinge", "flap");
                    yyjson_val *no = req_arr(fv, "normal", "flap");
                    const float nx = static_cast<float>(yyjson_get_num(yyjson_arr_get(no, 0u)));
                    const float ny = static_cast<float>(yyjson_get_num(yyjson_arr_get(no, 1u)));
                    const float nl = std::max(std::sqrt(nx * nx + ny * ny), 1.0e-6f);
                    fop.p0 = {
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(hp, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(hp, 1u))),
                        nx / nl, ny / nl};
                    fop.p1 = {
                        opt_float(fv, "length_m", 0.013f),
                        opt_float(fv, "s_min_m", -0.014f),
                        opt_float(fv, "s_max_m", 0.014f),
                        opt_float(fv, "curl_deg", 115.0f) * kDeg2Rad};
                    fop.p2 = {
                        opt_float(fv, "curl_power", 1.55f),
                        opt_bool(fv, "asymmetric", true) ? 1.0f : 0.0f,
                        opt_float(fv, "length_var", 0.18f),
                        opt_float(fv, "thickness_scale", 1.0f)};
                    pt.ops.push_back(fop);
                }

                for (std::size_t c = 0u; c < n_poly_ops; ++c) {
                    PhaseTreeOpDesc dop{};
                    dop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_paint_patch);
                    for (std::size_t l = 0u; l < 6u; ++l) {
                        const std::size_t vi = c * 6u + l;
                        if (vi >= n_poly_v) { break; }
                        yyjson_val *ptv = yyjson_arr_get(poly_arr, vi);
                        const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                        const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                        auto &dst = (l < 2u) ? dop.p0 : ((l < 4u) ? dop.p1 : dop.p2);
                        const std::size_t off = (l & 1u) * 2u;
                        dst[off] = u;
                        dst[off + 1u] = v;
                    }
                    pt.ops.push_back(dop);
                }
                continue;
            }
            const PhaseTreeOpDesc parsed_op = parse_phasetree_op(od);
            pt.ops.push_back(parsed_op);
            using Op = PhaseTreeOpCode;
            const auto code = static_cast<Op>(parsed_op.op_code);
            if (code != Op::local_xform && code != Op::asym_warp && code != Op::clay_round &&
                code != Op::sculpt_press && code != Op::sculpt_brim_gesture && code != Op::sculpt_groove_ring &&
                code != Op::sculpt_glaze_fracture && code != Op::sculpt_paint_patch &&
                code != Op::symmetry_mirror && code != Op::polar_repeat &&
                code != Op::pt_push && code != Op::pt_pop_over && code != Op::pt_pop_under &&
                code != Op::pt_shrink && code != Op::pt_remove && code != Op::pt_bound_skip) {
                used_phases[parsed_op.aux & 7u] = true;
                if (code == Op::pt_voronoi_chip || code == Op::pt_interface ||
                    parsed_op.combine_op == static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_change) ||
                    parsed_op.combine_op == static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_thin_shell)) {
                    used_phases[(parsed_op.aux >> 4u) & 7u] = true;
                }
            }
        }
        MaterialId fallback_slot = clay_mat_id;
        for (std::size_t pi = 0u; pi < phasetree_max_phases; ++pi) {
            if (used_phases[pi] && pi < phase_mat_names.size()) {
                fallback_slot = (mode == "clay") ? clay_mat_id : ensure_material(phase_mat_names[pi]);
                break;
            }
        }
        std::vector<MaterialId> beauty_slots(phasetree_max_phases, fallback_slot);
        for (std::size_t pi = 0u; pi < phasetree_max_phases; ++pi) {
            if (mode == "clay") {
                beauty_slots[pi] = clay_mat_id;
            } else if (used_phases[pi] && pi < phase_mat_names.size()) {
                beauty_slots[pi] = ensure_material(phase_mat_names[pi]);
            }
        }
        pt.material_slots = beauty_slots;

        const Mat4f world_xform = mul_mat4(m_y2z, make_hf_trs(pos, rot, scl));
        const GeometryId gid{next_id++};
        const InstanceId iid{next_id++};
        if (!out.has_primary_instance) {
            out.has_primary_instance = true;
            out.primary_instance_id = iid;
            out.primary_pos = pos;
            out.primary_rot_deg = rot;
            out.primary_scale = scl;
        }

        PhaseTreeGeometryDesc pt_diag = pt;
        pt_diag.material_slots.assign(phasetree_max_phases, diag_pt_mat);

        out.beauty_scene.phasetree_geometries.emplace(gid, std::move(pt));
        out.beauty_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});

        out.phase_diag_scene.phasetree_geometries.emplace(gid, pt_diag);
        out.phase_diag_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});

        out.sculpt_diag_scene.phasetree_geometries.emplace(gid, pt_diag);
        out.sculpt_diag_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});

        out.groove_diag_scene.phasetree_geometries.emplace(gid, std::move(pt_diag));
        out.groove_diag_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});
    }

    // Parse lights
    yyjson_val *lights = req_arr(root, "lights", "root");
    if (yyjson_arr_size(lights) == 0u) {
        throw std::runtime_error{"Scene IR 'lights' array must not be empty"};
    }
    yyjson_arr_iter l_it = yyjson_arr_iter_with(lights);
    while (yyjson_val *lv = yyjson_arr_iter_next(&l_it)) {
        const std::string lid_name = req_str(lv, "id", "light");
        const std::string ltype = req_str(lv, "type", lid_name);
        const Vec3f pos_p = yup_to_zup(req_vec3(lv, "position", lid_name));
        const Vec3f col = req_vec3(lv, "color_linear", lid_name);
        const float power = req_float(lv, "power_w", lid_name);

        LightDesc ld{};
        ld.name = lid_name;
        ld.color = col;
        ld.power = power;
        ld.normalize = true;
        ld.use_mis = true;
        ld.cast_shadow = opt_bool(lv, "cast_shadow", true);
        // Hide studio softboxes from camera rays (visible to diffuse/glossy/transmission/shadow)
        ld.visibility_mask =
            visibility_bit(RayVisibility::diffuse) |
            visibility_bit(RayVisibility::glossy) |
            visibility_bit(RayVisibility::transmission) |
            visibility_bit(RayVisibility::shadow);

        if (ltype == "area") {
            const Vec3f tgt_p = yup_to_zup(opt_vec3(lv, "target", {0.0f, 0.0f, 0.0f}));
            ld.type = LightType::area;
            ld.transform = make_area_light_transform(pos_p, tgt_p);
            ld.size = opt_float(lv, "size_u", 1.0f);
            ld.size_y = opt_float(lv, "size_v", ld.size);
            ld.spread = std::clamp(opt_float(lv, "spread_deg", 180.0f), 5.0f, 180.0f) * kDeg2Rad;
            ld.ellipse = opt_str(lv, "shape", "rect") == "disk";
        } else if (ltype == "point") {
            ld.type = LightType::point;
            Mat4f m{};
            m.elements[12u] = pos_p.x; m.elements[13u] = pos_p.y; m.elements[14u] = pos_p.z;
            ld.transform = m;
            ld.size = opt_float(lv, "radius", 0.05f);
            ld.is_sphere = true;
        } else {
            throw std::runtime_error{"Unsupported light type '" + ltype + "' on '" + lid_name + "'"};
        }
        out.beauty_scene.lights.emplace(LightId{next_id++}, std::move(ld));
    }

    // Parse camera (allow --camera override from `cameras` map)
    yyjson_val *cam_val = req_obj(root, "camera", "root");
    if (!camera_override.empty()) {
        yyjson_val *cams = yyjson_obj_get(root, "cameras");
        if (!cams || !yyjson_is_obj(cams)) {
            throw std::runtime_error{"--camera requested, but Scene IR has no 'cameras' map"};
        }
        yyjson_val *found = yyjson_obj_get(cams, camera_override.c_str());
        if (!found || !yyjson_is_obj(found)) {
            throw std::runtime_error{"Camera '" + camera_override + "' not found in Scene IR 'cameras'"};
        }
        cam_val = found;
    }
    out.camera_name = opt_str(cam_val, "name", "studio_main");
    const Vec3f cam_pos_p = yup_to_zup(req_vec3(cam_val, "position", "camera"));
    const Vec3f cam_tgt_p = yup_to_zup(req_vec3(cam_val, "target", "camera"));
    const Vec3f cam_up_p = yup_to_zup(req_vec3(cam_val, "up", "camera"));
    const float vfov_deg = req_float(cam_val, "vertical_fov_deg", "camera");
    if (!(vfov_deg > 0.0f && vfov_deg < 179.0f)) {
        throw std::runtime_error{"Invalid camera.vertical_fov_deg"};
    }
    out.exposure_ev = opt_float(cam_val, "exposure_ev", 0.0f);

    CameraDesc cam{};
    cam.name = out.camera_name;
    cam.projection = CameraProjection::perspective;
    cam.transform = make_camera_transform(cam_pos_p, cam_tgt_p, cam_up_p);
    cam.field_of_view = vfov_deg * kDeg2Rad;
    cam.horizontal_field_of_view = vfov_deg * kDeg2Rad;
    cam.sensor_fit = CameraSensorFit::vertical;
    cam.near_clip = opt_float(cam_val, "near_clip_m", 0.01f);
    cam.far_clip = opt_float(cam_val, "far_clip_m", 260.0f);
    cam.aperture_radius = opt_float(cam_val, "aperture_radius_m", 0.0f);
    cam.focal_distance = opt_float(cam_val, "focus_distance_m", 2.0f);
    cam.aperture_blades = static_cast<std::uint32_t>(std::max(opt_int(cam_val, "aperture_blades", 0), 0));

    const CameraId cid{next_id++};
    out.beauty_scene.cameras.emplace(cid, cam);
    out.beauty_scene.active_camera = cid;
    out.phase_diag_scene.cameras.emplace(cid, cam);
    out.phase_diag_scene.active_camera = cid;
    out.sculpt_diag_scene.cameras.emplace(cid, cam);
    out.sculpt_diag_scene.active_camera = cid;
    out.groove_diag_scene.cameras.emplace(cid, cam);
    out.groove_diag_scene.active_camera = cid;

    return out;
}

void write_pass_pfm(const io::MemoryOutputSink &sink, PassKind kind, const fs::path &path) {
    const auto *img = sink.find(kind);
    if (!img) { return; }
    if (!io::write_pfm(*img, path)) {
        throw std::runtime_error{"Failed writing PFM: " + path.string()};
    }
}

} // namespace

int main(int argc, char **argv) try {
    const auto t0 = Clock::now();
    auto o = parse_cli(argc, argv);
    if (!o.devices.prepare(argv[0])) { return 1; }
    if (o.devices.list_devices) { return 0; }

    auto loaded = load_hf_scene_ir(o.scene_path, o.mode, o.camera_name, o.height);
    const std::uint32_t width = o.width.value_or(loaded.default_width);
    const std::uint32_t height = o.height.value_or(loaded.default_height);
    const std::uint32_t spp = o.spp.value_or(loaded.default_spp);
    const std::uint32_t seed = o.seed.value_or(loaded.default_seed);
    const std::uint32_t max_bounces = o.max_bounces.value_or(loaded.default_max_bounces);

    // Apply optional raymarching overrides (e.g. dense-step oracle audit) identically to all scenes
    if (o.step_relax || o.max_steps || o.refine_steps) {
        auto apply_march = [&](SceneSnapshot &sn) {
            for (auto &[_, pt] : sn.phasetree_geometries) {
                if (o.step_relax) { pt.step_relaxation = *o.step_relax; }
                if (o.max_steps) { pt.max_steps = *o.max_steps; }
                if (o.refine_steps) { pt.refine_steps = *o.refine_steps; }
            }
        };
        apply_march(loaded.beauty_scene);
        apply_march(loaded.phase_diag_scene);
        apply_march(loaded.sculpt_diag_scene);
        apply_march(loaded.groove_diag_scene);
    }

    // Apply optional exact optical sensor shift (in pixels) identically to all passes
    if (o.pixel_shift_px) {
        const float denom = static_cast<float>(height);
        const float sx = (*o.pixel_shift_px)[0] / denom;
        const float sy = -(*o.pixel_shift_px)[1] / denom;
        auto apply_shift = [&](SceneSnapshot &sn) {
            for (auto &[_, c] : sn.cameras) {
                c.lens_shift_x = sx;
                c.lens_shift_y = sy;
            }
        };
        apply_shift(loaded.beauty_scene);
        apply_shift(loaded.phase_diag_scene);
        apply_shift(loaded.sculpt_diag_scene);
        apply_shift(loaded.groove_diag_scene);
    }

    fs::create_directories(o.out_dir);
    auto device = o.devices.create_device(argv[0]);

    EngineConfig cfg{};
    const std::uint32_t chunk_spp = std::max(1u, std::min(spp, o.chunk_spp.value_or(8u)));
    cfg.batch_film.samples = chunk_spp;
    Engine engine{device, cfg};

    auto render_chunked = [&](scene::RenderSession &sess, io::MemoryOutputSink &dst_sink) {
        for (std::uint32_t first = 0u; first < spp;) {
            const std::uint32_t cnt = std::min(spp - first, chunk_spp);
            if (!sess.render_samples(
                    {.first = first, .count = cnt, .offset = 0u, .total = spp}, dst_sink)) {
                throw std::runtime_error{"render_samples failed"};
            }
            first += cnt;
        }
    };

    RenderSettings settings{};
    settings.full_extent = {.width = width, .height = height};
    if (o.crop_tl) {
        const auto [cx, cy_tl, cw, ch] = *o.crop_tl;
        if (cw == 0u || ch == 0u || cx + cw > width || cy_tl + ch > height) {
            throw std::runtime_error{"--crop window outside render resolution"};
        }
        // Psycles RenderSettings::window uses top-left pixel coordinates matching output image Y.
        settings.window = {
            .x = cx,
            .y = cy_tl,
            .width = cw,
            .height = ch};
    }
    settings.seed = seed;
    settings.transparent_background = false;
    settings.pixel_filter = PixelFilter::blackman_harris;
    settings.filter_width = 1.5f;
    settings.integrator.max_bounces = max_bounces;
    settings.integrator.diffuse_bounces = std::min(max_bounces, loaded.default_diffuse_bounces);
    settings.integrator.glossy_bounces = std::min(max_bounces, loaded.default_glossy_bounces);
    settings.integrator.transmission_bounces = std::min(max_bounces, loaded.default_transmission_bounces);
    settings.integrator.sample_clamp_indirect = 10.0f;
    settings.integrator.filter_glossy = 0.5f;
    settings.integrator.use_light_tree = false;
    settings.integrator.direct_light_sampling = DirectLightSampling::multiple_importance_sampling;
    if (o.minimal_passes) {
        settings.passes = {{PassKind::combined, "combined", "", 4u}};
    } else {
        settings.passes = {
            {PassKind::combined, "combined", "", 4u},
            {PassKind::depth, "depth", "", 1u},
            {PassKind::geometric_normal, "geometric_normal", "", 3u},
            {PassKind::normal, "normal", "", 3u},
            {PassKind::albedo, "albedo", "", 3u},
            {PassKind::diffuse_direct, "diffuse_direct", "", 3u},
            {PassKind::diffuse_indirect, "diffuse_indirect", "", 3u},
            {PassKind::glossy_direct, "glossy_direct", "", 3u},
            {PassKind::glossy_indirect, "glossy_indirect", "", 3u},
        };
    }

    // Batch focus-sweep mode: fixed camera & lights, pull thin-lens focus distance across frames!
    if (!o.focus_sweep_m.empty()) {
        double total_render_s = 0.0;
        for (std::size_t fi = 0u; fi < o.focus_sweep_m.size(); ++fi) {
            for (auto &[_, c] : loaded.beauty_scene.cameras) { c.focal_distance = o.focus_sweep_m[fi]; }
            loaded.beauty_scene.revision += 1u;
            std::ostringstream fstem;
            fstem << o.stem << "_f" << std::setw(3) << std::setfill('0') << fi;
            auto compiled = engine.compile_scene(loaded.beauty_scene);
            if (!compiled.ok()) { return 1; }
            auto session = engine.create_session(*compiled.scene, settings);
            const auto tr0 = Clock::now();
            io::MemoryOutputSink sink;
            render_chunked(*session, sink);
            total_render_s += std::chrono::duration<double>(Clock::now() - tr0).count();
            write_pass_pfm(sink, PassKind::combined, o.out_dir / (fstem.str() + ".pfm"));
        }
        std::cout << "[psycles_render_hf_scene] FOCUS_SWEEP OK frames=" << o.focus_sweep_m.size()
                  << " render=" << total_render_s << "s\n";
        return 0;
    }

    // Batch light-sweep mode: fixed camera & object, rotate all studio lights around vertical axis!
    if (!o.light_sweep_angles_deg.empty()) {
        std::map<LightId, Mat4f> orig_light_xforms;
        for (const auto &[lid, ldesc] : loaded.beauty_scene.lights) {
            orig_light_xforms.emplace(lid, ldesc.transform);
        }
        double total_compile_s = 0.0;
        double total_render_s = 0.0;
        for (std::size_t fi = 0u; fi < o.light_sweep_angles_deg.size(); ++fi) {
            const Mat4f rz = make_rot_z_mat4(o.light_sweep_angles_deg[fi] * kDeg2Rad);
            for (auto &[lid, ldesc] : loaded.beauty_scene.lights) {
                ldesc.transform = mul_mat4(rz, orig_light_xforms.at(lid));
            }
            loaded.beauty_scene.revision += 1u;
            std::ostringstream fstem;
            fstem << o.stem << "_f" << std::setw(3) << std::setfill('0') << fi;
            const auto tc0 = Clock::now();
            auto compiled = engine.compile_scene(loaded.beauty_scene);
            if (!compiled.ok()) {
                for (const auto &d : compiled.diagnostics) { std::cerr << "compile error: " << d.message << "\n"; }
                return 1;
            }
            auto session = engine.create_session(*compiled.scene, settings);
            total_compile_s += std::chrono::duration<double>(Clock::now() - tc0).count();
            const auto tr0 = Clock::now();
            io::MemoryOutputSink sink;
            render_chunked(*session, sink);
            total_render_s += std::chrono::duration<double>(Clock::now() - tr0).count();
            write_pass_pfm(sink, PassKind::combined, o.out_dir / (fstem.str() + ".pfm"));
        }
        const double total_s = std::chrono::duration<double>(Clock::now() - t0).count();
        std::ofstream rf{o.out_dir / (o.stem + ".light_sweep_receipt.json")};
        rf << std::fixed << std::setprecision(4)
           << "{\n  \"scene_id\": \"" << loaded.scene_id << "\",\n  \"frames\": "
           << o.light_sweep_angles_deg.size() << ",\n  \"compile_s\": " << total_compile_s
           << ",\n  \"render_s\": " << total_render_s << ",\n  \"total_s\": " << total_s << "\n}\n";
        std::cout << "[psycles_render_hf_scene] LIGHT_SWEEP OK scene=" << loaded.scene_id
                  << " frames=" << o.light_sweep_angles_deg.size()
                  << " " << width << "x" << height << "@" << spp << "spp"
                  << " compile=" << total_compile_s << "s render=" << total_render_s
                  << "s total=" << total_s << "s\n";
        return 0;
    }

    // Batch turntable mode: render all requested object-Y yaw angles in one warm Device/Engine!
    if (!o.turntable_angles_deg.empty()) {
        const Mat4f m_y2z = make_yup_to_zup_mat4();
        double total_compile_s = 0.0;
        double total_render_s = 0.0;
        double total_diag_s = 0.0;
        RenderSettings diag_settings{};
        diag_settings.full_extent = {.width = width, .height = height};
        diag_settings.window = settings.window;
        diag_settings.seed = seed;
        diag_settings.pixel_filter = PixelFilter::box;
        diag_settings.filter_width = 1.0f;
        diag_settings.integrator.max_bounces = 0u;
        diag_settings.integrator.diffuse_bounces = 0u;
        diag_settings.integrator.glossy_bounces = 0u;
        diag_settings.passes = {{PassKind::combined, "phase_id", "", 4u}};

        for (std::size_t fi = 0u; fi < o.turntable_angles_deg.size(); ++fi) {
            const float ang_deg = o.turntable_angles_deg[fi];
            Vec3f rot = loaded.primary_rot_deg;
            rot.y += ang_deg;
            const Mat4f xform = mul_mat4(m_y2z, make_hf_trs(loaded.primary_pos, rot, loaded.primary_scale));
            loaded.beauty_scene.instances.at(loaded.primary_instance_id).transform = xform;
            loaded.beauty_scene.revision += 1u;
            loaded.phase_diag_scene.instances.at(loaded.primary_instance_id).transform = xform;
            loaded.phase_diag_scene.revision += 1u;

            std::ostringstream fstem;
            fstem << o.stem << "_f" << std::setw(3) << std::setfill('0') << fi;
            const std::string stem_i = fstem.str();

            const auto tc0 = Clock::now();
            auto compiled = engine.compile_scene(loaded.beauty_scene);
            if (!compiled.ok()) {
                for (const auto &d : compiled.diagnostics) { std::cerr << "compile error: " << d.message << "\n"; }
                return 1;
            }
            auto session = engine.create_session(*compiled.scene, settings);
            total_compile_s += std::chrono::duration<double>(Clock::now() - tc0).count();

            const auto tr0 = Clock::now();
            io::MemoryOutputSink sink;
            render_chunked(*session, sink);
            total_render_s += std::chrono::duration<double>(Clock::now() - tr0).count();
            write_pass_pfm(sink, PassKind::combined, o.out_dir / (stem_i + ".pfm"));
            if (!o.minimal_passes) {
                write_pass_pfm(sink, PassKind::depth, o.out_dir / (stem_i + ".depth.pfm"));
                write_pass_pfm(sink, PassKind::geometric_normal, o.out_dir / (stem_i + ".geometric_normal.pfm"));
                write_pass_pfm(sink, PassKind::normal, o.out_dir / (stem_i + ".normal.pfm"));
                write_pass_pfm(sink, PassKind::albedo, o.out_dir / (stem_i + ".albedo.pfm"));
            }

            if (!o.skip_phase_pass) {
                const auto td0 = Clock::now();
                auto dc = engine.compile_scene(loaded.phase_diag_scene);
                if (!dc.ok()) { return 1; }
                auto ds = engine.create_session(*dc.scene, diag_settings);
                io::MemoryOutputSink dsink;
                if (!ds->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, dsink)) {
                    throw std::runtime_error{"Turntable phase_diag failed"};
                }
                write_pass_pfm(dsink, PassKind::combined, o.out_dir / (stem_i + ".phase_id.pfm"));
                total_diag_s += std::chrono::duration<double>(Clock::now() - td0).count();
            }
        }
        const double total_s = std::chrono::duration<double>(Clock::now() - t0).count();
        const fs::path receipt_path = o.out_dir / (o.stem + ".turntable_receipt.json");
        {
            std::ofstream rf{receipt_path};
            rf << std::fixed << std::setprecision(4)
               << "{\n"
               << "  \"scene_id\": \"" << loaded.scene_id << "\",\n"
               << "  \"camera\": \"" << loaded.camera_name << "\",\n"
               << "  \"backend\": \"" << o.devices.backend << "\",\n"
               << "  \"mode\": \"" << o.mode << "\",\n"
               << "  \"width\": " << width << ",\n"
               << "  \"height\": " << height << ",\n"
               << "  \"spp\": " << spp << ",\n"
               << "  \"frames\": " << o.turntable_angles_deg.size() << ",\n"
               << "  \"compile_s\": " << total_compile_s << ",\n"
               << "  \"render_s\": " << total_render_s << ",\n"
               << "  \"phase_diag_s\": " << total_diag_s << ",\n"
               << "  \"total_s\": " << total_s << "\n"
               << "}\n";
        }
        std::cout << "[psycles_render_hf_scene] TURNTABLE OK scene=" << loaded.scene_id
                  << " frames=" << o.turntable_angles_deg.size()
                  << " " << width << "x" << height << "@" << spp << "spp"
                  << " compile=" << total_compile_s << "s render=" << total_render_s
                  << "s diag=" << total_diag_s << "s total=" << total_s << "s\n";
        return 0;
    }

    const auto t_compile0 = Clock::now();
    auto compiled = engine.compile_scene(loaded.beauty_scene);
    if (!compiled.ok()) {
        for (const auto &d : compiled.diagnostics) { std::cerr << "compile error: " << d.message << "\n"; }
        return 1;
    }

    auto session = engine.create_session(*compiled.scene, settings);
    const double compile_s = std::chrono::duration<double>(Clock::now() - t_compile0).count();

    const auto t_render0 = Clock::now();
    io::MemoryOutputSink sink;
    render_chunked(*session, sink);
    const double render_s = std::chrono::duration<double>(Clock::now() - t_render0).count();

    write_pass_pfm(sink, PassKind::combined, o.out_dir / (o.stem + ".pfm"));
    if (!o.minimal_passes) {
        write_pass_pfm(sink, PassKind::depth, o.out_dir / (o.stem + ".depth.pfm"));
        write_pass_pfm(sink, PassKind::geometric_normal, o.out_dir / (o.stem + ".geometric_normal.pfm"));
        write_pass_pfm(sink, PassKind::normal, o.out_dir / (o.stem + ".normal.pfm"));
        write_pass_pfm(sink, PassKind::albedo, o.out_dir / (o.stem + ".albedo.pfm"));
        write_pass_pfm(sink, PassKind::diffuse_direct, o.out_dir / (o.stem + ".diffuse_direct.pfm"));
        write_pass_pfm(sink, PassKind::diffuse_indirect, o.out_dir / (o.stem + ".diffuse_indirect.pfm"));
        write_pass_pfm(sink, PassKind::glossy_direct, o.out_dir / (o.stem + ".glossy_direct.pfm"));
        write_pass_pfm(sink, PassKind::glossy_indirect, o.out_dir / (o.stem + ".glossy_indirect.pfm"));
    }

    double phase_s = 0.0;
    if (!o.skip_phase_pass) {
        const auto t_ph0 = Clock::now();
        auto diag_compiled = engine.compile_scene(loaded.phase_diag_scene);
        if (!diag_compiled.ok()) {
            for (const auto &d : diag_compiled.diagnostics) { std::cerr << "diag compile error: " << d.message << "\n"; }
            return 1;
        }
        RenderSettings diag_settings{};
        diag_settings.full_extent = {.width = width, .height = height};
        diag_settings.window = settings.window;
        diag_settings.seed = seed;
        diag_settings.pixel_filter = PixelFilter::box;
        diag_settings.filter_width = 1.0f;
        diag_settings.integrator.max_bounces = 0u;
        diag_settings.integrator.diffuse_bounces = 0u;
        diag_settings.integrator.glossy_bounces = 0u;
        diag_settings.passes = {{PassKind::combined, "phase_id", "", 4u}};
        auto diag_session = engine.create_session(*diag_compiled.scene, diag_settings);
        io::MemoryOutputSink diag_sink;
        if (!diag_session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, diag_sink)) {
            throw std::runtime_error{"Phase diagnostic render failed"};
        }
        write_pass_pfm(diag_sink, PassKind::combined, o.out_dir / (o.stem + ".phase_id.pfm"));

        if (!o.minimal_passes) {
            auto sculpt_compiled = engine.compile_scene(loaded.sculpt_diag_scene);
            if (!sculpt_compiled.ok()) {
                for (const auto &d : sculpt_compiled.diagnostics) { std::cerr << "sculpt diag compile error: " << d.message << "\n"; }
                return 1;
            }
            auto sculpt_session = engine.create_session(*sculpt_compiled.scene, diag_settings);
            io::MemoryOutputSink sculpt_sink;
            if (!sculpt_session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sculpt_sink)) {
                throw std::runtime_error{"Sculpt diagnostic render failed"};
            }
            write_pass_pfm(sculpt_sink, PassKind::combined, o.out_dir / (o.stem + ".sculpt_diag.pfm"));

            if (loaded.has_groove_ring) {
                auto grv_compiled = engine.compile_scene(loaded.groove_diag_scene);
                if (!grv_compiled.ok()) {
                    for (const auto &d : grv_compiled.diagnostics) { std::cerr << "groove diag compile error: " << d.message << "\n"; }
                    return 1;
                }
                auto grv_session = engine.create_session(*grv_compiled.scene, diag_settings);
                io::MemoryOutputSink grv_sink;
                if (!grv_session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, grv_sink)) {
                    throw std::runtime_error{"Groove diagnostic render failed"};
                }
                write_pass_pfm(grv_sink, PassKind::combined, o.out_dir / (o.stem + ".groove_diag.pfm"));
            }
        }
        phase_s = std::chrono::duration<double>(Clock::now() - t_ph0).count();
    }

    const auto mem_info = device.query<luisa::compute::DeviceMemoryInfo>();
    double vram_used_mib = -1.0;
    double vram_total_mib = -1.0;
    if (mem_info) {
        if (mem_info->total_bytes.has_value()) {
            vram_total_mib = static_cast<double>(*mem_info->total_bytes) / (1024.0 * 1024.0);
        }
        if (mem_info->local_usage_bytes.has_value()) {
            vram_used_mib = static_cast<double>(*mem_info->local_usage_bytes) / (1024.0 * 1024.0);
        } else if (mem_info->total_bytes.has_value() && mem_info->free_bytes.has_value() &&
                   *mem_info->total_bytes >= *mem_info->free_bytes) {
            vram_used_mib =
                static_cast<double>(*mem_info->total_bytes - *mem_info->free_bytes) / (1024.0 * 1024.0);
        }
    }
    const double total_s = std::chrono::duration<double>(Clock::now() - t0).count();

    // Write structured receipt JSON
    const fs::path receipt_path = o.out_dir / (o.stem + ".receipt.json");
    {
        std::ofstream rf{receipt_path};
        rf << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"scene_id\": \"" << loaded.scene_id << "\",\n"
           << "  \"camera\": \"" << loaded.camera_name << "\",\n"
           << "  \"backend\": \"" << o.devices.backend << "\",\n"
           << "  \"mode\": \"" << o.mode << "\",\n"
           << "  \"width\": " << width << ",\n"
           << "  \"height\": " << height << ",\n"
           << "  \"spp\": " << spp << ",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"max_bounces\": " << max_bounces << ",\n"
           << "  \"exposure_ev\": " << loaded.exposure_ev << ",\n"
           << "  \"compile_s\": " << compile_s << ",\n"
           << "  \"render_s\": " << render_s << ",\n"
           << "  \"phase_diag_s\": " << phase_s << ",\n"
           << "  \"total_s\": " << total_s << ",\n"
           << "  \"vram_used_mib\": " << vram_used_mib << ",\n"
           << "  \"vram_total_mib\": " << vram_total_mib << "\n"
           << "}\n";
    }

    std::cout << "[psycles_render_hf_scene] OK scene=" << loaded.scene_id
              << " cam=" << loaded.camera_name
              << " backend=" << o.devices.backend
              << " mode=" << o.mode
              << " " << width << "x" << height << "@" << spp << "spp"
              << " compile=" << compile_s << "s render=" << render_s << "s"
              << " phase_diag=" << phase_s << "s vram_mib=" << vram_used_mib
              << " out=" << (o.out_dir / (o.stem + ".pfm")).string() << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "[psycles_render_hf_scene] ERROR: " << e.what() << "\n";
    return 1;
}
