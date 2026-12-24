#pragma once

#include "render_device_cli.h"
#include <psycles/scene/scene.h>
#include <psycles/bridge/usd/import/scene_loader.h>
#include <psycles/io/image.h>
#include <psycles/io/post_process.h>
#include <psycles/render/schedule/renderer.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace usd_render {

using namespace psycles::contract;
using namespace psycles::frontend_usd;
using namespace psycles::io;
using namespace psycles::luisa_backend;
using psycles::Mat4f;
using psycles::Vec2f;
using psycles::Vec3f;

struct CropRect {
    std::uint32_t x{};
    std::uint32_t y{};
    std::uint32_t w{};
    std::uint32_t h{};
};

struct CliArgs {
    struct AdditionalView {
        std::string camera;
        std::filesystem::path directory;
    };
    std::filesystem::path usd_path;
    psycles::examples::RenderDeviceOptions devices;
    std::string scheduler{"wavefront-staged"};
    std::string camera;
    std::vector<AdditionalView> additional_views;
    std::string element;
    std::uint32_t width{1024u};
    std::uint32_t height{429u};
    std::uint32_t spp{8u};
    std::uint32_t progress_spp{};
    bool checkpoint{};
    std::uint32_t seed{1u};
    std::uint32_t max_bounces{8u};
    std::uint32_t diffuse_bounces{4u};
    std::uint32_t glossy_bounces{4u};
    std::uint32_t transmission_bounces{8u};
    std::uint32_t transparent_bounces{8u};
    std::uint32_t volume_bounces{0u};
    float filter_glossy{0.0f};
    SpectralMode spectral_mode{SpectralMode::none};
    bool reflective_caustics{true};
    bool refractive_caustics{true};
    float sample_clamp_indirect{0.0f};
    std::uint32_t texture_limit{2048u};
    std::uint64_t vt_budget_mb{0u};
    bool vt_auto{};
    LuisaVirtualTextureCompressionMode vt_compression{LuisaVirtualTextureCompressionMode::off};
    LuisaVirtualTextureCopyQueueMode vt_copy_queue{LuisaVirtualTextureCopyQueueMode::off};
    bool vt_adaptive_bc{false};
    bool vt_pack_regular{false};
    std::uint64_t vt_native_bytes{UINT64_MAX};
    std::uint64_t vt_pack_bytes{8ull << 30u};
    std::string vt_native_file, vt_warm_file, vt_bc_catalog;
    std::optional<std::uint64_t> vt_host_bytes;
    std::uint64_t ooc_budget_mb{0u};
    std::uint32_t wavefront_frame_capacity{0u};
    bool include_pi{false};
    bool include_curves{false};
    std::optional<UsdCurveUvPair> curve_uv_pair;
    bool include_volumes{false};
    std::uint32_t volume_grid_max_dim{512u}; // 0 preserves the original axis-aligned lattice.
    bool enable_ptex{false};
    bool enable_displacement{false};
    int subdiv_level{-1};
    bool adaptive_subdivision{};
    bool adaptive_offscreen{};
    float subdivision_pixel_error{0.25f};
    bool explicit_subdivision{};
    bool explicit_displacement{};
    bool flat_cage{false};
    bool merge_static_meshes{true};
    std::optional<bool> share_identical_meshes;
    bool load_payloads{true};
    bool use_light_tree{true};
    bool inspect_prims{false};
    bool load_only{false};
    std::filesystem::path inspect_ptex_path;
    LuisaTextureMipMode mip_mode{LuisaTextureMipMode::mip0};
    bool sample_scaled_differentials{false};
    SecondaryFootprint secondary_footprint{SecondaryFootprint::ray_cone};
    std::uint32_t ptex_max_aniso{8u};
    bool legacy_ptex_lod{false};
    std::string film_tile{"auto"};
    std::uint32_t vt_tile_size{64u};
    bool vt_preflight{false};
    PixelFilter pixel_filter{PixelFilter::blackman_harris};
    float filter_width{1.5f};
    float filter_sigma{0.5f};
    SamplerKind sampler{SamplerKind::tabulated_sobol};
    bool albedo_only{false};
    bool raw_ptex_only{false};
    std::filesystem::path verify_ptex_parity_dir;
    std::filesystem::path dump_lod_dir;
    std::string curves_elements;
    std::string instancers_elements;
    float pi_cull_frustum_margin_deg{-1.0f};
    bool pi_spatial_batch{true};
    std::uint64_t pi_bake_max_tris_per_pi{2'000'000ull};
    std::uint32_t pi_bake_max_tris_per_instance{128u};
    std::uint32_t pi_patch_target_tris{250'000u};
    std::uint64_t pi_nested_proto_bake_max_tris{8'000'000ull};
    bool pi_nested_fit_budget{false};
    std::uint64_t pi_max_instances_per_pi{0ull};
    bool lossless_pi_partition{false};
    std::uint64_t pi_partition_threshold{50'000ull};
    std::uint32_t pi_partition_max_cells{256u};
    std::uint32_t pi_partition_max_insts_per_cell{393'216u};
    std::uint32_t pi_partition_page_records{};
    std::uint32_t pi_partition_slots{12u};
    std::string ooc_storage{"auto"};
    std::filesystem::path ooc_disk_dir;
    std::filesystem::path reconcile_json;
    std::filesystem::path verify_reconcile_json;
    std::string dump_material;
    std::string no_shadow_elements;
    std::string caustics_casters;
    std::string caustics_receivers;
    std::string caustics_lights;
    std::string photon_only_lights;
    std::string disable_lights;
    UsdMaterialPurpose material_purpose{UsdMaterialPurpose::all};
    bool default_light_camera_visibility{true};
    bool fit_camera_window{false};
    bool use_authored_camera_model{false};
    std::optional<double> time_code;
    std::optional<std::string> frame_range;
    std::filesystem::path anim_out_dir;
    bool anim_save_exr{false};
    bool enable_depth_of_field{true};
    bool explicit_depth_of_field{false};
    bool strict{false};
    psycles::contract::ImageColorSpace exr_color_space{psycles::contract::ImageColorSpace::linear};
    bool multiply_baked_occlusion{false};
    psycles::compiler::OpenPbrThinScattering open_pbr_thin_scattering{
        psycles::compiler::OpenPbrThinScattering::multi};
    CausticsMethod caustics_method{CausticsMethod::mnee};
    IntegratorConfig integrator_config{};
    SppmConfig sppm{};
    std::uint32_t nee_ris_candidates{0u};
    bool nee_ris_adaptive{true};
    bool sppm_pass{};
    bool sppm_volume_pass{};
    bool save_light_aovs{false};
    std::optional<Vec3f> debug_material_color;
    std::string debug_material_match;
    std::optional<CropRect> crop;
    float exposure_stops{0.0f};
    bool apply_tonemap{false};
    std::filesystem::path out_exr;
    std::filesystem::path out_png;
    std::filesystem::path out_aces_png;
    std::filesystem::path out_ppm;
    std::filesystem::path save_aovs_dir;
    bool depth_pass{};
};

struct FrameRangeSpec {
    bool is_auto{false};
    double start{0.0};
    double end{0.0};
    double step{1.0};
};

void print_usage(const char *argv0);
[[nodiscard]] bool parse_cli(int argc, char **argv, CliArgs &args);
[[nodiscard]] std::optional<FrameRangeSpec> parse_frame_range_spec(std::string_view spec);

[[nodiscard]] bool write_tonemapped_png(
    const PassImage &combined,
    const std::filesystem::path &out_png,
    const DisplayTransformOptions &display_opts,
    std::string *error);
[[nodiscard]] bool write_rgb8_png(
    std::uint32_t w,
    std::uint32_t h,
    const std::vector<std::uint8_t> &rgb8,
    const std::filesystem::path &out_png,
    std::string *error);
[[nodiscard]] PassImage extract_cropped_pass(
    const PassImage &src,
    const CropRect &crop);
[[nodiscard]] std::uint8_t to_unorm8_clamped(float v) noexcept;
[[nodiscard]] bool save_diagnostic_aovs(
    const std::vector<PassImage> &passes,
    const std::filesystem::path &dir,
    float exposure_stops,
    std::string *error);

#ifdef PSYCLES_HAS_PTEX
[[nodiscard]] bool run_ptex_parity_verification(
    const SceneSnapshot &snap,
    const CameraDesc &cam,
    const CliArgs &args,
    const PassImage *combined_pass,
    const PassImage *ng_pass);
#endif

} // namespace usd_render
