#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <psycles/contract/quad_refinement.h>
#include <psycles/contract/shader_graph.h>
#include <psycles/core/id.h>
#include <psycles/core/math.h>

namespace psycles::contract {

[[nodiscard]] constexpr std::uint64_t attribute_id(
    std::string_view name) noexcept {
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto character : name) {
        hash ^= static_cast<std::uint8_t>(character);
        hash *= 1099511628211ull;
    }
    return hash;
}

// Cycles exposes Pointiness as a standard geometry attribute rather than a
// user-named attribute. Keep its binding in a reserved namespace so a custom
// attribute called "pointiness" cannot alias it.
inline constexpr auto cycles_pointiness_attribute_id =
    attribute_id("geom:pointiness");

[[nodiscard]] inline std::uint64_t uv_attribute_id(
    std::string_view name) {
    std::string qualified{"geom:uv:"};
    qualified.append(name);
    return attribute_id(qualified);
}

[[nodiscard]] inline std::uint64_t uv_tangent_attribute_id(
    std::string_view name) {
    std::string qualified{"geom:tangent:"};
    qualified.append(name);
    return attribute_id(qualified);
}

[[nodiscard]] inline std::uint64_t
uv_undisplaced_tangent_attribute_id(std::string_view name) {
    std::string qualified{"geom:undisplaced_tangent:"};
    qualified.append(name);
    return attribute_id(qualified);
}

struct MaterialTag;
struct ImageTag;
struct GeometryTag;
struct InstanceTag;
struct CameraTag;
struct LightTag;

using MaterialId = Id<MaterialTag>;
using ImageId = Id<ImageTag>;
using GeometryId = Id<GeometryTag>;
using InstanceId = Id<InstanceTag>;
using CameraId = Id<CameraTag>;
using LightId = Id<LightTag>;

enum class EmissionSampling : std::uint8_t {
    none,
    automatic,
    front,
    back,
    front_back
};

// Cycles represents volume direct-light sampling as two independent
// techniques. Keeping the same bit algebra makes a stack of authored media
// composable: mixing distance and equiangular necessarily yields MIS.
enum class VolumeSampling : std::uint8_t {
    distance = 1u << 0u,
    equiangular = 1u << 1u,
    multiple_importance =
        (1u << 0u) | (1u << 1u)
};

enum class VolumeInterpolation : std::uint8_t {
    linear,
    cubic
};

// Blender/Cycles material displacement policy. This is deliberately an enum
// rather than a pair of booleans: the three authored states have distinct
// shader-evaluation and geometry-rebuild semantics.
enum class DisplacementMethod : std::uint8_t {
    bump,
    displacement,
    both
};

[[nodiscard]] constexpr bool uses_true_displacement(
    DisplacementMethod method) noexcept {
    return method == DisplacementMethod::displacement ||
           method == DisplacementMethod::both;
}

[[nodiscard]] constexpr bool uses_displacement_bump(
    DisplacementMethod method) noexcept {
    return method == DisplacementMethod::bump ||
           method == DisplacementMethod::both;
}

struct CyclesMaterialCompatMeta {
    // Index in Cycles' Scene::shaders vector, before per-hit shader flags
    // such as SHADER_CAST_SHADOW and SHADER_SMOOTH_NORMAL are applied.
    std::optional<std::uint32_t> shader_index;
    // Cycles Shader::pass_id, sourced from Blender Material.pass_index. This
    // remains independent of Scene::shaders identity: the SVM Object Info
    // node exposes it as Material Index without inspecting the shader graph.
    std::int32_t pass_id{};
};

struct MaterialDesc {
    std::string name;
    ShaderGraph shader;
    // Cycles Shader::use_transparent_shadow. This gates shadow-ray
    // transmission only; the original Transparent closure remains available
    // to camera and indirect surface evaluation.
    bool use_transparent_shadow{true};
    // Cycles Shader::use_bump_map_correction. This remains material
    // metadata beside the raw closure graph because structurally identical
    // graphs may use different correction policies at runtime.
    bool use_bump_map_correction{true};
    // This is the original Cycles material setting. It controls whether and
    // from which side an emissive closure participates in light sampling; it
    // never replaces or pre-evaluates the closure graph above.
    EmissionSampling emission_sampling{
        EmissionSampling::automatic};
    // The original Cycles volume-sampling policy. Blender's current default
    // is Multiple Importance; this remains metadata beside the raw closure
    // graph and is interpreted only when the material is active in a volume
    // stack.
    VolumeSampling volume_sampling{
        VolumeSampling::multiple_importance};
    // Cycles Shader::volume_interpolation_method controls volume-grid
    // attribute filtering and contributes directly to KernelShader flags.
    VolumeInterpolation volume_interpolation{
        VolumeInterpolation::linear};
    // Cycles keeps geometry with true displacement in object space even when
    // it has a single user. The raw graph is retained above; this enum owns
    // the exact authored BUMP/DISPLACEMENT/BOTH policy.
    DisplacementMethod displacement_method{
        DisplacementMethod::bump};
    // Optional optical Abbe number (V_d) for Cauchy spectral dispersion in
    // refractive closures. Non-positive disables dispersion.
    float dispersion_abbe{0.0f};
    // Optional Cycles-differential metadata omitted by USD / DCC builders.
    std::optional<CyclesMaterialCompatMeta> cycles_compat;
};

enum class ImageColorSpace : std::uint8_t {
    data,
    linear,
    srgb, // Cycles filters encoded texels, then applies the transfer.
    acescg,
    // Apply the sRGB transfer to each texel before interpolation. The
    // shader receives a linear sample. No primary or gamut conversion.
    srgb_linear_filter
};

enum class ImageAlphaType : std::uint8_t {
    straight,
    premultiplied,
    channel_packed,
    ignore,
    // An encoded scalar in A, treated like a color channel for filtering.
    alpha_as_color
};

struct ImageUdimTileDesc {
    std::uint32_t tile_id{1001u};
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<std::uint8_t> encoded_data;
    std::string source_path;
    bool load_failed{};
};

struct ImageUdimDesc {
    std::vector<ImageUdimTileDesc> tiles;
    // Optional scene-linear sampler result for a hole in a sparse tile set.
    // Unspecified retains the ordinary missing-image diagnostic color.
    std::optional<Vec4f> missing_value;

    [[nodiscard]] bool empty() const noexcept { return tiles.empty(); }
};

struct ImageDesc {
    std::string name;
    std::string source_format;
    ImageColorSpace color_space{ImageColorSpace::data};
    ImageAlphaType alpha_type{ImageAlphaType::straight};
    std::uint32_t width{};
    std::uint32_t height{};
    std::string source_path;
    std::vector<std::uint8_t> encoded_data;
    // An assigned image whose original loader could not obtain pixels.
    // Cycles keeps its ImageManager identity and sampler, but full-image
    // sampling returns IMAGE_MISSING_RGBA before wrapping or texture access.
    bool load_failed{};
    // Optional UDIM tile mapping (designed to map onto VirtualTextureCache).
    std::optional<ImageUdimDesc> udim;
    // In some archives texture row 0 corresponds to V=0. Resolve UDIM
    // coordinates first so this does not reflect the entire tile grid.
    bool first_row_at_v_zero{false};
};

enum class MeshAttributeDomain : std::uint8_t {
    point,
    corner,
    face
};

template<typename T>
struct MeshAttribute {
    MeshAttributeDomain domain{MeshAttributeDomain::point};
    std::vector<T> values;
};

// Source topology retained for Cycles' mesh-sync Pointiness construction.
// These are the evaluated Blender point normals and original (pre-triangle-
// tessellation) edges. Pointiness is derived from them by Psycles at scene
// synchronization time; this is geometry preprocessing, never shader baking.
struct MeshPointinessSource {
    std::vector<Vec3f> point_normals;
    std::vector<std::array<std::uint32_t, 2u>> edges;
};

enum class VolumeGridFormat : std::uint8_t {
    dense_float32 = 0u,
    nanovdb = 1u,
    openvdb = 2u,
    // Continuous five-octave gradient noise with optional domain warping.
    // The payload contains three float32 values (density, frequency, wispiness).
    procedural_cloud = 3u
};

// Optional volumetric field attached to meshes or scene-level volumes.
// A procedural field is evaluated directly in object space within its bounds.
struct VolumeGridDesc {
    std::string name;
    VolumeGridFormat format{VolumeGridFormat::nanovdb};
    std::uint32_t channels{1u};
    Mat4f index_to_object{};
    Vec3f bounds_min{};
    Vec3f bounds_max{};
    std::vector<std::uint8_t> payload;
    std::string source_path;
};

struct CyclesMeshCompatMeta {
    // Cycles keeps CORNER/BYTE_COLOR in its original four-byte storage and
    // performs sRGB plus working-space conversion in the attribute fetch.
    std::map<
        std::string,
        MeshAttribute<std::array<std::uint8_t, 4u>>,
        std::less<>>
        byte_color_attributes;
    // First triangle in Cycles' global primitive array.
    std::optional<std::uint32_t> primitive_offset;
};

struct TriangleMeshDesc {
    std::string name;
    std::vector<Vec3f> positions;
    MeshAttribute<Vec3f> normals;
    MeshAttribute<Vec2f> uv;
    // `uv` remains a total shader-coordinate field and may therefore contain
    // zero placeholders. This optional distinguishes those placeholders from
    // a real standard UV layer. Programmatic scenes that omit it preserve the
    // historical inference from whether `uv` contains values.
    std::optional<bool> default_uv_available;
    // Serialized Blender MikkTSpace tangent input. The Luisa scene stage
    // regenerates corner frames with the aligned Cycles Mikk implementation
    // so true displacement can maintain separate current and ORIGINAL
    // attributes. When no real default UV exists, Cycles' spherical-position
    // fallback is used instead of mistaking the total zero UV buffer for a
    // genuine map. xyz is the tangent and w is the orientation sign.
    MeshAttribute<Vec4f> uv_tangents;
    // Every evaluated Blender UV layer is retained by name. The active layer
    // is also present in `uv`/`uv_tangents` for the unnamed Cycles contract.
    // Named UV Map and Normal Map nodes select these immutable attributes by
    // their structure-time layer name.
    std::map<std::string, MeshAttribute<Vec2f>, std::less<>>
        uv_layers;
    std::map<std::string, MeshAttribute<Vec4f>, std::less<>>
        uv_tangent_layers;
    // Cycles' Generated attribute is evaluated from the undeformed position
    // in Blender texture space. Keeping it explicit avoids reconstructing a
    // subtly different bounding-box mapping in a device backend.
    MeshAttribute<Vec3f> generated;
    // Volume shaders do not have a surface primitive from which Generated
    // can be interpolated. Cycles instead transforms the object-space
    // shading position with ATTR_STD_GENERATED_TRANSFORM. Blender bundles
    // preserve that affine transform explicitly; programmatic scenes may
    // omit it and let the runtime derive the ordinary bounds mapping.
    std::optional<Mat4f> generated_transform;
    // Named vertex/corner values are stored in scene-linear space.
    std::map<std::string, MeshAttribute<Vec4f>, std::less<>>
        color_attributes;
    std::map<std::string, MeshAttribute<float>, std::less<>>
        float_attributes;
    std::map<std::string, MeshAttribute<Vec2f>, std::less<>>
        float2_attributes;
    std::map<std::string, MeshAttribute<Vec3f>, std::less<>>
        float3_attributes;
    // Blender's ID-level default color name, used by Cycles to bind
    // ATTR_STD_VERTEX_COLOR independently from explicitly named requests.
    std::optional<std::string> default_color_attribute;
    std::optional<MeshPointinessSource> pointiness_source;
    std::vector<std::array<std::uint32_t, 3u>> triangles;
    std::vector<MaterialId> material_slots;
    std::vector<std::uint32_t> triangle_material_slots;
    // Cycles' SHADER_SMOOTH_NORMAL flag is a per-triangle topology
    // property. It gates shadow-terminator geometry offset and cannot be
    // reconstructed reliably from corner-normal values.
    std::vector<std::uint8_t> triangle_smooth;
    // Optional per-triangle Ptex quad mapping: packed (ptex_face_id << 1) | tri_in_quad
    // (0 for first triangle of a quad, 1 for second triangle of a split quad).
    std::vector<std::uint32_t> triangle_ptex_face_data;
    // Explicit per-triangle Ptex base face ID and corner Ptex (u, v) coordinates
    // (preserved across triangulation, winding flips, Catmull-Clark subdiv, and merging).
    std::vector<std::uint32_t> triangle_ptex_face_id;
    MeshAttribute<Vec2f> ptex_uv;
    // Face-domain ATTR_STD_RANDOM_PER_ISLAND values, already hashed with the
    // Cycles hash. This must not be interpolated across a triangle.
    std::vector<float> triangle_random_per_island;
    // Adaptive subdivision meshes are never eligible for Cycles' static
    // object-transform application. This is source geometry metadata, not a
    // tessellation or baking result.
    bool uses_adaptive_subdivision{};
    // Optional volumetric grids attached to this mesh's bounding volume.
    std::vector<VolumeGridDesc> volume_grids;
    // Optional Cycles-differential metadata omitted by USD / DCC builders.
    std::optional<CyclesMeshCompatMeta> cycles_compat;
    // When set, positions and triangles are the control cage, and only the
    // evaluated finite quads may be traced. Shared across snapshot copies.
    std::shared_ptr<const QuadRefinement> refinement;
    // For vector-valued point normals, interpolate the authored vectors
    // before normalization and orient Ng to the result at the hit. The
    // ordinary Cycles path keeps its unit-direction convention.
    bool authoritative_vertex_normals{};
};

// Cycles keeps legacy particle hair as an independent Geometry rather than
// tessellating it into the emitter mesh. The control points and radii below
// are therefore source geometry, not a render-time mesh approximation. A
// renderer backend is responsible for applying the selected Cycles curve
// intersection model to every adjacent key pair.
enum class CurveShape : std::uint8_t {
    ribbon,
    thick,
    thick_linear
};

// Normal profile across a camera-facing strip. The intersection remains
// on the strip for all three modes. Cylindrical sweeps the normal through
// a half turn as the transverse coordinate runs from -1 to 1.
enum class CurveRibbonProfile : std::uint8_t {
    standard,
    flat,
    cylindrical
};

enum class CurveBasis : std::uint8_t {
    catmull_rom,
    bspline,
    // Four independent cardinal controls per source polynomial knot span.
    // The strand, material, segment count and subdivision level are retained.
    bspline_spans,
    // OpenUSD nonperiodic Catmull-Rom has two authored exterior controls.
    // Cycles catmull_rom instead clamps the endpoints of the visible keys.
    catmull_rom_nonperiodic,
    linear,
    // Four keys per cubic Bezier span, in [out handle, start, end, in
    // handle] order. This keeps the two visible keys at +1 and +2 for
    // segment attributes. A shared endpoint is repeated at the next span.
    bezier_spans
};

[[nodiscard]] constexpr bool curve_uses_independent_spans(CurveBasis basis) noexcept {
    return basis == CurveBasis::bspline_spans || basis == CurveBasis::bezier_spans;
}

[[nodiscard]] constexpr bool curve_basis_is_bspline(CurveBasis basis) noexcept {
    return basis == CurveBasis::bspline || basis == CurveBasis::bspline_spans;
}

[[nodiscard]] constexpr bool curve_uses_four_controls(CurveBasis basis) noexcept {
    return curve_uses_independent_spans(basis) || basis == CurveBasis::bspline ||
           basis == CurveBasis::catmull_rom_nonperiodic;
}

struct CyclesCurveCompatMeta {
    // Curves and curve segments occupy independent Cycles primitive spaces;
    // neither offset may be reconstructed from triangle primitive offsets.
    std::optional<std::uint32_t> curve_offset;
    std::optional<std::uint32_t> segment_offset;
};

// Curve-domain UVs are constant along a strand. A key-domain layer can
// instead vary linearly between knots or follow the position basis.
struct CurveKeyUvLayer {
    enum class Interpolation : std::uint8_t { linear, basis };
    Interpolation interpolation{Interpolation::linear};
    std::vector<Vec2f> values;
};

struct CurveGeometryDesc {
    std::string name;
    CurveShape shape{CurveShape::ribbon};
    CurveBasis basis{CurveBasis::catmull_rom};
    // Cycles subdivides each Catmull-Rom key interval into 2^subdivisions
    // intersection intervals, clamped by its scene parameter range.
    std::uint32_t subdivisions{2u};
    // xyz is the object-space key position and w is the object-space radius.
    std::vector<Vec4f> keys;
    // One entry per curve. The end of a curve is the next entry, or
    // keys.size() for the final curve.
    std::vector<std::uint32_t> curve_first_key;
    std::vector<MaterialId> material_slots;
    std::vector<std::uint32_t> curve_material_slots;
    // Cycles stores legacy particle-hair UV coordinates on the curve domain:
    // every strand receives the root coordinate reconstructed on its emitter.
    // The active-render layer supplies ATTR_STD_UV while named UV Map nodes
    // address the same immutable values by layer name.
    std::optional<std::string> default_uv_layer;
    std::map<std::string, std::vector<Vec2f>, std::less<>> uv_layers;
    std::map<std::string, CurveKeyUvLayer, std::less<>> key_uv_layers;
    // Named emitter CORNER/BYTE_COLOR attributes are projected by Blender's
    // particle system to one scene-linear value per strand, exactly as
    // Cycles stores ATTR_ELEMENT_CURVE. These are raw geometry attributes;
    // material closure evaluation remains entirely in the Luisa SVM.
    std::map<std::string, std::vector<Vec4f>, std::less<>> color_attributes;
    // Cycles Hair Info attributes retain their native domains: Intercept is
    // per key, while Length and Random are per curve.
    std::vector<float> intercept;
    std::vector<float> length;
    std::vector<float> random;
    // Optional Cycles-differential metadata omitted by USD / DCC builders.
    std::optional<CyclesCurveCompatMeta> cycles_compat;
    // An oriented ribbon sweeps its width along normal x tangent. An empty
    // array retains the Cycles camera-facing ribbon or round cross section.
    std::vector<Vec3f> orientation_normals;
    // Varying widths interpolate between visible knots, even when the
    // centerline and vertex attributes are cubic.
    bool linear_radii{};
    // Some interchange formats request ray-facing normals on round fibers.
    // This never changes their intersection distance or their silhouettes.
    bool ray_facing_normals{};
    // Oriented USD ribbons can interpolate normals between knots even
    // when position and radius are cubic.
    bool linear_normals{};
    CurveRibbonProfile ribbon_profile{CurveRibbonProfile::standard};
};

struct MotionTransformKey {
    float time{};
    Mat4f transform;
};
using MotionTransform = MotionTransformKey;

// Raw source record passed to BlenderSync::sync_dupli_particle. `system`
// preserves equality of Cycles ParticleSystemKey groups but is deliberately
// not a device offset. The runtime filters groups by actual SVM attribute
// demand, appends records in object-sync order, inserts dummy entry zero, and
// only then resolves KernelObject::particle_index.
struct CyclesParticleSource {
    std::uint32_t system{};
    std::uint32_t source_index{};
    float age{};
    float lifetime{};
    Vec3f location{};
    Vec4f rotation{};
    float size{};
    Vec3f velocity{};
    Vec3f angular_velocity{};
};

struct CyclesInstanceCompatMeta {
    // Topmost Blender parent name copied to Cycles Object::asset_name for
    // Cryptomatte.
    std::string asset_name;
    // Lossless source integer used by KernelObject.
    std::optional<std::uint32_t> random_id;
    // Stable index produced by BlenderSync/ObjectManager.
    std::optional<std::uint32_t> object_index;
    std::int32_t light_group{-1};
    bool is_blender_instance{};
    std::optional<CyclesParticleSource> particle_source;
};

enum class RayVisibility : std::uint32_t {
    camera = 1u << 0u,
    diffuse = 1u << 1u,
    glossy = 1u << 2u,
    transmission = 1u << 3u,
    shadow = 1u << 4u,
    volume_scatter = 1u << 5u
};

[[nodiscard]] constexpr std::uint32_t visibility_bit(
    RayVisibility visibility) noexcept {
    return static_cast<std::uint32_t>(visibility);
}

inline constexpr auto all_ray_visibility =
    visibility_bit(RayVisibility::camera) |
    visibility_bit(RayVisibility::diffuse) |
    visibility_bit(RayVisibility::glossy) |
    visibility_bit(RayVisibility::transmission) |
    visibility_bit(RayVisibility::shadow) |
    visibility_bit(RayVisibility::volume_scatter);

// An exclusive value of a triangle instance's visibility_mask. Register
// its emissive triangles for lighting, but let every ray pass through.
// This is not an additional ray type. Existing all-rays masks (including
// 0xff and ~0u) retain their usual intersection and sampling behavior.
inline constexpr std::uint32_t sampled_emission_only_visibility = 1u << 6u;
static_assert((sampled_emission_only_visibility & all_ray_visibility) == 0u);
[[nodiscard]] constexpr bool sampled_emission_only(std::uint32_t visibility) noexcept {
    return visibility == sampled_emission_only_visibility;
}
[[nodiscard]] constexpr std::uint32_t instance_ray_visibility(std::uint32_t visibility) noexcept {
    return sampled_emission_only(visibility) ? 0u :
           visibility == ~std::uint32_t{0u} ? all_ray_visibility : visibility;
}

// Illumination and shadow membership are independent of camera visibility.
// Share the (usually empty) exclusions across placements with the same links.
struct InstanceLightLinks {
    std::vector<LightId> excluded_lights;
    std::vector<LightId> excluded_shadow_lights;
    bool exclude_world{};
    bool exclude_world_shadow{};
};

struct InstanceDesc {
    std::string name;
    GeometryId geometry;
    Mat4f transform;
    std::vector<MotionTransformKey> motion;
    std::vector<MaterialId> material_overrides;
    // Cycles Object Info.Random in [0, 1], computed from Object::random_id.
    float random{};
    // Cycles Particle Info indexes its particle table separately from object
    // identity. Zero is the non-particle sentinel used by ordinary objects.
    std::uint32_t particle_index{};
    // Cycles Object::shadow_terminator_geometry_offset. This is evaluated per
    // instance because objects sharing a mesh may author different values.
    float shadow_terminator_geometry_offset{};
    // Cycles Object::ao_distance. Zero inherits the world Fast GI distance;
    // non-zero values replace it for the ray leaving this exact object.
    float ambient_occlusion_distance{};
    std::uint32_t visibility_mask{all_ray_visibility};
    // Cycles folds shadow-catcher membership into sampled-emitter shader
    // identity. Keep it per instance because shared geometry may be instanced
    // both as a catcher and as an ordinary object.
    bool is_shadow_catcher{};
    bool use_holdout{};
    bool is_caustics_caster{};
    bool is_caustics_receiver{};
    bool hidden_in_primary_tlas{};
    // Raw BlenderSync Object inputs consumed by Cycles' KernelObject table.
    // These are deliberately not folded into material parameters: Object
    // Info and Texture Coordinate read them per instance at shader runtime.
    Vec3f object_color{};
    float object_alpha{};
    std::int32_t object_pass_id{};
    Vec3f dupli_generated{};
    Vec2f dupli_uv{};
    // Authored Object value. Cycles converts it to the reciprocal frequency
    // correction while constructing KernelObject; retaining the source value
    // keeps the scene contract lossless.
    float shadow_terminator_shading_offset{};
    // Optional Cycles-differential metadata omitted by USD / DCC builders.
    std::optional<CyclesInstanceCompatMeta> cycles_compat;
    std::shared_ptr<const InstanceLightLinks> light_links;
};

enum class CameraProjection : std::uint8_t {
    perspective,
    orthographic,
    panorama
};

enum class CameraSensorFit : std::uint8_t {
    horizontal,
    vertical,
    automatic
};

struct CameraSensor {
    float lens_mm{};
    float width_mm{};
    float height_mm{};
};

// Projection defines the ideal gate. The optional camera model changes how a
// sensor sample generates a ray, independently of aperture sampling.
enum class CameraModelKind : std::uint8_t {
    standard,
    classic_3de,
    compound_lens
};

struct Classic3DECoefficients {
    // Focal length divided by half the original physical film diagonal.
    // Independent of gate fit, raster size and render window.
    float focal_over_radius{1.0f};
    float distortion{};
    float anamorphic_squeeze{1.0f};
    float curvature_x{};
    float curvature_y{};
    float quartic{};

    [[nodiscard]] constexpr bool is_identity() const noexcept {
        return distortion == 0.0f && curvature_x == 0.0f &&
               curvature_y == 0.0f && quartic == 0.0f;
    }
};

struct CompoundLens;

struct CameraModelDesc {
    CameraModelKind kind{CameraModelKind::standard};
    Classic3DECoefficients classic_3de{};
    std::shared_ptr<const CompoundLens> compound_lens;

    [[nodiscard]] constexpr CameraModelKind effective_kind() const noexcept {
        if (kind == CameraModelKind::classic_3de && classic_3de.is_identity()) {
            return CameraModelKind::standard;
        }
        return kind;
    }
};

struct CameraDesc {
    std::string name;
    CameraProjection projection{CameraProjection::perspective};
    Mat4f transform;
    // Optional multi-key camera motion transforms (time in [0, 1] shutter interval).
    std::vector<MotionTransformKey> motion;
    // field_of_view is the vertical sensor angle. Blender also exposes a
    // horizontal sensor angle; keeping both avoids baking the source
    // render aspect ratio into the scene contract.
    float field_of_view{0.78539816339f};
    float horizontal_field_of_view{0.78539816339f};
    CameraSensorFit sensor_fit{CameraSensorFit::vertical};
    float orthographic_scale{1.0f};
    float lens_shift_x{};
    float lens_shift_y{};
    float near_clip{1.0e-4f};
    float far_clip{1.0e5f};
    float aperture_radius{};
    float focal_distance{};
    std::uint32_t aperture_blades{};
    float aperture_rotation{};
    float aperture_ratio{1.0f};
    // Preserve Blender's physical projection inputs. Reconstructing them
    // from angle_x/y loses the sensor-fit operation order (AUTO always uses
    // sensor width, including portrait renders). Old bundles keep the angle
    // representation by leaving this absent.
    std::optional<CameraSensor> sensor;
    Vec2f pixel_aspect{1.0f, 1.0f};
    CameraModelDesc model;
};

enum class LightType : std::uint8_t {
    point,
    spot,
    area,
    distant,
    background,
    // Finite, outward emitting lateral surface. Local X length = size,
    // local Y/Z radius = size_y. The affine transform is applied in full.
    cylinder
};

struct CyclesLightCompatMeta {
    std::string asset_name;
    std::optional<std::uint32_t> shader_index;
    std::optional<std::uint32_t> object_index;
    std::int32_t light_group{-1};
    std::optional<std::uint32_t> random_id;
    std::optional<CyclesParticleSource> particle_source;
};

struct LightDesc {
    std::string name;
    LightType type{LightType::point};
    Mat4f transform;
    Vec3f color{1.0f, 1.0f, 1.0f};
    float power{1.0f};
    float size{};
    float size_y{};
    float spread{3.14159265359f};
    float spot_angle{0.78539816339f};
    float spot_smooth{0.15f};
    // Interpolate over the fraction spot_smooth of the half angle. This
    // modulates radiance, independently of an area emitter's shape/spread.
    // Cycles spots use their native cosine-space blend by default.
    bool angular_cone{};
    float angle{};
    bool normalize{true};
    bool ellipse{};
    bool is_sphere{true};
    // A planar emitter can radiate from both faces with the same radiance.
    bool two_sided{};
    // Cycles area-light portal. Portals are environment sampling geometry,
    // never ordinary analytic emitters.
    bool is_portal{};
    std::optional<MaterialId> shader;
    bool use_mis{true};
    bool cast_shadow{true};
    std::uint32_t visibility_mask{all_ray_visibility};
    bool is_shadow_catcher{};
    bool use_holdout{};
    bool is_caustics_caster{};
    bool is_caustics_receiver{};
    bool hidden_in_primary_tlas{};
    bool is_caustics_light{};
    // Supply a source to the photon pass without introducing a second
    // direct, camera-visible, or volume-sampled emitter.
    bool photon_only{};
    // Opaque light geometry terminates camera rays after emission. Analytic
    // lights keep their usual additive hit behavior unless explicitly set.
    bool opaque_to_camera{};
    // CyclesLightSettings::max_bounces. This limits NEE selection of lamp
    // emitters; it does not hide a lamp reached by forward path tracing.
    std::uint32_t max_bounces{1024u};
    // Analytic lamps are ordinary entries in Cycles' scene->objects vector.
    // Their light color/power above is distinct from these Object Info fields.
    Vec3f object_color{};
    float object_alpha{};
    std::int32_t object_pass_id{};
    float object_random{};
    std::uint32_t particle_index{};
    Vec3f dupli_generated{};
    Vec2f dupli_uv{};
    float shadow_terminator_shading_offset{};
    float shadow_terminator_geometry_offset{0.1f};
    // Optional Cycles-differential metadata omitted by USD / DCC builders.
    std::optional<CyclesLightCompatMeta> cycles_compat;
    float diffuse{1.0f};
    float specular{1.0f};
};

struct EnvironmentSunDesc {
    Vec3f direction{0.0f, 0.0f, 1.0f};
    // Disk-average radiance. The Cycles Nishita sun uses the radial profile
    // 0.4 + 0.6 * sqrt(1 - r^2), whose unit-disk average is 0.8.
    Vec3f radiance{};
    float angular_radius{};
};

struct NishitaSkyDesc {
    // Cycles' simplified node parameters. `sun_rotation` already follows the
    // Cycles device convention after Blender's node-space wrap.
    float sun_elevation{};
    float sun_rotation{};
    float angular_diameter{-1.0f};
    float sun_intensity{1.0f};
    float altitude{};
    float air_density{1.0f};
    float dust_density{1.0f};
    float ozone_density{1.0f};
    float background_strength{1.0f};
};

struct EnvironmentDesc {
    std::string name;
    std::uint32_t width{};
    std::uint32_t height{};
    // Linear RGB, top-to-bottom equirectangular rows. The sun discs are
    // excluded and represented by `suns` so they can be sampled explicitly.
    std::vector<Vec3f> pixels;
    std::vector<EnvironmentSunDesc> suns;
    // Procedural Cycles Nishita data is compiled into a Luisa precompute
    // kernel. It is intentionally not a Blender/Cycles-baked image.
    std::optional<NishitaSkyDesc> nishita;
};

enum class WorldSampling : std::uint8_t {
    none,
    automatic,
    manual
};

struct BlenderColorSpaceCompatMeta {
    Vec3f luma_weights{0.2126f, 0.7152f, 0.0722f};
};

// Working-space colorimetry transforms (scene-linear RGB <-> CIE XYZ / Rec.709).
// DCC frontends convert authored color spaces here; Shader nodes such as Blackbody
// and Wavelength consume the canonical transforms directly.
struct ShaderColorSpace {
    Vec3f xyz_to_r{3.2404542f, -1.5371385f, -0.4985314f};
    Vec3f xyz_to_g{-0.9692660f, 1.8760108f, 0.0415560f};
    Vec3f xyz_to_b{0.0556434f, -0.2040259f, 1.0572252f};
    Vec3f rec709_to_r{1.0f, 0.0f, 0.0f};
    Vec3f rec709_to_g{0.0f, 1.0f, 0.0f};
    Vec3f rec709_to_b{0.0f, 0.0f, 1.0f};
    Vec3f luma_weights{0.2126f, 0.7152f, 0.0722f};
    // Optional Blender OCIO primitive conversion luma override.
    std::optional<BlenderColorSpaceCompatMeta> blender_compat;

    [[nodiscard]] constexpr Vec3f effective_luma_weights() const noexcept {
        return blender_compat ? blender_compat->luma_weights : luma_weights;
    }
};

enum class CoordinateHandedness : std::uint8_t {
    right_handed = 0u,
    left_handed = 1u
};

enum class UpAxis : std::uint8_t {
    z_up = 0u,
    y_up = 1u
};

// Canonical Psycles core coordinate and unit convention:
//   - Handedness: right-handed
//   - World/object space: Z-up, 1 world unit = 1 meter
//   - Camera local space: +X right, +Y up, -Z forward (lower-left raster UV)
// DCC frontends (e.g., Y-up USD stages) convert at their frontend boundary
// into this canonical basis before submitting SceneSnapshot / SceneDelta.
struct SceneCoordinateConvention {
    CoordinateHandedness handedness{CoordinateHandedness::right_handed};
    UpAxis up_axis{UpAxis::z_up};
    float meters_per_unit{1.0f};
};

struct PartitionedInstanceRecord {
    std::array<float, 12u> transform_3x4{};
    std::uint32_t template_index{};
    std::uint32_t global_id{};
};
static_assert(sizeof(PartitionedInstanceRecord) == 56u);

struct PartitionedInstanceTemplate {
    InstanceId template_instance_id{};
    GeometryId geometry{};
    std::uint32_t ray_visibility{all_ray_visibility};
};

struct InstancedPartitionCell {
    Vec3f bounds_min{};
    Vec3f bounds_max{};
    std::uint32_t first_record{};
    std::uint32_t record_count{};
};

struct InstancedPartitionSet {
    std::vector<PartitionedInstanceTemplate> templates;
    std::vector<InstancedPartitionCell> cells;
    std::vector<PartitionedInstanceRecord> records;
    // Nonzero for spatial subpages. These retain the unsplit cache's physical
    // bank count and record budget while cells index individually loadable pages.
    std::uint32_t coarse_cell_count{};
    std::uint32_t coarse_max_records{};
};

struct CyclesSceneCompatMeta {
    std::optional<std::uint32_t> background_object_index;
    std::string background_asset_name;
    std::optional<std::uint32_t> object_count;
    bool uses_light_linking{};
    std::int32_t background_light_group{-1};
};
using CyclesCompatMeta = CyclesSceneCompatMeta;

// Closed volumes may overlap and accumulate on an object stack. An explicit
// interface instead assigns a single medium to each outgoing ray, including
// reflections. Its opposite side is vacuum. Geometry is oriented so the
// assigned medium lies on the negative side of the geometric normal.
enum class MediumBoundaryPolicy : std::uint8_t { closed_stack, outgoing_side };

struct SceneSnapshot {
    std::uint64_t revision{};
    SceneCoordinateConvention coordinate_convention{};
    std::map<MaterialId, MaterialDesc> materials;
    std::map<ImageId, ImageDesc> images;
    std::map<GeometryId, TriangleMeshDesc> geometries;
    std::map<GeometryId, CurveGeometryDesc> curve_geometries;
    std::map<InstanceId, InstanceDesc> instances;
    std::map<CameraId, CameraDesc> cameras;
    std::map<LightId, LightDesc> lights;
    std::map<std::string, VolumeGridDesc, std::less<>> volume_grids;
    std::optional<CameraId> active_camera;
    std::optional<MaterialId> world_shader;
    std::optional<EnvironmentDesc> environment;
    ShaderColorSpace shader_color_space;
    // Preserve Cycles' world-light policy independently from the raw world
    // closure graph and procedural environment resources.
    WorldSampling world_sampling{WorldSampling::automatic};
    std::uint32_t world_sample_map_resolution{1024u};
    // Optional proposal for a single square equal-area world map. Only the
    // orthogonal part of this light-to-world frame is used. The world shader
    // still defines radiance. Manual map sizing keeps the lat-long proposal.
    std::optional<Mat4f> world_equal_area_frame;
    // Cycles Background::visibility. Unlike an ordinary object this belongs
    // to the world shader/background-light pair, but uses the same public ray
    // categories.
    std::uint32_t world_visibility_mask{all_ray_visibility};
    bool world_cast_shadow{true};
    float world_diffuse{1.f};
    float world_specular{1.f};
    // CyclesWorldSettings::max_bounces follows the same inclusive NEE limit
    // as analytic lamps.
    std::uint32_t world_max_bounces{1024u};
    // World Fast GI / AO radius (meters).
    float ambient_occlusion_distance{10.0f};
    // Maximum decoded texture resolution clamp (0 = unlimited).
    std::uint32_t texture_limit{0u};
    // Optional spatial partition of massive opaque PointInstancer occurrences
    // streamed out-of-core via Sub-TLAS slots (templates reside in `instances`
    // with `hidden_in_primary_tlas = true`).
    std::shared_ptr<const InstancedPartitionSet> partitioned_instances;
    // Optional Cycles-differential scene metadata omitted by USD / DCC builders.
    std::optional<CyclesSceneCompatMeta> cycles_compat;
    // Immutable scattering data. Measured reflection, optical and diffusion
    // tables share storage. Shader handles are validated against record kinds.
    std::shared_ptr<const std::vector<float>> measured_brdf_tables;
    MediumBoundaryPolicy medium_boundary_policy{MediumBoundaryPolicy::closed_stack};
};

[[nodiscard]] inline CyclesMaterialCompatMeta &ensure_cycles_compat(
    MaterialDesc &desc) {
    return desc.cycles_compat ? *desc.cycles_compat : desc.cycles_compat.emplace();
}
[[nodiscard]] inline CyclesMeshCompatMeta &ensure_cycles_compat(
    TriangleMeshDesc &desc) {
    return desc.cycles_compat ? *desc.cycles_compat : desc.cycles_compat.emplace();
}
[[nodiscard]] inline CyclesCurveCompatMeta &ensure_cycles_compat(
    CurveGeometryDesc &desc) {
    return desc.cycles_compat ? *desc.cycles_compat : desc.cycles_compat.emplace();
}
[[nodiscard]] inline CyclesInstanceCompatMeta &ensure_cycles_compat(
    InstanceDesc &desc) {
    return desc.cycles_compat ? *desc.cycles_compat : desc.cycles_compat.emplace();
}
[[nodiscard]] inline CyclesLightCompatMeta &ensure_cycles_compat(
    LightDesc &desc) {
    return desc.cycles_compat ? *desc.cycles_compat : desc.cycles_compat.emplace();
}
[[nodiscard]] inline CyclesSceneCompatMeta &ensure_cycles_compat(
    SceneSnapshot &scene) {
    return scene.cycles_compat ? *scene.cycles_compat
                               : scene.cycles_compat.emplace();
}

[[nodiscard]] inline std::optional<std::uint32_t> cycles_shader_index_of(
    const MaterialDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->shader_index : std::nullopt;
}
[[nodiscard]] inline std::int32_t cycles_pass_id_of(
    const MaterialDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->pass_id : 0;
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_primitive_offset_of(
    const TriangleMeshDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->primitive_offset
                              : std::nullopt;
}
[[nodiscard]] inline const std::map<
    std::string,
    MeshAttribute<std::array<std::uint8_t, 4u>>,
    std::less<>> *
cycles_byte_color_attributes_of(const TriangleMeshDesc &desc) noexcept {
    return desc.cycles_compat ? &desc.cycles_compat->byte_color_attributes
                              : nullptr;
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_curve_offset_of(
    const CurveGeometryDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->curve_offset : std::nullopt;
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_segment_offset_of(
    const CurveGeometryDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->segment_offset
                              : std::nullopt;
}
[[nodiscard]] inline std::string_view cycles_asset_name_of(
    const InstanceDesc &desc) noexcept {
    return desc.cycles_compat ? std::string_view{desc.cycles_compat->asset_name}
                              : std::string_view{};
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_random_id_of(
    const InstanceDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->random_id : std::nullopt;
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_object_index_of(
    const InstanceDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->object_index : std::nullopt;
}
[[nodiscard]] inline std::int32_t cycles_light_group_of(
    const InstanceDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->light_group : -1;
}
[[nodiscard]] inline bool is_blender_instance_of(
    const InstanceDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->is_blender_instance : false;
}
[[nodiscard]] inline std::optional<CyclesParticleSource>
cycles_particle_source_of(const InstanceDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->particle_source
                              : std::nullopt;
}
[[nodiscard]] inline std::string_view cycles_asset_name_of(
    const LightDesc &desc) noexcept {
    return desc.cycles_compat ? std::string_view{desc.cycles_compat->asset_name}
                              : std::string_view{};
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_shader_index_of(
    const LightDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->shader_index : std::nullopt;
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_object_index_of(
    const LightDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->object_index : std::nullopt;
}
[[nodiscard]] inline std::int32_t cycles_light_group_of(
    const LightDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->light_group : -1;
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_random_id_of(
    const LightDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->random_id : std::nullopt;
}
[[nodiscard]] inline std::optional<CyclesParticleSource>
cycles_particle_source_of(const LightDesc &desc) noexcept {
    return desc.cycles_compat ? desc.cycles_compat->particle_source
                              : std::nullopt;
}
[[nodiscard]] inline std::optional<std::uint32_t>
cycles_background_object_index_of(const SceneSnapshot &scene) noexcept {
    return scene.cycles_compat ? scene.cycles_compat->background_object_index
                               : std::nullopt;
}
[[nodiscard]] inline std::string_view cycles_background_asset_name_of(
    const SceneSnapshot &scene) noexcept {
    return scene.cycles_compat
               ? std::string_view{scene.cycles_compat->background_asset_name}
               : std::string_view{};
}
[[nodiscard]] inline std::optional<std::uint32_t> cycles_object_count_of(
    const SceneSnapshot &scene) noexcept {
    return scene.cycles_compat ? scene.cycles_compat->object_count
                               : std::nullopt;
}
[[nodiscard]] inline bool cycles_uses_light_linking_of(
    const SceneSnapshot &scene) noexcept {
    return scene.cycles_compat ? scene.cycles_compat->uses_light_linking
                               : false;
}
[[nodiscard]] inline std::int32_t cycles_background_light_group_of(
    const SceneSnapshot &scene) noexcept {
    return scene.cycles_compat ? scene.cycles_compat->background_light_group
                               : -1;
}

struct UpsertMaterial {
    MaterialId id;
    MaterialDesc value;
};
struct RemoveMaterial {
    MaterialId id;
};
struct UpsertImage {
    ImageId id;
    ImageDesc value;
};
struct RemoveImage {
    ImageId id;
};
struct UpsertGeometry {
    GeometryId id;
    TriangleMeshDesc value;
};
struct RemoveGeometry {
    GeometryId id;
};
struct UpsertCurveGeometry {
    GeometryId id;
    CurveGeometryDesc value;
};
struct RemoveCurveGeometry {
    GeometryId id;
};
struct UpsertInstance {
    InstanceId id;
    InstanceDesc value;
};
struct RemoveInstance {
    InstanceId id;
};
struct UpsertCamera {
    CameraId id;
    CameraDesc value;
};
struct RemoveCamera {
    CameraId id;
};
struct SetActiveCamera {
    std::optional<CameraId> id;
};
struct UpsertLight {
    LightId id;
    LightDesc value;
};
struct RemoveLight {
    LightId id;
};
struct WorldLightSettings {
    std::uint32_t visibility_mask{all_ray_visibility};
    bool cast_shadow{true};
    float diffuse{1.f};
    float specular{1.f};
};
struct SetWorldShader {
    std::optional<MaterialId> id;
    // Shader-only edits preserve the current ray and lighting settings.
    std::optional<WorldLightSettings> lighting{};
};
struct SetEnvironment {
    std::optional<EnvironmentDesc> value;
};
struct SetPartitionedInstances {
    std::shared_ptr<const InstancedPartitionSet> value;
};

using SceneCommand = std::variant<
    UpsertMaterial,
    RemoveMaterial,
    UpsertImage,
    RemoveImage,
    UpsertGeometry,
    RemoveGeometry,
    UpsertCurveGeometry,
    RemoveCurveGeometry,
    UpsertInstance,
    RemoveInstance,
    UpsertCamera,
    RemoveCamera,
    SetActiveCamera,
    UpsertLight,
    RemoveLight,
    SetWorldShader,
    SetEnvironment,
    SetPartitionedInstances>;

struct SceneDelta {
    std::uint64_t base_revision{};
    std::vector<SceneCommand> commands;

    template<typename Command, typename... Args>
    void emplace(Args &&...args) {
        commands.emplace_back(Command{std::forward<Args>(args)...});
    }
};

enum class SceneChange : std::uint64_t {
    none = 0u,
    materials = 1ull << 0u,
    geometry = 1ull << 1u,
    instances = 1ull << 2u,
    cameras = 1ull << 3u,
    lights = 1ull << 4u,
    world = 1ull << 5u,
    images = 1ull << 6u
};

[[nodiscard]] constexpr std::uint64_t change_bit(SceneChange change) noexcept {
    return static_cast<std::uint64_t>(change);
}

enum class SceneDiagnosticCode : std::uint8_t {
    stale_revision,
    invalid_id,
    invalid_mesh,
    invalid_reference,
    invalid_camera
};

struct SceneDiagnostic {
    SceneDiagnosticCode code{};
    std::string message;
};

struct SceneApplyResult {
    bool committed{false};
    std::uint64_t revision{};
    std::uint64_t changes{};
    std::vector<SceneDiagnostic> diagnostics;
};

class SceneDatabase {

private:
    SceneSnapshot _snapshot;
    // An arbitrary snapshot may have been assembled outside apply().
    bool _validated{true};

public:
    SceneDatabase() = default;
    explicit SceneDatabase(SceneSnapshot snapshot) noexcept
        : _snapshot{std::move(snapshot)}, _validated{false} {}
    [[nodiscard]] const SceneSnapshot &snapshot() const noexcept { return _snapshot; }
    [[nodiscard]] SceneApplyResult apply(const SceneDelta &delta);
};

}// namespace psycles::contract
