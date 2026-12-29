/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdint>

// Isomorphic host ABI of Blender/Cycles v5.2.1 (9e2066aef7ef7e20c142ad7bd3303138a4304c93).
// Only the platform utility spellings below are projected into ordinary C++
// standard-layout types; all SVM enum values and encodings remain unchanged.

namespace psycles::compiler::svm {

using uint = std::uint32_t;
using uint8_t = std::uint8_t;
using uint16_t = std::uint16_t;

struct packed_float3 {
  float x;
  float y;
  float z;
};
static_assert(sizeof(packed_float3) == 12u);
static_assert(alignof(packed_float3) == alignof(float));

struct packed_float2 {
  float x;
  float y;
};
static_assert(sizeof(packed_float2) == 8u);
static_assert(alignof(packed_float2) == alignof(float));

struct packed_uint3 {
  uint x;
  uint y;
  uint z;
};
static_assert(sizeof(packed_uint3) == 12u);
static_assert(alignof(packed_uint3) == alignof(uint));

struct packed_float4 {
  float x;
  float y;
  float z;
  float w;
};
static_assert(sizeof(packed_float4) == 16u);
static_assert(alignof(packed_float4) == alignof(float));

/* Exact host storage projections of Cycles' device attribute arrays. The
 * names and fields follow util/types_normal.h, util/types_uchar4.h, and
 * kernel/types.h; no widened or pre-decoded representation is stored. */
struct packed_normal {
  uint value;
};
static_assert(sizeof(packed_normal) == 4u);
static_assert(alignof(packed_normal) == alignof(uint));

struct uchar4 {
  uint8_t x;
  uint8_t y;
  uint8_t z;
  uint8_t w;
};
static_assert(sizeof(uchar4) == 4u);
static_assert(alignof(uchar4) == alignof(uint8_t));

struct PackedTransform {
  packed_float4 x;
  packed_float4 y;
  packed_float4 z;
};
static_assert(sizeof(PackedTransform) == 48u);
static_assert(alignof(PackedTransform) == alignof(float));

/* Object flags. */
enum ShaderDataObjectFlag : uint {
  SD_OBJECT_HOLDOUT_MASK = (1u << 0u),
  SD_OBJECT_MOTION = (1u << 1u),
  SD_OBJECT_TRANSFORM_APPLIED = (1u << 2u),
  SD_OBJECT_NEGATIVE_SCALE = (1u << 3u),
  SD_OBJECT_HAS_VOLUME = (1u << 4u),
  SD_OBJECT_INTERSECTS_VOLUME = (1u << 5u),
  SD_OBJECT_HAS_VERTEX_MOTION = (1u << 6u),
  SD_OBJECT_SHADOW_CATCHER = (1u << 7u),
  SD_OBJECT_HAS_VOLUME_ATTRIBUTES = (1u << 8u),
  SD_OBJECT_CAUSTICS_CASTER = (1u << 9u),
  SD_OBJECT_CAUSTICS_RECEIVER = (1u << 10u),
  SD_OBJECT_HAS_VOLUME_MOTION = (1u << 11u),
  SD_OBJECT_HAS_CORNER_NORMALS = (1u << 12u),

  SD_OBJECT_CAUSTICS =
      (SD_OBJECT_CAUSTICS_CASTER | SD_OBJECT_CAUSTICS_RECEIVER),

  SD_OBJECT_FLAGS =
      (SD_OBJECT_HOLDOUT_MASK | SD_OBJECT_MOTION |
       SD_OBJECT_TRANSFORM_APPLIED | SD_OBJECT_NEGATIVE_SCALE |
       SD_OBJECT_HAS_VOLUME | SD_OBJECT_INTERSECTS_VOLUME |
       SD_OBJECT_SHADOW_CATCHER | SD_OBJECT_HAS_VOLUME_ATTRIBUTES |
       SD_OBJECT_CAUSTICS | SD_OBJECT_HAS_VOLUME_MOTION |
       SD_OBJECT_HAS_CORNER_NORMALS)
};

/* Exact host image of Cycles' 16-byte-aligned KernelObject. Explicit padding
 * names the bytes inserted by the C++ ABI so zero-initialized upload records
 * have deterministic object representations without changing any observable
 * Cycles field offset. */
struct alignas(16) KernelObject {
  PackedTransform tfm;
  PackedTransform itfm;

  float volume_density;
  float pass_id;
  float random_number;
  packed_float3 color;
  float alpha;
  int particle_index;

  packed_float3 dupli_generated;
  packed_float2 dupli_uv;

  uint16_t num_geom_steps;
  uint16_t num_tfm_steps;
  int numverts;
  int numprims;

  uint attribute_map_offset;
  uint motion_offset;
  int position_offset;
  int normal_offset;

  float cryptomatte_object;
  float cryptomatte_asset;
  float shadow_terminator_shading_offset;
  float shadow_terminator_geometry_offset;
  float ao_distance;
  int lightgroup;
  uint visibility;
  int primitive_type;
  float velocity_scale;

  uint _pad_light_set_alignment;
  std::uint64_t light_set_membership;
  uint receiver_light_set;
  uint _pad_shadow_set_alignment;
  std::uint64_t shadow_set_membership;
  uint blocker_shadow_set;
  uint _pad_tail[3];
};
static_assert(sizeof(KernelObject) == 256u);
static_assert(alignof(KernelObject) == 16u);

/* Exact host image of Cycles' 16-byte-aligned KernelShader. Cycles spells
 * constant_emission as float[3]; packed_float3 is its standard-layout host
 * projection and preserves the same 12-byte prefix while remaining a typed
 * Luisa structure member. */
struct alignas(16) KernelShader {
  packed_float3 constant_emission;
  float cryptomatte_id;
  int flags;
  int pass_id;
  int pad2;
  int pad3;
};
static_assert(sizeof(KernelShader) == 32u);
static_assert(alignof(KernelShader) == 16u);

/* Stack */

/* Stack offset type. Stack offsets are in the range [0, SVM_STACK_SIZE]. */
using SVMStackOffset = uint8_t;

/* Store int value and stack offset. */
struct SVMInputInt {
  int value;
  SVMStackOffset offset;
  uint8_t _pad[3];
};

/* Encodes a node float input, as either float value or a stack offset
 * encoded in a NaN bit pattern. */
struct SVMInputFloat {
  uint bits;
};

/* Encodes a node float input, as either float3 value or a stack offset
 * encoded in a NaN bit pattern in the x component. */
struct SVMInputFloat3 {
  SVMInputFloat x, y, z;
};

/* Bit mask for encoding stack offset as NaN. */
#define SVM_INPUT_STACK_OFFSET_MASK 0x7FC00000u

// NOLINTBEGIN
/* SVM stack has a fixed size */
#define SVM_STACK_SIZE 255
/* SVM stack offsets with this value indicate that it's not on the stack */
inline constexpr SVMStackOffset SVM_STACK_INVALID = 255u;

#define SVM_BUMP_EVAL_STATE_SIZE 10
// NOLINTEND

/* Nodes */

enum ShaderNodeType : uint {
#define SHADER_NODE_TYPE(name) name,
#define SHADER_NODE_TYPE_DERIVATIVE(name) name, name##_DERIVATIVE,
#include <psycles/compiler/svm/node_types_template.h>

  NODE_NUM
};

enum NodeAttributeOutputType : uint8_t {
  NODE_ATTR_OUTPUT_FLOAT3 = 0,
  NODE_ATTR_OUTPUT_FLOAT,
  NODE_ATTR_OUTPUT_FLOAT_ALPHA,
};

enum NodeAttributeType : uint8_t {
  NODE_ATTR_FLOAT = 0,
  NODE_ATTR_FLOAT2,
  NODE_ATTR_FLOAT3,
  NODE_ATTR_FLOAT4,
  NODE_ATTR_RGBA,
  NODE_ATTR_MATRIX
};

enum AttributePrimitive {
  ATTR_PRIM_GEOMETRY = 0,
  ATTR_PRIM_SUBD,

  ATTR_PRIM_TYPES
};

enum AttributeElement {
  ATTR_ELEMENT_NONE = 0,
  ATTR_ELEMENT_OBJECT = (1 << 0),
  ATTR_ELEMENT_MESH = (1 << 1),
  ATTR_ELEMENT_FACE = (1 << 2),
  ATTR_ELEMENT_VERTEX = (1 << 3),
  ATTR_ELEMENT_CORNER = (1 << 4),
  ATTR_ELEMENT_CURVE = (1 << 5),
  ATTR_ELEMENT_CURVE_KEY = (1 << 6),
  ATTR_ELEMENT_VOXEL = (1 << 7),
  ATTR_ELEMENT_IS_MOTION = (1 << 8),
  ATTR_ELEMENT_IS_NORMAL = (1 << 9),
  ATTR_ELEMENT_IS_BYTE = (1 << 10),
  // Psycles qualifiers on native CURVE_KEY UVs. Unqualified key attributes
  // keep the linear interpolation used by Cycles.
  ATTR_ELEMENT_IS_BSPLINE = (1 << 11),
  ATTR_ELEMENT_IS_CATMULL_ROM = (1 << 12),
  ATTR_ELEMENT_CUBIC_MASK = ATTR_ELEMENT_IS_BSPLINE | ATTR_ELEMENT_IS_CATMULL_ROM,
  ATTR_ELEMENT_VERTEX_NORMAL = ATTR_ELEMENT_VERTEX | ATTR_ELEMENT_IS_NORMAL,
  ATTR_ELEMENT_CORNER_BYTE = ATTR_ELEMENT_CORNER | ATTR_ELEMENT_IS_BYTE,
  ATTR_ELEMENT_CORNER_NORMAL = ATTR_ELEMENT_CORNER | ATTR_ELEMENT_IS_NORMAL,
  ATTR_ELEMENT_CURVE_KEY_NORMAL =
      ATTR_ELEMENT_CURVE_KEY | ATTR_ELEMENT_IS_NORMAL,
};

enum AttributeStandard : int {
  ATTR_STD_NONE = 0,
  ATTR_STD_POSITION,
  ATTR_STD_RADIUS,
  ATTR_STD_VERTEX_NORMAL,
  ATTR_STD_CORNER_NORMAL,
  ATTR_STD_UV,
  ATTR_STD_UV_TANGENT,
  ATTR_STD_UV_TANGENT_SIGN,
  ATTR_STD_UV_TANGENT_UNDISPLACED,
  ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED,
  ATTR_STD_VERTEX_COLOR,
  ATTR_STD_GENERATED,
  ATTR_STD_GENERATED_TRANSFORM,
  ATTR_STD_POSITION_UNDEFORMED,
  ATTR_STD_POSITION_UNDISPLACED,
  ATTR_STD_NORMAL_UNDISPLACED,
  ATTR_STD_PARTICLE,
  ATTR_STD_CURVE_INTERCEPT,
  ATTR_STD_CURVE_LENGTH,
  ATTR_STD_CURVE_RANDOM,
  ATTR_STD_POINT_RANDOM,
  ATTR_STD_PTEX_FACE_ID,
  ATTR_STD_PTEX_UV,
  ATTR_STD_VOLUME_DENSITY,
  ATTR_STD_VOLUME_COLOR,
  ATTR_STD_VOLUME_FLAME,
  ATTR_STD_VOLUME_HEAT,
  ATTR_STD_VOLUME_TEMPERATURE,
  ATTR_STD_VOLUME_VELOCITY,
  ATTR_STD_VOLUME_VELOCITY_X,
  ATTR_STD_VOLUME_VELOCITY_Y,
  ATTR_STD_VOLUME_VELOCITY_Z,
  ATTR_STD_POINTINESS,
  ATTR_STD_RANDOM_PER_ISLAND,
  ATTR_STD_SHADOW_TRANSPARENCY,
  ATTR_STD_PHASETREE_PHASE_ID,
  ATTR_STD_PHASETREE_INNER_PHASE_ID,
  ATTR_STD_PHASETREE_PROXIMITY,
  ATTR_STD_PHASETREE_OBJECT_P,
  ATTR_STD_PHASETREE_SCULPT_DEPTH,
  ATTR_STD_PHASETREE_GLAZE_THICKNESS,
  ATTR_STD_PHASETREE_GROOVE_DEPTH,
  ATTR_STD_NUM,
  ATTR_STD_NOT_FOUND = -0x7fffffff,
};

struct AttributeDescriptor {
  AttributeElement element;
  NodeAttributeType type;
  int offset;
};
static_assert(sizeof(AttributeDescriptor) == 12u);
static_assert(alignof(AttributeDescriptor) == alignof(int));

struct AttributeMap {
  std::uint64_t id;
  int offset;
  uint16_t element;
  uint8_t type;
  uint8_t pad;
};
static_assert(sizeof(AttributeMap) == 16u);
static_assert(alignof(AttributeMap) == alignof(std::uint64_t));

enum InterpolationType {
  INTERPOLATION_NONE = ~0,
  INTERPOLATION_LINEAR = 0,
  INTERPOLATION_CLOSEST = 1,
  INTERPOLATION_CUBIC = 2,
  INTERPOLATION_SMART = 3,

  INTERPOLATION_NUM_TYPES,
};

enum PrimitiveType {
  PRIMITIVE_NONE = 0,
  PRIMITIVE_TRIANGLE = (1 << 0),
  PRIMITIVE_CURVE_THICK = (1 << 1),
  PRIMITIVE_CURVE_RIBBON = (1 << 2),
  PRIMITIVE_CURVE_THICK_LINEAR =
      PRIMITIVE_CURVE_THICK | PRIMITIVE_CURVE_RIBBON,
  PRIMITIVE_POINT = (1 << 3),
  PRIMITIVE_VOLUME = (1 << 4),
  PRIMITIVE_LAMP = (1 << 5),

  PRIMITIVE_MOTION = (1 << 6),
  PRIMITIVE_PHASETREE = (1 << 7),
  PRIMITIVE_MOTION_TRIANGLE = PRIMITIVE_TRIANGLE | PRIMITIVE_MOTION,
  PRIMITIVE_MOTION_CURVE_THICK = PRIMITIVE_CURVE_THICK | PRIMITIVE_MOTION,
  PRIMITIVE_MOTION_CURVE_RIBBON = PRIMITIVE_CURVE_RIBBON | PRIMITIVE_MOTION,
  PRIMITIVE_MOTION_CURVE_THICK_LINEAR =
      PRIMITIVE_CURVE_THICK_LINEAR | PRIMITIVE_MOTION,
  PRIMITIVE_MOTION_POINT = PRIMITIVE_POINT | PRIMITIVE_MOTION,

  PRIMITIVE_CURVE = PRIMITIVE_CURVE_THICK | PRIMITIVE_CURVE_RIBBON,
  PRIMITIVE_ALL = PRIMITIVE_TRIANGLE | PRIMITIVE_CURVE | PRIMITIVE_POINT |
                  PRIMITIVE_VOLUME | PRIMITIVE_LAMP | PRIMITIVE_MOTION,

  PRIMITIVE_NUM_SHAPES = 6,
  PRIMITIVE_NUM_BITS = PRIMITIVE_NUM_SHAPES + 1,
  PRIMITIVE_NUM = PRIMITIVE_NUM_SHAPES * 2,
};

enum PathRayVisibilityFlag : uint {
  PATH_RAY_VISIBILITY_NONE = 0u,
  PATH_RAY_VISIBILITY_CAMERA = (1u << 0u),
  PATH_RAY_VISIBILITY_TRANSMIT = (1u << 1u),
  PATH_RAY_VISIBILITY_DIFFUSE = (1u << 2u),
  PATH_RAY_VISIBILITY_GLOSSY = (1u << 3u),
  PATH_RAY_VISIBILITY_VOLUME_SCATTER = (1u << 4u),
  PATH_RAY_VISIBILITY_SHADOW_OPAQUE = (1u << 5u),
  PATH_RAY_VISIBILITY_SHADOW_TRANSPARENT = (1u << 6u),
  PATH_RAY_VISIBILITY_SHADOW =
      (PATH_RAY_VISIBILITY_SHADOW_OPAQUE |
       PATH_RAY_VISIBILITY_SHADOW_TRANSPARENT),
  PATH_RAY_VISIBILITY_ALL = ((1u << 7u) - 1u),
  PATH_RAY_VISIBILITY_NODE_UNALIGNED = (1u << 15u),
};

inline constexpr uint LIGHT_LINK_SET_MAX = 64u;
inline constexpr std::uint64_t LIGHT_LINK_MASK_ALL =
    ~std::uint64_t{0u};

enum ShaderDataFlag {
  SD_BACKFACING = (1 << 0),
  SD_EMISSION = (1 << 1),
  SD_BSDF = (1 << 2),
  SD_BSDF_HAS_EVAL = (1 << 3),
  SD_BSSRDF = (1 << 4),
  SD_HOLDOUT = (1 << 5),
  SD_EXTINCTION = (1 << 6),
  SD_SCATTER = (1 << 7),
  SD_IS_VOLUME_SHADER_EVAL = (1 << 8),
  SD_TRANSPARENT = (1 << 9),
  SD_BSDF_HAS_TRANSMISSION = (1 << 10),
  SD_RAY_PORTAL = (1 << 11),
  SD_CACHE_MISS = (1 << 12),

  SD_CLOSURE_FLAGS =
      (SD_EMISSION | SD_BSDF | SD_BSDF_HAS_EVAL | SD_BSSRDF | SD_HOLDOUT |
       SD_EXTINCTION | SD_SCATTER | SD_IS_VOLUME_SHADER_EVAL |
       SD_BSDF_HAS_TRANSMISSION | SD_RAY_PORTAL | SD_CACHE_MISS),

  SD_HAS_LIGHT_PATH_NODE = (1 << 13),
  SD_HAS_BUMP_FROM_SURFACE = (1 << 14),
  SD_USE_BUMP_MAP_CORRECTION = (1 << 15),
  SD_MIS_FRONT = (1 << 16),
  SD_HAS_TRANSPARENT_SHADOW = (1 << 17),
  SD_HAS_VOLUME = (1 << 18),
  SD_HAS_ONLY_VOLUME = (1 << 19),
  SD_HETEROGENEOUS_VOLUME = (1 << 20),
  SD_HAS_BSSRDF_BUMP = (1 << 21),
  SD_VOLUME_EQUIANGULAR = (1 << 22),
  SD_VOLUME_MIS = (1 << 23),
  SD_VOLUME_CUBIC = (1 << 24),
  SD_HAS_BUMP_FROM_DISPLACEMENT = (1 << 25),
  SD_HAS_BUMP = (SD_HAS_BUMP_FROM_DISPLACEMENT | SD_HAS_BUMP_FROM_SURFACE),
  SD_HAS_DISPLACEMENT = (1 << 26),
  SD_HAS_CONSTANT_EMISSION = (1 << 27),
  SD_NEED_VOLUME_ATTRIBUTES = (1 << 28),
  SD_HAS_EMISSION = (1 << 29),
  SD_HAS_RAYTRACE = (1 << 30),
  SD_MIS_BACK = (1u << 31),

  SD_SHADER_FLAGS =
      (SD_MIS_FRONT | SD_HAS_TRANSPARENT_SHADOW | SD_HAS_VOLUME |
       SD_HAS_ONLY_VOLUME | SD_HETEROGENEOUS_VOLUME | SD_HAS_BSSRDF_BUMP |
       SD_VOLUME_EQUIANGULAR | SD_VOLUME_MIS | SD_VOLUME_CUBIC | SD_HAS_BUMP |
       SD_HAS_DISPLACEMENT | SD_HAS_CONSTANT_EMISSION |
       SD_NEED_VOLUME_ATTRIBUTES | SD_HAS_EMISSION | SD_HAS_RAYTRACE |
       SD_MIS_BACK)
};

struct KernelCurve {
  int shader_id;
  int first_key;
  int num_keys;
  int type;
};
static_assert(sizeof(KernelCurve) == 16u);
static_assert(alignof(KernelCurve) == alignof(int));

enum NodeGeometry : uint8_t {
  NODE_GEOM_P = 0,
  NODE_GEOM_N,
  NODE_GEOM_T,
  NODE_GEOM_I,
  NODE_GEOM_Ng,
  NODE_GEOM_uv
};

enum NodeObjectInfo : uint {
  NODE_INFO_OB_LOCATION,
  NODE_INFO_OB_COLOR,
  NODE_INFO_OB_ALPHA,
  NODE_INFO_OB_INDEX,
  NODE_INFO_MAT_INDEX,
  NODE_INFO_OB_RANDOM
};

enum NodeParticleInfo : uint {
  NODE_INFO_PAR_INDEX,
  NODE_INFO_PAR_RANDOM,
  NODE_INFO_PAR_AGE,
  NODE_INFO_PAR_LIFETIME,
  NODE_INFO_PAR_LOCATION,
  // NODE_INFO_PAR_ROTATION,
  NODE_INFO_PAR_SIZE,
  NODE_INFO_PAR_VELOCITY,
  NODE_INFO_PAR_ANGULAR_VELOCITY
};

enum NodeHairInfo : uint {
  NODE_INFO_CURVE_IS_STRAND,
  NODE_INFO_CURVE_INTERCEPT,
  NODE_INFO_CURVE_LENGTH,
  NODE_INFO_CURVE_THICKNESS,
  NODE_INFO_CURVE_TANGENT_NORMAL,
  NODE_INFO_CURVE_RANDOM,
};

enum NodePointInfo : uint {
  NODE_INFO_POINT_POSITION,
  NODE_INFO_POINT_RADIUS,
  NODE_INFO_POINT_RANDOM,
};

enum NodeLightPath : uint {
  NODE_LP_camera = 0,
  NODE_LP_shadow,
  NODE_LP_diffuse,
  NODE_LP_glossy,
  NODE_LP_singular,
  NODE_LP_reflection,
  NODE_LP_transmission,
  NODE_LP_volume_scatter,
  NODE_LP_backfacing,
  NODE_LP_ray_length,
  NODE_LP_ray_depth,
  NODE_LP_ray_diffuse,
  NODE_LP_ray_glossy,
  NODE_LP_ray_transparent,
  NODE_LP_ray_transmission,
  NODE_LP_ray_portal,
};

enum NodeLightFalloff : uint {
  NODE_LIGHT_FALLOFF_QUADRATIC,
  NODE_LIGHT_FALLOFF_LINEAR,
  NODE_LIGHT_FALLOFF_CONSTANT
};

enum NodeTexCoord : uint8_t {
  NODE_TEXCO_NORMAL,
  NODE_TEXCO_OBJECT,
  NODE_TEXCO_OBJECT_WITH_TRANSFORM,
  NODE_TEXCO_CAMERA,
  NODE_TEXCO_WINDOW,
  NODE_TEXCO_REFLECTION,
  NODE_TEXCO_DUPLI_GENERATED,
  NODE_TEXCO_DUPLI_UV,
  NODE_TEXCO_VOLUME_GENERATED,
  NODE_TEXCO_PORTAL_MASK
};

enum NodeMix : uint {
  NODE_MIX_BLEND = 0,
  NODE_MIX_ADD,
  NODE_MIX_MUL,
  NODE_MIX_SUB,
  NODE_MIX_SCREEN,
  NODE_MIX_DIV,
  NODE_MIX_DIFF,
  NODE_MIX_DARK,
  NODE_MIX_LIGHT,
  NODE_MIX_OVERLAY,
  NODE_MIX_DODGE,
  NODE_MIX_BURN,
  NODE_MIX_HUE,
  NODE_MIX_SAT,
  NODE_MIX_VAL,
  NODE_MIX_COL,
  NODE_MIX_SOFT,
  NODE_MIX_LINEAR,
  NODE_MIX_EXCLUSION,
  NODE_MIX_CLAMP /* used for the clamp UI option */
};

enum NodeMathType : uint {
  NODE_MATH_ADD,
  NODE_MATH_SUBTRACT,
  NODE_MATH_MULTIPLY,
  NODE_MATH_DIVIDE,
  NODE_MATH_SINE,
  NODE_MATH_COSINE,
  NODE_MATH_TANGENT,
  NODE_MATH_ARCSINE,
  NODE_MATH_ARCCOSINE,
  NODE_MATH_ARCTANGENT,
  NODE_MATH_POWER,
  NODE_MATH_LOGARITHM,
  NODE_MATH_MINIMUM,
  NODE_MATH_MAXIMUM,
  NODE_MATH_ROUND,
  NODE_MATH_LESS_THAN,
  NODE_MATH_GREATER_THAN,
  NODE_MATH_MODULO,
  NODE_MATH_ABSOLUTE,
  NODE_MATH_ARCTAN2,
  NODE_MATH_FLOOR,
  NODE_MATH_CEIL,
  NODE_MATH_FRACTION,
  NODE_MATH_SQRT,
  NODE_MATH_INV_SQRT,
  NODE_MATH_SIGN,
  NODE_MATH_EXPONENT,
  NODE_MATH_RADIANS,
  NODE_MATH_DEGREES,
  NODE_MATH_SINH,
  NODE_MATH_COSH,
  NODE_MATH_TANH,
  NODE_MATH_TRUNC,
  NODE_MATH_SNAP,
  NODE_MATH_WRAP,
  NODE_MATH_COMPARE,
  NODE_MATH_MULTIPLY_ADD,
  NODE_MATH_PINGPONG,
  NODE_MATH_SMOOTH_MIN,
  NODE_MATH_SMOOTH_MAX,
  NODE_MATH_FLOORED_MODULO,
};

enum NodeVectorMathType : uint {
  NODE_VECTOR_MATH_ADD,
  NODE_VECTOR_MATH_SUBTRACT,
  NODE_VECTOR_MATH_MULTIPLY,
  NODE_VECTOR_MATH_DIVIDE,

  NODE_VECTOR_MATH_CROSS_PRODUCT,
  NODE_VECTOR_MATH_PROJECT,
  NODE_VECTOR_MATH_REFLECT,
  NODE_VECTOR_MATH_DOT_PRODUCT,

  NODE_VECTOR_MATH_DISTANCE,
  NODE_VECTOR_MATH_LENGTH,
  NODE_VECTOR_MATH_SCALE,
  NODE_VECTOR_MATH_NORMALIZE,

  NODE_VECTOR_MATH_SNAP,
  NODE_VECTOR_MATH_FLOOR,
  NODE_VECTOR_MATH_CEIL,
  NODE_VECTOR_MATH_MODULO,
  NODE_VECTOR_MATH_FRACTION,
  NODE_VECTOR_MATH_ABSOLUTE,
  NODE_VECTOR_MATH_MINIMUM,
  NODE_VECTOR_MATH_MAXIMUM,
  NODE_VECTOR_MATH_WRAP,
  NODE_VECTOR_MATH_SINE,
  NODE_VECTOR_MATH_COSINE,
  NODE_VECTOR_MATH_TANGENT,
  NODE_VECTOR_MATH_REFRACT,
  NODE_VECTOR_MATH_FACEFORWARD,
  NODE_VECTOR_MATH_MULTIPLY_ADD,
  NODE_VECTOR_MATH_POWER,
  NODE_VECTOR_MATH_SIGN,
  NODE_VECTOR_MATH_ROUND,
};

enum NodeClampType : uint {
  NODE_CLAMP_MINMAX,
  NODE_CLAMP_RANGE,
};

enum NodeMapRangeType : uint {
  NODE_MAP_RANGE_LINEAR,
  NODE_MAP_RANGE_STEPPED,
  NODE_MAP_RANGE_SMOOTHSTEP,
  NODE_MAP_RANGE_SMOOTHERSTEP,
};

enum NodeMappingType : uint {
  NODE_MAPPING_TYPE_POINT,
  NODE_MAPPING_TYPE_TEXTURE,
  NODE_MAPPING_TYPE_VECTOR,
  NODE_MAPPING_TYPE_NORMAL
};

enum NodeVectorRotateType : uint {
  NODE_VECTOR_ROTATE_TYPE_AXIS,
  NODE_VECTOR_ROTATE_TYPE_AXIS_X,
  NODE_VECTOR_ROTATE_TYPE_AXIS_Y,
  NODE_VECTOR_ROTATE_TYPE_AXIS_Z,
  NODE_VECTOR_ROTATE_TYPE_EULER_XYZ,
};

enum NodeVectorTransformType : uint {
  NODE_VECTOR_TRANSFORM_TYPE_VECTOR,
  NODE_VECTOR_TRANSFORM_TYPE_POINT,
  NODE_VECTOR_TRANSFORM_TYPE_NORMAL
};

enum NodeVectorTransformConvertSpace : uint {
  NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD,
  NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT,
  NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA
};

enum NodeConvert : uint {
  NODE_CONVERT_FV,
  NODE_CONVERT_FI,
  NODE_CONVERT_CF,
  NODE_CONVERT_CI,
  NODE_CONVERT_VF,
  NODE_CONVERT_VI,
  NODE_CONVERT_IF,
  NODE_CONVERT_IV,
  NODE_CONVERT_NONE,
};

enum NodeNoiseType : uint {
  NODE_NOISE_MULTIFRACTAL,
  NODE_NOISE_FBM,
  NODE_NOISE_HYBRID_MULTIFRACTAL,
  NODE_NOISE_RIDGED_MULTIFRACTAL,
  NODE_NOISE_HETERO_TERRAIN
};

enum NodeGaborType : uint {
  NODE_GABOR_TYPE_2D,
  NODE_GABOR_TYPE_3D,
};

enum NodeWaveType : uint { NODE_WAVE_BANDS, NODE_WAVE_RINGS };

enum NodeWaveBandsDirection : uint {
  NODE_WAVE_BANDS_DIRECTION_X,
  NODE_WAVE_BANDS_DIRECTION_Y,
  NODE_WAVE_BANDS_DIRECTION_Z,
  NODE_WAVE_BANDS_DIRECTION_DIAGONAL
};

enum NodeWaveRingsDirection : uint {
  NODE_WAVE_RINGS_DIRECTION_X,
  NODE_WAVE_RINGS_DIRECTION_Y,
  NODE_WAVE_RINGS_DIRECTION_Z,
  NODE_WAVE_RINGS_DIRECTION_SPHERICAL
};

enum NodeWaveProfile : uint {
  NODE_WAVE_PROFILE_SIN,
  NODE_WAVE_PROFILE_SAW,
  NODE_WAVE_PROFILE_TRI,
};

enum NodeSkyType : uint {
  NODE_SKY_PREETHAM,
  NODE_SKY_HOSEK,
  NODE_SKY_SINGLE_SCATTERING,
  NODE_SKY_MULTIPLE_SCATTERING
};

enum NodeGradientType : uint {
  NODE_BLEND_LINEAR,
  NODE_BLEND_QUADRATIC,
  NODE_BLEND_EASING,
  NODE_BLEND_DIAGONAL,
  NODE_BLEND_RADIAL,
  NODE_BLEND_QUADRATIC_SPHERE,
  NODE_BLEND_SPHERICAL
};

enum NodeVoronoiDistanceMetric : uint {
  NODE_VORONOI_EUCLIDEAN,
  NODE_VORONOI_MANHATTAN,
  NODE_VORONOI_CHEBYCHEV,
  NODE_VORONOI_MINKOWSKI,
};

enum NodeVoronoiFeature : uint {
  NODE_VORONOI_F1,
  NODE_VORONOI_F2,
  NODE_VORONOI_SMOOTH_F1,
  NODE_VORONOI_DISTANCE_TO_EDGE,
  NODE_VORONOI_N_SPHERE_RADIUS,
};

enum NodeBlendWeightType : uint { NODE_LAYER_WEIGHT_FRESNEL, NODE_LAYER_WEIGHT_FACING };

enum NodeTangentDirectionType : uint { NODE_TANGENT_RADIAL, NODE_TANGENT_UVMAP };

enum NodeTangentAxis : uint { NODE_TANGENT_AXIS_X, NODE_TANGENT_AXIS_Y, NODE_TANGENT_AXIS_Z };

enum NodeNormalMapSpace : uint {
  NODE_NORMAL_MAP_TANGENT,
  NODE_NORMAL_MAP_OBJECT,
  NODE_NORMAL_MAP_WORLD,
  NODE_NORMAL_MAP_BLENDER_OBJECT,
  NODE_NORMAL_MAP_BLENDER_WORLD,
};

enum NodeNormalMapConvention {
  NODE_NORMAL_MAP_CONVENTION_OPENGL = 0,
  NODE_NORMAL_MAP_CONVENTION_DIRECTX = 1,
};

enum NodeNormalMapBase {
  NODE_NORMAL_MAP_BASE_ORIGINAL = 0,
  NODE_NORMAL_MAP_BASE_DISPLACED = 1,
};

/* Flags for SVM node encoding, packing space/convention/base into one byte. */
enum NodeNormalMapFlags {
  NODE_NORMAL_MAP_FLAG_SPACE_MASK = 0x7,
  NODE_NORMAL_MAP_FLAG_DIRECTX = (1 << 3),
  NODE_NORMAL_MAP_FLAG_ORIGINAL = (1 << 4),
};

enum NodeImageProjection : uint {
  NODE_IMAGE_PROJ_FLAT = 0,
  NODE_IMAGE_PROJ_BOX = 1,
  NODE_IMAGE_PROJ_SPHERE = 2,
  NODE_IMAGE_PROJ_TUBE = 3,
};

enum NodeImageFlags {
  NODE_IMAGE_COMPRESS_AS_SRGB = 1,
  NODE_IMAGE_ALPHA_UNASSOCIATE = 2,
  NODE_IMAGE_BUMP_SAMPLE = 4,
  // Implicit Ptex coordinates use the hit's barycentrics. The image
  // instruction carries a finite-difference step instead of a projection.
  NODE_IMAGE_PTEX_BUMP_DX = 8,
  NODE_IMAGE_PTEX_BUMP_DY = 16,
  // Filter the scalar channel into a tangent-space normal map.
  NODE_IMAGE_HEIGHT_TO_NORMAL = 32,
};

enum NodeEnvironmentProjection : uint {
  NODE_ENVIRONMENT_EQUIRECTANGULAR = 0,
  NODE_ENVIRONMENT_MIRROR_BALL = 1,
  // Native extension, leaving the serialized Cycles values unchanged.
  NODE_ENVIRONMENT_EQUAL_AREA = 2,
};

enum NodeBumpOffset : uint8_t {
  NODE_BUMP_OFFSET_CENTER,
  NODE_BUMP_OFFSET_DX,
  NODE_BUMP_OFFSET_DY,
  // A half-filter step in each parameter. This mode uses the derivative
  // attribute opcode without displacing the original sample coordinates.
  NODE_BUMP_OFFSET_FOOTPRINT,
  // Optional UV layer derivatives, emitted only when the outputs are used.
  NODE_BUMP_OFFSET_DPDU,
  NODE_BUMP_OFFSET_DPDV,
  NODE_BUMP_OFFSET_DNDU,
  NODE_BUMP_OFFSET_DNDV,
};

enum NodeAO {
  NODE_AO_ONLY_LOCAL = (1 << 0),
  NODE_AO_INSIDE = (1 << 1),
  NODE_AO_GLOBAL_RADIUS = (1 << 2),
};

enum ShaderType {
  SHADER_TYPE_SURFACE,
  SHADER_TYPE_VOLUME,
  SHADER_TYPE_DISPLACEMENT,
  SHADER_TYPE_BUMP,
};

enum NodePrincipledHairModel : uint {
  NODE_PRINCIPLED_HAIR_CHIANG = 0,
  NODE_PRINCIPLED_HAIR_HUANG = 1,
  NODE_PRINCIPLED_HAIR_MODEL_NUM,
};

enum NodePrincipledHairParametrization : uint {
  NODE_PRINCIPLED_HAIR_REFLECTANCE = 0,
  NODE_PRINCIPLED_HAIR_PIGMENT_CONCENTRATION = 1,
  NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION = 2,
  NODE_PRINCIPLED_HAIR_PARAMETRIZATION_NUM,
};

enum NodeCombSepColorType : uint {
  NODE_COMBSEP_COLOR_RGB,
  NODE_COMBSEP_COLOR_HSV,
  NODE_COMBSEP_COLOR_HSL,
};

/* Closure */

enum ClosureType : uint {
  /* Special type, flags generic node as a non-BSDF. */
  CLOSURE_NONE_ID,

  CLOSURE_BSDF_ID,

  /* Diffuse */
  CLOSURE_BSDF_DIFFUSE_ID,
  CLOSURE_BSDF_OREN_NAYAR_ID,
  CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID,
  CLOSURE_BSDF_BURLEY_ID,
  CLOSURE_BSDF_DIFFUSE_RAMP_ID,
  CLOSURE_BSDF_SHEEN_ID,
  CLOSURE_BSDF_DIFFUSE_TOON_ID,
  CLOSURE_BSDF_TRANSLUCENT_ID,

  /* Glossy */
  CLOSURE_BSDF_PHYSICAL_CONDUCTOR, /* virtual closure */
  CLOSURE_BSDF_F82_CONDUCTOR,      /* virtual closure */
  CLOSURE_BSDF_MICROFACET_GGX_ID,
  CLOSURE_BSDF_MICROFACET_BECKMANN_ID,
  CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID, /* virtual closure */
  CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID,
  CLOSURE_BSDF_ASHIKHMIN_VELVET_ID,
  CLOSURE_BSDF_PHONG_RAMP_ID,
  CLOSURE_BSDF_GLOSSY_TOON_ID,
  CLOSURE_BSDF_HAIR_REFLECTION_ID,

  /* Transmission */
  CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID,
  CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID,
  CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID,
  CLOSURE_BSDF_HAIR_TRANSMISSION_ID,

  /* Glass */
  CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID,  /* virtual closure */
  CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID,       /* virtual closure */
  CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID, /* virtual closure */
  CLOSURE_BSDF_HAIR_CHIANG_ID,
  CLOSURE_BSDF_HAIR_HUANG_ID,

  /* Special cases */
  CLOSURE_BSDF_RAY_PORTAL_ID,
  CLOSURE_BSDF_TRANSPARENT_ID,

  /* BSSRDF */
  CLOSURE_BSSRDF_BURLEY_ID,
  CLOSURE_BSSRDF_RANDOM_WALK_ID,
  CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID,
  CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID,

  /* Other */
  CLOSURE_HOLDOUT_ID,

  /* Volume */
  CLOSURE_VOLUME_ID,
  CLOSURE_VOLUME_ABSORPTION_ID,
  CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID,
  CLOSURE_VOLUME_MIE_ID, /* virtual closure */
  CLOSURE_VOLUME_FOURNIER_FORAND_ID,
  CLOSURE_VOLUME_RAYLEIGH_ID,
  CLOSURE_VOLUME_DRAINE_ID,

  CLOSURE_BSDF_PRINCIPLED_ID,

  NBUILTIN_CLOSURES,
  // Psycles extension. Preserve both Cycles' closure numbers and its sentinel.
  CLOSURE_BSDF_MEASURED_ID,
  CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID,
  CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID,
  CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID,
  CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID,
  CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID,
  CLOSURE_BSDF_SCATTERING_FIBER_ID,
  CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID,
  CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID,
  CLOSURE_BSDF_SCATTERING_FRESNEL_EXIT_ID,
  // Post-setup Lambertian closure with a shading-frame hemisphere.
  CLOSURE_BSDF_FRAME_DIFFUSE_ID,
};

#define CLOSURE_IS_SCATTERING(type) \
  ((type) >= CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID && (type) <= CLOSURE_BSDF_SCATTERING_FRESNEL_EXIT_ID)

static_assert(NBUILTIN_CLOSURES < 256, "Too many Closure types (need to change SVM packing)");

/* watch this, being lazy with memory usage */
#define CLOSURE_IS_BSDF(type) \
  ((type != CLOSURE_NONE_ID && type <= CLOSURE_BSDF_TRANSPARENT_ID) || type == CLOSURE_BSDF_MEASURED_ID || \
   type == CLOSURE_BSDF_FRAME_DIFFUSE_ID || CLOSURE_IS_SCATTERING(type))
#define CLOSURE_IS_BSDF_DIFFUSE(type) \
  ((type >= CLOSURE_BSDF_DIFFUSE_ID && type <= CLOSURE_BSDF_TRANSLUCENT_ID) || \
   type == CLOSURE_BSDF_FRAME_DIFFUSE_ID || type == CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID || \
   type == CLOSURE_BSDF_SCATTERING_FRESNEL_EXIT_ID)
#define CLOSURE_IS_BSDF_GLOSSY(type) \
  ((type >= CLOSURE_BSDF_MICROFACET_GGX_ID && type <= CLOSURE_BSDF_HAIR_REFLECTION_ID) || \
   (type == CLOSURE_BSDF_HAIR_CHIANG_ID) || (type == CLOSURE_BSDF_HAIR_HUANG_ID) || \
   (type == CLOSURE_BSDF_MEASURED_ID) || \
   (CLOSURE_IS_SCATTERING(type) && !CLOSURE_IS_BSDF_DIFFUSE(type)))
#define CLOSURE_IS_BSDF_TRANSMISSION(type) \
  (type >= CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID && \
   type <= CLOSURE_BSDF_HAIR_TRANSMISSION_ID)
#define CLOSURE_IS_BSDF_SINGULAR(type) \
  (type == CLOSURE_BSDF_TRANSPARENT_ID || type == CLOSURE_BSDF_RAY_PORTAL_ID)
#define CLOSURE_IS_BSDF_TRANSPARENT(type) (type == CLOSURE_BSDF_TRANSPARENT_ID)
#define CLOSURE_IS_BSDF_MULTISCATTER(type) \
  (type == CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID || \
   type == CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID)
#define CLOSURE_IS_BSDF_MICROFACET(type) \
  ((type >= CLOSURE_BSDF_MICROFACET_GGX_ID && type <= CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID) || \
   (type >= CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID && \
    type <= CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID) || \
   (type >= CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID && \
    type <= CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID))
#define CLOSURE_IS_BSDF_OR_BSSRDF(type) \
  ((type != CLOSURE_NONE_ID && type <= CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID) || type == CLOSURE_BSDF_MEASURED_ID || \
   type == CLOSURE_BSDF_FRAME_DIFFUSE_ID || CLOSURE_IS_SCATTERING(type))
#define CLOSURE_IS_BSSRDF(type) \
  (type >= CLOSURE_BSSRDF_BURLEY_ID && type <= CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID)
#define CLOSURE_IS_VOLUME(type) (type >= CLOSURE_VOLUME_ID && type <= CLOSURE_VOLUME_DRAINE_ID)
#define CLOSURE_IS_VOLUME_SCATTER(type) \
  (type >= CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID && type <= CLOSURE_VOLUME_DRAINE_ID)
#define CLOSURE_IS_VOLUME_ABSORPTION(type) (type == CLOSURE_VOLUME_ABSORPTION_ID)
#define CLOSURE_IS_HOLDOUT(type) (type == CLOSURE_HOLDOUT_ID)
#define CLOSURE_IS_PHASE(type) \
  (type >= CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID && type <= CLOSURE_VOLUME_DRAINE_ID)
#define CLOSURE_IS_REFRACTION(type) \
  (type >= CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID && \
   type <= CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID)
#define CLOSURE_IS_GLASS(type) \
  (type >= CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID && \
   type <= CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID)
#define CLOSURE_IS_PRINCIPLED(type) (type == CLOSURE_BSDF_PRINCIPLED_ID)
#define CLOSURE_IS_RAY_PORTAL(type) (type == CLOSURE_BSDF_RAY_PORTAL_ID)

#define CLOSURE_WEIGHT_CUTOFF 1e-5f
#define THINFILM_THICKNESS_CUTOFF 0.1f

} // namespace psycles::compiler::svm
