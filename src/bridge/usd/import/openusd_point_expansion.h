#pragma once

#include "openusd_stage_import.h"

#ifdef PSYCLES_HAS_OPENUSD
namespace psycles::frontend_usd {

using namespace stage_detail;

// Release the potentially large partition chunks, nested prototype cache and
// bounding-box cache immediately after expanding all point instancers.
struct UsdSceneSession::StageImport::PointExpansion {
    StageImport &load;
    explicit PointExpansion(StageImport &owner) : load{owner} {}
    [[nodiscard]] bool run();
    const bool parallel_proto_materials = load.profile.fast_materials && !load.debug_mat_id &&
        UsdLoadProfile::enabled("PSYCLES_USD_PROTO_MATERIALS");

    struct ProtoCurveRec {
        std::vector<contract::GeometryId> chunk_gids;
        pxr::GfMatrix4d rel_gf{1.0};
        std::uint32_t vis_mask{contract::all_ray_visibility};
        bool caster{false};
        bool receiver{false};
    };

    struct ProtoNestedPiRec {
        pxr::UsdPrim prim;
        pxr::GfMatrix4d rel_gf{1.0};
        std::uint32_t vis_mask{contract::all_ray_visibility};
        bool caster{false};
        bool receiver{false};
    };

    struct ProtoExtraMesh {
        contract::TriangleMeshDesc mesh;
        std::optional<contract::GeometryId> gid;
        std::uint32_t vis_mask{contract::all_ray_visibility};
        bool caster{false};
        bool receiver{false};
    };

    struct PreparedProto {
        bool built{false};
        bool has_mesh{false};
        std::optional<contract::TriangleMeshDesc> merged_mesh;
        std::optional<contract::GeometryId> mesh_gid;
        std::uint32_t mesh_vis_mask{contract::all_ray_visibility};
        bool mesh_caster{false};
        bool mesh_receiver{false};
        std::vector<ProtoExtraMesh> extra_meshes;
        std::vector<ProtoCurveRec> curves;
        std::vector<ProtoNestedPiRec> nested_pis;
        Vec3f bound_center_local{0.0f, 0.0f, 0.0f};
        float bound_radius_local{0.0f};
        bool has_bounds{false};
        Vec3f local_bmin{0.0f, 0.0f, 0.0f};
        Vec3f local_bmax{0.0f, 0.0f, 0.0f};
        bool has_local_aabb{false};
        bool partition_eligible{false};
    };

    std::unordered_map<std::string, PreparedProto> prepared_protos;
    pxr::UsdGeomBBoxCache bbox_cache{
        load.sample.time(),
        load.purposes.tokens()};

    struct ProtoBoundInfo {
        Vec3f center_local{0.0f, 0.0f, 0.0f};
        float radius_local{0.0f};
        bool has_bounds{false};
    };
    std::unordered_map<std::string, ProtoBoundInfo> proto_bounds_cache;
    auto get_proto_bounds(const pxr::UsdPrim &proto_prim) -> ProtoBoundInfo;
    static auto max_core_scale_fn(const Mat4f &m) noexcept -> float;
    auto placement_lod_metric(const pxr::GfMatrix4d &inst_world_gf,
        const ProtoBoundInfo &pb) noexcept -> float;

    struct ChildMeshScan {
        pxr::UsdGeomMesh mesh_schema;
        RawCageKey raw_cage;
        pxr::GfMatrix4d rel_gf{1.0};
        Mat4f rel_mat{};
        contract::MaterialId mat_id{};
        PtexDisplacementSpec disp{};
        std::vector<FaceBinding> bindings;
        std::uint32_t vis_mask{contract::all_ray_visibility};
        bool caster{false};
        bool receiver{false};
        Vec3f local_center{0.0f, 0.0f, 0.0f};
        Vec3f local_extents{0.0f, 0.0f, 0.0f};
        bool is_catmull_clark{false};
        bool disp_enabled{false};
        std::uint64_t n_faces{0ull};
    };

    struct ProtoTemplateScan {
        bool built{false};
        bool active{false};
        bool triangles_counted{false};
        ProtoBoundInfo bounds{};
        pxr::GfMatrix4d proto_world_inv{1.0};
        Mat4f proto_world_core{};
        std::vector<ChildMeshScan> meshes;
        std::vector<ProtoCurveRec> curves;
        std::vector<ProtoNestedPiRec> nested_pis;
    };

    std::unordered_map<std::string, ProtoTemplateScan> proto_scans;

    struct PiTier1Entry {
        RawCageKey cage;
        std::array<float, 16> rel_mat{};
        int uniform_lv{0};
        bool disp_enabled{false};
        contract::TriangleMeshDesc mesh;
    };

    std::vector<PiTier1Entry> pi_tier1_entries;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> pi_tier1_buckets;
    auto hash_pi_tier1(const RawCageKey &cage,
        const std::array<float, 16> &rel_mat,
        int uniform_lv,
        bool disp_enabled) noexcept -> std::uint64_t;
    auto resolve_pi_child_uniform_subdiv(const ChildMeshScan &cm,
        const pxr::GfMatrix4d &rep_world_gf) -> int;
    auto scan_proto(const pxr::UsdPrim &proto_prim) -> ProtoTemplateScan &;
    auto prepare_proto(const pxr::UsdPrim &proto_prim,
        const std::optional<pxr::GfMatrix4d> &rep_world_gf) -> PreparedProto &;
    // Collection membership on a PointInstancer applies to its placements.
    std::uint32_t placement_group{};

    struct StagedPiInstance {
        std::uint32_t light_group{};
        contract::GeometryId gid{};
        Mat4f transform{};
        std::uint32_t visibility_mask{contract::all_ray_visibility};
        bool is_caustics_caster{false};
        bool is_caustics_receiver{false};
    };

    std::vector<StagedPiInstance> staged_pi_instances;
    std::uint64_t total_pi_emitted = 0ull;
    std::uint64_t total_pi_culled = 0ull;
    const std::uint64_t base_static_instances = load.out.stats.emitted_instances;

    struct PartTemplateMeta {
        std::uint32_t light_group{};
        contract::GeometryId gid{};
        Vec3f local_bmin{};
        Vec3f local_bmax{};
        Vec3f local_center{};
        bool caster{false};
        bool receiver{false};
        Mat4f first_transform{};
    };

    std::shared_ptr<contract::InstancedPartitionSet> part_set = std::make_shared<contract::InstancedPartitionSet>();
    std::vector<PartTemplateMeta> part_template_metas;
    using PartTemplateKey = std::tuple<std::uint64_t, std::uint32_t, std::uint32_t, bool>;
    std::map<PartTemplateKey, std::uint32_t> part_template_lookup;
    std::vector<std::vector<contract::PartitionedInstanceRecord>> part_chunks;
    std::uint64_t total_partitioned_count = 0ull;
    static constexpr std::size_t kPartChunkCapacity = 1'048'576u;
    const bool parallel_pi = load.profile.fast && UsdLoadProfile::enabled("PSYCLES_USD_PARALLEL_PI");
    std::uint64_t parallel_pi_records = 0, parallel_pi_groups = 0;
    auto partition_template(contract::GeometryId gid, const Mat4f &xf_core,
        std::uint32_t vis_mask, bool receiver,
        const Vec3f &local_bmin, const Vec3f &local_bmax) -> std::uint32_t;
    auto writable_chunk() -> std::vector<contract::PartitionedInstanceRecord> &;
    static auto partition_record(const Mat4f &xf_core, std::uint32_t tpl_idx, std::uint64_t index) -> contract::PartitionedInstanceRecord;
    auto stage_partitioned_instance(contract::GeometryId gid, const Mat4f &xf_core,
        std::uint32_t vis_mask, bool receiver,
        const Vec3f &local_bmin, const Vec3f &local_bmax,
        std::uint64_t &local_emitted) -> void;
    auto stage_or_count_instance(contract::GeometryId gid,
        const Mat4f &xf_core,
        std::uint32_t vis_mask,
        bool caster,
        bool receiver,
        std::uint64_t &local_emitted) -> void;
    static auto max_core_axis_scale(const Mat4f &m) noexcept -> float;

    struct PiExpandStats {
        std::uint64_t emitted{0ull};
        std::uint64_t masked{0ull};
        std::uint64_t culled{0ull};
        std::size_t protos{0u};
        int max_depth{0};
    };

    auto publish_prototype(const contract::TriangleMeshDesc &mesh,
        bool can_share) -> contract::GeometryId;
    auto ensure_proto_mesh_gid(PreparedProto &pp) -> contract::GeometryId;
    auto ensure_extra_mesh_gid(ProtoExtraMesh &em) -> contract::GeometryId;

    struct ParsedPiCacheEntry {
        bool valid{false};
        std::string pi_path;
        std::uint64_t raw_count{};
        std::uint64_t masked_count{};
        pxr::VtArray<int> proto_indices;
        std::vector<std::int64_t> active_ids;
        pxr::VtArray<pxr::GfMatrix4d> xforms;
        pxr::SdfPathVector proto_paths;
    };

    std::unordered_map<std::string, ParsedPiCacheEntry> nested_pi_cache;

    struct PiReconcileState {
        std::string path;
        std::uint64_t raw_instances{};
        std::uint64_t authored_masked{};
        std::uint64_t active_depth0{};
        std::uint64_t nested_active{};
        std::uint64_t draw_items{};
        std::uint64_t renderer_culled{};
        std::uint64_t renderer_capped{};
        std::uint64_t skipped_empty_proto{};
        std::uint64_t skipped_invalid_proto_index{};
        std::uint64_t geometry_substitutions{};
        ReconcileChecksum128 depth0_hash;
        ReconcileChecksum128 nested_hash;
        bool logged_bad_proto{false};
    };

    auto parse_pi_entry(const pxr::UsdPrim &pi_prim,
        ParsedPiCacheEntry &dst,
        PiReconcileState &rec,
        int depth) -> bool;
    auto expand_pi(const pxr::UsdPrim &pi_prim,
        const pxr::GfMatrix4d &pi_world_gf,
        std::uint32_t parent_vis_mask,
        bool parent_caster,
        bool parent_receiver,
        int depth,
        std::uint64_t parent_multiplier,
        PiExpandStats &stats_out,
        PiReconcileState &rec,
        std::size_t id_prefix_len) -> void;

};

} // namespace psycles::frontend_usd
#endif // PSYCLES_HAS_OPENUSD
