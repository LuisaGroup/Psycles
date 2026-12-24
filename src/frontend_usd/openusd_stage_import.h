#pragma once

#include "openusd_stage_access.h"

#ifdef PSYCLES_HAS_OPENUSD
namespace psycles::frontend_usd {

using namespace stage_detail;

// One owner for the lifetime of a stage import. The session owns the database
// and allocated IDs. Scratch data, binding caches and the uncommitted delta
// stay local to this load, including for early diagnostic returns.
struct UsdSceneSession::StageImport {
    UsdSceneSession &session;
    const UsdLoadOptions &options;
    const std::filesystem::path &usd_path;
    const std::filesystem::path &stage_dir;
    const pxr::UsdStageRefPtr &stage;
    const UsdSample &sample;
    const RenderPurposes &purposes;
    const bool effective_enable_dof;
    UsdLoadResult &out;
    UsdLoadProfile &profile;
    const UsdLoadProfile::Time t_start;
    const std::string &root_path_str;

    StageImport(UsdSceneSession &owner, const UsdLoadOptions &settings,
                const std::filesystem::path &path, const std::filesystem::path &base,
                const pxr::UsdStageRefPtr &usd, const UsdSample &frame,
                const RenderPurposes &render_purposes, bool dof,
                UsdLoadResult &result, UsdLoadProfile &timings,
                UsdLoadProfile::Time start, const std::string &root)
        : session{owner}, options{settings}, usd_path{path}, stage_dir{base},
          stage{usd}, sample{frame}, purposes{render_purposes},
          effective_enable_dof{dof}, out{result}, profile{timings},
          t_start{start}, root_path_str{root} {}

    [[nodiscard]] bool setup();
    [[nodiscard]] bool traverse();
    [[nodiscard]] bool flush_prototypes();
    [[nodiscard]] bool expand_instances();
    [[nodiscard]] bool finish();
    struct PointExpansion;

    contract::SceneDelta delta;
    StaticMeshInterner static_meshes;
    const std::vector<std::string> filter_tokens = split_filter_tokens(options.element_filter);
    const std::vector<std::string> no_shadow_tokens = split_filter_tokens(options.no_shadow_elements);
    const std::vector<std::string> caster_tokens = split_filter_tokens(options.caustics_casters);
    const std::vector<std::string> receiver_tokens = split_filter_tokens(options.caustics_receivers);
    const std::vector<std::string> caustics_light_tokens = split_filter_tokens(options.caustics_lights);
    // Keep absolute paths intact. The existing element filters strip their
    // prefixes, which would conflate unrelated lamps with identical names.
    std::unordered_map<std::string, std::size_t> photon_only_matches;
    const std::vector<std::string> disable_light_tokens = split_filter_tokens(options.disable_lights);
    const std::vector<std::string> curve_filter_tokens = split_filter_tokens(options.curves_elements);
    const std::vector<std::string> pi_filter_tokens = split_filter_tokens(options.instancers_elements);
    static auto has_all_token(const std::vector<std::string> &toks) -> bool;
    const bool casters_all = has_all_token(caster_tokens);
    const bool receivers_all = has_all_token(receiver_tokens);
    const bool caustics_lights_all = has_all_token(caustics_light_tokens);
    detail::RayVisibilityResolver ray_visibility;
    detail::LightLinkResolver light_links{stage};
    auto resolve_inst_flags(const pxr::UsdPrim &prim,
        std::uint32_t &vis_mask,
        bool &is_caster,
        bool &is_receiver) -> void;

    struct FrustumCuller {
        bool enabled{false};
        Mat4f world_to_cam{};
        float tan_hx{1.0f};
        float tan_hy{1.0f};
        float sec_x{1.41421356f};
        float sec_y{1.41421356f};

        [[nodiscard]] bool keeps_sphere(Vec3f center_core, float radius_core) const noexcept {
            if (!enabled) {
                return true;
            }
            const Vec3f c = transform_point_mat4(world_to_cam, center_core);
            const float dist2 = c.x * c.x + c.y * c.y + c.z * c.z;
            if (dist2 <= radius_core * radius_core) {
                return true;
            }
            if (c.z >= 0.0f) {
                return false;
            }
            const float neg_z = -c.z;
            return (std::abs(c.x) <= neg_z * tan_hx + radius_core * sec_x) &&
                   (std::abs(c.y) <= neg_z * tan_hy + radius_core * sec_y);
        }
    };

    FrustumCuller pi_culler{};
    struct PiCamView {
        bool valid{false};
        Mat4f world_to_camera{};
        float focal_pixels{0.0f};
        float near_clip{1.0e-3f};
    } pi_cam_view;
    SubdivisionView subdivision_view{};
    AdaptiveSubdivisionStats subdivision_stats{};

    struct SubdivisionPolicy {
        bool adaptive_outside{};
        int minimum_level{};
        std::optional<int> uniform_level;
        bool valid{true};
    };

    struct SharedSurface {
        std::vector<Mat4f> placements;
        SubdivisionPolicy policy;
    };
    std::unordered_map<std::string, SharedSurface> subdivision_instances;
    // An authored uniform iteration count takes precedence over the size
    // heuristic only in auto mode. Never opt a polygonal cage into subdivision.
    auto authored_uniform_level(const pxr::UsdPrim &p) -> std::optional<int>;
    // Constant primvars may be set on the mesh or inherited from an asset
    // or instance root. Read each opinion at the chosen USD time.
    auto subdivision_policy(const pxr::UsdPrim &p) -> SubdivisionPolicy;
    std::size_t subdivision_protected = 0u, subdivision_rejected = 0u;
    const bool cull_pi = options.include_point_instancers && !options.use_authored_camera_model &&
                         options.pi_cull_frustum_margin_deg >= 0.0f;

    struct PendingPointInstancer {
        pxr::UsdPrim prim;
        pxr::GfMatrix4d world_gf{1.0};
        std::uint32_t visibility_mask{contract::all_ray_visibility};
        bool is_caustics_caster{false};
        bool is_caustics_receiver{false};
    };

    std::vector<PendingPointInstancer> pending_instancers;
    std::unordered_map<std::string, std::vector<contract::GeometryId>> curve_proto_cache;
    std::map<std::string, std::vector<contract::GeometryId>> reconcile_curve_chunks;
    auto build_curve_chunks(const pxr::UsdGeomCurves &curves,
        pxr::VtArray<int> vcounts,
        const std::string &geom_name,
        const std::string &reg_key_prefix,
        contract::MaterialId mat_id,
        bool is_ri_surface,
        std::vector<contract::GeometryId> &out_gids) -> bool;
    std::unordered_set<std::string> dumped_material_keys;
    static auto format_socket_value(const SocketValue &sv) -> std::string;
    const DirectMaterialBuilder dmb{};
    const UsdMaterialFrontend usd_mat_fe{};
    static auto is_material_partition_eligible(const contract::MaterialDesc &mat) noexcept -> bool;
    std::unordered_map<std::uint64_t, bool> material_partition_eligible;
    std::unordered_set<std::uint64_t> volume_materials;
    contract::MaterialId default_mat_id{};
    const std::string debug_material_match = to_lower_ascii(options.debug_material_match);
    std::optional<contract::MaterialId> debug_mat_id;
    UdimFiles udim_files;
    bool strict_material_failed = false;
    auto record_strict_failure(std::string msg) -> void;
    std::unordered_map<std::string, contract::ImageId> resolved_images;
    std::unordered_map<std::uint64_t, std::filesystem::path> ptex_image_paths;
    std::unordered_map<std::uint64_t, LoadedEnvPreview> env_previews;
    auto resolve_image_asset_impl(std::string_view asset_path,
        contract::ImageColorSpace cs,
        bool capture_env_preview,
        std::optional<Vec4f> missing = std::nullopt) -> std::optional<contract::ImageId>;
    std::unordered_map<std::string, contract::MaterialId> material_cache;
    // One immutable graph per full material path within this composed stage.
    // Mesh inputs, bindings and the lowered material remain per occurrence.
    std::unordered_map<std::string, UsdShaderNetwork> base_networks;
    std::unordered_map<std::string, bool> base_network_is_ri;
    std::unordered_map<std::string, PtexDisplacementSpec> material_disp_cache;
    std::unordered_map<std::string, bool> material_is_ri_cache;
    std::unordered_map<std::string, contract::MaterialId> lowered_material_cache;
    std::unordered_map<std::uint64_t, std::vector<std::filesystem::path>> material_ptex_paths;
    std::unordered_map<std::uint64_t, std::set<std::string>> material_uv_names;
    std::set<std::string> unknown_shaders;
    pxr::UsdShadeMaterialBindingAPI::BindingsCache mat_bindings_cache;
    pxr::UsdShadeMaterialBindingAPI::CollectionQueryCache mat_col_cache;

    struct ResolvedBoundMaterial {
        contract::MaterialId id{};
        PtexDisplacementSpec disp{};
        bool is_ri_surface{false};
    };
    auto bind_material(const pxr::UsdPrim &prim) -> pxr::UsdShadeMaterial;
    // A descendant can override a restriction on its instance root in
    // either direction. Compare composed proxies, since an explicit enable
    // can look like the default on the prototype. Keep the split consistent
    // across all occurrences, even when only one has a restricted ancestor.
    std::set<pxr::SdfPath> split_proxy_meshes;
    // Read the composed stage in bounded batches. Only USD queries run on
    // workers. Binding caches, network publication, lowering, asset loading
    // and every ID assignment stay on the original traversal thread.
    using MeshInputs = std::vector<std::pair<std::string, UsdShaderInput>>;

    struct MaterialRead {
        pxr::UsdPrim prim;
        pxr::UsdShadeMaterial bound;
        UsdShaderNetwork *graph{};
        bool is_ri_surface{false};
        MeshInputs inputs;
        std::string signature;
    };

    std::vector<MaterialRead> reads;
    std::size_t read_index{};
    auto prepare_material_reads() -> void;
    // Keep displayColor and displayOpacity separate until a corner is
    // requested. They can have different indices or interpolation modes.

    enum class DisplayDomain { constant, face, point, corner };

    struct DisplayData {
        pxr::VtArray<pxr::GfVec3f> color;
        pxr::VtArray<float> opacity;
        DisplayDomain rgb_domain{}, alpha_domain{};
        bool operator==(const DisplayData &) const = default;

        static std::size_t index(DisplayDomain d, std::size_t face, std::size_t point,
                                 std::size_t corner) noexcept {
            switch (d) {
                case DisplayDomain::face: return face;
                case DisplayDomain::point: return point;
                case DisplayDomain::corner: return corner;
                default: return 0u;
            }
        }
        Vec4f get(std::size_t face, std::size_t point, std::size_t corner) const {
            const auto c = index(rgb_domain, face, point, corner);
            const auto a = index(alpha_domain, face, point, corner);
            auto v = default_display;
            if (c < color.size()) {
                v.x = color[c][0]; v.y = color[c][1]; v.z = color[c][2];
            }
            if (a < opacity.size()) v.w = opacity[a];
            return v;
        }
    };

    std::map<pxr::SdfPath, DisplayData> display_data;
    auto find_display(const pxr::UsdPrim &prim) -> const DisplayData *;
    // A composed material always wins. Only fold a primvar when every
    // addressed element is the same, including for indexed swatches.
    auto unbound_display_material(const pxr::UsdPrim &prim) -> contract::MaterialId;
    auto resolve_bound_material(const pxr::UsdPrim &prim,
        MaterialRead *prepared = nullptr,
        const pxr::UsdPrim &binding = {}) -> ResolvedBoundMaterial;
    struct PtexCacheGuard {
        void *ptr{nullptr};
        ~PtexCacheGuard() {
#ifdef PSYCLES_HAS_PTEX
            if (ptr != nullptr) {
                static_cast<Ptex::PtexCache *>(ptr)->release();
                ptr = nullptr;
            }
#endif
        }
    } disp_ptex_cache_guard;

    std::unordered_map<std::string, contract::GeometryId> prototype_geometries;
    std::unordered_map<std::string, ProtoGroup> proto_groups;
    // OpenUSD's generated prototype names can change between stage opens.
    // Assign runtime geometry/instance indices in authored traversal order.
    // Element pointers survive unordered_map rehashes, and no group is erased.
    std::vector<ProtoGroup *> prototype_order;
    std::map<MergeBucketKey, std::vector<MeshBucket>> merge_buckets;
    std::uint64_t subdiv_added_tris = 0u;
#ifdef PSYCLES_HAS_PTEX
    // A square Ptex face per original quad proves a mesh-local face domain
    // only when the file contains exactly this mesh's complete set of faces.
    // Non-quad Catmull-Clark faces have one Ptex subface per corner instead.
    std::map<std::filesystem::path, int> whole_quad_face_counts;
    int whole_quad_face_count(const std::filesystem::path &path) {
        auto [it, inserted] = whole_quad_face_counts.try_emplace(path, 0);
        if (inserted) {
            Ptex::String error;
            Ptex::PtexPtr<Ptex::PtexTexture> tex(
                Ptex::PtexTexture::open(path.string().c_str(), error, false));
            if (tex && tex->meshType() == Ptex::mt_quad) {
                const int n = tex->numFaces();
                int i = 0;
                while (i < n && !tex->getFaceInfo(i).isSubface()) ++i;
                if (i == n) it->second = n;
            }
        }
        return it->second;
    }
#endif

    struct FaceBinding {
        pxr::UsdGeomSubset subset;
        contract::MaterialId material;
    };

    struct MeshReport {
        UsdLoadProfile::Metric timing{};
        AdaptiveSubdivisionStats subdivision{};
        std::vector<std::string> diagnostics;
        std::size_t protected_meshes{}, rejected{};
        bool bad_subset{};
    };

    bool bad_subset = false;
    auto subset_error(const pxr::UsdPrim &prim, const char *reason,
        MeshReport *report = nullptr) -> void;
    auto resolve_face_bindings(const pxr::UsdPrim &prim, const ResolvedBoundMaterial &parent) -> std::vector<FaceBinding>;
    // Most meshes have one shaded set and some have large, unused preview
    // charts. Only retain explicit lookups, including those on face subsets.
    auto requested_uvs(contract::MaterialId material,
        const std::vector<FaceBinding> &bindings) -> std::set<std::string>;
    using NamedUVs = std::map<std::string, MeshUV>;
    auto named_uvs(const pxr::UsdGeomPrimvarsAPI &api, contract::MaterialId material,
        const std::vector<FaceBinding> &bindings) -> NamedUVs;
    auto uv_key(contract::MaterialId material, const std::vector<FaceBinding> &bindings) -> std::string;
    const char *mesh_setting = std::getenv("PSYCLES_USD_PARALLEL_MESHES");
    const std::size_t mesh_batch_size = std::min<std::size_t>(psycles::default_parallel_threads(), 16u);
    const bool parallel_meshes = options.adaptive_subdivision && mesh_batch_size > 1u &&
        (!mesh_setting || std::string_view{mesh_setting} != "0");
    auto independent_domain(contract::MaterialId material,
        const std::vector<FaceBinding> &bindings,
        const PtexDisplacementSpec &disp) -> bool;
    auto convert_mesh_data(const pxr::UsdGeomMesh &mesh_prim,
        const Mat4f *bake_transform,
        const Mat4f &world_for_size,
        contract::MaterialId mat_id,
        const PtexDisplacementSpec &disp_spec,
        const std::vector<FaceBinding> &bindings,
        contract::TriangleMeshDesc &dst_mesh,
        bool is_pi_prototype = false,
        MeshReport *report = nullptr,
        std::span<const Mat4f> extra_placements = {},
        std::optional<int> forced_uniform_subdiv_level = std::nullopt) -> bool;
    static constexpr std::size_t kMaxSingleMeshTris = 2'000'000u;
    static auto split_oversized_mesh(contract::TriangleMeshDesc &&src,
        std::vector<contract::TriangleMeshDesc> &out_parts) -> void;
    auto append_single_mesh(contract::TriangleMeshDesc &&local_mesh,
        contract::MaterialId fallback_mat,
        const std::string &prim_path,
        std::uint32_t vis_mask,
        bool is_caustics_caster,
        bool is_caustics_receiver) -> void;
    auto append_to_merge_buckets(contract::TriangleMeshDesc &&local_mesh,
        contract::MaterialId fallback_mat,
        const std::string &prim_path,
        std::uint32_t vis_mask = contract::all_ray_visibility,
        bool is_caustics_caster = false,
        bool is_caustics_receiver = false) -> void;
    std::string partition_page_summary;
    std::string partition_record_summary;
    ReconcileChecksum128 reconcile_non_pi_meshes_hash;
    ReconcileChecksum128 reconcile_non_pi_curves_hash;
    ReconcileChecksum128 reconcile_volumes_hash;
    ReconcileChecksum128 global_pi_depth0_hash;
    ReconcileChecksum128 global_pi_nested_hash;
    std::uint64_t total_pi_draw_items = 0ull;
    std::string reconcile_id_scratch;
    pxr::UsdGeomXformCache xform_cache{sample.time()};
    std::vector<DomeLightRecord> domes;
    std::optional<contract::CameraId> first_camera;
    std::optional<contract::CameraId> preferred_camera;
    auto append_prototype(ProtoGroup &pg, const pxr::UsdPrim &prim,
        const pxr::UsdPrim &proto, const std::string &sub_key,
        const contract::TriangleMeshDesc &local_mesh) -> void;
    auto append_static(const pxr::UsdPrim &prim, contract::MaterialId material,
        std::uint32_t visibility, bool caster, bool receiver,
        contract::TriangleMeshDesc &&mesh) -> void;
    // Stage reads are concurrent only within a flush. Resolve materials, mutate
    // transform/binding caches and assign slots on the traversal thread. Ptex,
    // displacement and the legacy global subdivision budget stay serial.

    struct PendingMesh {
        ProtoGroup *group;
        pxr::UsdPrim prim, proto;
        std::string key;
        Mat4f bake, world;
        contract::MaterialId material;
        std::vector<FaceBinding> bindings;
        std::uint32_t visibility;
        bool caster, receiver;
        contract::TriangleMeshDesc mesh{};
        MeshReport report{};
        bool valid{};
    };

    // Limit simultaneous cages, never the tessellation rate or output size.
    static constexpr std::size_t max_batch_corners = 256u * 1024u;
    std::size_t pending_corners = 0u;
    std::vector<PendingMesh> pending_meshes;
    auto merge_mesh_report(const MeshReport &report) -> void;
    auto flush_meshes() -> void;

    struct RawCageKey {
        const DisplayData *display{};
        pxr::VtArray<pxr::GfVec3f> points;
        pxr::VtArray<int> counts;
        pxr::VtArray<int> indices;
        bool is_left_handed{false};
        pxr::TfToken subdiv_scheme;
        pxr::TfToken normals_interp;
        pxr::VtArray<pxr::GfVec3f> src_normals;
        MeshUV uv;
        NamedUVs named;
        bool has_ptex_offsets{false};
        bool has_single_ptex_offset{false};
        int single_ptex_offset{0};
        pxr::VtArray<int> ptex_offsets;
        pxr::VtArray<int> crease_indices, crease_lengths, corner_indices, holes;
        pxr::VtArray<float> crease_sharpnesses, corner_sharpnesses;
        pxr::TfToken interp_boundary, face_varying_linear, triangle_rule;
        SubdivisionPolicy policy{};
        bool has_authored_creases_or_corners{false};
        contract::MaterialId mat_id{};
        std::vector<std::pair<std::uint64_t, pxr::VtIntArray>> subset_bindings;
        pxr::TfToken subset_family;
    };

    struct PreSubdivOccurrence {
        pxr::UsdPrim prim;
        std::string prim_path;
        std::string name;
        contract::InstanceId iid{};
        std::uint32_t visibility_mask{contract::all_ray_visibility};
        std::shared_ptr<const contract::InstanceLightLinks> light_links;
        bool is_caustics_caster{false};
        bool is_caustics_receiver{false};
    };

    struct PreSubdivGroup {
        RawCageKey key;
        pxr::UsdGeomMesh first_mesh;
        contract::GeometryId gid{};
        contract::MaterialId mat_id{};
        PtexDisplacementSpec disp_spec{};
        std::vector<FaceBinding> bindings;
        Mat4f largest_world_core{};
        float max_scale{0.0f};
        std::vector<Mat4f> placements;
        std::vector<PreSubdivOccurrence> occurrences;
    };

    std::vector<PreSubdivGroup> pre_subdiv_groups;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> pre_subdiv_buckets;
    static auto max_axis_scale(const Mat4f &m) noexcept -> float;
    template<typename T>
    static auto vt_eq(const pxr::VtArray<T> &a, const pxr::VtArray<T> &b) -> bool {
        return a.size() == b.size() &&
               (a.cdata() == b.cdata() || std::equal(a.cbegin(), a.cend(), b.cbegin()));
    }
    auto raw_cage_equal(const RawCageKey &a, const RawCageKey &b) -> bool;
    static auto hash_raw_cage(const RawCageKey &k) noexcept -> std::uint64_t;
    auto read_raw_cage(const pxr::UsdGeomMesh &mesh_schema,
        contract::MaterialId mat_id,
        const std::vector<FaceBinding> &bindings,
        RawCageKey &key) -> bool;

    // Cache only the visible positions in this same immutable range. Stop
    // before entering any subtree whose pruning belongs to a type handler.
    std::vector<pxr::UsdPrimRange::iterator> pending;
    std::size_t next_prim{};
    void reset_material_batch() {
        pending.clear();
        reads.clear();
        next_prim = read_index = 0u;
    }
    bool next_material_prim(pxr::UsdPrimRange::iterator &it,
                            const pxr::UsdPrimRange &prims,
                            const auto &visible) {
        if (next_prim == pending.size()) {
            reset_material_batch();
            for (auto ahead = it; ahead != prims.end() && pending.size() < 4096u; ++ahead) {
                if (!visible(ahead)) { continue; }
                pending.push_back(ahead);
                const auto candidate = *ahead;
                if (candidate.IsA<pxr::UsdGeomPointInstancer>() ||
                    candidate.IsA<pxr::UsdVolVolume>()) { break; }
                if (candidate.IsA<pxr::UsdGeomMesh>()) {
                    reads.emplace_back().prim = candidate;
                }
            }
            if (pending.empty()) { return false; }
            if (!reads.empty()) { prepare_material_reads(); }
        }
        it = pending[next_prim++];
        return true;
    }
    MaterialRead *prepared_mesh(const pxr::UsdPrim &prim) {
        return read_index < reads.size() && reads[read_index].prim == prim
                   ? &reads[read_index++] : nullptr;
    }

    std::vector<AnimatedLightEntry> emitted_lights_for_anim;

};

} // namespace psycles::frontend_usd
#endif // PSYCLES_HAS_OPENUSD
