#include "stage_access.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::adapter::usd::stage_detail {

// Decode only the token itself. Percent-escaped characters elsewhere
// in a resource name can be significant to the USD resolver.
[[nodiscard]] std::string normalize_udim_token(std::string path) {
    const auto lower = to_lower_ascii(path);
    const auto encoded = lower.find("%3cudim%3e");
    if (encoded != std::string::npos) {
        path.replace(encoded, 10u, "<UDIM>");
    } else if (const auto raw = lower.find("<udim>"); raw != std::string::npos) {
        path.replace(raw, 6u, "<UDIM>");
    }
    return path;
}

[[nodiscard]] std::filesystem::path resolve_shader_asset(
    const pxr::SdfAssetPath &asset, const pxr::UsdAttribute &attr,
    const UsdSample &sample, const std::filesystem::path &stage_dir) {
    const auto path = normalize_udim_token(asset.GetAssetPath());
    if (path.find("<UDIM>") == std::string::npos) {
        return resolve_asset_disk_path(asset, stage_dir);
    }
    // A template has no resolved file. Its value may originate in a
    // referenced layer several levels away from the composed root.
    std::filesystem::path anchor = stage_dir;
    const auto disk = io::image_path_from_utf8(path);
    if (disk.is_relative()) {
        for (const auto &spec : attr.GetPropertyStack(sample.time_for(attr))) {
            const auto &layer = spec->GetLayer();
            if (!spec->HasDefaultValue() && !layer->GetNumTimeSamplesForPath(spec->GetPath())) continue;
            if (!layer->GetRealPath().empty()) {
                anchor = io::image_path_from_utf8(layer->GetRealPath()).parent_path();
            }
            break;
        }
    }
    return std::filesystem::absolute(anchor / disk).lexically_normal();
}

[[nodiscard]] std::optional<UsdShaderValue> vt_to_usd_shader_value(
    const pxr::VtValue &val,
    const pxr::UsdAttribute &source, const UsdSample &sample,
    const std::filesystem::path &stage_dir) {
    if (val.IsEmpty()) {
        return std::nullopt;
    }
    if (val.IsHolding<float>()) {
        return val.UncheckedGet<float>();
    }
    if (val.IsHolding<double>()) {
        return val.UncheckedGet<double>();
    }
    if (val.IsHolding<int>()) {
        return static_cast<std::int64_t>(val.UncheckedGet<int>());
    }
    if (val.IsHolding<std::int64_t>()) {
        return val.UncheckedGet<std::int64_t>();
    }
    if (val.IsHolding<bool>()) {
        return val.UncheckedGet<bool>();
    }
    if (val.IsHolding<pxr::GfVec2f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec2f>();
        return Vec2f{v[0], v[1]};
    }
    if (val.IsHolding<pxr::GfVec2d>()) {
        const auto v = val.UncheckedGet<pxr::GfVec2d>();
        return Vec2f{static_cast<float>(v[0]), static_cast<float>(v[1])};
    }
    if (val.IsHolding<pxr::GfVec3f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec3f>();
        return Vec3f{v[0], v[1], v[2]};
    }
    if (val.IsHolding<pxr::GfVec3d>()) {
        const auto v = val.UncheckedGet<pxr::GfVec3d>();
        return Vec3f{static_cast<float>(v[0]),
                     static_cast<float>(v[1]),
                     static_cast<float>(v[2])};
    }
    if (val.IsHolding<pxr::GfVec4f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec4f>();
        return Vec4f{v[0], v[1], v[2], v[3]};
    }
    if (val.IsHolding<pxr::TfToken>()) {
        return val.UncheckedGet<pxr::TfToken>().GetString();
    }
    if (val.IsHolding<std::string>()) {
        return val.UncheckedGet<std::string>();
    }
    if (val.IsHolding<pxr::SdfAssetPath>()) {
        const auto p = resolve_shader_asset(
            val.UncheckedGet<pxr::SdfAssetPath>(), source, sample, stage_dir);
        return UsdShaderAsset{.path = io::image_path_utf8(p)};
    }
    return std::nullopt;
}

[[nodiscard]] std::string signature_of_value(const UsdShaderValue &val) {
    std::ostringstream os;
    // Mesh override cache keys must distinguish adjacent authored values.
    os.precision(std::holds_alternative<double>(val)
                     ? std::numeric_limits<double>::max_digits10
                     : std::numeric_limits<float>::max_digits10);
    std::visit(
        [&](const auto &v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, Vec2f>) {
                os << "v2(" << v.x << ',' << v.y << ')';
            } else if constexpr (std::is_same_v<T, Vec3f>) {
                os << "v3(" << v.x << ',' << v.y << ',' << v.z << ')';
            } else if constexpr (std::is_same_v<T, Vec4f>) {
                os << "v4(" << v.x << ',' << v.y << ',' << v.z << ',' << v.w << ')';
            } else if constexpr (std::is_same_v<T, UsdShaderAsset>) {
                os << "a(" << v.path << ')';
            } else if constexpr (std::is_same_v<T, bool>) {
                os << "b(" << (v ? 1 : 0) << ')';
            } else {
                os << v;
            }
        },
        val);
    return os.str();
}

[[nodiscard]] float srgb_to_linear_channel(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

[[nodiscard]] std::optional<ImageDesc> load_image_for_stage(
    const std::filesystem::path &disk_path,
    ImageColorSpace color_space,
    std::uint32_t texture_limit,
    std::vector<std::string> &diagnostics,
    LoadedEnvPreview *env_preview_out) {
    if (disk_path.empty() || is_apple_double(disk_path)) {
        return std::nullopt;
    }
    if (!std::filesystem::exists(disk_path)) {
        diagnostics.push_back("Missing image file '" + disk_path.string() + "'");
        return std::nullopt;
    }

    const auto ext = to_lower_ascii(disk_path.extension().string());
    if (ext == ".ptx") {
        ImageDesc image;
        image.name = disk_path.filename().string();
        image.source_format = "ptex";
        image.color_space = color_space;
        image.alpha_type = ImageAlphaType::straight;
        image.width = 0u;
        image.height = 0u;
        image.source_path = disk_path.string();
        return image;
    }
    const bool is_hdr_ext = (ext == ".exr" || ext == ".hdr" || ext == ".tex" ||
                             ext == ".tif" || ext == ".tiff" || ext == ".pfm");

#ifdef PSYCLES_USD_HAS_OIIO
    const auto source_image = [&](int width, int height) {
        ImageDesc image;
        image.name = disk_path.filename().string();
        image.source_format = ext.starts_with('.') ? ext.substr(1u) : ext;
        image.color_space = color_space;
        image.width = static_cast<std::uint32_t>(width);
        image.height = static_cast<std::uint32_t>(height);
        image.source_path = disk_path.string();
        return image;
    };
    if (texture_limit == 0u && env_preview_out == nullptr &&
        ext != ".tex" && ext != ".tif" && ext != ".tiff") {
        // Preserve the original container and mip chain. The renderer can
        // load file-backed images on demand, with or without a VT cache.
        auto input = open_stage_image(disk_path, diagnostics);
        if (!input || input->spec().width <= 0 || input->spec().height <= 0) {
            diagnostics.push_back(
                "Unable to read image metadata '" + disk_path.string() + "'");
            return std::nullopt;
        }
        return source_image(input->spec().width, input->spec().height);
    }
    if (texture_limit > 0u || ext == ".tex" || ext == ".tif" || ext == ".tiff" ||
        env_preview_out != nullptr) {
        auto in = open_stage_image(disk_path, diagnostics);
        if (in) {
            int chosen_subimage = 0;
            int chosen_miplevel = 0;
            OIIO::ImageSpec chosen_spec = in->spec();
            auto maybe_select = [&](int sub, int mip, const OIIO::ImageSpec &s) {
                if (sub == 0 && mip == 0) {
                    chosen_subimage = 0;
                    chosen_miplevel = 0;
                    chosen_spec = s;
                    return;
                }
                if (texture_limit == 0u) {
                    return;
                }
                const int cmax = std::max(chosen_spec.width, chosen_spec.height);
                const int smax = std::max(s.width, s.height);
                const int lim = static_cast<int>(texture_limit);
                if ((cmax < lim && smax > cmax) ||
                    (smax >= lim && smax < cmax)) {
                    chosen_subimage = sub;
                    chosen_miplevel = mip;
                    chosen_spec = s;
                }
            };
            int mip = 0;
            while (in->seek_subimage(0, mip)) {
                maybe_select(0, mip, in->spec());
                ++mip;
            }
            if (mip <= 1) {
                int sub = 1;
                while (in->seek_subimage(sub, 0)) {
                    maybe_select(sub, 0, in->spec());
                    ++sub;
                }
            }

            if (in->seek_subimage(chosen_subimage, chosen_miplevel)) {
                const int w = std::max(chosen_spec.width, 1);
                const int h = std::max(chosen_spec.height, 1);
                const int nch = std::clamp(chosen_spec.nchannels, 1, 4);
                std::vector<float> pixels(
                    static_cast<std::size_t>(w) *
                    static_cast<std::size_t>(h) *
                    static_cast<std::size_t>(nch),
                    0.0f);
                const bool read_ok = in->read_image(
                    chosen_subimage, chosen_miplevel, 0, nch,
                    OIIO::TypeDesc::FLOAT, pixels.data());
                in->close();
                if (read_ok) {
                    if (is_hdr_ext) {
                        for (float &v : pixels) {
                            v = std::isfinite(v) ? std::max(v, 0.0f) : 0.0f;
                        }
                    }
                    int dst_w = w;
                    int dst_h = h;
                    OIIO::ImageBuf src_buf(
                        OIIO::ImageSpec(w, h, nch, OIIO::TypeDesc::FLOAT),
                        pixels.data());
                    OIIO::ImageBuf out_buf;
                    const bool need_resize =
                        (texture_limit > 0u &&
                         (w > static_cast<int>(texture_limit) ||
                          h > static_cast<int>(texture_limit)));
                    if (need_resize) {
                        const double scale =
                            static_cast<double>(texture_limit) /
                            static_cast<double>(std::max(w, h));
                        dst_w = std::max(1, static_cast<int>(std::lround(w * scale)));
                        dst_h = std::max(1, static_cast<int>(std::lround(h * scale)));
                        out_buf.reset(OIIO::ImageSpec(
                            dst_w, dst_h, nch, OIIO::TypeDesc::FLOAT));
                        OIIO::ImageBufAlgo::resize(
                            out_buf, src_buf, "triangle", 0.0f,
                            OIIO::ROI(0, dst_w, 0, dst_h, 0, 1, 0, nch));
                    } else {
                        out_buf = std::move(src_buf);
                    }

                    if (env_preview_out != nullptr) {
                        int pw = dst_w;
                        int ph = dst_h;
                        if (pw > 512 || ph > 256) {
                            const double ps = std::min(
                                512.0 / static_cast<double>(dst_w),
                                256.0 / static_cast<double>(dst_h));
                            pw = std::max(1, static_cast<int>(std::lround(dst_w * ps)));
                            ph = std::max(1, static_cast<int>(std::lround(dst_h * ps)));
                        }
                        OIIO::ImageBuf pv_buf;
                        const OIIO::ImageBuf *src_pv = &out_buf;
                        if (pw != dst_w || ph != dst_h) {
                            pv_buf.reset(OIIO::ImageSpec(
                                pw, ph, nch, OIIO::TypeDesc::FLOAT));
                            OIIO::ImageBufAlgo::resize(
                                pv_buf, out_buf, "triangle", 0.0f,
                                OIIO::ROI(0, pw, 0, ph, 0, 1, 0, nch));
                            src_pv = &pv_buf;
                        }
                        const auto *pptr =
                            static_cast<const float *>(src_pv->localpixels());
                        if (pptr != nullptr) {
                            const std::size_t npx =
                                static_cast<std::size_t>(pw) *
                                static_cast<std::size_t>(ph);
                            env_preview_out->width = static_cast<std::uint32_t>(pw);
                            env_preview_out->height = static_cast<std::uint32_t>(ph);
                            env_preview_out->pixels.resize(npx);
                            const bool lin_from_srgb =
                                (color_space == ImageColorSpace::srgb);
                            for (std::size_t i = 0u; i < npx; ++i) {
                                const float *px =
                                    pptr + i * static_cast<std::size_t>(nch);
                                float r = px[0];
                                float g = (nch >= 2) ? px[1] : r;
                                float b = (nch >= 3) ? px[2] : r;
                                r = std::isfinite(r) ? std::max(r, 0.0f) : 0.0f;
                                g = std::isfinite(g) ? std::max(g, 0.0f) : 0.0f;
                                b = std::isfinite(b) ? std::max(b, 0.0f) : 0.0f;
                                if (lin_from_srgb) {
                                    r = srgb_to_linear_channel(r);
                                    g = srgb_to_linear_channel(g);
                                    b = srgb_to_linear_channel(b);
                                }
                                env_preview_out->pixels[i] = {r, g, b};
                            }
                        }
                    }

                    // The importance table has its own resolution. Capturing it
                    // must not flatten authored mips or round the radiance
                    // texture through a new half-float image.
                    if (env_preview_out && texture_limit == 0u &&
                        (ext == ".exr" || ext == ".hdr") && chosen_subimage == 0 &&
                        chosen_miplevel == 0 && chosen_spec.nchannels == nch) {
                        return source_image(w, h);
                    }

                    const std::string out_ext = is_hdr_ext ? "exr" : "png";
                    const std::string hint =
                        disk_path.stem().string() + "." + out_ext;
                    OIIO::ImageSpec enc_spec(
                        dst_w, dst_h, nch,
                        is_hdr_ext ? OIIO::TypeDesc::HALF
                                   : OIIO::TypeDesc::UINT8);
                    if (is_hdr_ext) {
                        enc_spec.attribute("compression", "zip");
                        // The generated container is part of the persistent VT key.
                        // Omit OIIO's default wall-clock capture time.
                        enc_spec.attribute("DateTime", "");
                    }
                    std::vector<std::uint8_t> encoded;
                    OIIO::Filesystem::IOVecOutput io_out(encoded);
                    if (auto out = OIIO::ImageOutput::create(hint, &io_out);
                        out && out->set_ioproxy(&io_out) &&
                        out->open(hint, enc_spec) &&
                        out->write_image(
                            OIIO::TypeDesc::FLOAT,
                            out_buf.localpixels())) {
                        out->close();
                        ImageDesc desc;
                        desc.name = hint;
                        desc.source_format = out_ext;
                        desc.color_space = color_space;
                        desc.width = static_cast<std::uint32_t>(dst_w);
                        desc.height = static_cast<std::uint32_t>(dst_h);
                        desc.source_path = disk_path.string();
                        desc.encoded_data = std::move(encoded);
                        return desc;
                    }
                }
            } else {
                in->close();
            }
        }
    }
#endif

    // Raw file fallback when texture_limit doesn't require transcoding.
    if (ext == ".tex" || ext == ".tif" || ext == ".tiff") {
        diagnostics.push_back(
            "Unable to decode .tex image '" + disk_path.string() + "'");
        return std::nullopt;
    }
    std::ifstream ifs(disk_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        diagnostics.push_back(
            "Unable to open image '" + disk_path.string() + "'");
        return std::nullopt;
    }
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<std::uint8_t> raw(sz);
    if (!ifs.read(reinterpret_cast<char *>(raw.data()),
                  static_cast<std::streamsize>(sz))) {
        return std::nullopt;
    }
    ImageDesc desc;
    desc.name = disk_path.filename().string();
    desc.source_format = ext.starts_with('.') ? ext.substr(1u) : ext;
    desc.color_space = color_space;
    desc.source_path = disk_path.string();
    desc.encoded_data = std::move(raw);
    return desc;
}

[[nodiscard]] std::vector<std::string> split_filter_tokens(
    std::string_view spec) {
    std::vector<std::string> tokens;
    std::size_t pos = 0u;
    while (pos < spec.size()) {
        const std::size_t sep = spec.find_first_of(",; ", pos);
        const std::string_view part =
            (sep == std::string_view::npos) ? spec.substr(pos)
                                            : spec.substr(pos, sep - pos);
        if (!part.empty()) {
            std::string normalized{part};
            while (!normalized.empty() && normalized.front() == '/') {
                normalized.erase(normalized.begin());
            }
            if (const auto slash = normalized.rfind('/');
                slash != std::string::npos) {
                normalized = normalized.substr(slash + 1u);
            }
            if (!normalized.empty()) {
                tokens.push_back(std::move(normalized));
            }
        }
        if (sep == std::string_view::npos) {
            break;
        }
        pos = sep + 1u;
    }
    return tokens;
}

[[nodiscard]] bool element_tokens_allow_prim(
    const std::vector<std::string> &filter_tokens,
    const pxr::UsdPrim &prim) {
    if (filter_tokens.empty()) {
        return true;
    }
    const std::string pstr = prim.GetPath().GetString();
    const std::string name = prim.GetName().GetString();
    for (const auto &tok : filter_tokens) {
        if (name == tok) {
            return true;
        }
        if (pstr == "/" + tok ||
            pstr.starts_with("/" + tok + "/") ||
            pstr.find("/" + tok + "/") != std::string::npos ||
            pstr.ends_with("/" + tok)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool is_dome_light(const pxr::UsdPrim &prim) {
    static const pxr::TfToken family{"DomeLight"};
    return prim.IsInFamily(family);
}

[[nodiscard]] bool selected_stage_prim(
    const std::vector<std::string> &filter_tokens,
    pxr::UsdPrimRange::iterator &it) {
    if (filter_tokens.empty()) {
        return true;
    }
    const pxr::UsdPrim prim = *it;
    if (element_tokens_allow_prim(filter_tokens, prim) ||
        prim.IsA<pxr::UsdGeomCamera>() || is_dome_light(prim) ||
        prim.IsA<pxr::UsdLuxRectLight>() || prim.IsA<pxr::UsdLuxDiskLight>() ||
        prim.IsA<pxr::UsdLuxCylinderLight>() ||
        prim.IsA<pxr::UsdLuxSphereLight>() || prim.IsA<pxr::UsdLuxDistantLight>()) {
        return true;
    }
    // Ancestors of selected elements, cameras or lights can have arbitrary names.
    // Only skip subtrees whose prototypes or fields belong to the excluded prim.
    if (prim.IsA<pxr::UsdGeomPointInstancer>() || prim.IsA<pxr::UsdVolVolume>()) {
        it.PruneChildren();
    }
    return false;
}

[[nodiscard]] bool invert_mat4(const Mat4f &m, Mat4f &out_inv) noexcept {
    // Gauss-Jordan 4x4 inversion on column-major Mat4f.
    float aug[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            aug[r][c] = m.elements[static_cast<std::size_t>(c * 4 + r)];
        }
        aug[r][4 + r] = 1.0f;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        float best = std::abs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const float v = std::abs(aug[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best <= 1.0e-12f) {
            return false;
        }
        if (piv != col) {
            for (int j = 0; j < 8; ++j) {
                std::swap(aug[col][j], aug[piv][j]);
            }
        }
        const float inv_diag = 1.0f / aug[col][col];
        for (int j = 0; j < 8; ++j) {
            aug[col][j] *= inv_diag;
        }
        for (int r = 0; r < 4; ++r) {
            if (r == col) {
                continue;
            }
            const float factor = aug[r][col];
            if (factor != 0.0f) {
                for (int j = 0; j < 8; ++j) {
                    aug[r][j] -= factor * aug[col][j];
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out_inv.elements[static_cast<std::size_t>(c * 4 + r)] = aug[r][4 + c];
        }
    }
    return true;
}

[[nodiscard]] std::string canonical_material_signature(const MaterialDesc &mat) {
    std::string sig;
    sig.reserve(512u);

    sig_append_u8(sig, mat.use_transparent_shadow ? 1u : 0u);
    sig_append_u8(sig, mat.use_bump_map_correction ? 1u : 0u);
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.emission_sampling));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.volume_sampling));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.volume_interpolation));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.displacement_method));
    sig_append_f32(sig, mat.dispersion_abbe);
    if (mat.source_metadata) {
        sig_append_u8(sig, 1u);
        sig_append_u8(sig, mat.source_metadata->shader_index ? 1u : 0u);
        if (mat.source_metadata->shader_index) {
            sig_append_pod(sig, *mat.source_metadata->shader_index);
        }
        sig_append_pod(sig, mat.source_metadata->pass_id);
    } else {
        sig_append_u8(sig, 0u);
    }

    constexpr std::array<ShaderDomain, 4u> kDomains{
        ShaderDomain::surface,
        ShaderDomain::volume,
        ShaderDomain::surface_normal,
        ShaderDomain::displacement};
    std::unordered_map<std::uint32_t, std::uint32_t> id_map;
    std::vector<const ShaderNode *> order;

    auto visit = [&](auto &self, NodeId nid) -> std::uint32_t {
        if (const auto it = id_map.find(nid.value); it != id_map.end()) {
            return it->second;
        }
        const auto dense = static_cast<std::uint32_t>(order.size());
        id_map.emplace(nid.value, dense);
        const ShaderNode *node = mat.shader.find(nid);
        order.push_back(node);
        if (node != nullptr) {
            for (const auto &[in_name, binding] : node->inputs) {
                static_cast<void>(in_name);
                if (binding.source) {
                    static_cast<void>(self(self, binding.source->node));
                }
            }
        }
        return dense;
    };

    for (const ShaderDomain dom : kDomains) {
        if (const auto &root = mat.shader.root(dom)) {
            sig_append_u8(sig, 1u);
            const auto mapped = visit(visit, root->node);
            sig_append_pod(sig, mapped);
            sig_append_str(sig, root->socket);
        } else {
            sig_append_u8(sig, 0u);
        }
    }

    const auto node_count = static_cast<std::uint32_t>(order.size());
    sig_append_pod(sig, node_count);
    for (const ShaderNode *node : order) {
        if (node == nullptr) {
            sig_append_u8(sig, 0u);
            continue;
        }
        sig_append_u8(sig, 1u);
        sig_append_str(sig, node->type);
        if (node->blender_compat) {
            sig_append_u8(sig, 1u);
            sig_append_u8(sig, static_cast<std::uint8_t>(node->blender_compat->origin));
        } else {
            sig_append_u8(sig, 0u);
        }

        const auto prop_count = static_cast<std::uint32_t>(node->properties.size());
        sig_append_pod(sig, prop_count);
        for (const auto &[pname, pval] : node->properties) {
            sig_append_str(sig, pname);
            sig_append_socket_value(sig, pval);
        }

        const auto in_count = static_cast<std::uint32_t>(node->inputs.size());
        sig_append_pod(sig, in_count);
        for (const auto &[iname, binding] : node->inputs) {
            sig_append_str(sig, iname);
            if (binding.source) {
                sig_append_u8(sig, 1u);
                sig_append_pod(sig, id_map.at(binding.source->node.value));
                sig_append_str(sig, binding.source->socket);
            } else {
                sig_append_u8(sig, 0u);
            }
            if (binding.value) {
                sig_append_u8(sig, 1u);
                sig_append_socket_value(sig, *binding.value);
            } else {
                sig_append_u8(sig, 0u);
            }
        }
    }
    return sig;
}

} // namespace psycles::adapter::usd::stage_detail

#endif // PSYCLES_HAS_OPENUSD
