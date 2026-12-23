// SPDX-License-Identifier: Apache-2.0
// Included by cycles_svm_closure_nodes.cpp inside its anonymous namespace.
class ScatteringBsdfNode final : public BsdfNode {
public:
  ScatteringBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    const auto model = string_property(this, "Model");
    if (model == "DIELECTRIC") { return CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID; }
    if (model == "THIN_DIELECTRIC") { return CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID; }
    if (model == "CONDUCTOR") { return CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID; }
    if (model == "COATED_DIFFUSE") { return CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID; }
    if (model == "COATED_CONDUCTOR") { return CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID; }
    if (model == "FIBER") { return CLOSURE_BSDF_SCATTERING_FIBER_ID; }
    if (model == "SUBSURFACE") { return CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID; }
    if (model == "DIFFUSE_TRANSMISSION") { return CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID; }
    return CLOSURE_NONE_ID;
  }

  [[nodiscard]] ClosureUsage get_surface_closure_usage() const noexcept override {
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(get_closure_type());
    usage.surface_closure_mask = usage.svm_bsdf_node_mask;
    if (has_surface_bssrdf()) { usage.surface_closure_mask |= ClosureUsage::bit(CLOSURE_BSDF_SCATTERING_FRESNEL_EXIT_ID); }
    return usage;
  }

  [[nodiscard]] bool has_surface_bssrdf() const noexcept override {
    return get_closure_type() == CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID;
  }
  [[nodiscard]] bool has_bssrdf_bump() const noexcept override {
    return has_surface_bssrdf() && has_non_default_normal(this);
  }
  void compile(SVMCompiler &compiler) override {
    const auto type = get_closure_type();
    if (type == CLOSURE_NONE_ID) {
      compiler.fail("Unknown physical scattering model");
      return;
    }
    const auto count = [&](const char *name) -> uint {
      const auto entry = properties.find(name);
      const auto *n = entry == properties.end() ? nullptr :
          std::get_if<std::uint64_t>(&entry->second.value);
      if (!n || *n > INT32_MAX || *n == 0u) {
        compiler.fail("Invalid scattering integration count");
        return 1u;
      }
      return static_cast<uint>(*n);
    };
    const bool metal = type == CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID ||
                       type == CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID;
    const bool fiber = type == CLOSURE_BSDF_SCATTERING_FIBER_ID;
    const bool subsurface = has_surface_bssrdf();
    const auto table = properties.find(subsurface ? "DiffusionTable" : "OpticalTable");
    const auto *handle = table == properties.end() ? nullptr : std::get_if<std::uint64_t>(&table->second.value);
    if ((table != properties.end() && (!handle || *handle > UINT32_MAX)) ||
        (subsurface && (!handle || !*handle))) {
      compiler.fail("Invalid scattering table handle");
      return;
    }
    const auto it = properties.find("FromReflectance");
    const auto *flag = it == properties.end() ? nullptr : std::get_if<bool>(&it->second.value);
    const bool reflectance = flag && *flag;
    const auto mode = properties.find("MultiGGX");
    const auto *active = mode == properties.end() ? nullptr : std::get_if<bool>(&mode->second.value);
    const bool compensate = active && *active;
    const auto option = properties.find("Regularize");
    const auto *blur = option == properties.end() ? nullptr : std::get_if<bool>(&option->second.value);
    const bool regularize = blur && *blur;
    if (regularize && (fiber || type == CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID ||
                       type == CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID)) {
      compiler.fail("Regularization requires a GGX interface");
      return;
    }
    if (compensate && type != CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID &&
        type != CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID) {
      compiler.fail("MultiGGX is available only on bare dielectric and conductor interfaces");
      return;
    }
    compile_bsdf(compiler, type, SVMNodeScatteringBsdfData{
        .primary = compiler.input_float3(metal && !reflectance ? "ConductorEta" :
            (fiber || subsurface) && !reflectance ? "Absorption" : "Reflectance"),
        .secondary = compiler.input_float3(metal ? "ConductorK" : subsurface ? (reflectance ? "MeanFreePath" : "Scattering") : "Transmittance"),
        .albedo = compiler.input_float3("LayerAlbedo"),
        .alpha_u = compiler.input_float("AlphaU"),
        .alpha_v = compiler.input_float("AlphaV"),
        .base_u = compiler.input_float("BaseAlphaU"),
        .base_v = compiler.input_float("BaseAlphaV"),
        .ior = compiler.input_float("IOR"),
        .thickness = compiler.input_float("Thickness"),
        .phase_g = compiler.input_float("PhaseG"),
        .tilt = compiler.input_float("Tilt"),
        .max_depth = count("MaxDepth"),
        .samples = count("Samples") | (compensate ? scattering_options::multi_ggx : 0u),
        .optical_table = handle ? static_cast<uint>(*handle) : 0u,
        .normal_offset = compiler.input_link("Normal"),
        .tangent_offset = compiler.input_link("Tangent"),
        .from_reflectance = static_cast<uint8_t>((metal || fiber) && reflectance),
        .regularize = static_cast<uint8_t>(regularize)});
  }
};
