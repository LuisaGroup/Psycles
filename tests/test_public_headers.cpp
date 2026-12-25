#include <psycles/scene/scene.h>
#include <psycles/scene/integrator.h>
#include <psycles/bridge/registry.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/bridge/blender/cycles/shader_graph.h>
#include <psycles/bridge/usd/hydra/render_delegate.h>
#include <psycles/bridge/capi/api.h>

#if PSYCLES_HAS_HYDRA
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/tokens.h>
#endif

// The template supplies multiple lists from the same public opcode order.
// Both inclusion sites must expand even when the compiler header used it.
constexpr int opcode_count = 0
#define SHADER_NODE_TYPE(name) + 1
#include <psycles/compiler/svm/node_types_template.h>
;
constexpr int second_opcode_count = 0
#define SHADER_NODE_TYPE(name) + 1
#include <psycles/compiler/svm/node_types_template.h>
;
static_assert(opcode_count > 0 && second_opcode_count == opcode_count);

static_assert(psycles::adapter::integrator_id("cycles_path") == "path");
static_assert(psycles::adapter::integrator_id("PATH", "path") == "path");
static_assert(psycles::adapter::integrator_id("Studio.MyPT", "studio.mypt") == "Studio.MyPT");
static_assert(psycles::adapter::sampler_id("PMJ02BN", "pmj02bn") == "pmj02bn");
static_assert(psycles::adapter::sampler_id("Studio.RNG", "studio.rng") == "Studio.RNG");
static_assert(psycles::adapter::spectrum_id("hero4") == "hero_4");
static_assert(psycles::adapter::spectrum_id("hero8") == "hero_8");
static_assert(psycles::adapter::spectrum_id("none") == "srgb");
static_assert(psycles::adapter::spectrum_id("Studio.Spectral", "studio.spectral") == "Studio.Spectral");
static_assert(PSYCLES_CORE_CAPI_VERSION == 1u);
static_assert(psycles::adapter::usd::openusd_hydra_enabled() == bool(EXPECT_HYDRA));

int main() {
    if (psycles::scene::IntegratorConfig{}.plugin_name != "path") return 2;
#if PSYCLES_HAS_HYDRA
    psycles::adapter::usd::HdPsyclesRenderDelegate delegate;
    if (delegate.GetSupportedRprimTypes().empty()) return 3;
    auto *material = delegate.CreateFallbackSprim(PXR_NS::HdPrimTypeTokens->material);
    if (!material) return 4;
    const auto dirty = material->GetInitialDirtyBitsMask();
    delegate.DestroySprim(material);
    constexpr auto required = PXR_NS::HdMaterial::DirtyParams | PXR_NS::HdMaterial::DirtyResource;
    if ((dirty & required) != required) return 5;
#endif
    psycles::scene::SceneDatabase scene;
    return scene.apply(psycles::scene::SceneDelta{}).committed ? 0 : 1;
}
