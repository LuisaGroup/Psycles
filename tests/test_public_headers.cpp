#include <psycles/scene/scene.h>
#include <psycles/scene/integrator.h>
#include <psycles/bridge/plugin_names.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/bridge/blender/cycles/shader_graph.h>
#include <psycles/bridge/usd/hydra/render_delegate.h>
#include <psycles/bridge/capi/api.h>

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

static_assert(psycles::bridge::integrator_id("cycles_path") == "path");
static_assert(psycles::bridge::integrator_id("PATH", "path") == "path");
static_assert(psycles::bridge::integrator_id("Studio.MyPT", "studio.mypt") == "Studio.MyPT");
static_assert(psycles::bridge::sampler_id("PMJ02BN", "pmj02bn") == "pmj02bn");
static_assert(psycles::bridge::sampler_id("Studio.RNG", "studio.rng") == "Studio.RNG");
static_assert(psycles::bridge::spectrum_id("hero4") == "hero_4");
static_assert(psycles::bridge::spectrum_id("hero8") == "hero_8");
static_assert(psycles::bridge::spectrum_id("none") == "srgb");
static_assert(psycles::bridge::spectrum_id("Studio.Spectral", "studio.spectral") == "Studio.Spectral");
static_assert(PSYCLES_CORE_CAPI_VERSION == 1u);
static_assert(psycles::adapter::usd::openusd_hydra_enabled() == bool(EXPECT_HYDRA));

int main() {
    if (psycles::contract::IntegratorConfig{}.plugin_name != "path") return 2;
    psycles::contract::SceneDatabase scene;
    return scene.apply(psycles::contract::SceneDelta{}).committed ? 0 : 1;
}
