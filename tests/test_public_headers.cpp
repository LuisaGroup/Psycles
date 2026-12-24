// Deliberately mix old and canonical paths to verify forwarding and guards.
#include <psycles/contract/scene.h>
#include <psycles/scene/scene.h>
#include <psycles/compiler/cycles_svm_compiler.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/adapter/cycles_shader_graph.h>
#include <psycles/bridge/cycles/shader_graph.h>
#include <psycles/frontend_usd/hd_psycles_render_delegate.h>
#include <psycles/bridge/usd/hydra/render_delegate.h>
#include <psycles/capi/psycles_capi.h>
#include <psycles/bridge/capi/api.h>

static_assert(PSYCLES_CORE_CAPI_VERSION == 1u);
static_assert(psycles::frontend_usd::openusd_hydra_enabled() == bool(EXPECT_HYDRA));

int main() {
    psycles::contract::SceneDatabase scene;
    return scene.apply(psycles::contract::SceneDelta{}).committed ? 0 : 1;
}
