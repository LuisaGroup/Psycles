// No shader compiler, IO, frontend or device libraries on this link line.
#include <psycles/contract/scene.h>

int main() {
    using namespace psycles::contract;
    SceneDatabase db;
    const auto applied = db.apply(SceneDelta{});
    if (!applied.committed || applied.revision != 1u || db.snapshot().revision != 1u) {
        return 1;
    }
    const auto stale = db.apply(SceneDelta{});
    if (stale.committed || stale.diagnostics.size() != 1u ||
        stale.diagnostics.front().code != SceneDiagnosticCode::stale_revision ||
        db.snapshot().revision != applied.revision) {
        return 2;
    }
    return 0;
}
