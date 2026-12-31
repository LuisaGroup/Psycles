// No shader compiler, IO, frontend or device libraries on this link line.
#include <psycles/scene/scene.h>

#include <utility>
#include <variant>

int main() {
    using namespace psycles::scene;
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
    constexpr GeometryId mesh_id{1u};
    constexpr ImageId image_id{2u};
    TriangleMeshDesc mesh;
    mesh.positions = {{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {1.f, 0.f, 0.f}};
    mesh.triangles = {{0u, 1u, 2u}};
    ImageDesc image;
    image.width = image.height = 1u;
    image.encoded_data = {12u, 34u, 56u, 255u};
    SceneDelta input{.base_revision = 1u, .commands = {}};
    input.emplace<UpsertGeometry>(mesh_id, std::move(mesh));
    input.emplace<UpsertImage>(image_id, std::move(image));
    const auto *vertices = std::get<UpsertGeometry>(input.commands[0]).value.positions.data();
    const auto *pixels = std::get<UpsertImage>(input.commands[1]).value.encoded_data.data();

    // Appending more commands must not copy already staged mesh data.
    for (unsigned i = 0u; i < 64u; ++i) {
        input.emplace<RemoveImage>(ImageId{99u});
    }
    if (std::get<UpsertGeometry>(input.commands[0]).value.positions.data() != vertices ||
        std::get<UpsertImage>(input.commands[1]).value.encoded_data.data() != pixels) {
        return 7;
    }

    // A retained delta may be replayed into another database.
    const auto copied = db.apply(input);
    if (!copied.committed || copied.revision != 2u ||
        db.snapshot().geometries.at(mesh_id).positions.data() == vertices ||
        db.snapshot().images.at(image_id).encoded_data.data() == pixels ||
        std::get<UpsertGeometry>(input.commands[0]).value.positions.data() != vertices ||
        std::get<UpsertImage>(input.commands[1]).value.encoded_data.data() != pixels) {
        return 3;
    }
    // A stale delta must fail before even the first payload is consumed.
    if (db.apply(std::move(input)).committed ||
        std::get<UpsertGeometry>(input.commands[0]).value.positions.data() != vertices ||
        std::get<UpsertImage>(input.commands[1]).value.encoded_data.data() != pixels) {
        return 4;
    }

    SceneDatabase owned;
    input.base_revision = 0u;
    const auto transferred = owned.apply(std::move(input));
    if (!transferred.committed || transferred.revision != 1u ||
        transferred.changes != copied.changes ||
        owned.snapshot().geometries.at(mesh_id).positions.data() != vertices ||
        owned.snapshot().images.at(image_id).encoded_data.data() != pixels) {
        return 5;
    }

    // Validation of a later command can still reject the entire batch.
    SceneDelta invalid{.base_revision = 1u, .commands = {}};
    invalid.emplace<RemoveImage>(image_id);
    invalid.emplace<UpsertGeometry>(mesh_id, TriangleMeshDesc{});
    const auto rejected = owned.apply(std::move(invalid));
    if (rejected.committed || rejected.diagnostics.empty() || rejected.changes ||
        owned.snapshot().revision != 1u ||
        owned.snapshot().geometries.at(mesh_id).positions.data() != vertices ||
        owned.snapshot().images.at(image_id).encoded_data.data() != pixels) {
        return 6;
    }
    return 0;
}
