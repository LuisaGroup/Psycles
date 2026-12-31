#pragma once

#include "upload_internal.h"

namespace psycles::render::detail {

// Contains no borrowed geometry. Measured time excludes the independent
// light upload between instance collection and the partition preload.
struct PartitionPreloadProfile {
    bool enabled{};
    bool fast{};
    std::uint64_t instances{}, materials{}, candidates{}, skipped{}, skipped_instances{}, emitters{};
    double instances_ms{}, emission_ms{}, templates_ms{}, constructor_ms{};
};

void preload_scene_partitions(SceneUploadBuildState &state, const PartitionPreloadProfile &profile);

[[nodiscard]] bool upload_scene_instances(
    SceneUploadBuildState &state,
    const scene::SceneSnapshot &snapshot,
    PartitionPreloadProfile &preload_profile);

}// namespace psycles::render::detail
