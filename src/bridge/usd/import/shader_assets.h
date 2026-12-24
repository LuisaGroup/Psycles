#pragma once

#include <psycles/compiler/graph/usd_material_frontend.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace psycles::adapter::usd::stage_detail {

struct MdlWrapperParsed {
    std::string shader_id;
    std::map<std::string, compiler::UsdShaderInput, std::less<>> inputs;
    bool ok{false};
};

struct MaterialXDocument {
    struct SurfaceMatRec {
        std::string name;
        std::string surface_node;
    };
    std::vector<SurfaceMatRec> surfacemats;
    std::vector<compiler::UsdShaderNode> nodes;
    std::vector<std::string> unknown_ids;
    bool ok{false};
};

// Workers in one stage import share the source graph. Each binding receives
// a private copy before applying USD overrides. Parsing never holds a lock.
template<typename Document>
class ShaderFileCache {
    struct Entry {
        std::uintmax_t size;
        std::filesystem::file_time_type mtime;
        Document document;
    };
    std::mutex _mutex;
    std::unordered_map<std::string, Entry> _files;

public:
    [[nodiscard]] bool lookup(const std::string &key, std::uintmax_t size,
                              std::filesystem::file_time_type mtime, Document &out) {
        std::lock_guard lock{_mutex};
        auto it = _files.find(key);
        if (it == _files.end() || it->second.size != size || it->second.mtime != mtime) {
            return false;
        }
        out = it->second.document;
        return true;
    }

    void store(const std::string &key, std::uintmax_t size,
               std::filesystem::file_time_type mtime, const Document &document) {
        Entry entry{size, mtime, document};
        std::lock_guard lock{_mutex};
        _files.insert_or_assign(key, std::move(entry));
    }
};

struct ShaderAssets {
    ShaderFileCache<MdlWrapperParsed> mdl;
    ShaderFileCache<MaterialXDocument> material_x;
};

} // namespace psycles::adapter::usd::stage_detail
