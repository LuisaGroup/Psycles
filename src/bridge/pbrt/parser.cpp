#include "import.h"
#include <psycles/io/lens_prescription.h>

#include <charconv>
#include <fstream>
#include <limits>
#include <system_error>

#ifdef PSYCLES_PBRT_WITH_ZLIB
#include <zlib.h>
#endif

namespace psycles::adapter::pbrt::detail {

std::string read_file(const fs::path &path) {
    if (path.extension() == ".gz") {
#ifdef PSYCLES_PBRT_WITH_ZLIB
#ifdef _WIN32
        auto *input = gzopen_w(path.c_str(), "rb");
#else
        auto *input = gzopen(path.c_str(), "rb");
#endif
        if (!input) { throw std::runtime_error("cannot open " + path.string()); }
        const std::unique_ptr<gzFile_s, decltype(&gzclose)> stream(input, gzclose);
        if (gzdirect(input)) { throw std::runtime_error("missing gzip header in " + path.string()); }
        std::string data;
        std::vector<char> chunk(1u << 20u);
        for (;;) {
            const int n = gzread(input, chunk.data(), unsigned(chunk.size()));
            int status;
            const char *msg = gzerror(input, &status);
            if (n < 0 || (status != Z_OK && status != Z_STREAM_END)) {
                throw std::runtime_error("gzip error in " + path.string() + " " + msg);
            }
            if (n == 0) { break; }
            data.append(chunk.data(), std::size_t(n));
        }
        return data;
#else
        throw std::runtime_error("gzip assets require ZLIB " + path.string());
#endif
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { throw std::runtime_error("cannot read " + path.string()); }
    const auto n = file.tellg();
    if (n < 0) { throw std::runtime_error("cannot size " + path.string()); }
    std::string data(std::size_t(n), '\0');
    file.seekg(0);
    if (!file.read(data.data(), std::streamsize(data.size()))) {
        throw std::runtime_error("truncated input " + path.string());
    }
    return data;
}

fs::path Import::resolve(const std::string &name) const {
    const auto path = fs::path(std::u8string(name.begin(),name.end()));
    // PBRT sets the search directory for ParseFiles, never for nested
    // Include or Import. Only use the process-relative spelling on a miss.
    auto resolved = (directory / path).lexically_normal();
    if (!path.is_absolute() && !fs::is_regular_file(resolved) && fs::is_regular_file(path)) {
        resolved = fs::absolute(path);
    }
    return resolved;
}

void Import::depend(const fs::path &path) {
    if (dependencies.insert(path).second && !fs::is_regular_file(path)) {
        result.missing.push_back(path.generic_string());
    }
}

namespace {

constexpr auto white(char c) noexcept { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

struct Reader {
    Import &job;
    std::string_view data;
    std::uint64_t line{1u};
    std::string path;
    struct Continuation {
        std::string_view tail;
        std::uint64_t line;
        std::string path;
        fs::path canonical;
        std::unique_ptr<std::string> contents;
    };
    std::vector<Continuation> includes;

    void include_file(const fs::path &file) {
        const auto canonical=fs::weakly_canonical(file);
        if (job.visiting.size()>=128u || !job.visiting.insert(canonical).second) {
            error("cyclic or excessively nested Include " + file.string());
        }
        auto source=std::make_unique<std::string>(read_file(file));
        includes.push_back({data,line,path,canonical,std::move(source)});
        data=*includes.back().contents;
        if (data.starts_with("\xef\xbb\xbf")) { data.remove_prefix(3u); }
        line=1;
        path=file.lexically_relative(job.directory).generic_string();
    }

    [[noreturn]] void error(std::string message) const {
        job.location = path + ":" + std::to_string(line);
        job.fail(message);
    }
    char peek() {
        for (;;) {
            while (!data.empty() && white(data.front())) {
                if (data.front() == '\n') { ++line; }
                data.remove_prefix(1);
            }
            if (data.empty()) {
                // Include splices tokens. A directive at the end of the
                // fragment can receive parameters from the parent stream.
                if (includes.empty()) { return '\0'; }
                const auto &previous=includes.back();
                data=previous.tail;
                line=previous.line;
                path=previous.path;
                job.visiting.erase(previous.canonical);
                includes.pop_back();
                continue;
            }
            if (data.front() != '#') { return data.front(); }
            const auto n = data.find('\n');
            data.remove_prefix(std::min(n, data.size()));
        }
    }
    void take(char c) {
        if (peek() != c) { error(std::string("expected '") + c + "'"); }
        data.remove_prefix(1);
    }
    std::string_view bare() {
        if (peek() == '\0') { error("unexpected end of file"); }
        std::size_t n{};
        for (char c : data) {
            if (white(c) || c == '[' || c == ']' || c == '"' || c == '#') { break; }
            ++n;
        }
        if (n == 0) { error("expected unquoted token"); }
        const auto v = data.substr(0,n);
        data.remove_prefix(n);
        return v;
    }
    std::string quoted() {
        take('"');
        std::string v;
        for (;;) {
            const auto n = data.find_first_of("\"\n\\");
            if (n == data.npos || data[n] == '\n') { error("unterminated quoted string"); }
            v.append(data.data(),n);
            const char terminator = data[n];
            data.remove_prefix(n+1);
            if (terminator == '"') { return v; }
            if (data.empty()) { error("unterminated escape"); }
            const char c = data.front();
            data.remove_prefix(1);
            switch (c) {
                case '"': case '\\': case '\'': v += c; break;
                case 'n': v += '\n'; break;
                case 'r': v += '\r'; break;
                case 't': v += '\t'; break;
                case 'b': v += '\b'; break;
                case 'f': v += '\f'; break;
                case 'v': v += '\v'; break;
                default: error("invalid escape in quoted string");
            }
        }
    }
    template<typename T = float> T number() {
        auto token = bare();
        if (token.front() == '+') { token.remove_prefix(1); }
        T x{};
        const auto *end = token.data()+token.size();
        const auto [p,ec] = std::from_chars(token.data(),end,x);
        if (ec != std::errc{} || p != end || !std::isfinite(x)) {
            // strtof in the reference accepts underflow to a signed zero.
            if constexpr (std::is_same_v<T,float>) {
                if (ec == std::errc::result_out_of_range && p == end) {
                    double d{};
                    if (std::from_chars(token.data(),end,d).ec == std::errc{} &&
                        std::abs(d) < std::numeric_limits<float>::min()) { return float(d); }
                }
            }
            error("invalid number '" + std::string(token) + "'");
        }
        return x;
    }
    Vec3f xyz() { return {number(),number(),number()}; }
    Value value(std::string type) {
        const bool array = peek() == '[';
        if (array) { take('['); }
        Value v;
        v.type = std::move(type);
        v.space = job.state.color_space;
        const bool is_string = v.type == "string" || v.type == "texture" ||
                               (v.type == "spectrum" && peek() == '"');
        const bool boolean = v.type == "bool";
        const bool integer = v.type == "integer";
        const bool numeric = v.type == "float" || v.type == "point2" || v.type == "vector2" ||
                             v.type == "point3" || v.type == "vector3" || v.type == "normal" ||
                             v.type == "rgb" || v.type == "blackbody" || v.type == "spectrum";
        if (!is_string && !boolean && !integer && !numeric) { error("unknown parameter type " + v.type); }
        do {
            if (array && peek() == ']') { break; }
            if (is_string) { v.strings.emplace_back(quoted()); }
            else if (boolean) {
                auto s = peek() == '"' ? quoted() : std::string(bare());
                if (s != "true" && s != "false") { error("invalid boolean " + s); }
                v.strings.emplace_back(std::move(s));
            } else if (integer) { v.indices.push_back(number<std::int32_t>()); }
            else { v.nums.push_back(number()); }
        } while (array);
        if (array) { take(']'); }
        if ((v.type == "point2" || v.type == "vector2") && v.nums.size()%2) { error("incomplete pair"); }
        if ((v.type == "point3" || v.type == "normal" || v.type == "vector3" || v.type == "rgb") &&
            v.nums.size()%3) { error("incomplete triple"); }
        return v;
    }
    Params params(std::string_view target = {}) {
        Params out;
        while (peek() == '"') {
            const auto decl = quoted();
            const auto begin = decl.find_first_not_of(" \t");
            if (begin == decl.npos) { error("empty parameter declaration"); }
            const auto sep = decl.find_first_of(" \t",begin);
            const auto key_pos = decl.find_first_not_of(" \t",sep);
            if (key_pos == decl.npos) { error("missing parameter name for '" + decl + "'"); }
            const auto key = decl.substr(key_pos, decl.find_last_not_of(" \t")-key_pos+1);
            auto v = value(decl.substr(begin,sep-begin));
            if (v.type == "texture") { job.texture_refs.insert(v.text()); }
            if (v.type == "string" && (key == "filename" || key == "lensfile" ||
                                       key == "normalmap" || key == "mapname") && target != "film") {
                if (!v.text().empty()) {
                    const auto file = job.resolve(v.text());
                    job.depend(file);
                    if (key == "lensfile" && fs::is_regular_file(file)) {
                        for (const auto &data : io::lens_dependencies(file)) { job.depend(data); }
                    }
                }
            }
            if (v.type == "string" && key == "aperture" && fs::path(v.text()).has_extension()) {
                job.depend(job.resolve(v.text()));
            }
            if (v.type == "spectrum") {
                for (const auto &s : v.strings) {
                    if (s.ends_with(".spd") || s.ends_with(".txt") || s.ends_with(".dat") ||
                        fs::is_regular_file(job.resolve(s))) { job.depend(job.resolve(s)); }
                }
            }
            if (!out.values.insert_or_assign(key,std::move(v)).second) {
                job.warn("duplicate parameter '" + key + "', last declaration used");
            }
        }
        if (auto it = job.state.attributes.find(target); it != job.state.attributes.end()) {
            out.values.insert(it->second.values.begin(),it->second.values.end());
        }
        return out;
    }
    Entity entity(std::string type, std::string_view target = {}) {
        return {std::move(type),params(target),job.state.transform,job.location,job.state.color_space};
    }
    void transform(std::string_view word) {
        auto &state = job.state;
        Mat4f m;
        bool replace = false;
        if (word == "Identity") { replace = true; }
        else if (word == "Translate") {
            const auto v = xyz();
            m.elements[12] = v.x; m.elements[13] = v.y; m.elements[14] = v.z;
        } else if (word == "Scale") {
            m.elements[0] = number(); m.elements[5] = number(); m.elements[10] = number();
        } else if (word == "Rotate") {
            const auto angle = rad(number());
            const auto a = unit(xyz());
            const auto c = std::cos(angle), s = std::sin(angle);
            auto rotate = [=](Vec3f v) { return v*c + cross(a,v)*s + a*((1.f-c)*dot(a,v)); };
            m = frame(rotate({1,0,0}),rotate({0,1,0}),rotate({0,0,1}));
        } else if (word == "LookAt") {
            const auto eye = xyz(), forward = unit(xyz()-eye), up = unit(xyz());
            const auto right = unit(cross(up,forward));
            m = inverse(frame(right,cross(forward,right),forward,eye));
        } else if (word == "Transform" || word == "ConcatTransform") {
            take('[');
            for (float &e : m.elements) { e = number(); }
            take(']');
            if (m.elements[3] != 0.f || m.elements[7] != 0.f ||
                m.elements[11] != 0.f || m.elements[15] != 1.f) { error("projective object transform"); }
            replace = word == "Transform";
        } else if (word == "CoordinateSystem") {
            job.coordinates[quoted()] = state.transform;
            return;
        } else if (word == "CoordSysTransform") {
            const auto name = quoted();
            const auto it = job.coordinates.find(name);
            if (it == job.coordinates.end()) { error("unknown coordinate system " + name); }
            state.transform = it->second;
            return;
        } else if (word == "ActiveTransform") {
            const auto active = bare();
            if (active == "StartTime") { state.active = 1u; }
            else if (active == "EndTime") { state.active = 2u; }
            else if (active == "All") { state.active = 3u; }
            else { error("invalid ActiveTransform"); }
            return;
        } else { error("unknown PBRT statement " + std::string(word)); }
        state.transform.apply(state.active,m,replace);
    }
    void import_file(const fs::path &file) {
        // Import gets a snapshot of the current graphics state, not the
        // caller's attribute stack or named transforms. Definitions and
        // output geometry are retained, local graphics edits are discarded.
        if (!job.world) { error("Import outside WorldBegin"); }
        State before = job.state;
        auto stack = std::exchange(job.stack,{});
        auto systems = std::exchange(job.coordinates,{});
        const auto object = job.object;
        job.parse(file);
        if (!job.stack.empty() || job.object != object) { error("unbalanced Import " + file.string()); }
        job.state = std::move(before);
        job.stack = std::move(stack);
        job.coordinates = std::move(systems);
    }
    void run();
};

void Reader::run() {
    if (data.starts_with("\xef\xbb\xbf")) { data.remove_prefix(3u); }
    auto &state = job.state;
    auto &stats = job.result.stats;
    auto &settings = job.result.settings;
    while (peek() != '\0') {
        const std::string word(bare());
        job.location = path + ":" + std::to_string(line);
        ++stats.directives;
        if (word == "Include" || word == "Import") {
            const auto file = job.resolve(quoted());
            job.depend(file);
            if (word == "Include") { include_file(file); }
            else { import_file(file); }
        } else if (word == "WorldBegin") {
            if (job.world) { error("duplicate WorldBegin"); }
            job.world = true;
            state.transform = {};
            state.active = 3u;
            job.coordinates["world"] = state.transform;
        } else if (word == "ColorSpace") {
            state.color_space = quoted();
            ++stats.features["ColorSpace " + state.color_space];
        } else if (word == "MediumInterface") {
            state.inside = quoted();
            state.outside = peek() == '"' ? quoted() : state.inside;
            if (!state.inside.empty()) { job.medium_refs.insert(state.inside); }
            if (!state.outside.empty()) { job.medium_refs.insert(state.outside); }
        } else if (word == "MakeNamedMedium") {
            const auto name = quoted();
            auto e = entity({}, "medium");
            e.type = e.params.need("type").text();
            ++stats.features["Medium " + e.type];
            ++stats.media;
            if (!job.media.emplace(name,std::move(e)).second) { error("duplicate medium " + name); }
        } else if (word == "TransformTimes" || word == "Film" || word == "Camera" ||
                   word == "Integrator" || word == "Sampler" || word == "Accelerator" ||
                   word == "PixelFilter" || word == "Option") {
            if (job.world) { error(std::string(word)+" after WorldBegin"); }
            if (word == "TransformTimes") {
                job.start_time = number(); job.end_time = number();
                if (!(job.start_time < job.end_time)) { error("invalid transform time range"); }
                continue;
            }
            if (word == "Option") {
                const auto key = quoted();
                const auto v = peek() == '"' ? quoted() : std::string(bare());
                job.approximate("PBRT command option " + key + "=" + v + " is not executed");
                continue;
            }
            const auto type = quoted();
            auto e = entity(type,word == "Film" ? "film" : "");
            ++stats.features[std::string(word)+" "+type];
            if (word == "Film") { settings.film = type; job.film = std::move(e); }
            else if (word == "Camera") {
                settings.camera = type;
                e.transform = state.transform.inverted();
                job.coordinates["camera"] = e.transform;
                job.camera_medium = state.outside;
                job.camera = std::move(e);
            } else if (word == "Integrator") { settings.integrator = type; job.integrator = std::move(e); }
            else if (word == "Sampler") { settings.sampler = type; job.sampler = std::move(e); }
            else if (word == "PixelFilter") { settings.filter = type; job.filter = std::move(e); }
            else { job.approximate("PBRT acceleration policy " + type + " replaced by renderer traversal"); }
        } else if (word == "AttributeBegin" || word == "TransformBegin" || word == "ObjectBegin") {
            if (!job.world) { error("scope before WorldBegin"); }
            if (word == "ObjectBegin") {
                if (!job.object.empty()) { error("nested ObjectBegin"); }
                job.object = quoted();
                if (job.object.empty() || !job.objects.try_emplace(job.object).second) { error("invalid object definition"); }
                ++stats.definitions;
                job.stack.emplace_back('o',state);
            } else { job.stack.emplace_back('a',state); }
        } else if (word == "AttributeEnd" || word == "TransformEnd" || word == "ObjectEnd") {
            const bool end_object = word == "ObjectEnd";
            if (job.stack.empty() || job.stack.back().first != (end_object ? 'o':'a')) {
                error("mismatched " + std::string(word));
            }
            state = std::move(job.stack.back().second);
            job.stack.pop_back();
            if (end_object) { job.object.clear(); }
        } else if (word == "ObjectInstance") {
            if (!job.world || !job.object.empty()) { error("misplaced ObjectInstance"); }
            job.uses.emplace_back(quoted(),state.transform);
            ++stats.instance_uses;
        } else if (word == "Attribute") {
            const auto target = quoted();
            if (target != "shape" && target != "material" && target != "light" &&
                target != "medium" && target != "texture") { error("unknown attribute target " + target); }
            auto p = params();
            for (auto &[key,v] : p.values) {
                v.inherited = true;
                state.attributes[target].values.insert_or_assign(key,std::move(v));
            }
        } else if (word == "Material" || word == "MakeNamedMaterial" || word == "NamedMaterial" ||
                   word == "Texture" || word == "Shape" || word == "LightSource" ||
                   word == "AreaLightSource" || word == "ReverseOrientation") {
            if (!job.world) { error(std::string(word) + " before WorldBegin"); }
            if (word == "ReverseOrientation") { state.reverse = !state.reverse; continue; }
            const auto name = quoted();
            if (word == "Material" || word == "MakeNamedMaterial") {
                const bool named = word == "MakeNamedMaterial";
                auto e = entity(name,"material");
                if (named) { e.type = e.params.need("type").text(); }
                ++stats.features["Material " + e.type];
                ++stats.authored_materials;
                const auto key = named ? name : std::string("\x01") + std::to_string(stats.authored_materials);
                if (!job.materials.emplace(key,std::move(e)).second) { error("duplicate material " + name); }
                if (!named) { state.material = key; }
            } else if (word == "NamedMaterial") {
                state.material = name;
            } else if (word == "Texture") {
                const auto type = quoted(), impl = quoted();
                if (type != "float" && type != "spectrum") { error("unknown texture type " + type); }
                ++stats.features["Texture " + impl];
                ++stats.authored_textures;
                auto e = entity(impl,"texture");
                if (!job.textures.emplace(type+":"+name,std::move(e)).second) { error("duplicate texture " + name); }
            } else if (word == "Shape") {
                ++stats.features["Shape " + name];
                ++stats.shapes;
                // A NamedMaterial directive only changes state. PBRT resolves
                // its name if a shape is actually emitted in this scope.
                if (!state.material.empty()) { job.material_refs.insert(state.material); }
                auto p = params("shape");
                if (state.emitter) { ++stats.area_lights; }
                if (!job.options.parse_only) {
                    job.shape(name,p);
                    job.check(p,"Shape " + name);
                }
            } else {
                auto e = entity(name,"light");
                ++stats.features[std::string(word)+" "+name];
                if (word == "AreaLightSource") {
                    state.emitter = name.empty() ? 0u : unsigned(job.emitters.size());
                    if (state.emitter) { job.emitters.emplace_back(std::move(e)); }
                } else {
                    ++stats.authored_lights;
                    if (name == "infinite") { ++stats.infinite_lights; }
                    job.lights.emplace_back(std::move(e));
                }
            }
        } else { transform(word); }
    }
    if (!data.empty()) { error("embedded NUL byte"); }
}

} // namespace

void Import::parse(const fs::path &path) {
    depend(path);
    const auto canonical = fs::weakly_canonical(path);
    if (visiting.size() >= 128u || !visiting.insert(canonical).second) {
        fail("cyclic or excessively nested Include/Import " + path.string());
    }
    const auto source = read_file(path);
    Reader{*this,source,1u,path.lexically_relative(directory).generic_string()}.run();
    visiting.erase(canonical);
}

} // namespace psycles::adapter::pbrt::detail
