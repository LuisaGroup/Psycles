#include "offsets.h"
#include "transport.h"

#include <algorithm>

namespace psycles::render::detail::optics {

Bundle physical(const Data &t, const Gate &g, const UInt &hash, const UInt *sample_index) noexcept {
    const auto &shapes = t.key.shapes;
    const auto has = [&](spec::Shape k) {
        return std::find(shapes.begin(), shapes.end(), k) != shapes.end();
    };
    const bool reflective = sample_index && (t.key.transport == spec::Transport::combined ||
                                             t.key.transport == spec::Transport::ghosts);
    const bool measure = sample_index && t.key.transport != spec::Transport::geometric;
    const auto q = pupil_point(t, g);
    const Float z = t.field(slot::rear);
    const Float3 origin = make_float3(g.film, 0.f);
    const Float3 initial = make_float3(q.x, q.y, z) - origin;
    Beam r{origin, normalize(initial), true};
    const auto offset = [&](Float3 dp) -> Beam { return {dp, normalized_difference(initial, -dp), true}; };
    auto dx = offset(make_float3(-g.pitch, 0.f, 0.f));
    auto dy = offset(make_float3(0.f, -g.pitch, 0.f));
    Float flux = lens::sensor_weight<Dsl>(r.d.z, z, q.pdf, true);
    Int4 turns = make_int4(-1);
    if (reflective) {
        const auto path = route(t, hash, *sample_index);
        turns = path.bounce;
        flux *= path.reciprocal;
    }
    // Rebase z at every face. Accumulating absolute film distances and
    // subtracting them again would quantize a differential to one ULP
    // of the entire optical track, especially for long-focus lenses.
    Float anchor = 0.f;
    Int index = 0, step = 1;
    const UInt start = t.offset(slot::first_surface);
    const auto visit = [&](const UInt &at, std::optional<spec::Shape> fixed) {
        const UInt kind = fixed ? UInt{unsigned(*fixed)} : cast<unsigned>(t.get(at + slot::shape));
        const Float3 vertex = t.triple(at + slot::vx);
        const Float dz = anchor - vertex.z;
        const Float open = t.get(at + slot::aperture);
        const Bool flip = reflective ? Bool{step < 0} : Bool{false};
        const Bool mirror = reflective ? Bool{index == turns.x} : Bool{false};
        const Float sense = reflective ? Float{cast<float>(step)} : Float{1.f};
        const UInt before = cast<unsigned>(t.get(at + slot::incident));
        const UInt after = cast<unsigned>(t.get(at + slot::transmitted));
        const auto in = medium(t, select(before, after, flip), g.nm);
        const Float nt = medium(t, select(after, before, flip), g.nm).n;
        const Float eta = in.n / nt;
        std::optional<Frame3> axes;
        if (t.key.posed) {
            axes.emplace(Frame3{t.triple(at + slot::ux), t.triple(at + slot::bx), t.triple(at + slot::nx)});
        }
        const auto local = [&](Float3 v) -> Float3 { return axes ? axes->local(v) : v; };
        const auto global = [&](Float3 v) -> Float3 { return axes ? axes->world(v) : v; };
        const Float3 relative = make_float3(r.p.xy(), r.p.z + dz);
        const Float3 o = local(make_float3(relative.xy() - vertex.xy(), relative.z)), dir = local(r.d);
        const auto h =
            contact(t, at, kind, o, dir, open, has(spec::Shape::asphere), has(spec::Shape::sphere), fixed);
        const Float3 normal = -sense * global(h.normal);
        const Float ci = clamp(-dot(r.d, normal), 0.f, 1.f);
        const Float disc = 1.f - eta * eta * max(0.f, 1.f - ci * ci);
        const Float ct = sqrt(max(0.f, disc));
        const Float3 td = r.d * eta + (ci * eta - ct) * normal;
        const Float3 rd = r.d + (2.f * ci) * normal;
        const Bool stop = kind == unsigned(spec::Shape::stop);
        const Bool passed = r.ok & h.valid & (h.distance >= 0.f) & (dir.z * sense > 0.f) & (ci > 0.f) &
                            ((disc > 0.f) | mirror | stop);
        if (measure) {
            const Float refl = bare_reflection(in.n, nt, ci, ct);
            const auto response = [&](const Float &nm) {
                Float power = select(1.f - refl, refl, mirror);
                if (t.key.coated) {
                    const UInt film = cast<unsigned>(t.get(at + slot::coating));
                    $if(film != 0u) {
                        power = film_power(t, film, nm, in.n, nt, ci, flip, mirror);
                    };
                }
                return select(power, 1.f, stop);
            };
            if (auto *packet = t.packet) {
                // The pupil proposal and discrete path probability are shared.
                // Do not divide by the hero response: a black hero lane
                // must not suppress a different transmitted wavelength.
                const Float length_mm = max(0.f, h.distance);
                for (unsigned i = 0; i < packet->wavelengths.dim(); ++i) {
                    const Float nm = packet->wavelengths.lane(i);
                    Float energy = response(nm);
                    if (t.key.absorption) {
                        const UInt incident = select(before, after, flip);
                        energy *= exp(-medium(t, incident, nm).sigma * length_mm);
                    }
                    auto &tau = packet->attenuation;
                    tau.set_lane(i, tau.lane(i) * energy);
                }
            } else {
                flux *= response(g.nm);
                if (t.key.absorption) {
                    flux *= exp(-in.sigma * max(0.f, h.distance));
                }
            }
        }
        const Float2 xy = o.xy() + h.distance * dir.xy();
        const auto advance = [&](Beam &diff) {
            // At the primary distance the neighboring ray misses this
            // contact by 'shift'. Only its additional travel is unknown.
            const Float3 shift = local(diff.p + h.distance * diff.d);
            const Float3 adjacent = r.d + diff.d;
            const Float3 side = local(adjacent);
            const auto off = surface_offset(t, at, kind, xy, h.normal, shift, side, open,
                                            has(spec::Shape::asphere), has(spec::Shape::sphere), fixed);
            const Float3 dn = -sense * global(off.normal);
            // Finite Snell difference, including the cross terms. Avoid
            // cancellation in sqrt(disc + delta) - sqrt(disc).
            const Float dci = -dot(diff.d, normal) - dot(adjacent, dn);
            const Float dd = eta * eta * dci * (2.f * ci + dci);
            const Float dct = dd / max(1.e-12f, ct + sqrt(max(0.f, disc + dd)));
            const Float3 dt = eta * diff.d + (ci * eta - ct) * dn + (dci * eta - dct) * (normal + dn);
            const Float3 dr = diff.d + 2.f * (ci * dn + dci * (normal + dn));
            const Bool good = passed & diff.ok & off.valid & (h.distance + off.dt >= 0.f) &
                              (side.z * sense > 0.f) & (ci + dci > 0.f) &
                              ((disc + dd > 0.f) | mirror | stop);
            diff.p = select(make_float3(0.f), global(off.point), good);
            diff.d = select(make_float3(0.f), select(select(dt, dr, mirror), diff.d, stop), good);
            diff.ok = good;
        };
        advance(dx);
        advance(dy);
        const Float3 hit = fma(r.d, make_float3(h.distance), relative);
        r.p = select(relative, hit, passed);
        r.d = normalize(select(r.d, select(td, rd, mirror), passed & (!stop)));
        r.ok = passed;
        anchor = vertex.z;
        if (reflective) {
            $if(mirror) {
                turns = make_int4(turns.y, turns.z, turns.w, -1);
                step = -step;
            };
        }
    };
    if (t.key.unrolled) {
        // The prescription topology is a JIT key. Vertex positions,
        // response tables and radii remain dynamic buffer entries.
        for (unsigned i = 0; i < shapes.size(); ++i) {
            $if(r.ok) {
                visit(start + i * slot::surface_size, shapes[i]);
            };
        }
    } else {
        $while(r.ok & (index >= 0) & (index < int(shapes.size()))) {
            visit(start + cast<unsigned>(index) * slot::surface_size, std::nullopt);
            index += step;
        };
    }
    if (!t.key.modes.empty()) {
        const Float3 shift = make_float3(0.f, 0.f, anchor);
        r.p += shift;
        residual(t, g, r, dx, dy);
        anchor = 0.f;
    }
    r.ok &= (turns.x < 0) & (r.d.z > 0.f);
    return {r, dx, dy, flux, anchor, true};
}
} // namespace psycles::render::detail::optics
