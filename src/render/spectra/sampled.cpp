#include <psycles/render/spectra/sampled.h>
#include <luisa/core/logging.h>

#include <algorithm>
#include <utility>

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

[[nodiscard]] std::uint32_t chunks_for_dim(std::uint32_t dim) noexcept {
  return std::max(1u, (dim + 3u) / 4u);
}

[[nodiscard]] SampledSpectrum::Storage clone_storage(
    const SampledSpectrum::Storage &src) {
  return std::visit(
      [](const auto &val) -> SampledSpectrum::Storage {
        using T = std::decay_t<decltype(val)>;
        if constexpr (std::is_same_v<T, Float> || std::is_same_v<T, Float3> ||
                      std::is_same_v<T, Float4>) {
          return def(val);
        } else if constexpr (std::is_same_v<T, std::array<Float4, 2u>>) {
          return std::array<Float4, 2u>{def<luisa::float4>(val[0u]),
                                        def<luisa::float4>(val[1u])};
        } else {
          luisa::vector<Float4> cloned;
          cloned.reserve(val.size());
          for (const auto &c : val) {
            cloned.emplace_back(def<luisa::float4>(c));
          }
          return cloned;
        }
      },
      src);
}

[[nodiscard]] Float chunk_lane(const Float4 &v, std::uint32_t c) noexcept {
  switch (c) {
    case 0u:
      return v.x;
    case 1u:
      return v.y;
    case 2u:
      return v.z;
    default:
      return v.w;
  }
}

void set_chunk_lane(Float4 &v, std::uint32_t c, Expr<float> val) noexcept {
  switch (c) {
    case 0u:
      v.x = val;
      break;
    case 1u:
      v.y = val;
      break;
    case 2u:
      v.z = val;
      break;
    default:
      v.w = val;
      break;
  }
}

template <typename Fn>
[[nodiscard]] SampledSpectrum map_unary(const SampledSpectrum &s, Fn &&fn) noexcept {
  if (s.is_scalar()) {
    return SampledSpectrum::from_scalar(fn(s.scalar()));
  }
  if (s.is_vec3()) {
    return SampledSpectrum::from_vec3(fn(s.vec3()));
  }
  if (s.is_vec4()) {
    return SampledSpectrum::from_vec4(fn(s.vec4()));
  }
  if (s.is_vec8()) {
    const auto &v = s.vec8();
    return SampledSpectrum::from_vec8(fn(v[0u]), fn(v[1u]));
  }
  const auto &src = s.chunks();
  luisa::vector<Float4> dst;
  dst.reserve(src.size());
  for (const auto &c : src) {
    dst.emplace_back(fn(c));
  }
  return SampledSpectrum::from_chunks(s.dim(), std::move(dst));
}

template <typename Fn>
[[nodiscard]] SampledSpectrum map_binary(const SampledSpectrum &a,
                                         const SampledSpectrum &b,
                                         Fn &&fn) noexcept {
  LUISA_ASSERT(a.dim() == b.dim(),
               "SampledSpectrum dimension mismatch ({} vs {}).", a.dim(),
               b.dim());
  if (a.is_scalar()) {
    return SampledSpectrum::from_scalar(fn(a.scalar(), b.scalar()));
  }
  if (a.is_vec3()) {
    return SampledSpectrum::from_vec3(fn(a.vec3(), b.vec3()));
  }
  if (a.is_vec4()) {
    return SampledSpectrum::from_vec4(fn(a.vec4(), b.vec4()));
  }
  if (a.is_vec8()) {
    const auto &va = a.vec8();
    const auto &vb = b.vec8();
    return SampledSpectrum::from_vec8(fn(va[0u], vb[0u]), fn(va[1u], vb[1u]));
  }
  const auto &ca = a.chunks();
  const auto &cb = b.chunks();
  LUISA_ASSERT(ca.size() == cb.size(),
               "SampledSpectrum chunk count mismatch.");
  luisa::vector<Float4> dst;
  dst.reserve(ca.size());
  for (std::size_t i = 0u; i < ca.size(); ++i) {
    dst.emplace_back(fn(ca[i], cb[i]));
  }
  return SampledSpectrum::from_chunks(a.dim(), std::move(dst));
}

[[nodiscard]] Float reduce_vec4_max(const Float4 &v) noexcept {
  return luisa::compute::max(luisa::compute::max(v.x, v.y),
                             luisa::compute::max(v.z, v.w));
}

[[nodiscard]] Float reduce_vec4_min(const Float4 &v) noexcept {
  return luisa::compute::min(luisa::compute::min(v.x, v.y),
                             luisa::compute::min(v.z, v.w));
}

[[nodiscard]] Float reduce_vec4_sum(const Float4 &v) noexcept {
  return (v.x + v.y) + (v.z + v.w);
}

[[nodiscard]] Float safe_div_scalar(Expr<float> n, Expr<float> d) noexcept {
  return select(0.0f, n / d, d != 0.0f);
}

[[nodiscard]] Float3 safe_div_vec3(Expr<luisa::float3> n,
                                   Expr<luisa::float3> d) noexcept {
  return select(make_float3(0.0f), n / d, d != make_float3(0.0f));
}

[[nodiscard]] Float4 safe_div_vec4(Expr<luisa::float4> n,
                                   Expr<luisa::float4> d) noexcept {
  return select(make_float4(0.0f), n / d, d != make_float4(0.0f));
}

} // namespace

SampledSpectrum::SampledSpectrum(const SampledSpectrum &other) noexcept
    : _dim{other._dim}, _data{clone_storage(other._data)} {}

SampledSpectrum &SampledSpectrum::operator=(
    const SampledSpectrum &other) noexcept {
  if (this == &other) {
    return *this;
  }
  LUISA_ASSERT(_dim == other._dim && _data.index() == other._data.index(),
               "SampledSpectrum assignment requires matching dim ({} vs {}).",
               _dim, other._dim);
  if (is_scalar()) {
    scalar() = other.scalar();
  } else if (is_vec3()) {
    vec3() = other.vec3();
  } else if (is_vec4()) {
    vec4() = other.vec4();
  } else if (is_vec8()) {
    vec8()[0u] = other.vec8()[0u];
    vec8()[1u] = other.vec8()[1u];
  } else {
    auto &dst = chunks();
    const auto &src = other.chunks();
    LUISA_ASSERT(dst.size() == src.size(),
                 "SampledSpectrum chunk count mismatch.");
    for (std::size_t i = 0u; i < dst.size(); ++i) {
      dst[i] = src[i];
    }
  }
  return *this;
}

SampledSpectrum &SampledSpectrum::operator=(SampledSpectrum &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  return *this = static_cast<const SampledSpectrum &>(other);
}

void SampledSpectrum::assign_or_rebind(const SampledSpectrum &other) noexcept {
  if (_dim == other._dim && _data.index() == other._data.index()) {
    *this = other;
    return;
  }
  _dim = other._dim;
  _data = clone_storage(other._data);
}

SampledSpectrum SampledSpectrum::zero(std::uint32_t dim) noexcept {
  return constant(dim, 0.0f);
}

SampledSpectrum SampledSpectrum::one(std::uint32_t dim) noexcept {
  return constant(dim, 1.0f);
}

SampledSpectrum SampledSpectrum::constant(std::uint32_t dim,
                                          Expr<float> scalar) noexcept {
  if (dim == 1u) {
    return from_scalar(scalar);
  }
  if (dim == 3u) {
    return from_vec3(make_float3(scalar));
  }
  if (dim == 4u) {
    return from_vec4(make_float4(scalar));
  }
  if (dim == 8u) {
    return from_vec8(make_float4(scalar), make_float4(scalar));
  }
  LUISA_ASSERT(dim > 0u, "SampledSpectrum dimension must be positive.");
  const std::uint32_t nc = chunks_for_dim(dim);
  luisa::vector<Float4> chunks;
  chunks.reserve(nc);
  for (std::uint32_t c = 0u; c < nc; ++c) {
    const std::uint32_t rem = dim - c * 4u;
    if (rem >= 4u) {
      chunks.emplace_back(make_float4(scalar));
    } else {
      Float4 tail = make_float4(0.0f);
      for (std::uint32_t k = 0u; k < rem; ++k) {
        set_chunk_lane(tail, k, scalar);
      }
      chunks.emplace_back(std::move(tail));
    }
  }
  return from_chunks(dim, std::move(chunks));
}

SampledSpectrum SampledSpectrum::from_scalar(Expr<float> value) noexcept {
  return SampledSpectrum{1u, Float{value}};
}

SampledSpectrum SampledSpectrum::from_vec3(Expr<luisa::float3> value) noexcept {
  return SampledSpectrum{3u, Float3{value}};
}

SampledSpectrum SampledSpectrum::from_vec4(Expr<luisa::float4> value) noexcept {
  return SampledSpectrum{4u, Float4{value}};
}

SampledSpectrum SampledSpectrum::from_vec8(Expr<luisa::float4> lo,
                                           Expr<luisa::float4> hi) noexcept {
  return SampledSpectrum{8u, std::array<Float4, 2u>{Float4{lo}, Float4{hi}}};
}

SampledSpectrum SampledSpectrum::from_chunks(
    std::uint32_t dim, luisa::vector<Float4> chunks) noexcept {
  if (dim == 1u) {
    LUISA_ASSERT(chunks.size() == 1u, "Invalid chunk count for dim=1.");
    return from_scalar(chunks[0u].x);
  }
  if (dim == 3u) {
    LUISA_ASSERT(chunks.size() == 1u, "Invalid chunk count for dim=3.");
    return from_vec3(chunks[0u].xyz());
  }
  if (dim == 4u) {
    LUISA_ASSERT(chunks.size() == 1u, "Invalid chunk count for dim=4.");
    return from_vec4(chunks[0u]);
  }
  if (dim == 8u) {
    LUISA_ASSERT(chunks.size() == 2u, "Invalid chunk count for dim=8.");
    return from_vec8(chunks[0u], chunks[1u]);
  }
  LUISA_ASSERT(chunks.size() == chunks_for_dim(dim),
               "Invalid chunk count {} for dim={}.", chunks.size(), dim);
  return SampledSpectrum{dim, std::move(chunks)};
}

std::uint32_t SampledSpectrum::chunk_count() const noexcept {
  return chunks_for_dim(_dim);
}

const Float &SampledSpectrum::scalar(std::source_location loc) const noexcept {
  LUISA_ASSERT(is_scalar(), "Expected scalar SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<Float>(_data);
}
Float &SampledSpectrum::scalar(std::source_location loc) noexcept {
  LUISA_ASSERT(is_scalar(), "Expected scalar SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<Float>(_data);
}

const Float3 &SampledSpectrum::vec3(std::source_location loc) const noexcept {
  LUISA_ASSERT(is_vec3(), "Expected vec3 SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<Float3>(_data);
}
Float3 &SampledSpectrum::vec3(std::source_location loc) noexcept {
  LUISA_ASSERT(is_vec3(), "Expected vec3 SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<Float3>(_data);
}

const Float4 &SampledSpectrum::vec4(std::source_location loc) const noexcept {
  LUISA_ASSERT(is_vec4(), "Expected vec4 SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<Float4>(_data);
}
Float4 &SampledSpectrum::vec4(std::source_location loc) noexcept {
  LUISA_ASSERT(is_vec4(), "Expected vec4 SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<Float4>(_data);
}

const std::array<Float4, 2u> &SampledSpectrum::vec8(
    std::source_location loc) const noexcept {
  LUISA_ASSERT(is_vec8(), "Expected vec8 SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<std::array<Float4, 2u>>(_data);
}
std::array<Float4, 2u> &SampledSpectrum::vec8(
    std::source_location loc) noexcept {
  LUISA_ASSERT(is_vec8(), "Expected vec8 SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<std::array<Float4, 2u>>(_data);
}

const luisa::vector<Float4> &SampledSpectrum::chunks(
    std::source_location loc) const noexcept {
  LUISA_ASSERT(is_chunked(), "Expected chunked SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<luisa::vector<Float4>>(_data);
}
luisa::vector<Float4> &SampledSpectrum::chunks(
    std::source_location loc) noexcept {
  LUISA_ASSERT(is_chunked(), "Expected chunked SampledSpectrum at {}:{}.",
               loc.file_name(), loc.line());
  return std::get<luisa::vector<Float4>>(_data);
}

Float SampledSpectrum::hero() const noexcept { return lane(0u); }

Float SampledSpectrum::lane(std::uint32_t idx) const noexcept {
  LUISA_ASSERT(idx < _dim, "Lane index {} out of range for dim={}.", idx, _dim);
  if (is_scalar()) {
    return scalar();
  }
  if (is_vec3()) {
    const auto &v = vec3();
    return idx == 0u ? Float{v.x} : (idx == 1u ? Float{v.y} : Float{v.z});
  }
  if (is_vec4()) {
    return chunk_lane(vec4(), idx);
  }
  if (is_vec8()) {
    return chunk_lane(vec8()[idx >> 2u], idx & 3u);
  }
  return chunk_lane(chunks()[idx >> 2u], idx & 3u);
}

void SampledSpectrum::set_lane(std::uint32_t idx, Expr<float> value) noexcept {
  LUISA_ASSERT(idx < _dim, "Lane index {} out of range for dim={}.", idx, _dim);
  if (is_scalar()) {
    scalar() = value;
  } else if (is_vec3()) {
    auto &v = vec3();
    if (idx == 0u) {
      v.x = value;
    } else if (idx == 1u) {
      v.y = value;
    } else {
      v.z = value;
    }
  } else if (is_vec4()) {
    set_chunk_lane(vec4(), idx, value);
  } else if (is_vec8()) {
    set_chunk_lane(vec8()[idx >> 2u], idx & 3u, value);
  } else {
    set_chunk_lane(chunks()[idx >> 2u], idx & 3u, value);
  }
}

Float4 SampledSpectrum::chunk_at(std::uint32_t chunk_idx) const noexcept {
  if (is_scalar()) {
    LUISA_ASSERT(chunk_idx == 0u, "Invalid chunk_idx for scalar.");
    return make_float4(scalar(), 0.0f, 0.0f, 0.0f);
  }
  if (is_vec3()) {
    LUISA_ASSERT(chunk_idx == 0u, "Invalid chunk_idx for vec3.");
    return make_float4(vec3(), 0.0f);
  }
  if (is_vec4()) {
    LUISA_ASSERT(chunk_idx == 0u, "Invalid chunk_idx for vec4.");
    return vec4();
  }
  if (is_vec8()) {
    LUISA_ASSERT(chunk_idx < 2u, "Invalid chunk_idx for vec8.");
    return vec8()[chunk_idx];
  }
  LUISA_ASSERT(chunk_idx < chunks().size(), "Invalid chunk_idx.");
  return chunks()[chunk_idx];
}

void SampledSpectrum::terminate_secondary() noexcept {
  if (is_vec4()) {
    auto &v = vec4();
    v = make_float4(v.x, 0.0f, 0.0f, 0.0f);
  } else if (is_vec8()) {
    auto &v = vec8();
    v[0u] = make_float4(v[0u].x, 0.0f, 0.0f, 0.0f);
    v[1u] = make_float4(0.0f);
  } else if (is_chunked()) {
    auto &c = chunks();
    c[0u] = make_float4(c[0u].x, 0.0f, 0.0f, 0.0f);
    for (std::size_t i = 1u; i < c.size(); ++i) {
      c[i] = make_float4(0.0f);
    }
  }
}

SampledSpectrum &SampledSpectrum::operator+=(const SampledSpectrum &rhs) noexcept {
  LUISA_ASSERT(_dim == rhs._dim && _data.index() == rhs._data.index(),
               "SampledSpectrum += mismatch.");
  if (is_scalar()) {
    scalar() += rhs.scalar();
  } else if (is_vec3()) {
    vec3() += rhs.vec3();
  } else if (is_vec4()) {
    vec4() += rhs.vec4();
  } else if (is_vec8()) {
    vec8()[0u] += rhs.vec8()[0u];
    vec8()[1u] += rhs.vec8()[1u];
  } else {
    auto &dst = chunks();
    const auto &src = rhs.chunks();
    for (std::size_t i = 0u; i < dst.size(); ++i) {
      dst[i] += src[i];
    }
  }
  return *this;
}

SampledSpectrum &SampledSpectrum::operator-=(const SampledSpectrum &rhs) noexcept {
  LUISA_ASSERT(_dim == rhs._dim && _data.index() == rhs._data.index(),
               "SampledSpectrum -= mismatch.");
  if (is_scalar()) {
    scalar() -= rhs.scalar();
  } else if (is_vec3()) {
    vec3() -= rhs.vec3();
  } else if (is_vec4()) {
    vec4() -= rhs.vec4();
  } else if (is_vec8()) {
    vec8()[0u] -= rhs.vec8()[0u];
    vec8()[1u] -= rhs.vec8()[1u];
  } else {
    auto &dst = chunks();
    const auto &src = rhs.chunks();
    for (std::size_t i = 0u; i < dst.size(); ++i) {
      dst[i] -= src[i];
    }
  }
  return *this;
}

SampledSpectrum &SampledSpectrum::operator*=(const SampledSpectrum &rhs) noexcept {
  LUISA_ASSERT(_dim == rhs._dim && _data.index() == rhs._data.index(),
               "SampledSpectrum *= mismatch.");
  if (is_scalar()) {
    scalar() *= rhs.scalar();
  } else if (is_vec3()) {
    vec3() *= rhs.vec3();
  } else if (is_vec4()) {
    vec4() *= rhs.vec4();
  } else if (is_vec8()) {
    vec8()[0u] *= rhs.vec8()[0u];
    vec8()[1u] *= rhs.vec8()[1u];
  } else {
    auto &dst = chunks();
    const auto &src = rhs.chunks();
    for (std::size_t i = 0u; i < dst.size(); ++i) {
      dst[i] *= src[i];
    }
  }
  return *this;
}

SampledSpectrum &SampledSpectrum::operator/=(const SampledSpectrum &rhs) noexcept {
  LUISA_ASSERT(_dim == rhs._dim && _data.index() == rhs._data.index(),
               "SampledSpectrum /= mismatch.");
  if (is_scalar()) {
    scalar() /= rhs.scalar();
  } else if (is_vec3()) {
    vec3() /= rhs.vec3();
  } else if (is_vec4()) {
    vec4() /= rhs.vec4();
  } else if (is_vec8()) {
    vec8()[0u] /= rhs.vec8()[0u];
    vec8()[1u] /= rhs.vec8()[1u];
  } else {
    auto &dst = chunks();
    const auto &src = rhs.chunks();
    for (std::size_t i = 0u; i < dst.size(); ++i) {
      dst[i] /= src[i];
    }
  }
  return *this;
}

SampledSpectrum &SampledSpectrum::operator*=(Expr<float> s) noexcept {
  if (is_scalar()) {
    scalar() *= s;
  } else if (is_vec3()) {
    vec3() *= s;
  } else if (is_vec4()) {
    vec4() *= s;
  } else if (is_vec8()) {
    vec8()[0u] *= s;
    vec8()[1u] *= s;
  } else {
    for (auto &c : chunks()) {
      c *= s;
    }
  }
  return *this;
}

SampledSpectrum &SampledSpectrum::operator/=(Expr<float> s) noexcept {
  if (is_scalar()) {
    scalar() /= s;
  } else if (is_vec3()) {
    vec3() /= s;
  } else if (is_vec4()) {
    vec4() /= s;
  } else if (is_vec8()) {
    vec8()[0u] /= s;
    vec8()[1u] /= s;
  } else {
    for (auto &c : chunks()) {
      c /= s;
    }
  }
  return *this;
}

SampledSpectrum SampledSpectrum::add_impl(
    const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
  auto out = a;
  out += b;
  return out;
}

SampledSpectrum SampledSpectrum::sub_impl(
    const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
  auto out = a;
  out -= b;
  return out;
}

SampledSpectrum SampledSpectrum::mul_impl(
    const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
  auto out = a;
  out *= b;
  return out;
}

SampledSpectrum SampledSpectrum::div_impl(
    const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
  auto out = a;
  out /= b;
  return out;
}

SampledSpectrum SampledSpectrum::scale_impl(
    const SampledSpectrum &a, Expr<float> s) noexcept {
  auto out = a;
  out *= s;
  return out;
}

SampledSpectrum SampledSpectrum::div_scale_impl(
    const SampledSpectrum &a, Expr<float> s) noexcept {
  auto out = a;
  out /= s;
  return out;
}

SampledSpectrum SampledSpectrum::select_impl(
    const SampledSpectrum &false_val, const SampledSpectrum &true_val,
    Expr<bool> predicate) noexcept {
  return map_binary(false_val, true_val, [&](const auto &f, const auto &t) {
    return luisa::compute::select(f, t, predicate);
  });
}

SampledSpectrum spec_select(
    const SampledSpectrum &false_val, const SampledSpectrum &true_val,
    Expr<bool> predicate) noexcept {
  return SampledSpectrum::select_impl(false_val, true_val, predicate);
}

Float max_component(const SampledSpectrum &s,
                    Expr<bool> secondary_terminated) noexcept {
  if (s.is_scalar()) {
    return s.scalar();
  }
  if (s.is_vec3()) {
    const auto &v = s.vec3();
    return luisa::compute::max(v.x, luisa::compute::max(v.y, v.z));
  }
  if (s.is_vec4()) {
    const auto &v = s.vec4();
    return select(reduce_vec4_max(v), v.x, secondary_terminated);
  }
  if (s.is_vec8()) {
    const auto &v = s.vec8();
    const auto m =
        luisa::compute::max(reduce_vec4_max(v[0u]), reduce_vec4_max(v[1u]));
    return select(m, v[0u].x, secondary_terminated);
  }
  Float m = s.lane(0u);
  for (std::uint32_t i = 1u; i < s.dim(); ++i) {
    m = luisa::compute::max(m, s.lane(i));
  }
  return select(m, s.lane(0u), secondary_terminated);
}

Float max_abs_component(const SampledSpectrum &s,
                        Expr<bool> secondary_terminated) noexcept {
  if (s.is_scalar()) {
    return luisa::compute::abs(s.scalar());
  }
  if (s.is_vec3()) {
    const auto a = luisa::compute::abs(s.vec3());
    return luisa::compute::max(a.x, luisa::compute::max(a.y, a.z));
  }
  if (s.is_vec4()) {
    const auto a = luisa::compute::abs(s.vec4());
    return select(reduce_vec4_max(a), a.x, secondary_terminated);
  }
  if (s.is_vec8()) {
    const auto &v = s.vec8();
    const auto a0 = luisa::compute::abs(v[0u]);
    const auto a1 = luisa::compute::abs(v[1u]);
    const auto m =
        luisa::compute::max(reduce_vec4_max(a0), reduce_vec4_max(a1));
    return select(m, a0.x, secondary_terminated);
  }
  Float m = luisa::compute::abs(s.lane(0u));
  for (std::uint32_t i = 1u; i < s.dim(); ++i) {
    m = luisa::compute::max(m, luisa::compute::abs(s.lane(i)));
  }
  return select(m, luisa::compute::abs(s.lane(0u)), secondary_terminated);
}

Float min_component(const SampledSpectrum &s,
                    Expr<bool> secondary_terminated) noexcept {
  if (s.is_scalar()) {
    return s.scalar();
  }
  if (s.is_vec3()) {
    const auto &v = s.vec3();
    return luisa::compute::min(v.x, luisa::compute::min(v.y, v.z));
  }
  if (s.is_vec4()) {
    const auto &v = s.vec4();
    return select(reduce_vec4_min(v), v.x, secondary_terminated);
  }
  if (s.is_vec8()) {
    const auto &v = s.vec8();
    const auto m =
        luisa::compute::min(reduce_vec4_min(v[0u]), reduce_vec4_min(v[1u]));
    return select(m, v[0u].x, secondary_terminated);
  }
  Float m = s.lane(0u);
  for (std::uint32_t i = 1u; i < s.dim(); ++i) {
    m = luisa::compute::min(m, s.lane(i));
  }
  return select(m, s.lane(0u), secondary_terminated);
}

Float average(const SampledSpectrum &s,
              Expr<bool> secondary_terminated) noexcept {
  if (s.is_scalar()) {
    return s.scalar();
  }
  if (s.is_vec3()) {
    const auto &v = s.vec3();
    return (v.x + v.y + v.z) * (1.0f / 3.0f);
  }
  if (s.is_vec4()) {
    const auto &v = s.vec4();
    return select(reduce_vec4_sum(v) * 0.25f, v.x, secondary_terminated);
  }
  if (s.is_vec8()) {
    const auto &v = s.vec8();
    const auto avg8 =
        (reduce_vec4_sum(v[0u]) + reduce_vec4_sum(v[1u])) * 0.125f;
    return select(avg8, v[0u].x, secondary_terminated);
  }
  Float sum = s.lane(0u);
  for (std::uint32_t i = 1u; i < s.dim(); ++i) {
    sum += s.lane(i);
  }
  return select(sum / static_cast<float>(s.dim()), s.lane(0u),
                secondary_terminated);
}

Bool any_nonzero(const SampledSpectrum &s) noexcept {
  if (s.is_scalar()) {
    return s.scalar() != 0.0f;
  }
  if (s.is_vec3()) {
    return luisa::compute::any(s.vec3() != make_float3(0.0f));
  }
  if (s.is_vec4()) {
    return luisa::compute::any(s.vec4() != make_float4(0.0f));
  }
  if (s.is_vec8()) {
    const auto &v = s.vec8();
    return luisa::compute::any(v[0u] != make_float4(0.0f)) |
           luisa::compute::any(v[1u] != make_float4(0.0f));
  }
  Bool nz = false;
  for (std::uint32_t i = 0u; i < s.dim(); ++i) {
    nz = nz | (s.lane(i) != 0.0f);
  }
  return nz;
}

Bool all_zero(const SampledSpectrum &s) noexcept { return !any_nonzero(s); }

Bool all_finite(const SampledSpectrum &s) noexcept {
  auto chunk_ok = [](const Float4 &v) noexcept -> Bool {
    return !(luisa::compute::any(luisa::compute::dsl::isnan(v)) |
             luisa::compute::any(luisa::compute::dsl::isinf(v)));
  };
  if (s.is_scalar()) {
    const auto &v = s.scalar();
    return !luisa::compute::dsl::isnan(v) & !luisa::compute::dsl::isinf(v);
  }
  if (s.is_vec3()) {
    const auto &v = s.vec3();
    return !(luisa::compute::any(luisa::compute::dsl::isnan(v)) |
             luisa::compute::any(luisa::compute::dsl::isinf(v)));
  }
  if (s.is_vec4()) {
    return chunk_ok(s.vec4());
  }
  if (s.is_vec8()) {
    const auto &v = s.vec8();
    return chunk_ok(v[0u]) & chunk_ok(v[1u]);
  }
  Bool ok = true;
  for (std::uint32_t i = 0u; i < s.dim(); ++i) {
    const auto l = s.lane(i);
    ok = ok & !luisa::compute::dsl::isnan(l) & !luisa::compute::dsl::isinf(l);
  }
  return ok;
}

SampledSpectrum clamp_nonnegative(const SampledSpectrum &s) noexcept {
  return map_unary(s, [](const auto &v) {
    return luisa::compute::max(v, 0.0f);
  });
}

SampledSpectrum safe_div(const SampledSpectrum &num,
                         const SampledSpectrum &den) noexcept {
  LUISA_ASSERT(num.dim() == den.dim(), "safe_div dimension mismatch.");
  if (num.is_scalar()) {
    return SampledSpectrum::from_scalar(
        safe_div_scalar(num.scalar(), den.scalar()));
  }
  if (num.is_vec3()) {
    return SampledSpectrum::from_vec3(safe_div_vec3(num.vec3(), den.vec3()));
  }
  if (num.is_vec4()) {
    return SampledSpectrum::from_vec4(safe_div_vec4(num.vec4(), den.vec4()));
  }
  if (num.is_vec8()) {
    const auto &na = num.vec8();
    const auto &da = den.vec8();
    return SampledSpectrum::from_vec8(safe_div_vec4(na[0u], da[0u]),
                                      safe_div_vec4(na[1u], da[1u]));
  }
  const auto &ca = num.chunks();
  const auto &cb = den.chunks();
  luisa::vector<Float4> out;
  out.reserve(ca.size());
  for (std::size_t i = 0u; i < ca.size(); ++i) {
    out.emplace_back(safe_div_vec4(ca[i], cb[i]));
  }
  return SampledSpectrum::from_chunks(num.dim(), std::move(out));
}

SampledSpectrum SampledSpectrum::exp_impl(const SampledSpectrum &s) noexcept {
  return map_unary(s, [](const auto &v) { return luisa::compute::exp(v); });
}

SampledSpectrum SampledSpectrum::sqrt_impl(const SampledSpectrum &s) noexcept {
  return map_unary(s, [](const auto &v) { return luisa::compute::sqrt(v); });
}

SampledSpectrum spec_max(const SampledSpectrum &a,
                         const SampledSpectrum &b) noexcept {
  return map_binary(a, b, [](const auto &x, const auto &y) {
    return luisa::compute::max(x, y);
  });
}

SampledSpectrum spec_max(const SampledSpectrum &a, Expr<float> scalar) noexcept {
  return map_unary(a, [&](const auto &x) {
    return luisa::compute::max(x, scalar);
  });
}

SampledSpectrum spec_clamp(const SampledSpectrum &a, Expr<float> lo,
                           Expr<float> hi) noexcept {
  return map_unary(a, [&](const auto &x) {
    return luisa::compute::clamp(x, lo, hi);
  });
}

SampledSpectrum spec_lerp(const SampledSpectrum &a, const SampledSpectrum &b,
                          const SampledSpectrum &t) noexcept {
  return a + (b - a) * t;
}

SampledSpectrum spec_pow(const SampledSpectrum &a, Expr<float> exponent) noexcept {
  return map_unary(a, [&](const auto &x) {
    return luisa::compute::pow(x, exponent);
  });
}

SampledSpectrum spec_square(const SampledSpectrum &a) noexcept { return a * a; }

Bool spec_any_greater(const SampledSpectrum &a, Expr<float> threshold) noexcept {
  if (a.is_scalar()) {
    return a.scalar() > threshold;
  }
  if (a.is_vec3()) {
    return luisa::compute::any(a.vec3() > threshold);
  }
  if (a.is_vec4()) {
    return luisa::compute::any(a.vec4() > threshold);
  }
  if (a.is_vec8()) {
    const auto &v = a.vec8();
    return luisa::compute::any(v[0u] > threshold) |
           luisa::compute::any(v[1u] > threshold);
  }
  Bool ok = false;
  for (std::uint32_t i = 0u; i < a.dim(); ++i) {
    ok = ok | (a.lane(i) > threshold);
  }
  return ok;
}

Float3 spec_component_ratio(const SampledSpectrum &num,
                            const SampledSpectrum &den,
                            Expr<bool> secondary_terminated) noexcept {
  const Float n = average(num, secondary_terminated);
  const Float d = average(den, secondary_terminated);
  return make_float3(luisa::compute::select(0.0f, n / d, d != 0.0f));
}

} // namespace psycles::luisa_backend
