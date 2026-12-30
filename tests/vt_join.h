#pragma once

#include "../src/render/schedule/coro/scheduler_factory.h"
#include "../src/render/schedule/memory/vt/cache.h"

#include <luisa/dsl/sugar.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace psycles::render::detail::test {

// Independent VT reads share the scheduler's resident-page extension. Count
// attempted suspensions separately from committed values and observe the latter
// both at the parent continuation and at dispatch completion.
class JoinedTextureReads {
private:
  std::uint32_t _count;
  luisa::compute::Buffer<luisa::uint> _events;
  std::vector<luisa::uint> _host;

public:
  JoinedTextureReads(luisa::compute::Device &device, std::uint32_t count)
      : _count{count}, _events{device.create_buffer<luisa::uint>(2u * count + 1u)},
        _host(2u * count + 1u) {}

  template<typename Primary>
  void record(const VirtualTextureCache &cache,
              const luisa::compute::BindlessArray &heap,
              luisa::compute::Expr<luisa::uint> tid,
              luisa::compute::Expr<bool> enabled,
              luisa::compute::Expr<luisa::uint> binding,
              luisa::compute::Expr<luisa::float2> uv,
              const luisa::compute::BufferFloat4 &output,
              Primary &&primary) const {
    using namespace luisa::compute;
    using namespace luisa::compute::coro;
    $await {
      $async("primary") { primary(); };
      $async("secondary") {
        $if(enabled) {
          $loop {
            UInt page = vt_invalid_page;
            const auto color = cache.sample_2d_dynamic(Int(binding), uv, heap, &page);
            $if(page == vt_invalid_page) {
              output.write(tid, color);
              _events->atomic(tid).fetch_add(1u);
              $break;
            };
            _events->atomic(2u * _count).fetch_add(1u);
            $loop {
              $suspend("vt_wait_child",
                       coro_stage(luisa::string{vt_extension_schema})
                           .read(luisa::string{vt_extension_binding}, page)
                           .blocking_async()
                           .async_domain(luisa::string{vt_extension_schema}));
              $if(cache.is_resident(page)) { $break; };
            };
          };
        };
      };
    };
    _events->write(_count + tid, _events->read(tid));
  }

  void clear(luisa::compute::Stream &stream) {
    std::fill(_host.begin(), _host.end(), 0u);
    stream << _events.copy_from(luisa::span{_host});
  }

  template<typename Predicate>
  [[nodiscard]] std::uint32_t verify(luisa::compute::Stream &stream, Predicate expected) {
    stream << _events.copy_to(luisa::span{_host}) << luisa::compute::synchronize();
    for (auto i = 0u; i < _count; ++i) {
      const auto commits = expected(i) ? 1u : 0u;
      if (_host[i] != commits || _host[_count + i] != commits) {
        throw std::runtime_error{
            "VT secondary lane " + std::to_string(i) + " expected " +
            std::to_string(commits) + ", parent observed " +
            std::to_string(_host[_count + i]) + ", final count " +
            std::to_string(_host[i])};
      }
    }
    return _host.back();
  }
};

}// namespace psycles::render::detail::test
