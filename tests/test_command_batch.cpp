// SPDX-License-Identifier: Apache-2.0
#include "../src/render/schedule/queues/command_batch.h"

#include <utility>
#include <vector>

namespace {

using Commands = std::vector<unsigned>;
struct List {
  Commands pending;
  void operator<<(unsigned command) { pending.push_back(command); }
  bool empty() const { return pending.empty(); }
  Commands commit() { return std::exchange(pending, {}); }
};

struct Stream {
  std::vector<Commands> submissions;
  void operator<<(Commands group) { submissions.push_back(std::move(group)); }
  void operator<<(unsigned command) { submissions.push_back({command}); }
};

// A Coro dispatch must observe all preceding commands. Profiling submits
// individual commands but preserves the same order and empty flushes.
bool check(bool batched, unsigned rounds) {
  using psycles::render::detail::scheduler::CommandBatch;
  Stream stream;
  CommandBatch batch{stream, List{}, batched};
  batch.flush();
  if (!stream.submissions.empty()) { return false; }
  std::vector<Commands> expected;
  for (unsigned i = 0; i < rounds; ++i) {
    const auto base = 3u * i;
    batch.push(base);
    batch.push(base + 1u);
    if (batched && stream.submissions != expected) { return false; }
    batch.flush();
    batch.flush();
    if (batched) {
      expected.push_back({base, base + 1u});
    } else {
      expected.push_back({base});
      expected.push_back({base + 1u});
    }
    if (stream.submissions != expected) { return false; }
    batch.stream() << (base + 2u);
    expected.push_back({base + 2u});
  }
  batch.flush();
  return stream.submissions == expected;
}

} // namespace

int main() {
  for (unsigned n = 0; n <= 12u; ++n) {
    if (!check(true, n) || !check(false, n)) { return 1; }
  }
  return 0;
}
