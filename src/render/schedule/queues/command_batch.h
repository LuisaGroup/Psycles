#pragma once

#include <utility>

namespace psycles::render::detail::scheduler {

// Commands capture the currently bound buffers. Flush before direct stream
// operations, host readbacks and phase boundaries. Profiling can submit each
// command immediately without changing the recorded order.
template<typename Stream, typename List>
class CommandBatch {
  Stream &_stream;
  List _commands;
  bool _batched;

public:
  CommandBatch(Stream &stream, List &&commands, bool batched = true) noexcept
      : _stream{stream}, _commands{std::move(commands)}, _batched{batched} {}

  [[nodiscard]] Stream &stream() noexcept { return _stream; }

  template<typename Command>
  void push(Command &&command) {
    if (_batched) {
      _commands << std::forward<Command>(command);
    } else {
      _stream << std::forward<Command>(command);
    }
  }

  void flush() {
    if (!_commands.empty()) { _stream << _commands.commit(); }
  }

  // In particular a counter clear and its producer belong to one submission.
  template<typename... Commands>
  void submit(Commands &&...commands) {
    if (_batched) { _commands.reserve(sizeof...(Commands), 0u); }
    (push(std::forward<Commands>(commands)), ...);
    flush();
  }
};

} // namespace psycles::render::detail::scheduler
