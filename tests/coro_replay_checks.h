#pragma once

namespace luisa::compute {
class Device;
}

namespace psycles::test_support::custom_replay {

void test_coro_spawn_writeback(luisa::compute::Device &device);
void test_coro_async_tickets(luisa::compute::Device &device);
void test_coro_async_slots(luisa::compute::Device &device);
void test_coro_async_domain(luisa::compute::Device &device);
void test_restir_shadow_vt(luisa::compute::Device &device);
void test_runner_memory_quote(luisa::compute::Device &device);

} // namespace psycles::test_support::custom_replay
