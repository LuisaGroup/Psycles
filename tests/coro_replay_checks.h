#pragma once

#include <string_view>

namespace luisa::compute {
class Device;
}

namespace psycles::test_support::custom_replay {

void test_coro_spawn_writeback(luisa::compute::Device &device);
void test_coro_async_tickets(luisa::compute::Device &device);
void test_coro_async_slots(luisa::compute::Device &device);
void test_coro_async_domain(luisa::compute::Device &device);
void test_restir_shadow_vt(luisa::compute::Device &device);
void test_restir_reuse_vt(luisa::compute::Device &device);
void test_small_budget_multi_integrator_replay(
    luisa::compute::Device &device, bool is_cpu, std::string_view vt_only = {});
void test_coro_nrc_training(luisa::compute::Device &device);
void test_runner_memory_quote(luisa::compute::Device &device);

} // namespace psycles::test_support::custom_replay
