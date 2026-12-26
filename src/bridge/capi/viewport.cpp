#include <psycles/platform/host_profiler.h>
#include "internal.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace psycles::adapter::capi::detail {
namespace {

struct CoreViewportTaskImpl {
    std::shared_ptr<CoreSessionImpl> session;

    std::mutex state_mutex;
    uint32_t state{PSYCLES_CORE_VIEWPORT_STATE_IDLE};
    uint32_t rendered_samples{0u};
    uint32_t target_samples{1u};
    uint32_t width{0u};
    uint32_t height{0u};
    std::string error_message;

    PsyclesCoreCameraDesc pending_camera{};
    bool has_pending_camera{false};
    PsyclesCoreRenderParams pending_params{};
    bool has_pending_params{false};
    uint32_t pending_target_samples{1u};
    uint32_t pending_start_samples{1u};
    bool flip_y{true};

    std::atomic<uint64_t> camera_epoch{0u};
    std::atomic_bool stop_requested{false};
    std::atomic_bool finished{false};

    std::mutex frame_mutex;
    std::vector<float> frame_rgba;
    uint32_t frame_width{0u};
    uint32_t frame_height{0u};
    uint64_t frame_generation{0u};

    void finish(uint32_t final_state, std::string err = {}) noexcept {
        {
            std::scoped_lock lock{state_mutex};
            state = final_state;
            if (!err.empty()) {
                error_message = std::move(err);
            }
        }
        finished.store(true, std::memory_order_release);
    }
};

void viewport_worker_entry(std::shared_ptr<CoreViewportTaskImpl> task) noexcept {
    try {
        const auto session = task->session;
        if (!session || !session->session) {
            task->finish(PSYCLES_CORE_VIEWPORT_STATE_FAILED, "null session");
            return;
        }
        std::unique_lock<std::mutex> session_lock{session->op_mutex};

        uint32_t rendered = 0u;
        uint32_t target = 1u;
        uint32_t step = 1u;
        bool flip_y = true;
        {
            std::scoped_lock lock{task->state_mutex};
            target = std::max(task->pending_target_samples, 1u);
            step = std::clamp(task->pending_start_samples, 1u, target);
            flip_y = task->flip_y;
            task->target_samples = target;
            task->rendered_samples = 0u;
            task->state = PSYCLES_CORE_VIEWPORT_STATE_RENDERING;
        }
        uint64_t applied_epoch = 1u;

        for (;;) {
            if (task->stop_requested.load(std::memory_order_acquire)) {
                task->finish(PSYCLES_CORE_VIEWPORT_STATE_CANCELLED);
                return;
            }
            uint64_t desired_epoch = applied_epoch;
            PsyclesCoreCameraDesc cam_desc{};
            bool has_cam = false;
            PsyclesCoreRenderParams params_desc{};
            bool has_params = false;
            uint32_t new_target = 1u;
            uint32_t new_start = 1u;
            {
                std::scoped_lock lock{task->state_mutex};
                desired_epoch =
                    task->camera_epoch.load(std::memory_order_acquire);
                if (desired_epoch != applied_epoch) {
                    cam_desc = task->pending_camera;
                    has_cam = task->has_pending_camera;
                    params_desc = task->pending_params;
                    has_params = task->has_pending_params;
                    new_target = std::max(task->pending_target_samples, 1u);
                    new_start = std::max(task->pending_start_samples, 1u);
                }
            }
            if (desired_epoch != applied_epoch) {
                session->cancelled.store(false, std::memory_order_release);
                const auto settings = has_params
                                          ? make_render_settings(&params_desc)
                                          : session->settings;
                session->settings = settings;
                const auto cam = has_cam ? convert_camera(cam_desc)
                                         : session->scene->default_camera;
                if (!session->session->update_camera(cam, settings)) {
                    task->finish(PSYCLES_CORE_VIEWPORT_STATE_FAILED,
                                 "update_camera returned false");
                    return;
                }
                const auto w = settings.window.width > 0u
                                   ? settings.window.width
                                   : settings.full_extent.width;
                const auto h = settings.window.height > 0u
                                   ? settings.window.height
                                   : settings.full_extent.height;
                {
                    std::scoped_lock lock{task->state_mutex};
                    target = new_target;
                    step = std::clamp(new_start, 1u, target);
                    task->target_samples = target;
                    task->rendered_samples = 0u;
                    task->width = w;
                    task->height = h;
                    task->state = PSYCLES_CORE_VIEWPORT_STATE_RENDERING;
                }
                rendered = 0u;
                applied_epoch = desired_epoch;
                continue;
            }

            if (rendered >= target) {
                task->finish(PSYCLES_CORE_VIEWPORT_STATE_DONE);
                return;
            }

            const auto count = std::min(step, target - rendered);
            session->cancelled.store(false, std::memory_order_release);
            session->sink.set_flip_y(flip_y);
            [[maybe_unused]] auto render_zone = psycles::platform::host_profiler::zone("psycles.viewport.render");
            const bool ok = session->session->render_samples(
                psycles::scene::SampleRange{.first = rendered,
                                               .count = count,
                                               .offset = 0u,
                                               .total = target},
                session->sink);

            if (task->stop_requested.load(std::memory_order_acquire)) {
                task->finish(PSYCLES_CORE_VIEWPORT_STATE_CANCELLED);
                return;
            }
            if (task->camera_epoch.load(std::memory_order_acquire) !=
                applied_epoch) {
                continue;
            }
            if (!ok) {
                if (session->cancelled.load(std::memory_order_acquire) ||
                    session->sink.cancelled()) {
                    task->finish(PSYCLES_CORE_VIEWPORT_STATE_CANCELLED);
                } else {
                    task->finish(PSYCLES_CORE_VIEWPORT_STATE_FAILED,
                                 "viewport render_samples failed");
                }
                return;
            }

            if (!session->sink.rgba().empty()) {
                std::scoped_lock flock{task->frame_mutex};
                task->frame_rgba = session->sink.rgba();
                task->frame_width = session->sink.width();
                task->frame_height = session->sink.height();
                ++task->frame_generation;
            }

            rendered += count;
            psycles::platform::host_profiler::frame_mark("psycles.viewport.frame");
            {
                std::scoped_lock lock{task->state_mutex};
                task->rendered_samples = rendered;
            }
            step = std::min<uint32_t>(std::max<uint32_t>(step * 2u, 1u), 16u);
        }
    } catch (const std::exception &e) {
        task->finish(PSYCLES_CORE_VIEWPORT_STATE_FAILED, e.what());
    } catch (...) {
        task->finish(PSYCLES_CORE_VIEWPORT_STATE_FAILED,
                     "unknown exception in viewport worker");
    }
}

}// namespace
}// namespace psycles::adapter::capi::detail

struct PsyclesCoreViewportTask {
    std::shared_ptr<psycles::adapter::capi::detail::CoreViewportTaskImpl> impl;
    std::thread worker;
};

using namespace psycles::adapter::capi::detail;

extern "C" {

PsyclesCoreViewportTask *psycles_core_viewport_start(
    PsyclesCoreSession *session,
    uint32_t target_samples,
    uint32_t start_samples,
    uint8_t flip_y,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (session == nullptr || !session->impl || !session->impl->session) {
            write_cstr(err_buf, err_cap, "session is null");
            return nullptr;
        }
        auto task = std::make_shared<CoreViewportTaskImpl>();
        task->session = session->impl;
        task->pending_target_samples = std::max(target_samples, 1u);
        task->pending_start_samples = std::max(start_samples, 1u);
        task->flip_y = (flip_y != 0u);
        const auto &settings = session->impl->settings;
        task->width = settings.window.width > 0u ? settings.window.width
                                                 : settings.full_extent.width;
        task->height = settings.window.height > 0u
                           ? settings.window.height
                           : settings.full_extent.height;
        task->state = PSYCLES_CORE_VIEWPORT_STATE_RENDERING;
        task->camera_epoch.store(1u, std::memory_order_release);

        auto wrapper = std::make_unique<PsyclesCoreViewportTask>();
        wrapper->impl = task;
        wrapper->worker = std::thread([task]() noexcept {
            viewport_worker_entry(task);
        });
        return wrapper.release();
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return nullptr;
    }
}

int psycles_core_viewport_request_camera(
    PsyclesCoreViewportTask *task,
    const PsyclesCoreCameraDesc *camera,
    const PsyclesCoreRenderParams *params,
    uint32_t target_samples,
    uint32_t start_samples) {
    if (task == nullptr || !task->impl || camera == nullptr) {
        return -1;
    }
    const auto &impl = task->impl;
    {
        std::scoped_lock lock{impl->state_mutex};
        if (impl->finished.load(std::memory_order_acquire) ||
            impl->stop_requested.load(std::memory_order_acquire)) {
            return 0;
        }
        impl->pending_camera = *camera;
        impl->has_pending_camera = true;
        if (params != nullptr) {
            impl->pending_params = *params;
            impl->has_pending_params = true;
        }
        impl->pending_target_samples = std::max(target_samples, 1u);
        impl->pending_start_samples = std::max(start_samples, 1u);
        impl->camera_epoch.fetch_add(1u, std::memory_order_acq_rel);
        if (impl->session && impl->session->session) {
            impl->session->cancelled.store(true, std::memory_order_release);
            impl->session->session->cancel();
        }
    }
    return 1;
}

int psycles_core_viewport_poll(
    const PsyclesCoreViewportTask *task,
    PsyclesCoreViewportStatus *out_status,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    if (task == nullptr || !task->impl || out_status == nullptr) {
        return 0;
    }
    auto *impl = task->impl.get();
    {
        std::scoped_lock lock{impl->state_mutex};
        out_status->state = impl->state;
        out_status->rendered_samples = impl->rendered_samples;
        out_status->target_samples = impl->target_samples;
        out_status->width = impl->width;
        out_status->height = impl->height;
        out_status->is_finished =
            impl->finished.load(std::memory_order_acquire) ? 1u : 0u;
        write_cstr(err_buf, err_cap, impl->error_message);
    }
    {
        std::scoped_lock flock{impl->frame_mutex};
        out_status->frame_generation = impl->frame_generation;
    }
    return 1;
}

int psycles_core_viewport_copy_frame(
    const PsyclesCoreViewportTask *task,
    float *out_rgba,
    size_t out_float_cap,
    uint32_t *out_width,
    uint32_t *out_height,
    uint64_t *out_generation) {
    if (task == nullptr || !task->impl) {
        return 0;
    }
    auto *impl = task->impl.get();
    std::scoped_lock flock{impl->frame_mutex};
    if (impl->frame_rgba.empty() || impl->frame_width == 0u ||
        impl->frame_height == 0u) {
        return 0;
    }
    if (out_width != nullptr) *out_width = impl->frame_width;
    if (out_height != nullptr) *out_height = impl->frame_height;
    if (out_generation != nullptr) *out_generation = impl->frame_generation;
    if (out_rgba == nullptr || out_float_cap < impl->frame_rgba.size()) {
        return -1;
    }
    std::memcpy(
        out_rgba,
        impl->frame_rgba.data(),
        impl->frame_rgba.size() * sizeof(float));
    return 1;
}

void psycles_core_viewport_cancel(PsyclesCoreViewportTask *task) {
    if (task == nullptr || !task->impl) return;
    task->impl->stop_requested.store(true, std::memory_order_release);
    if (task->impl->session && task->impl->session->session) {
        task->impl->session->cancelled.store(true, std::memory_order_release);
        task->impl->session->session->cancel();
    }
}

void psycles_core_viewport_wait(PsyclesCoreViewportTask *task) {
    if (task != nullptr && task->worker.joinable()) {
        task->worker.join();
    }
}

void psycles_core_viewport_destroy(PsyclesCoreViewportTask *task) {
    if (task == nullptr) return;
    psycles_core_viewport_cancel(task);
    if (task->worker.joinable()) {
        if (task->impl &&
            task->impl->finished.load(std::memory_order_acquire)) {
            task->worker.join();
        } else {
            task->worker.detach();
        }
    }
    delete task;
}

} // extern "C"
