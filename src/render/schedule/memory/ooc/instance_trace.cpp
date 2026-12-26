#include "instance_partition_impl.h"

namespace psycles::render::detail {

namespace {
class OocPartWavefrontExtensionHandler final
    : public luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {

private:
  std::shared_ptr<OocInstancePartitionCache> _cache;
  const OocInstancePartitionCache::CollectShader *_collect_shader{nullptr};
  const OocInstancePartitionCache::FilterReadyShader *_filter_shader{nullptr};

public:
  OocPartWavefrontExtensionHandler(
      std::shared_ptr<OocInstancePartitionCache> cache,
      const OocInstancePartitionCache::CollectShader *collect_shader,
      const OocInstancePartitionCache::FilterReadyShader *filter_shader) noexcept
      : _cache{std::move(cache)},
        _collect_shader{collect_shader},
        _filter_shader{filter_shader} {}

  [[nodiscard]] luisa::string_view name() const noexcept override {
    return ooc_part_extension_schema;
  }

  [[nodiscard]] luisa::compute::coro::WavefrontCoroExtensionExecution
  execution() const noexcept override {
    return luisa::compute::coro::WavefrontCoroExtensionExecution::stage;
  }

  [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
    return true;
  }

  [[nodiscard]] bool supports_filtered_advance() const noexcept override {
    return _filter_shader != nullptr;
  }

  void encode_advance_filter(
      const luisa::compute::coro::WavefrontCoroAdvanceFilterContext &ctx)
      noexcept override {
    if (_cache && _filter_shader != nullptr && ctx.frame_count > 0u) {
      _cache->encode_wavefront_filter_ready(ctx, *_filter_shader);
    }
  }

  void dispatch(
      const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx)
      noexcept override {
    if (!_cache || _collect_shader == nullptr || ctx.frame_count == 0u) {
      return;
    }
    _cache->dispatch_wavefront_collect(ctx, *_collect_shader);
    _cache->service_demands(ctx.stream);
  }
};

} // namespace

void OocInstancePartitionCache::Impl::emit_trace_closest_step_impl(
    const std::shared_ptr<const TriangleSelfMap> &triangle_self_map,
    const SceneData *caustics_receiver_scene,
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<luisa::uint> visibility_mask,
    luisa::compute::Expr<luisa::uint> source_object,
    luisa::compute::Expr<luisa::uint> source_primitive,
    luisa::compute::UInt4 &tested_lo,
    luisa::compute::UInt4 &tested_hi,
    luisa::compute::Float &best_t,
    luisa::compute::Bool &hit_is_part,
    luisa::compute::UInt &part_tpl_obj,
    luisa::compute::UInt &part_prim,
    luisa::compute::UInt &part_gid,
    luisa::compute::Float2 &part_bary,
    luisa::compute::Float4 &o2w_r0,
    luisa::compute::Float4 &o2w_r1,
    luisa::compute::Float4 &o2w_r2,
    const std::function<void(luisa::compute::Expr<luisa::uint>)>
        &part_wait_resident,
    luisa::compute::UInt *miss_cell,
    luisa::compute::UInt *out_placement_id) const noexcept {
  const auto *_impl = this;
  using namespace luisa::compute;
  const auto ray_orig = ray->origin();
  const auto ray_dir = ray->direction();
  const auto ray_tmin = ray->t_min();
  const auto is_part_src =
      (source_object != surface_ray::invalid_primitive) &
      ((source_object & ooc_part_source_object_bit) != 0u);
  const auto src_gid = source_object & ooc_part_source_object_mask;

  // This is the effective ray endpoint, or the existing primary TLAS hit.
  // An equal-t partition triangle never displaces that original result.
  const Float original_limit = best_t;
  // A mapped TLAS is immutable across this entire trace. Carry just the
  // winning bank and native instance index through traversal. Materializing
  // all 12 affine components for each intermediate winner creates many
  // long-lived values across every hardware query and every switch arm.
  UInt mapped_winner = ooc_part_invalid_id;
  const auto trace_bank = [&](const UInt &bank, Expr<luisa::uint> base,
                              Expr<luisa::uint> span, Expr<float> search_limit) noexcept {
    const auto sub_ray = make_ray(ray_orig, ray_dir, ray_tmin, search_limit);
    $switch(bank) {
      for (std::uint32_t k = 0u; k < _impl->physical_banks; ++k) {
        $case(k) {
          const auto &accel = _impl->slots[k].accel;
          const auto visit_candidate = [&](SurfaceCandidate &cand, const auto &visit) {
            const auto ch = cand.hit();
            const auto test_source = [&] {
              Bool visible = true;
              if (caustics_receiver_scene != nullptr &&
                  caustics_receiver_scene->shader_runtime &&
                  caustics_receiver_scene->shader_runtime->objects) {
                const auto tpl = _impl->mapped_banks
                    ? _impl->slots[k].host_hits->read(ch->inst * 4u).z
                    : _impl->slots[k].accel->instance_user_id(ch->inst);
                const auto cobj =
                    caustics_receiver_scene->instance_buffer->read(tpl).source_object_index;
                const auto flags =
                    caustics_receiver_scene->shader_runtime->objects->object_flag_buffer->read(cobj);
                visible &= (flags & static_cast<unsigned>(
                    compiler::svm::SD_OBJECT_CAUSTICS_RECEIVER)) != 0u;
              }
              $if(visible & is_part_src) {
                const auto meta = _impl->identity(k, ch->inst);
                visible = !matches_triangle_endpoint(triangle_self_map.get(),
                    meta.x == src_gid, source_primitive, meta.y + ch->prim);
              };
              $if(visible) { visit(ch); };
            };
            if (_impl->paged() && !_impl->use_bank_mask) {
              $if((ch->inst - base) < span) { test_source(); };
            } else { test_source(); }
          };
          const auto publish = [&](const Float &distance, const UInt &inst, const UInt &prim,
                                   const UInt &gid, const Float2 &bary) noexcept {
            $if((distance < best_t) | (hit_is_part & (distance == best_t) &
                partition_storage::partition_triangle_precedes(gid, prim, part_gid, part_prim))) {
              best_t = distance;
              hit_is_part = true;
              part_prim = prim;
              part_gid = gid;
              part_bary = bary;
              if (_impl->mapped_banks) {
                mapped_winner = (k << 24u) | inst;
              } else {
                part_tpl_obj = accel->instance_user_id(inst);
                const auto m = accel->instance_transform(inst);
                o2w_r0 = make_float4(m[0].x, m[1].x, m[2].x, m[3].x);
                o2w_r1 = make_float4(m[0].y, m[1].y, m[2].y, m[3].y);
                o2w_r2 = make_float4(m[0].z, m[1].z, m[2].z, m[3].z);
              }
            };
          };
          if (_impl->use_single_pass) {
            // A hardware commit at the current minimum may suppress another
            // triangle at exactly that t. Reduce winners in software. Only
            // commit a strictly farther candidate: its pruning bound remains
            // above this minimum and every subsequent (non-increasing) one.
            Float distance = best_t;
            UInt inst = ooc_part_invalid_id;
            UInt prim = 0u;
            Float2 bary = make_float2(0.0f);
            static_cast<void>(accel->traverse(sub_ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate([&](SurfaceCandidate &cand) noexcept {
                  visit_candidate(cand, [&](const auto &ch) {
                    const auto t = ch->committed_ray_t;
                    $if(t > distance) {
                      cand.commit();
                    } $elif(t <= distance) {
                      Bool take = (t < distance) | (inst == ooc_part_invalid_id);
                      $if(!take) {
                        // Mapped GIDs are needed only for exact ties and
                        // the final winner, in addition to self exclusion.
                        const auto id = _impl->identity(k, ch->inst).x;
                        const auto other = _impl->identity(k, inst).x;
                        take = partition_storage::partition_triangle_precedes(id, ch->prim, other, prim);
                      };
                      $if(take) {
                        distance = t;
                        inst = ch->inst;
                        prim = ch->prim;
                        bary = ch->bary;
                      };
                    };
                  });
                }).trace());
            $if(inst != ooc_part_invalid_id) {
              const UInt gid = _impl->identity(k, inst).x;
              publish(distance, inst, prim, gid, bary);
            };
          } else {
            const auto nearest = accel->traverse(sub_ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate([&](SurfaceCandidate &cand) noexcept {
                  visit_candidate(cand, [&](const auto &) { cand.commit(); });
                }).trace();
            $if(!nearest->miss() & ((nearest->committed_ray_t < best_t) |
                                    (hit_is_part & (nearest->committed_ray_t == best_t)))) {
              Float distance = nearest->committed_ray_t;
              UInt inst = nearest->inst;
              UInt prim = nearest->prim;
              UInt gid = _impl->identity(k, inst).x;
              Float2 bary = nearest->bary;
              // A committed triangle can hide its equal-distance neighbors in
              // the same TLAS. Revisit this nearest endpoint without committing,
              // keeping the original t_min and the exact native triangle t.
              const auto tie_ray = make_ray(ray_orig, ray_dir, ray_tmin,
                                             partition_storage::partition_tie_upper_bound(distance, search_limit));
              static_cast<void>(accel->traverse(tie_ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate([&](SurfaceCandidate &cand) noexcept {
                    visit_candidate(cand, [&](const auto &ch) {
                      const auto t = ch->committed_ray_t;
                      $if(t <= distance) {
                        const auto id = _impl->identity(k, ch->inst).x;
                        $if((t < distance) | ((t == distance) &
                            partition_storage::partition_triangle_precedes(id, ch->prim, gid, prim))) {
                          distance = t;
                          inst = ch->inst;
                          prim = ch->prim;
                          gid = id;
                          bary = ch->bary;
                        };
                      };
                    });
                  }).trace());
              publish(distance, inst, prim, gid, bary);
            };
          }
        };
      }
      $default {};
    };
  };
  const auto resolve_winner = [&] {
    if (!_impl->mapped_banks) {
      if (out_placement_id != nullptr) {
        $if(hit_is_part) { *out_placement_id = part_gid; };
      }
      return;
    }
    // Each bank has <= 2^22 records. The high byte is the bank ID;
    // neither a miss nor a preexisting nonpartition hit changes the outputs.
    const UInt row = (mapped_winner & 0x00ffffffu) * 4u;
    $switch(mapped_winner >> 24u) {
      for (std::uint32_t k = 0u; k < _impl->physical_banks; ++k) {
        $case(k) {
          const auto &hits = _impl->slots[k].host_hits;
          part_tpl_obj = hits->read(row).z;
          o2w_r0 = hits->read(row + 1u).as<luisa::float4>();
          o2w_r1 = hits->read(row + 2u).as<luisa::float4>();
          o2w_r2 = hits->read(row + 3u).as<luisa::float4>();
        };
      }
      $default {};
    };
    if (out_placement_id != nullptr) {
      $if(hit_is_part) { *out_placement_id = mapped_winner; };
    }
  };
  if (_impl->use_bank_mask) {
    const auto proxy_ray = make_ray(ray_orig, ray_dir, ray_tmin, original_limit);
    _impl->visit_mapped_banks(proxy_ray, 0u, [&](const UInt &bank) {
      const auto limit = ite(hit_is_part, partition_storage::partition_tie_upper_bound(best_t, original_limit), best_t);
      trace_bank(bank, 0u, 0u, limit);
    });
    resolve_winner();
    _impl->record_ray_event(1u);
    return;
  }
  Bool part_loop = true;
  $while(part_loop) {
    UInt best_res_cell = ooc_part_invalid_id;
    Float best_res_t = best_t;
    UInt best_miss_cell = ooc_part_invalid_id;
    Float best_miss_t = best_t;

    const auto search_limit = ite(hit_is_part, partition_storage::partition_tie_upper_bound(best_t, original_limit), best_t);
    const auto proxy_ray = make_ray(ray_orig, ray_dir, ray_tmin, search_limit);
    static_cast<void>(
        _impl->proxy_accel
            ->traverse(proxy_ray, {.visibility_mask = 0xffu})
            .on_procedural_candidate(
                [&](ProceduralCandidate &cand) noexcept {
                  const auto cell = cand.hit()->prim;
                  $if(cell < _impl->cell_count) {
                    const auto aabb = _impl->cell_aabbs_gpu->read(cell);
                    Float t0 = ray_tmin;
                    Float t1 = search_limit;
                    Bool inside_parallel = true;
                    const auto clip_axis = [&](Expr<float> ox, Expr<float> dx,
                                               Expr<float> bmin,
                                               Expr<float> bmax) noexcept {
                      const Bool parallel = _impl->paged() ? dx == 0.0f : abs(dx) < 1.0e-12f;
                      $if(parallel) {
                        inside_parallel &= (ox >= bmin) & (ox <= bmax);
                      } $else {
                        const auto inv_d = 1.0f / dx;
                        const Float a = _impl->paged() ? (bmin - ox) / dx : (bmin - ox) * inv_d;
                        const Float b = _impl->paged() ? (bmax - ox) / dx : (bmax - ox) * inv_d;
                        t0 = max(t0, min(a, b));
                        t1 = min(t1, max(a, b));
                      };
                    };
                    clip_axis(ray_orig.x, ray_dir.x, aabb.packed_min[0],
                              aabb.packed_max[0]);
                    clip_axis(ray_orig.y, ray_dir.y, aabb.packed_min[1],
                              aabb.packed_max[1]);
                    clip_axis(ray_orig.z, ray_dir.z, aabb.packed_min[2],
                              aabb.packed_max[2]);
                    $if(inside_parallel & (t0 <= t1) & ((t0 < best_t) | (hit_is_part & (t0 == best_t))) &
                        _impl->page_unvisited(tested_lo, tested_hi, cell, t0)) {
                      const auto slot = _impl->cell_to_slot_gpu->read(cell);
                      $if(slot != ooc_part_invalid_id) {
                        $if((best_res_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_res_t, best_res_cell)) {
                          best_res_t = t0;
                          best_res_cell = cell;
                        };
                      } $else {
                        $if((best_miss_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_miss_t, best_miss_cell)) {
                          best_miss_t = t0;
                          best_miss_cell = cell;
                        };
                      };
                    };
                  };
                })
            .trace());

    Bool use_resident = best_res_cell != ooc_part_invalid_id;
    if (_impl->paged()) {
      use_resident &= (best_miss_cell == ooc_part_invalid_id) |
          _impl->earlier_page(best_res_t, best_res_cell, best_miss_t, best_miss_cell);
    }
    $if(use_resident) {
      if (_impl->paged()) {
        tested_lo.x = best_res_cell + 1u;
        tested_lo.y = best_res_t.as<luisa::uint>();
      } else {
        partition_storage::set_cell_bit(tested_lo, tested_hi, best_res_cell);
      }
      const auto slot = _impl->cell_to_slot_gpu->read(best_res_cell);
      $if(slot < _impl->active_slots) {
        _impl->record_page_query(0u, slot);
        $if(_impl->slot_touched_gpu->read(slot) == 0u) {
          _impl->slot_touched_gpu->write(slot, 1u);
        };
        UInt bank = slot;
        UInt base = 0u;
        UInt span = _impl->max_cell_records;
        _impl->locate_page(slot, bank, base, span);
        trace_bank(bank, base, span, search_limit);
      };
    } $elif(best_miss_cell != ooc_part_invalid_id) {
      if (part_wait_resident) {
        part_wait_resident(best_miss_cell);
      } else {
        if (miss_cell != nullptr) {
          *miss_cell = best_miss_cell;
        }
        part_loop = false;
      }
    } $else {
      _impl->record_ray_event(1u);
      part_loop = false;
    };
  };
  resolve_winner();
}

void OocInstancePartitionCache::emit_trace_closest_step(
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<luisa::uint> visibility_mask,
    luisa::compute::Expr<luisa::uint> source_object,
    luisa::compute::Expr<luisa::uint> source_primitive,
    luisa::compute::UInt4 &tested_lo,
    luisa::compute::UInt4 &tested_hi,
    luisa::compute::Float &best_t,
    luisa::compute::Bool &hit_is_part,
    luisa::compute::UInt &part_tpl_obj,
    luisa::compute::UInt &part_prim,
    luisa::compute::UInt &part_gid,
    luisa::compute::Float2 &part_bary,
    luisa::compute::Float4 &o2w_r0,
    luisa::compute::Float4 &o2w_r1,
    luisa::compute::Float4 &o2w_r2,
    const std::function<void(luisa::compute::Expr<luisa::uint>)>
        &part_wait_resident,
    luisa::compute::UInt *out_placement_id) const noexcept {
  _impl->emit_trace_closest_step_impl(
      _triangle_self_map, nullptr, ray, visibility_mask,
      source_object, source_primitive, tested_lo, tested_hi, best_t,
      hit_is_part, part_tpl_obj, part_prim, part_gid, part_bary,
      o2w_r0, o2w_r1, o2w_r2, part_wait_resident, nullptr, out_placement_id);
}

void OocInstancePartitionCache::emit_resolve_placement(
    luisa::compute::Expr<luisa::uint> placement_id,
    luisa::compute::UInt &template_inst_id,
    luisa::compute::UInt &source_prim_offset,
    PartitionHitPayload &payload) const noexcept {
  using namespace luisa::compute;
  if (_impl->mapped_banks) {
    const UInt bank = placement_id >> 24u;
    const UInt idx = placement_id & 0x00ffffffu;
    $switch(bank) {
      for (std::uint32_t k = 0u; k < _impl->physical_banks; ++k) {
        $case(k) {
          const auto &hits = _impl->slots[k].host_hits;
          const UInt count = static_cast<std::uint32_t>(hits.size() / 4u);
          $if(idx < count) {
            const UInt row = idx * 4u;
            const UInt4 meta = hits->read(row);
            payload.global_part_id = meta.x;
            source_prim_offset = meta.y;
            template_inst_id = meta.z;
            payload.o2w_r0 = hits->read(row + 1u).as<luisa::float4>();
            payload.o2w_r1 = hits->read(row + 2u).as<luisa::float4>();
            payload.o2w_r2 = hits->read(row + 3u).as<luisa::float4>();
          };
        };
      }
      $default {};
    };
  } else if (_impl->records_table_gpu) {
    const UInt count = _impl->records_table_count;
    $if(placement_id < count) {
      const UInt row = placement_id * 4u;
      const UInt4 meta = _impl->records_table_gpu->read(row);
      payload.global_part_id = meta.x;
      source_prim_offset = meta.y;
      template_inst_id = meta.z;
      payload.o2w_r0 = _impl->records_table_gpu->read(row + 1u).as<luisa::float4>();
      payload.o2w_r1 = _impl->records_table_gpu->read(row + 2u).as<luisa::float4>();
      payload.o2w_r2 = _impl->records_table_gpu->read(row + 3u).as<luisa::float4>();
    };
  }
}

void OocInstancePartitionCache::emit_trace_caustics_receiver_step(
    const SceneData &scene,
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<luisa::uint> visibility_mask,
    luisa::compute::Expr<luisa::uint> source_object,
    luisa::compute::Expr<luisa::uint> source_primitive,
    luisa::compute::UInt4 &tested_lo,
    luisa::compute::UInt4 &tested_hi,
    luisa::compute::Float &best_t,
    luisa::compute::Bool &hit_is_part,
    luisa::compute::UInt &part_tpl_obj,
    luisa::compute::UInt &part_prim,
    luisa::compute::UInt &part_gid,
    luisa::compute::Float2 &part_bary,
    luisa::compute::Float4 &o2w_r0,
    luisa::compute::Float4 &o2w_r1,
    luisa::compute::Float4 &o2w_r2,
    luisa::compute::UInt *miss_cell) const noexcept {
  _impl->emit_trace_closest_step_impl(
      _triangle_self_map, &scene, ray, visibility_mask,
      source_object, source_primitive, tested_lo, tested_hi, best_t,
      hit_is_part, part_tpl_obj, part_prim, part_gid, part_bary,
      o2w_r0, o2w_r1, o2w_r2, {}, miss_cell);
}

void OocInstancePartitionCache::bind_shadow_scene(
    std::weak_ptr<const SceneData> owner) noexcept {
  _impl->shadow_scene = std::move(owner);
}

OocPartitionShadowStepResult OocInstancePartitionCache::emit_trace_shadow_any_step(
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<luisa::uint> visibility_mask,
    luisa::compute::Expr<luisa::uint> source_object,
    luisa::compute::Expr<luisa::uint> source_primitive,
    luisa::compute::UInt4 &tested_lo,
    luisa::compute::UInt4 &tested_hi,
    luisa::compute::Expr<luisa::uint> light_object,
    luisa::compute::Expr<luisa::uint> target_object,
    luisa::compute::Expr<luisa::uint> target_primitive) const noexcept {
  const auto shadow_scene = _impl->shadow_scene.lock();
  using namespace luisa::compute;
  const auto ray_orig = ray->origin();
  const auto ray_dir = ray->direction();
  const auto ray_tmin = ray->t_min();
  const auto ray_tmax = ray->t_max();
  const auto is_part_src =
      (source_object != surface_ray::invalid_primitive) &
      ((source_object & ooc_part_source_object_bit) != 0u);
  const auto src_gid = source_object & ooc_part_source_object_mask;
  const auto is_part_dst =
      (target_object != surface_ray::invalid_primitive) &
      ((target_object & ooc_part_source_object_bit) != 0u);
  const auto dst_gid = target_object & ooc_part_source_object_mask;

  Bool occluded = false;
  UInt miss_cell = ooc_part_invalid_id;
  const auto trace_bank = [&](const UInt &bank, Expr<luisa::uint> base,
                              Expr<luisa::uint> span) noexcept {
    Bool slot_occluded = false;
    $switch(bank) {
      for (std::uint32_t k = 0u; k < _impl->physical_banks; ++k) {
        $case(k) {
          const auto sub_hit =
              _impl->slots[k].accel
                  ->traverse_any(ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate(
                      [&](SurfaceCandidate &cand) noexcept {
                        const auto ch = cand.hit();
                        const auto check_source = [&] {
                          $if(!is_part_src & !is_part_dst) {
                            cand.commit();
                            cand.terminate();
                          } $else {
                            const auto meta =
                                _impl->identity(k, ch->inst);
                            const auto cand_prim = meta.y + ch->prim;
                            const Bool skip_src =
                                is_part_src &
                                matches_triangle_endpoint(_triangle_self_map.get(),
                                    meta.x == src_gid, source_primitive, cand_prim);
                            const Bool skip_dst =
                                is_part_dst &
                                matches_triangle_endpoint(_triangle_self_map.get(),
                                    meta.x == dst_gid, target_primitive, cand_prim);
                            $if(!skip_src & !skip_dst) {
                              cand.commit();
                              cand.terminate();
                            };
                          };
                        };
                        const auto commit_visible = [&] {
                          if (shadow_scene) {
                            const auto tpl = _impl->mapped_banks
                                ? _impl->slots[k].host_hits->read(ch->inst * 4u).z
                                : _impl->slots[k].accel->instance_user_id(ch->inst);
                            $if(!excluded_shadow_instance(*shadow_scene, light_object, tpl)) {
                              check_source();
                            };
                          } else { check_source(); }
                        };
                        if (_impl->paged() && !_impl->use_bank_mask) {
                          $if((ch->inst - base) < span) { commit_visible(); };
                        } else { commit_visible(); }
                      })
                  .trace();
          slot_occluded = !sub_hit->miss();
        };
      }
      $default {};
    };
    return slot_occluded;
  };
  if (_impl->use_bank_mask) {
    _impl->visit_mapped_banks(ray, 2u, [&](const UInt &bank) {
      $if(trace_bank(bank, 0u, 0u)) {
        occluded = true;
        $break;
      };
    });
    _impl->record_ray_event(3u);
    return {.occluded = std::move(occluded), .miss_cell = std::move(miss_cell)};
  }

  $loop {
    UInt best_res_cell = ooc_part_invalid_id;
    Float best_res_t = ray_tmax;
    UInt best_miss_cell = ooc_part_invalid_id;
    Float best_miss_t = ray_tmax;

    static_cast<void>(
        _impl->proxy_accel
            ->traverse(ray, {.visibility_mask = 0xffu})
            .on_procedural_candidate(
                [&](ProceduralCandidate &cand) noexcept {
                  const auto cell = cand.hit()->prim;
                  $if(cell < _impl->cell_count) {
                    const auto aabb = _impl->cell_aabbs_gpu->read(cell);
                    Float t0 = ray_tmin;
                    Float t1 = ray_tmax;
                    Bool inside_parallel = true;
                    const auto clip_axis = [&](Expr<float> ox, Expr<float> dx,
                                               Expr<float> bmin,
                                               Expr<float> bmax) noexcept {
                      const Bool parallel = _impl->paged() ? dx == 0.0f : abs(dx) < 1.0e-12f;
                      $if(parallel) {
                        inside_parallel &= (ox >= bmin) & (ox <= bmax);
                      } $else {
                        const auto inv_d = 1.0f / dx;
                        const Float a = _impl->paged() ? (bmin - ox) / dx : (bmin - ox) * inv_d;
                        const Float b = _impl->paged() ? (bmax - ox) / dx : (bmax - ox) * inv_d;
                        t0 = max(t0, min(a, b));
                        t1 = min(t1, max(a, b));
                      };
                    };
                    clip_axis(ray_orig.x, ray_dir.x, aabb.packed_min[0],
                              aabb.packed_max[0]);
                    clip_axis(ray_orig.y, ray_dir.y, aabb.packed_min[1],
                              aabb.packed_max[1]);
                    clip_axis(ray_orig.z, ray_dir.z, aabb.packed_min[2],
                              aabb.packed_max[2]);
                    $if(inside_parallel & (t0 <= t1) & (t0 < ray_tmax) &
                        _impl->page_unvisited(tested_lo, tested_hi, cell, t0)) {
                      const auto slot = _impl->cell_to_slot_gpu->read(cell);
                      $if(slot != ooc_part_invalid_id) {
                        $if((best_res_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_res_t, best_res_cell)) {
                          best_res_t = t0;
                          best_res_cell = cell;
                        };
                      } $else {
                        $if((best_miss_cell == ooc_part_invalid_id) |
                            _impl->earlier_page(t0, cell, best_miss_t, best_miss_cell)) {
                          best_miss_t = t0;
                          best_miss_cell = cell;
                        };
                      };
                    };
                  };
                })
            .trace());

    Bool use_resident = best_res_cell != ooc_part_invalid_id;
    if (_impl->paged()) {
      use_resident &= (best_miss_cell == ooc_part_invalid_id) |
          _impl->earlier_page(best_res_t, best_res_cell, best_miss_t, best_miss_cell);
    }
    $if(use_resident) {
      if (_impl->paged()) {
        tested_lo.x = best_res_cell + 1u;
        tested_lo.y = best_res_t.as<luisa::uint>();
      } else {
        partition_storage::set_cell_bit(tested_lo, tested_hi, best_res_cell);
      }
      const auto slot = _impl->cell_to_slot_gpu->read(best_res_cell);
      $if(slot < _impl->active_slots) {
        _impl->record_page_query(2u, slot);
        $if(_impl->slot_touched_gpu->read(slot) == 0u) {
          _impl->slot_touched_gpu->write(slot, 1u);
        };
        UInt bank = slot;
        UInt base = 0u;
        UInt span = _impl->max_cell_records;
        _impl->locate_page(slot, bank, base, span);
        const auto slot_occluded = trace_bank(bank, base, span);
        $if(slot_occluded) {
          occluded = true;
          $break;
        };
      };
      $continue;
    } $elif(best_miss_cell != ooc_part_invalid_id) {
      miss_cell = best_miss_cell;
      $break;
    } $else {
      $break;
    };
  };

  if (_impl->telemetry) {
    $if(miss_cell == ooc_part_invalid_id) { _impl->record_ray_event(3u); };
  }
  return {.occluded = std::move(occluded), .miss_cell = std::move(miss_cell)};
}

void OocInstancePartitionCache::emit_trace_shadow_any_blocking(
    const luisa::compute::Var<luisa::compute::Ray> &ray,
    luisa::compute::Expr<luisa::uint> visibility_mask,
    luisa::compute::Expr<luisa::uint> source_object,
    luisa::compute::Expr<luisa::uint> source_primitive,
    luisa::compute::Bool &occluded,
    const std::function<void(luisa::compute::Expr<luisa::uint>)>
        &part_wait_resident,
    luisa::compute::Expr<luisa::uint> light_object,
    luisa::compute::Expr<luisa::uint> target_object,
    luisa::compute::Expr<luisa::uint> target_primitive) const noexcept {
  using namespace luisa::compute;
  UInt4 tested_lo = make_uint4(0u);
  UInt4 tested_hi = make_uint4(0u);
  Bool part_loop = true;
  $while(part_loop) {
    const auto step = emit_trace_shadow_any_step(
        ray, visibility_mask, source_object, source_primitive,
        tested_lo, tested_hi, light_object, target_object, target_primitive);
    $if(step.occluded) {
      occluded = true;
      part_loop = false;
    } $elif(step.miss_cell != ooc_part_invalid_id) {
      if (part_wait_resident) {
        part_wait_resident(step.miss_cell);
      } else {
        part_loop = false;
      }
    } $else {
      part_loop = false;
    };
  };
}

void OocInstancePartitionCache::encode_wavefront_filter_ready(
    const luisa::compute::coro::WavefrontCoroAdvanceFilterContext &ctx,
    const FilterReadyShader &filter_shader) noexcept {
  ctx.command_list << filter_shader(ctx.frame_buffer, ctx.frame_indices,
                                    _impl->resident_flags_gpu, ctx.ready_flags,
                                    ctx.frame_capacity, ctx.frame_count)
                          .dispatch(ctx.frame_count);
}

void OocInstancePartitionCache::dispatch_wavefront_collect(
    const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) {
  _impl->trace_primary_batch = _impl->queue_trace.dispatch("partition", ctx);
  if (ctx.command_list != nullptr && !ctx.command_list->empty()) {
    ctx.stream << ctx.command_list->commit();
  }
  ctx.stream << collect_shader(ctx.frame_buffer, ctx.frame_indices,
                               _impl->demand_counts_gpu, ctx.frame_capacity,
                               ctx.frame_count)
                    .dispatch(ctx.frame_count);
}

std::function<luisa::unique_ptr<
    luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
    const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
    const luisa::compute::coro::WavefrontCoroExtensionStage &)>
OocInstancePartitionCache::make_wavefront_extension_handler() {
  auto self = shared_from_this();
  return [self](const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &ctx,
                const luisa::compute::coro::WavefrontCoroExtensionStage &stage)
      -> luisa::unique_ptr<
          luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler> {
    if (stage.extension == nullptr ||
        stage.extension->schema() != ooc_part_extension_schema) {
      return nullptr;
    }
    const auto &cell_binding = stage.binding(ooc_part_extension_binding);
    const auto pieces = cell_binding.pieces();
    const bool single_field =
        (pieces.size() == 1u) && pieces.front().access_chain.empty() &&
        !pieces.front().bit_offset.has_value() &&
        pieces.front().logical_type == pieces.front().physical_type;
    const std::size_t field_index =
        single_field ? pieces.front().field_index : 0u;
    const auto layout = ctx.frame_layout;
    const auto layout_hash = partition_storage::hash_frame_layout(layout);
    const partition_storage::CollectShaderKey key{
        .soa = ctx.global_memory_soa,
        .single_field = single_field,
        .field_index = field_index,
        .layout_hash = layout_hash,
        .frame_desc = single_field ? nullptr : &ctx.frame_desc,
        .boundary_index = (single_field || stage.boundary == nullptr)
                              ? 0u
                              : static_cast<luisa::uint>(stage.boundary->index)};

    const CollectShader *cached_collect = nullptr;
    const FilterReadyShader *cached_filter = nullptr;
    {
      std::lock_guard lock{self->_impl->mutex};
      for (const auto &entry : self->_impl->collect_shader_cache) {
        if (entry.key == key) {
          cached_collect = &entry.shader;
          cached_filter = &entry.filter_shader;
          break;
        }
      }
      if (cached_collect == nullptr) {
        const auto total_cells = self->_impl->cell_count;
        const luisa::compute::coro::CoroSlotAccess *binding_ptr = &cell_binding;
        const luisa::compute::CoroFrameDesc *desc_ptr = &ctx.frame_desc;
        const auto fields = stage.dataflow != nullptr
                                ? stage.dataflow->reconstruct_slot_span()
                                : cell_binding.reconstruct_slots();
        luisa::vector<std::size_t> fields_copy{fields.begin(), fields.end()};
        auto emit_read_cell_id =
            [single_field, field_index, binding_ptr, desc_ptr,
             fields_copy = std::move(fields_copy), layout,
             frame_soa = ctx.global_memory_soa](
                const luisa::compute::ByteBufferVar &storage,
                const luisa::compute::UInt &idx,
                const luisa::compute::UInt &capacity) noexcept
            -> luisa::compute::UInt {
          if (single_field) {
            return layout.has_runtime_capacity()
                       ? luisa::compute::coro::coro_frame_read_field<luisa::uint>(
                             storage, idx, capacity, layout, frame_soa,
                             field_index)
                       : luisa::compute::coro::coro_frame_read_field<luisa::uint>(
                             storage, idx, layout, frame_soa, field_index);
          }
          auto frame = luisa::compute::CoroFrame::create(desc_ptr);
          if (layout.has_runtime_capacity()) {
            luisa::compute::coro::coro_frame_load_into(
                frame, storage, idx, capacity, layout, frame_soa, fields_copy,
                false, false);
          } else {
            luisa::compute::coro::coro_frame_load_into(
                frame, storage, idx, layout, frame_soa, fields_copy, false,
                false);
          }
          return binding_ptr->read<luisa::uint>(frame);
        };

        const auto warp_size = self->_impl->warp_size;
        luisa::compute::Kernel1D collect =
            [total_cells, emit_read_cell_id, warp_size](
                luisa::compute::ByteBufferVar storage,
                luisa::compute::BufferUInt indices,
                luisa::compute::BufferUInt demand_counts,
                luisa::compute::UInt capacity,
                luisa::compute::UInt n) noexcept {
              luisa::compute::set_block_size(256u);
              const auto x = luisa::compute::dispatch_x();
              $if(x >= n) { $return(); };
              const auto idx = indices.read(x);
              const auto cell_id = emit_read_cell_id(storage, idx, capacity);
              $if(cell_id < total_cells) {
                partition_storage::warp_aggregated_increment(demand_counts, cell_id, warp_size);
              };
            };

        luisa::compute::Kernel1D filter_ready =
            [total_cells, emit_read_cell_id](
                luisa::compute::ByteBufferVar storage,
                luisa::compute::BufferUInt indices,
                luisa::compute::BufferUInt resident_flags,
                luisa::compute::BufferUInt ready_flags,
                luisa::compute::UInt capacity,
                luisa::compute::UInt n) noexcept {
              luisa::compute::set_block_size(256u);
              const auto x = luisa::compute::dispatch_x();
              $if(x >= n) { $return(); };
              const auto idx = indices.read(x);
              const auto cell_id = emit_read_cell_id(storage, idx, capacity);
              luisa::compute::UInt ready = luisa::compute::def(1u);
              $if(cell_id < total_cells) {
                ready = luisa::compute::select(
                    0u, 1u, resident_flags.read(cell_id) != 0u);
              };
              ready_flags.write(x, ready);
            };

        auto &emplaced = self->_impl->collect_shader_cache.emplace_back(
            Impl::CollectShaderEntry{
                .key = key,
                .shader = ctx.device.compile(
                    collect, platform::with_cost_model_option(ctx.device, ctx.shader_option, "ooc_partition_collect")),
                .filter_shader = ctx.device.compile(
                    filter_ready, platform::with_cost_model_option(ctx.device, ctx.shader_option, "ooc_partition_filter_ready"))});
        cached_collect = &emplaced.shader;
        cached_filter = &emplaced.filter_shader;
      }
    }

    return luisa::make_unique<OocPartWavefrontExtensionHandler>(
        self, cached_collect, cached_filter);
  };
}

} // namespace psycles::render::detail
