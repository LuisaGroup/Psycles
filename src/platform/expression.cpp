/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "expression.h"

#include <luisa/ast/expression.h>

namespace psycles::luisa_backend {
namespace {

[[nodiscard]] std::optional<std::uint32_t>
eval_const_uint_expr(const luisa::compute::Expression *raw) noexcept {
  using namespace luisa::compute;
  if (raw == nullptr) {
    return std::nullopt;
  }
  switch (raw->tag()) {
    case Expression::Tag::LITERAL: {
      const auto &val = static_cast<const LiteralExpr *>(raw)->value();
      if (const auto *u = luisa::get_if<luisa::uint>(&val)) {
        return static_cast<std::uint32_t>(*u);
      }
      if (const auto *i = luisa::get_if<int>(&val)) {
        return static_cast<std::uint32_t>(*i);
      }
      return std::nullopt;
    }
    case Expression::Tag::BINARY: {
      const auto *bin = static_cast<const BinaryExpr *>(raw);
      const auto lhs = eval_const_uint_expr(bin->lhs());
      const auto rhs = eval_const_uint_expr(bin->rhs());
      if (!lhs || !rhs) {
        return std::nullopt;
      }
      switch (bin->op()) {
        case BinaryOp::ADD: return *lhs + *rhs;
        case BinaryOp::SUB: return *lhs - *rhs;
        case BinaryOp::BIT_AND: return *lhs & *rhs;
        case BinaryOp::BIT_OR: return *lhs | *rhs;
        case BinaryOp::BIT_XOR: return *lhs ^ *rhs;
        case BinaryOp::SHL: return (*rhs < 32u) ? (*lhs << *rhs) : 0u;
        case BinaryOp::SHR: return (*rhs < 32u) ? (*lhs >> *rhs) : 0u;
        default: return std::nullopt;
      }
    }
    case Expression::Tag::CAST: {
      const auto *cast = static_cast<const CastExpr *>(raw);
      if (cast->op() == CastOp::STATIC) {
        return eval_const_uint_expr(cast->expression());
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

} // namespace

std::optional<std::uint32_t>
try_const_uint(luisa::compute::Expr<std::uint32_t> expr) noexcept {
  return eval_const_uint_expr(expr.expression());
}

std::optional<std::int32_t>
try_const_int(luisa::compute::Expr<std::int32_t> expr) noexcept {
  const auto *raw = expr.expression();
  if (raw != nullptr &&
      raw->tag() == luisa::compute::Expression::Tag::LITERAL) {
    const auto &val =
        static_cast<const luisa::compute::LiteralExpr *>(raw)->value();
    if (const auto *i = luisa::get_if<int>(&val)) {
      return static_cast<std::int32_t>(*i);
    }
  }
  return std::nullopt;
}

std::optional<float>
try_const_float(luisa::compute::Expr<float> expr) noexcept {
  const auto *raw = expr.expression();
  if (raw != nullptr &&
      raw->tag() == luisa::compute::Expression::Tag::LITERAL) {
    const auto &val =
        static_cast<const luisa::compute::LiteralExpr *>(raw)->value();
    if (const auto *f = luisa::get_if<float>(&val)) {
      return *f;
    }
  }
  return std::nullopt;
}

} // namespace psycles::luisa_backend
