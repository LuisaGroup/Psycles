/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cstdint>
#include <optional>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <cwchar>
#include <memory>
#include <string_view>
#endif

namespace psycles::luisa_backend::detail {

// The OS budget and usage exposed by DXGI belong to the calling process.
// A one-shot query at a scene allocation fence complements them with the
// dedicated usage of the *same* adapter, including other processes. Refuse
// missing, ambiguous (linked adapter) or invalid counters.
std::optional<std::uint64_t> query_adapter_dedicated_usage(std::uint64_t luid) noexcept {
#if defined(_WIN32)
  if (!luid) return {};
  PDH_HQUERY query{};
  if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return {};
  const std::unique_ptr<void, decltype(&PdhCloseQuery)> close{query, PdhCloseQuery};
  PDH_HCOUNTER counter{};
  if (PdhAddEnglishCounterW(query, L"\\GPU Adapter Memory(*)\\Dedicated Usage",
                            0, &counter) != ERROR_SUCCESS ||
      PdhCollectQueryData(query) != ERROR_SUCCESS) return {};

  DWORD bytes{}, count{};
  if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, nullptr)
          != PDH_MORE_DATA || !bytes) return {};
  auto buf = std::unique_ptr<unsigned char[]>{new (std::nothrow) unsigned char[bytes]};
  auto *items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W *>(buf.get());
  if (!items ||
      PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, items)
          != ERROR_SUCCESS) return {};

  wchar_t prefix[64]{};
  const auto n = std::swprintf(prefix, 64, L"luid_0x%08X_0x%08X_phys_",
                               static_cast<unsigned>(luid >> 32u), static_cast<unsigned>(luid));
  if (n <= 0) return {};
  std::optional<std::uint64_t> result;
  for (DWORD i = 0; i < count; ++i) {
    const auto &item = items[i];
    if (!item.szName || _wcsnicmp(item.szName, prefix, n) != 0) continue;
    const auto &v = item.FmtValue;
    if (result || std::wstring_view{item.szName + n} != L"0" ||
        (v.CStatus != PDH_CSTATUS_VALID_DATA && v.CStatus != PDH_CSTATUS_NEW_DATA) ||
        v.largeValue < 0) return {};
    result = static_cast<std::uint64_t>(v.largeValue);
  }
  return result;
#else
  (void)luid;
  return {};
#endif
}

}// namespace psycles::luisa_backend::detail
