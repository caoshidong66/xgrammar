#pragma once
#include <cstdint>

namespace fa_decode::planner {
// Allocation-free identity intersection in cell-rank coordinates. A bit
// absent from BOTH sets creates no rank gap; their symmetric difference does.
template <typename Emit>
bool EmitIdentityWordRanges(
    std::uint64_t source,
    std::uint64_t target,
    std::uint32_t source_base,
    std::uint32_t target_base,
    Emit&& emit
) {
  auto both = source & target;
  while (both) {
    const auto bit = static_cast<unsigned>(__builtin_ctzll(both));
    const auto lower = (UINT64_C(1) << bit) - 1;
    const auto boundary = (source ^ target) & ~lower;
    const auto limit = boundary ? (boundary & (~boundary + 1)) - 1 : UINT64_MAX;
    const auto run = both & limit;
    if (!emit(
            source_base + __builtin_popcountll(source & lower),
            target_base + __builtin_popcountll(target & lower),
            static_cast<std::uint32_t>(__builtin_popcountll(run))
        ))
      return false;
    both &= ~run;
  }
  return true;
}
}  // namespace fa_decode::planner
