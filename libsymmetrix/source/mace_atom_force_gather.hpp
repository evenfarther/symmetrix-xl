#pragma once

// Atom forces by ownership on a prepared graph:
//
//     F(n) = sum_{e in src(n)} f_e - sum_{e in rcv(n)} f_e
//
// from the per-edge forces f_e, without atomics.  Two launches on one
// execution space, in this order for the plain graph:
//   K_s: one owner per source row (the prepared direct source list, edge ids
//        ascending), F(map(s)) = or += the row's sum;
//   K_r: one owner per receiver (its contiguous edge range), F(map(r)) -= the
//        range's sum.
// Each sum uses FP64 adds in edge-list order, independent of thread count.
//
// Write modes:
//   store (ASE): K_s writes every source slot, so no zero fill is needed;
//   add (LAMMPS): K_s skips empty rows, so an untouched -0.0 stays
//     -0.0, as with the scatter; K_r subtracts +0.0 at zero degree, which
//     leaves every value unchanged.

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <type_traits>

namespace symmetrix::execution {

// Host and HIP use ownership. Metal and CUDA use their existing scatter.
template <typename ExecutionSpace>
constexpr bool atom_force_gather_default()
{
    using MemorySpace = typename ExecutionSpace::memory_space;
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::HIP>)
        return true;
#endif
#if defined(SYMMETRIX_ENABLE_METAL)
    return false;
#else
    return std::is_same_v<MemorySpace, Kokkos::HostSpace>;
#endif
}

// A prepared graph takes the gather when it has a current direct source list
// over at least the slots the writer must cover and an edge count that
// matches the per-edge forces.
constexpr bool atom_force_gather_admits(
    const bool enabled,
    const std::size_t source_offsets,
    const std::size_t source_edges,
    const std::size_t sources_required,
    const std::size_t num_edges)
{
    return enabled && source_offsets == sources_required+1
        && source_edges == num_edges;
}

enum class AtomForceWrite { store, add };

// Forces as a flat (3 n) view.
template <typename View>
struct FlatAtomForces {
    View values;
    KOKKOS_INLINE_FUNCTION double& operator()(
        const int atom, const int component) const
    {
        return values(3*static_cast<std::size_t>(atom)+component);
    }
};

// Preserve the edge-list sum order under the host library's fast-math flags.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC push_options
#pragma GCC optimize ("no-associative-math")
#endif

// K_s over source rows [0, num_sources): row s sums the forces of the edges
// edges(offsets(s)) .. edges(offsets(s+1)-1) into out(map(s)); an empty map is
// the identity (sources that are atoms).  The map must be one-to-one over the
// launched range.
template <typename ExecutionSpace, typename Out, typename Forces,
          typename Offsets, typename Edges, typename Map>
void launch_atom_force_sources(
    const char* label,
    const ExecutionSpace& space,
    const int num_sources,
    const Forces& forces,
    const Offsets& offsets,
    const Edges& edges,
    const Map& map,
    const Out& out,
    const AtomForceWrite write)
{
    if (num_sources <= 0)
        return;
    const bool store = write == AtomForceWrite::store;
    const bool identity = map.extent(0) == 0;
    Kokkos::parallel_for(
        label,
        Kokkos::RangePolicy<ExecutionSpace>(space, 0, num_sources),
        KOKKOS_LAMBDA (const int source) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
            const int begin = offsets(source);
            const int end = offsets(source+1);
            if (!store && begin == end)
                return;
            double x = 0.0, y = 0.0, z = 0.0;
            for (int index=begin; index<end; ++index) {
                const std::size_t edge =
                    static_cast<std::size_t>(edges(index));
                x += forces(3*edge+0);
                y += forces(3*edge+1);
                z += forces(3*edge+2);
            }
            const int atom = identity ? source : map(source);
            if (store) {
                out(atom,0) = x;
                out(atom,1) = y;
                out(atom,2) = z;
            } else {
                out(atom,0) += x;
                out(atom,1) += y;
                out(atom,2) += z;
            }
        });
}

// K_r over receivers [0, num_receivers): receiver r subtracts the forces of
// its edges first(r) .. first(r)+degree(r)-1 from out(map(r)); an empty map is
// the identity.  The map must be one-to-one over the launched range.
template <typename ExecutionSpace, typename Out, typename Forces,
          typename First, typename Degree, typename Map>
void launch_atom_force_receivers(
    const char* label,
    const ExecutionSpace& space,
    const int num_receivers,
    const Forces& forces,
    const First& first,
    const Degree& degree,
    const Map& map,
    const Out& out)
{
    if (num_receivers <= 0)
        return;
    const bool identity = map.extent(0) == 0;
    Kokkos::parallel_for(
        label,
        Kokkos::RangePolicy<ExecutionSpace>(space, 0, num_receivers),
        KOKKOS_LAMBDA (const int receiver) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
            const int begin = first(receiver);
            const int end = begin+degree(receiver);
            double x = 0.0, y = 0.0, z = 0.0;
            for (int edge=begin; edge<end; ++edge) {
                const std::size_t e = static_cast<std::size_t>(edge);
                x += forces(3*e+0);
                y += forces(3*e+1);
                z += forces(3*e+2);
            }
            const int atom = identity ? receiver : map(receiver);
            out(atom,0) -= x;
            out(atom,1) -= y;
            out(atom,2) -= z;
        });
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC pop_options
#endif

}  // namespace symmetrix::execution
