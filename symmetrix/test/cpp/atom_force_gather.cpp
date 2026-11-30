// Compare the ownership passes with ordered serial sums, long-double
// references and the atomic scatter on receiver-major graphs.
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "mace_atom_force_gather.hpp"

namespace ex = symmetrix::execution;
using IndexView = Kokkos::View<int*>;
using ForceView = Kokkos::View<double*>;
using AtomForceView = Kokkos::View<double*[3], Kokkos::LayoutRight>;

static int failures = 0, checks = 0;
static void check(const bool ok, const char* what, const int a = 0)
{
    ++checks;
    if (!ok) { ++failures; std::printf("FAIL %s %d\n", what, a); }
}

static double gamma_of(const int n)
{
    const double u = std::ldexp(1.0, -53);
    return n*u/(1 - n*u);
}

static bool same_bits(const double a, const double b)
{
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static IndexView to_view(const char* label, const std::vector<int>& values)
{
    IndexView v(label, values.size());
    for (std::size_t i = 0; i < values.size(); ++i) v(i) = values[i];
    return v;
}

// Receiver r is atom map[r]. The feature rows include owned and ghost
// atoms that can appear as sources.
struct Graph {
    int receiver_count = 0, feature_count = 0, edge_count = 0;
    std::vector<int> map, degree, first, sources, offsets, source_edges;
    std::vector<double> forces;
};

static Graph make_graph(
    const int receiver_count, const int feature_count, const int max_degree,
    const bool permuted, const bool cancel, std::mt19937& rng)
{
    Graph g;
    g.receiver_count = receiver_count; g.feature_count = feature_count;
    g.map.resize(receiver_count);
    std::vector<int> atoms(feature_count);
    for (int i = 0; i < feature_count; ++i) atoms[i] = i;
    if (permuted) std::shuffle(atoms.begin(), atoms.end(), rng);
    for (int r = 0; r < receiver_count; ++r) g.map[r] = atoms[r];
    std::uniform_int_distribution<int> degree_distribution(0, max_degree);
    std::uniform_int_distribution<int> source_distribution(0, std::max(0, feature_count - 1));
    std::uniform_real_distribution<double> directed_force_distribution(-5, 5);
    for (int r = 0; r < receiver_count; ++r) {
        const int d = max_degree == 0 ? 0 : (r % 11 == 3 ? 0 : degree_distribution(rng));
        g.first.push_back(g.edge_count);
        g.degree.push_back(d);
        int previous = -1;
        for (int k = 0; k < d; ++k) {
            int s = source_distribution(rng);
            if (k == 1) s = g.map[r];                  // a self edge
            if (k == 2 && previous >= 0) s = previous; // a duplicate pair
            g.sources.push_back(s);
            previous = s;
            ++g.edge_count;
        }
    }
    g.forces.resize(3*static_cast<std::size_t>(g.edge_count));
    for (auto& x : g.forces) x = directed_force_distribution(rng);
    if (cancel)   // opposing large terms: a small true sum
        for (int e = 0; e + 1 < g.edge_count; e += 2)
            for (int c = 0; c < 3; ++c) {
                g.forces[3*e + c] = 1e6 + c;
                g.forces[3*(e + 1) + c] = -(1e6 + c)
                    + 1e-3*directed_force_distribution(rng);
            }
    // The direct source list as the graph builders make it: edge ids ascending per source.
    g.offsets.assign(feature_count + 1, 0);
    for (const int s : g.sources) g.offsets[s + 1] += 1;
    for (int s = 0; s < feature_count; ++s) g.offsets[s + 1] += g.offsets[s];
    std::vector<int> cursor(g.offsets.begin(), g.offsets.end() - 1);
    g.source_edges.resize(g.edge_count);
    for (int e = 0; e < g.edge_count; ++e) g.source_edges[cursor[g.sources[e]]++] = e;
    return g;
}

// Serial reference: sum sources first, then receivers. Add mode skips
// empty source rows.
static double ordered_add(double lhs, double rhs)
{
    volatile double result = lhs + rhs;
    return result;
}

static std::vector<double> serial_gather(
    const Graph& g, std::vector<double> prior, const bool store)
{
    for (int s = 0; s < g.feature_count; ++s) {
        const int b = g.offsets[s], e = g.offsets[s + 1];
        if (!store && b == e) continue;
        double t[3] = {0.0, 0.0, 0.0};
        for (int i = b; i < e; ++i)
            for (int c = 0; c < 3; ++c)
                t[c] = ordered_add(t[c], g.forces[3*g.source_edges[i] + c]);
        for (int c = 0; c < 3; ++c) prior[3*s + c] = store ? t[c] : prior[3*s + c] + t[c];
    }
    for (int r = 0; r < g.receiver_count; ++r) {
        double t[3] = {0.0, 0.0, 0.0};
        for (int e = g.first[r]; e < g.first[r] + g.degree[r]; ++e)
            for (int c = 0; c < 3; ++c) t[c] = ordered_add(t[c], g.forces[3*e + c]);
        for (int c = 0; c < 3; ++c) prior[3*g.map[r] + c] -= t[c];
    }
    return prior;
}

struct Views {
    ForceView forces;
    IndexView offsets, source_edges, first, degree, map;
};

static Views upload(const Graph& g, const bool identity_map)
{
    Views v;
    v.forces = ForceView("forces", g.forces.size());
    for (std::size_t i = 0; i < g.forces.size(); ++i) v.forces(i) = g.forces[i];
    v.offsets = to_view("offsets", g.offsets);
    v.source_edges = to_view("source edges", g.source_edges);
    v.first = to_view("first", g.first);
    v.degree = to_view("degree", g.degree);
    if (!identity_map) v.map = to_view("map", g.map);
    return v;
}

template <typename Out>
static void gather(const Graph& g, const Views& v, const Out& out, const ex::AtomForceWrite write)
{
    const auto space = Kokkos::DefaultExecutionSpace();
    ex::launch_atom_force_sources(
        "test sources", space, g.feature_count, v.forces, v.offsets,
        v.source_edges, IndexView(), out, write);
    ex::launch_atom_force_receivers(
        "test receivers", space, g.receiver_count, v.forces, v.first, v.degree, v.map, out);
    space.fence();
}

static void graph_case(
    const int receiver_count, const int feature_count, const int max_degree,
    const bool permuted, const bool cancel, std::mt19937& rng)
{
    const Graph g = make_graph(receiver_count, feature_count, max_degree, permuted, cancel, rng);
    const bool identity = !permuted;
    const Views v = upload(g, identity);
    const int tag = receiver_count*1000 + feature_count;

    // Store mode (ASE): every source slot is written, whatever it held.
    const auto components = 3*static_cast<std::size_t>(feature_count);
    ForceView stored("stored", components);
    ForceView again("again", components);
    Kokkos::deep_copy(stored, std::numeric_limits<double>::quiet_NaN());
    Kokkos::deep_copy(again, -1.0);
    gather(g, v, ex::FlatAtomForces<ForceView>{stored}, ex::AtomForceWrite::store);
    gather(g, v, ex::FlatAtomForces<ForceView>{again}, ex::AtomForceWrite::store);
    const auto serial = serial_gather(g, std::vector<double>(components, 0.0), true);
    bool finite = true, repeat = true, ordered = true;
    for (int i = 0; i < 3*feature_count; ++i) {
        finite = finite && std::isfinite(stored(i));
        repeat = repeat && same_bits(stored(i), again(i));
        ordered = ordered && same_bits(stored(i), serial[i]);
    }
    check(finite, "store overwrites the NaN prefill", tag);
    check(repeat, "store repeats bitwise", tag);
    check(ordered, "store equals the serial loop bitwise", tag);

    // Against the exact sums: gamma(deg_s + deg_r + 1) times the absolute sum, per component.
    std::vector<long double> exact(3*static_cast<std::size_t>(feature_count), 0.0L);
    std::vector<double> scale(3*static_cast<std::size_t>(feature_count), 0.0);
    std::vector<int> deg_s(feature_count, 0), deg_r(feature_count, 0);
    for (int r = 0; r < receiver_count; ++r)
        for (int e = g.first[r]; e < g.first[r] + g.degree[r]; ++e) {
            const int s = g.sources[e], a = g.map[r];
            deg_s[s] += 1; deg_r[a] += 1;
            for (int c = 0; c < 3; ++c) {
                exact[3*s + c] += g.forces[3*e + c];
                exact[3*a + c] -= g.forces[3*e + c];
                scale[3*s + c] += std::fabs(g.forces[3*e + c]);
                scale[3*a + c] += std::fabs(g.forces[3*e + c]);
            }
        }
    bool bounded = true, zero_rows = true;
    for (int n = 0; n < feature_count; ++n)
        for (int c = 0; c < 3; ++c) {
            const double err = std::fabs(static_cast<double>(stored(3*n + c) - exact[3*n + c]));
            bounded = bounded && err <= gamma_of(deg_s[n] + deg_r[n] + 1)*scale[3*n + c] + 1e-300;
            if (deg_s[n] == 0 && deg_r[n] == 0)
                zero_rows = zero_rows && same_bits(stored(3*n + c), 0.0);
        }
    check(bounded, cancel ? "store bound (cancellation)" : "store bound", tag);
    check(zero_rows, "atoms without edges read +0.0", tag);

    // The atomic scatter, as the default path did: within both bounds of the exact sums.
    ForceView scattered("scattered", 3*static_cast<std::size_t>(feature_count));
    {
        const auto forces = v.forces;
        const IndexView sources = to_view("sources", g.sources);
        std::vector<int> receivers_host(g.edge_count);
        for (int r = 0; r < receiver_count; ++r)
            for (int e = g.first[r]; e < g.first[r] + g.degree[r]; ++e)
                receivers_host[e] = g.map[r];
        const IndexView receivers = to_view("receivers", receivers_host);
        Kokkos::parallel_for(
            "test scatter", Kokkos::RangePolicy<>(0, g.edge_count),
            KOKKOS_LAMBDA (const int e) {
                for (int c = 0; c < 3; ++c) {
                    Kokkos::atomic_add(&scattered(3*sources(e) + c), forces(3*e + c));
                    Kokkos::atomic_add(&scattered(3*receivers(e) + c), -forces(3*e + c));
                }
            });
        Kokkos::fence();
    }
    bool near = true;
    for (int n = 0; n < feature_count; ++n)
        for (int c = 0; c < 3; ++c)
            near = near && std::fabs(stored(3*n + c) - scattered(3*n + c))
                <= (gamma_of(deg_s[n] + deg_r[n] + 1) + gamma_of(deg_s[n] + deg_r[n]))
                    *scale[3*n + c] + 1e-300;
    check(near, "store within both bounds of the scatter", tag);

    // Add mode preserves the prior bits of untouched atoms, including -0.0.
    std::vector<double> prior(3*static_cast<std::size_t>(feature_count));
    std::uniform_real_distribution<double> prior_force_distribution(-1, 1);
    for (int i = 0; i < 3*feature_count; ++i)
        prior[i] = (i/3) % 5 == 0 ? -0.0 : prior_force_distribution(rng);
    AtomForceView lmp("lammps forces", feature_count);
    ForceView flat("flat forces", 3*static_cast<std::size_t>(feature_count));
    for (int n = 0; n < feature_count; ++n)
        for (int c = 0; c < 3; ++c) {
            lmp(n, c) = prior[3*n + c];
            flat(3*n + c) = prior[3*n + c];
        }
    gather(g, v, lmp, ex::AtomForceWrite::add);
    gather(g, v, ex::FlatAtomForces<ForceView>{flat}, ex::AtomForceWrite::add);
    const auto serial_add = serial_gather(g, prior, false);
    bool add_ordered = true, add_flat = true, untouched = true;
    for (int n = 0; n < feature_count; ++n)
        for (int c = 0; c < 3; ++c) {
            add_ordered = add_ordered && same_bits(lmp(n, c), serial_add[3*n + c]);
            add_flat = add_flat && same_bits(flat(3*n + c), lmp(n, c));
            if (deg_s[n] == 0 && deg_r[n] == 0)
                untouched = untouched && same_bits(lmp(n, c), prior[3*n + c]);
        }
    check(add_ordered, "add equals the serial loop bitwise", tag);
    check(add_flat, "add: flat and (n,3) views agree bitwise", tag);
    check(untouched, "add leaves untouched atoms bitwise (-0.0 kept)", tag);
}

// Without domain decomposition the source list holds receiver rows. Both
// passes map those rows to atoms and must match atom-space assembly bitwise.
static void row_space_case(const int receiver_count, std::mt19937& rng)
{
    const Graph g = make_graph(receiver_count, receiver_count, 40, true, false, rng);
    std::vector<int> row_of(receiver_count);
    for (int r = 0; r < receiver_count; ++r) row_of[g.map[r]] = r;
    std::vector<int> offsets(receiver_count + 1, 0), source_edges(g.edge_count);
    for (const int s : g.sources) offsets[row_of[s] + 1] += 1;
    for (int s = 0; s < receiver_count; ++s) offsets[s + 1] += offsets[s];
    std::vector<int> cursor(offsets.begin(), offsets.end() - 1);
    for (int e = 0; e < g.edge_count; ++e) source_edges[cursor[row_of[g.sources[e]]]++] = e;
    const Views v = upload(g, false);
    const IndexView rows = to_view("row offsets", offsets);
    const IndexView row_edges = to_view("row source edges", source_edges);
    const auto space = Kokkos::DefaultExecutionSpace();
    for (const bool store : {true, false}) {
        std::vector<double> prior(
            3*static_cast<std::size_t>(receiver_count),
            store ? std::numeric_limits<double>::quiet_NaN() : 0.25);
        ForceView out("row-space forces", prior.size());
        for (std::size_t i = 0; i < prior.size(); ++i) out(i) = prior[i];
        const auto write = store ? ex::AtomForceWrite::store : ex::AtomForceWrite::add;
        ex::launch_atom_force_sources(
            "test row sources", space, receiver_count, v.forces, rows,
            row_edges, v.map, ex::FlatAtomForces<ForceView>{out}, write);
        ex::launch_atom_force_receivers(
            "test row receivers", space, receiver_count, v.forces, v.first,
            v.degree, v.map, ex::FlatAtomForces<ForceView>{out});
        space.fence();
        const auto serial = serial_gather(
            g, store ? std::vector<double>(prior.size(), 0.0) : prior, store);
        bool same = true;
        for (std::size_t i = 0; i < prior.size(); ++i) same = same && same_bits(out(i), serial[i]);
        check(same, store ? "row-space sources: store equals the atom-space loop bitwise"
                          : "row-space sources: add equals the atom-space loop bitwise",
              receiver_count);
    }
}

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);
    {
        // Route facts.
        check(ex::atom_force_gather_default<Kokkos::DefaultExecutionSpace>(),
              "host default is the gather");
        check(ex::atom_force_gather_admits(true, 11, 40, 10, 40), "admits a covering list");
        check(!ex::atom_force_gather_admits(false, 11, 40, 10, 40), "refuses when disabled");
        check(!ex::atom_force_gather_admits(true, 0, 0, 10, 40), "refuses without a source list");
        check(!ex::atom_force_gather_admits(true, 10, 40, 10, 40), "refuses a short list");
        check(!ex::atom_force_gather_admits(true, 11, 39, 10, 40), "refuses a stale edge count");
        check(ex::atom_force_gather_admits(true, 11, 0, 10, 0), "admits a graph without edges");

        std::mt19937 rng(1729);
        // ASE uses an identity map. MPI can have ghosts and permuted receivers.
        for (const int receiver_count : {1, 7, 64, 1000}) {
            graph_case(receiver_count, receiver_count, 80, false, false, rng);
            graph_case(receiver_count, receiver_count + receiver_count/2 + 1, 80, true, false, rng);
        }
        graph_case(200, 200, 60, false, true, rng);   // cancellation
        graph_case(0, 0, 0, false, false, rng);
        graph_case(50, 50, 0, false, false, rng);     // atoms, no edges
        graph_case(50, 80, 0, true, false, rng);
        for (const int receiver_count : {1, 7, 64, 1000}) row_space_case(receiver_count, rng);
    }
    Kokkos::finalize();
    std::printf("ATOM_FORCE_GATHER_HOST %s %d/%d\n",
                failures ? "FAIL" : "PASS", checks - failures, checks);
    return failures ? 1 : 0;
}
