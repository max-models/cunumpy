// Stable LSD radix argsort of 1D int64 keys, into int64 indices.
//
// Two 16-bit digits cover keys with a span up to 2**32 - 1 (the cell keys of the
// marker benchmarks): the first pass packs the remaining high digit and the
// marker index into one uint64, so the second pass reads its input sequentially
// instead of looking keys up at random. Wider spans fall back to a generic
// multi-pass sort of indices. A thread-local scratch buffer is reused across
// calls so a repeated sort allocates no large temporary.
//
// From MIN_PARALLEL keys on, spans up to 2**32 - 1 are sorted on all OpenMP threads: each
// counts the digits of its own contiguous share of the keys, and the places of a digit go
// to the threads in their order. A stable order is unique, so it is that of one thread.
// One thread merges the counts, so the threads are used only while their tables together
// are small next to the keys. A forked child sorts on one thread: libgomp's threads do not
// survive the fork, and a parallel region would wait for them forever.

#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace {

// Fewest keys worth a table of digits per thread.
constexpr int64_t MIN_PARALLEL = 200000;

// Keys per entry of the threads' tables that pay for merging them.
constexpr int64_t KEYS_PER_ENTRY = 4;

#if defined(__unix__) || defined(__APPLE__)
const pid_t loaded_by = getpid();
bool forked() { return getpid() != loaded_by; }
#else
bool forked() { return false; }
#endif

int team(int64_t n) {
#ifdef _OPENMP
    return n < MIN_PARALLEL || forked() ? 1 : omp_get_max_threads();
#else
    (void)n;
    (void)forked;
    return 1;
#endif
}

#ifdef _OPENMP
// One stable pass on `threads` threads: put(place, i) for i = 0 .. n - 1, the places in the
// order of digit(i) (below `digits`) and then of i.
template <typename Digit, typename Put>
void threaded_pass(int64_t n, int64_t digits, int threads, Digit digit, Put put) {
    static thread_local std::vector<int64_t> tables;
    const int64_t stride = (digits + 15) / 8 * 8;  // no cache line shared by two threads
    if (tables.size() < (size_t)(threads * stride)) tables.resize((size_t)(threads * stride));
    int64_t* const table = tables.data();  // of the calling thread, shared by the team
#pragma omp parallel num_threads(threads)
    {
        const int64_t size = omp_get_num_threads(), me = omp_get_thread_num();
        const int64_t first = n * me / size, last = n * (me + 1) / size;
        int64_t* const count = table + me * stride;
        std::memset(count, 0, (size_t)digits * sizeof(int64_t));
        for (int64_t i = first; i < last; ++i) count[digit(i)]++;
#pragma omp barrier
#pragma omp single
        {
            int64_t total = 0;
            for (int64_t d = 0; d < digits; ++d)
                for (int64_t t = 0; t < size; ++t) {
                    const int64_t c = table[t * stride + d];
                    table[t * stride + d] = total;
                    total += c;
                }
        }
        for (int64_t i = first; i < last; ++i) put(count[digit(i)]++, i);
    }
}

// The argsort of keys with a span of at most 2**32 - 1 above `lo`; false, and nothing
// done, when the tables would be too large for so few keys.
bool threaded_argsort(const int64_t* keys, int64_t* order, int64_t n, int64_t lo,
                      uint64_t span, uint64_t* scratch, int threads) {
    const auto above = [=](int64_t i) { return (uint64_t)keys[i] - (uint64_t)lo; };
    const auto worth = [=](int64_t digits) {
        return threads * digits * KEYS_PER_ENTRY <= n;
    };
    if (span <= 0xFFFFULL && worth((int64_t)span + 1)) {
        threaded_pass(n, (int64_t)span + 1, threads, above,
                      [=](int64_t place, int64_t i) { order[place] = i; });
        return true;
    }
    // Half of the bits per pass: the tables of all threads then stay small in a shared cache.
    int bits = 1;
    while (span >> bits) ++bits;
    const int low = (bits + 1) / 2;
    const uint64_t mask = (1ULL << low) - 1;
    if (!worth((int64_t)mask + 1)) return false;
    threaded_pass(
        n, (int64_t)mask + 1, threads, [=](int64_t i) { return above(i) & mask; },
        [=](int64_t place, int64_t i) {
            scratch[place] = ((above(i) >> low) << 32) | (uint64_t)(uint32_t)i;
        });
    threaded_pass(
        n, (int64_t)(span >> low) + 1, threads, [=](int64_t i) { return scratch[i] >> 32; },
        [=](int64_t place, int64_t i) { order[place] = (int64_t)(uint32_t)scratch[i]; });
    return true;
}
#endif

}  // namespace

extern "C" void radix_argsort(
    int64_t* keys, const int64_t* keys_shape,
    int64_t* order, const int64_t* order_shape) {
    (void)order_shape;
    const int64_t n = keys_shape[0];
    if (n <= 0) return;
    [[maybe_unused]] const int threads = team(n);
    int64_t lo = keys[0], hi = keys[0];
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static) \
    reduction(min : lo) reduction(max : hi)
    for (int64_t i = 1; i < n; ++i) {
        const int64_t k = keys[i];
        if (k < lo) lo = k;
        if (k > hi) hi = k;
    }
    const uint64_t span = (uint64_t)hi - (uint64_t)lo;
    if (span == 0) {
        for (int64_t i = 0; i < n; ++i) order[i] = i;
        return;
    }
    if (span <= 0xFFFFFFFFULL && n <= 0xFFFFFFFFLL) {
        static thread_local std::vector<uint64_t> scratch;
        if ((int64_t)scratch.size() < n) scratch.resize((size_t)n);
#ifdef _OPENMP
        if (threads > 1 &&
            threaded_argsort(keys, order, n, lo, span, scratch.data(), threads))
            return;
#endif
        if (span <= 0xFFFFULL) {
            int64_t count[65536] = {};
            for (int64_t i = 0; i < n; ++i) {
                const uint64_t u = (uint64_t)keys[i] - (uint64_t)lo;
                count[u & 0xFFFFULL]++;
            }
            int64_t total = 0;
            for (int d = 0; d < 65536; ++d) {
                const int64_t c = count[d];
                count[d] = total;
                total += c;
            }
            for (int64_t i = 0; i < n; ++i) {
                const uint64_t u = (uint64_t)keys[i] - (uint64_t)lo;
                order[count[u & 0xFFFFULL]++] = i;
            }
            return;
        }
        int64_t count[65536] = {};
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t u = (uint64_t)keys[i] - (uint64_t)lo;
            count[u & 0xFFFFULL]++;
        }
        int64_t total = 0;
        for (int d = 0; d < 65536; ++d) {
            const int64_t c = count[d];
            count[d] = total;
            total += c;
        }
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t u = (uint64_t)keys[i] - (uint64_t)lo;
            const uint64_t packed = ((u >> 16) << 32) | (uint64_t)(uint32_t)i;
            scratch[(size_t)count[u & 0xFFFFULL]++] = packed;
        }
        int64_t high[65536] = {};
        for (int64_t i = 0; i < n; ++i)
            high[(scratch[(size_t)i] >> 32) & 0xFFFFULL]++;
        total = 0;
        for (int d = 0; d < 65536; ++d) {
            const int64_t c = high[d];
            high[d] = total;
            total += c;
        }
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t v = scratch[(size_t)i];
            const uint32_t index = (uint32_t)v;
            order[high[(v >> 32) & 0xFFFFULL]++] = (int64_t)index;
        }
        return;
    }
    // Generic path for wider spans: stable LSD passes of indices.
    std::vector<int64_t> a((size_t)n), b((size_t)n);
    for (int64_t i = 0; i < n; ++i) a[(size_t)i] = i;
    int64_t* src = a.data();
    int64_t* dst = b.data();
    for (int shift = 0;; shift += 16) {
        int64_t count[65536] = {};
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t u = (uint64_t)keys[src[i]] - (uint64_t)lo;
            count[(u >> shift) & 0xFFFFULL]++;
        }
        int64_t total = 0;
        for (int d = 0; d < 65536; ++d) {
            const int64_t c = count[d];
            count[d] = total;
            total += c;
        }
        for (int64_t i = 0; i < n; ++i) {
            const int64_t index = src[i];
            const uint64_t u = (uint64_t)keys[index] - (uint64_t)lo;
            dst[count[(u >> shift) & 0xFFFFULL]++] = index;
        }
        int64_t* swap = src;
        src = dst;
        dst = swap;
        if (shift >= 48 || (span >> (shift + 16)) == 0) break;
    }
    if (src != order) std::memcpy(order, src, (size_t)n * sizeof(int64_t));
}
