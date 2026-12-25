// Stable LSD radix argsort of 1D int64 keys, into int64 indices.
//
// Two 16-bit digits cover keys with a span up to 2**32 - 1 (the cell keys of the
// marker benchmarks): the first pass packs the remaining high digit and the
// marker index into one uint64, so the second pass reads its input sequentially
// instead of looking keys up at random. Wider spans fall back to a generic
// multi-pass sort of indices. A thread-local scratch buffer is reused across
// calls so a repeated sort allocates no large temporary.

#include <cstdint>
#include <cstring>
#include <vector>

extern "C" void radix_argsort(
    int64_t* keys, const int64_t* keys_shape,
    int64_t* order, const int64_t* order_shape) {
    (void)order_shape;
    const int64_t n = keys_shape[0];
    if (n <= 0) return;
    int64_t lo = keys[0], hi = keys[0];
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
