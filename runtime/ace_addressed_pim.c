#include "ace/Runtime/ace_addressed_pim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LEGACY_WINDOW_SIZE (64u << 20)
#define MAX_WINDOW_SIZE ACE_MAX_OPERAND_BYTES

/* CPU-only guests still use gem5's ROI and wall clock. Keep their tensor
 * arena in the cacheable heap, with no device MMIO or PIM timing. */
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
#define ACE_DEVICE_MMIO 1
#else
#define ACE_DEVICE_MMIO 0
#endif

_Static_assert(sizeof(size_t) >= 8, "addressed PIM requires 64-bit offsets");

static void require(int ok, const char *msg) {
    if (!ok) {
        fprintf(stderr, "addressed PIM error: %s\n", msg);
        abort();
    }
}

#if ACE_DEVICE_MMIO
static void reg_write(unsigned off, uint64_t val) {
    __asm__ __volatile__("sfence" ::: "memory");
    *(volatile uint64_t *)(uintptr_t)(ACE_DOORBELL_VA + off) = val;
    __asm__ __volatile__("mfence" ::: "memory");
}

static uint64_t completed(void) {
    return *(volatile uint64_t *)(uintptr_t)(ACE_DOORBELL_VA + 0x90);
}
#endif

static size_t offset(const ace_pim_device_t *d, const void *ptr, size_t bytes) {
    uintptr_t off = (uintptr_t)ptr - (uintptr_t)d->base;
    require(!(off & 1) && bytes && off < d->used && bytes <= d->used - off,
            "out of window");
    return off;
}

void *ace_addressed_alloc(ace_pim_device_t *d, size_t bytes) {
    size_t start = (d->used + 63) & ~(size_t)63;
    require(bytes && start <= d->window_bytes && bytes <= d->window_bytes - start,
            "PIM window exhausted");
    d->used = start + bytes;
    return d->base + start;
}

void ace_addressed_init(ace_pim_device_t *d, uint32_t mask, unsigned capacity) {
    ace_addressed_init_window(d, mask, capacity, 0);
}

void ace_addressed_init_window(ace_pim_device_t *d, uint32_t mask,
                               unsigned capacity, size_t window_bytes) {
    const size_t size = window_bytes ? window_bytes : LEGACY_WINDOW_SIZE;
    require(size <= MAX_WINDOW_SIZE && !(size % 4096), "invalid PIM window size");
    const size_t input = (size_t)capacity * sizeof(uint16_t);
    const size_t output = (size_t)capacity * sizeof(float);
    require((mask == 12 || mask == 15) && capacity && output <= size &&
            ((input + 63) & ~(size_t)63) <= size - output,
            "unsupported mask or vector size");
    *d = (ace_pim_device_t){.mask = mask, .vector_capacity = capacity,
                            .window_bytes = size};
#if ACE_DEVICE_MMIO
    d->base = (unsigned char *)(uintptr_t)(window_bytes ? 0x1000000000ULL : 0x50000000ULL);
    require(completed() == 0, "expected a fresh device");
#else
    d->base = aligned_alloc(64, size);
    require(d->base != NULL, "allocation failed");
#endif
    d->x = ace_addressed_alloc(d, input);
    d->y = ace_addressed_alloc(d, output);
}

void ace_addressed_destroy(ace_pim_device_t *d) {
    require(!d->pending && d->completed == d->submitted, "unfinished GEMV");
#if !ACE_DEVICE_MMIO
    free(d->base);
#endif
    *d = (ace_pim_device_t){0};
}

void ace_addressed_publish(ace_pim_device_t *d, ace_pim_cache_t *p,
                           uint64_t owner, unsigned rows) {
    require(!d->pending && owner && (!p->owner || owner == p->owner) &&
            rows > p->rows && rows <= p->stride && !(p->stride % 2) &&
            p->width && !(p->width % 32) &&
            p->width <= d->window_bytes / 2 / p->stride, "invalid KV publication");
    size_t bytes = (size_t)p->stride * p->width * 2;
    size_t k = offset(d, p->k, bytes), v = offset(d, p->v, bytes);
    require(k + bytes <= v || v + bytes <= k, "overlapping KV");
#if ACE_DEVICE_MMIO
    reg_write(0x60, k);
    reg_write(0x68, v);
    reg_write(0x70, rows);
    reg_write(0x80, owner);
    reg_write(0x88, ((uint64_t)p->width << 32) | p->stride);
#endif
    p->owner = owner;
    p->rows = rows;
}

void ace_addressed_release(ace_pim_device_t *d, ace_pim_cache_t *p) {
    require(!d->pending && p->owner, "release of inactive or busy slot");
#if ACE_DEVICE_MMIO
    reg_write(0x98, p->owner);
#endif
    p->owner = 0;
    p->rows = 0;
}

#if ACE_CPU_ONLY && !defined(ACE_HOST_REFERENCE)
/* Each panel holds 32 outputs, with consecutive K rows interleaved in pairs.
 * Stream each panel once. Keep FP32 additions in increasing K order even
 * when the compiler vectorizes the independent columns. PV may have an odd
 * number of visible tokens, so never consume the next (unpublished) row. */
static void cpu_panel_product(const uint16_t *x, const uint16_t *weights,
                              unsigned stride, unsigned k, unsigned n, float *y) {
    for (unsigned j = 0; j < n; j += 32) {
        const uint16_t *pair = weights + (size_t)j * stride;
        float acc[32] = {0};
        for (unsigned i = 0; i + 1 < k; i += 2, pair += 64) {
            const float a = ace_bf16_to_fp32(x[i]), b = ace_bf16_to_fp32(x[i+1]);
            for (unsigned c = 0; c < 32; ++c) {
                acc[c] += a * ace_bf16_to_fp32(pair[2*c]);
                acc[c] += b * ace_bf16_to_fp32(pair[2*c+1]);
            }
        }
        if (k % 2) {
            const float a = ace_bf16_to_fp32(x[k-1]);
            for (unsigned c = 0; c < 32; ++c)
                acc[c] += a * ace_bf16_to_fp32(pair[2*c]);
        }
        memcpy(y+j, acc, sizeof(acc));
    }
}
#endif

void ace_addressed_submit(ace_pim_device_t *d, uint64_t owner, enum ace_pim_op op,
                          const uint16_t *x, const uint16_t *matrix,
                          unsigned k, unsigned n, const ace_pim_cache_t *p,
                          unsigned col) {
    require(!d->pending && owner && k && n && k <= d->vector_capacity &&
            n <= d->vector_capacity && x, "invalid/busy GEMV");
    size_t elems = (size_t)k * n;
    if (op == ACE_QK || op == ACE_PV) {
        unsigned width = op == ACE_QK ? k : n;
        require(p && p->owner == owner && p->rows == (op == ACE_QK ? n : k) &&
                width <= p->width && col <= p->width - width &&
                matrix == (op == ACE_QK ? p->k : p->v), "stale KV dependency");
        elems = (size_t)p->stride * p->width;
    } else {
        require((op == ACE_GEMV || (op == ACE_PANEL_GEMV && !(k%2) && !(n%32)))
                && !p && !col, "invalid GEMV layout");
    }
    require(elems <= d->window_bytes / 2, "matrix exceeds PIM window");
    size_t weight = offset(d, matrix, elems * 2);
    /* A CPU call consumes x synchronously. The split submit/wait API still
     * retains the result until its consumer and counts logical operations. */
#if !ACE_CPU_ONLY || defined(ACE_HOST_REFERENCE)
    memcpy(d->x, x, (size_t)k * sizeof(*x));
    x = d->x;
#endif
    d->pending = n;
    ++d->submitted;
#if ACE_DEVICE_MMIO
    reg_write(0x60, offset(d, d->x, (size_t)k * sizeof(*d->x)));
    reg_write(0x68, weight);
    reg_write(0x70, offset(d, d->y, (size_t)n * sizeof(*d->y)));
    reg_write(0x78, ((uint64_t)col << 8) | op);
    reg_write(0x80, owner);
    ace_pim_submit_async(1, n, k, d->mask, 3, 1, 0);
#else
    (void)weight;
#if ACE_CPU_ONLY && !defined(ACE_HOST_REFERENCE)
    if (op == ACE_PANEL_GEMV || (op == ACE_PV && !(col%32) && !(n%32))) {
        const unsigned stride = op == ACE_PANEL_GEMV ? k : p->stride;
        cpu_panel_product(x, matrix+(size_t)col*stride, stride, k, n, d->y);
        return;
    }
#endif
    /* Ordered FP32 reduction with sequential matrix reads for the
     * single-copy functional backend. SDE retains the column-wise path. */
#ifdef ACE_HOST_REFERENCE
    if (op == ACE_GEMV) {
        memset(d->y, 0, (size_t)n * sizeof(*d->y));
        for (unsigned i = 0; i < k; ++i) {
            const float value = ace_bf16_to_fp32(d->x[i]);
            for (unsigned j = 0; j < n; ++j)
                d->y[j] += value * ace_bf16_to_fp32(matrix[(size_t)i*n+j]);
        }
        return;
    }
#endif
    for (unsigned j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (unsigned i = 0; i < k; ++i) {
            size_t idx = op == ACE_QK ? ace_panel32_index(p->stride, j, col + i) :
                         op == ACE_PV ? ace_panel32_index(p->stride, i, col + j) :
                         op == ACE_PANEL_GEMV ? ace_panel32_index(k, i, j) :
                         (size_t)i * n + j;
            acc += ace_bf16_to_fp32(x[i]) * ace_bf16_to_fp32(matrix[idx]);
        }
        d->y[j] = acc;
    }
#endif
}

void ace_addressed_wait(ace_pim_device_t *d, float *out, unsigned n) {
    require(n && n == d->pending && out, "unexpected completion");
#if ACE_DEVICE_MMIO
    ace_pim_wait_channels(d->mask);
    require(completed() == d->submitted, "doorbell did not acknowledge GEMV");
#endif
    memcpy(out, d->y, (size_t)n * sizeof(*out));
    d->pending = 0;
    ++d->completed;
}
