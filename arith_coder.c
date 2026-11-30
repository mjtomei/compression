/*
 * Exact 32-bit state / 28-bit frequency Witten-Neal-Cleary Arithmetic Coder.
 *
 * Invariants:
 *   STATE_BITS = 32  => FULL = 2^32, HALF = 2^31, QUARTER = 2^30
 *   FREQ_BITS  = 28  => TOTAL = 2^28 = 268,435,456
 *   After renormalization, range = high - low + 1 > QUARTER = 2^30.
 *   Max product: range * TOTAL <= 2^32 * 2^28 = 2^60 < 2^64 (no uint64 overflow).
 *   Min sub-interval for freq >= 1: floor((2^30 + 1) * 1 / 2^28) = 4 >= 1 (no collapse).
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define STATE_BITS 32
#define FULL       (1ULL << STATE_BITS)
#define HALF       (1ULL << (STATE_BITS - 1))
#define QUARTER    (1ULL << (STATE_BITS - 2))
#define MASK       (FULL - 1ULL)

#define FREQ_BITS  28
#define TOTAL_FREQ (1ULL << FREQ_BITS)

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t byte_len;
    uint8_t cur_byte;
    int bit_pos;
} BitWriter;

static void bw_init(BitWriter *bw, size_t init_cap) {
    bw->cap = init_cap > 64 ? init_cap : 64;
    bw->buf = (uint8_t *)malloc(bw->cap);
    bw->byte_len = 0;
    bw->cur_byte = 0;
    bw->bit_pos = 0;
}

static inline void bw_put_bit(BitWriter *bw, int bit) {
    bw->cur_byte = (uint8_t)((bw->cur_byte << 1) | (bit & 1));
    bw->bit_pos++;
    if (bw->bit_pos == 8) {
        if (bw->byte_len >= bw->cap) {
            bw->cap *= 2;
            bw->buf = (uint8_t *)realloc(bw->buf, bw->cap);
        }
        bw->buf[bw->byte_len++] = bw->cur_byte;
        bw->cur_byte = 0;
        bw->bit_pos = 0;
    }
}

static void bw_finish(BitWriter *bw) {
    if (bw->bit_pos > 0) {
        bw->cur_byte <<= (8 - bw->bit_pos);
        if (bw->byte_len >= bw->cap) {
            bw->cap *= 2;
            bw->buf = (uint8_t *)realloc(bw->buf, bw->cap);
        }
        bw->buf[bw->byte_len++] = bw->cur_byte;
        bw->cur_byte = 0;
        bw->bit_pos = 0;
    }
}

static inline void emit_with_pending(BitWriter *bw, int bit, uint64_t *pending) {
    bw_put_bit(bw, bit);
    uint64_t p = *pending;
    int inv = bit ^ 1;
    while (p > 0) {
        bw_put_bit(bw, inv);
        p--;
    }
    *pending = 0;
}

/*
 * Encode `n` symbols given their precomputed integer CDF bounds [lo_freq[i], hi_freq[i])
 * in [0, TOTAL_FREQ], with hi_freq[i] > lo_freq[i].
 *
 * Returns newly malloc'd buffer via *out_buf and byte length via *out_len.
 * Caller must free via ac_free().
 */
int ac_encode_intervals(
    const uint32_t *lo_freqs,
    const uint32_t *hi_freqs,
    size_t n,
    uint8_t **out_buf,
    size_t *out_len
) {
    BitWriter bw;
    bw_init(&bw, n / 2 + 64);

    uint64_t low = 0;
    uint64_t high = MASK;
    uint64_t pending = 0;

    for (size_t i = 0; i < n; i++) {
        uint64_t lf = (uint64_t)lo_freqs[i];
        uint64_t hf = (uint64_t)hi_freqs[i];
        if (hf <= lf || hf > TOTAL_FREQ) {
            free(bw.buf);
            return -1;
        }
        uint64_t range = high - low + 1ULL;
        high = low + (range * hf) / TOTAL_FREQ - 1ULL;
        low  = low + (range * lf) / TOTAL_FREQ;

        for (;;) {
            if (high < HALF) {
                emit_with_pending(&bw, 0, &pending);
            } else if (low >= HALF) {
                emit_with_pending(&bw, 1, &pending);
                low  -= HALF;
                high -= HALF;
            } else if (low >= QUARTER && high < 3ULL * QUARTER) {
                pending++;
                low  -= QUARTER;
                high -= QUARTER;
            } else {
                break;
            }
            low  = (low << 1) & MASK;
            high = ((high << 1) | 1ULL) & MASK;
        }
    }

    /* Flush final state */
    pending++;
    if (low < QUARTER) {
        emit_with_pending(&bw, 0, &pending);
    } else {
        emit_with_pending(&bw, 1, &pending);
    }
    bw_finish(&bw);

    *out_buf = bw.buf;
    *out_len = bw.byte_len;
    return 0;
}

void ac_free(uint8_t *buf) {
    free(buf);
}

/* Stateful decoder for step-by-step decoding (including autoregressive LLM decoding). */
typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t byte_pos;
    int bit_pos;
    uint64_t low;
    uint64_t high;
    uint64_t value;
} ACDecoder;

static inline uint64_t br_get_bit(ACDecoder *dec) {
    if (dec->byte_pos >= dec->len) return 0ULL;
    uint64_t bit = (dec->buf[dec->byte_pos] >> (7 - dec->bit_pos)) & 1ULL;
    dec->bit_pos++;
    if (dec->bit_pos == 8) {
        dec->bit_pos = 0;
        dec->byte_pos++;
    }
    return bit;
}

ACDecoder *ac_decoder_create(const uint8_t *buf, size_t len) {
    ACDecoder *dec = (ACDecoder *)malloc(sizeof(ACDecoder));
    dec->buf = buf;
    dec->len = len;
    dec->byte_pos = 0;
    dec->bit_pos = 0;
    dec->low = 0;
    dec->high = MASK;
    dec->value = 0;
    for (int i = 0; i < STATE_BITS; i++) {
        dec->value = (dec->value << 1) | br_get_bit(dec);
    }
    return dec;
}

void ac_decoder_destroy(ACDecoder *dec) {
    free(dec);
}

/*
 * Return the scaled cumulative frequency target in [0, TOTAL_FREQ - 1]
 * such that the encoded symbol k satisfies:
 *   low + (range * cdf[k]) / TOTAL_FREQ <= value < low + (range * cdf[k+1]) / TOTAL_FREQ
 * Wait: because of integer division, the exact threshold is:
 *   scaled = ((value - low + 1) * TOTAL_FREQ - 1) / range
 * which guarantees:
 *   cdf[k] <= scaled < cdf[k+1]
 * <=> (range * cdf[k]) / TOTAL_FREQ <= value - low < (range * cdf[k+1]) / TOTAL_FREQ
 */
uint32_t ac_decoder_get_target(ACDecoder *dec) {
    uint64_t range = dec->high - dec->low + 1ULL;
    uint64_t offset = dec->value - dec->low;
    /* Use __uint128_t to avoid any overflow in (offset + 1) * TOTAL_FREQ */
    unsigned __int128 num = ((unsigned __int128)(offset + 1ULL) * (unsigned __int128)TOTAL_FREQ) - 1;
    uint64_t scaled = (uint64_t)(num / (unsigned __int128)range);
    if (scaled >= TOTAL_FREQ) scaled = TOTAL_FREQ - 1ULL;
    return (uint32_t)scaled;
}

/* Advance decoder state given the decoded symbol's [lo_freq, hi_freq). */
void ac_decoder_advance(ACDecoder *dec, uint32_t lo_freq, uint32_t hi_freq) {
    uint64_t range = dec->high - dec->low + 1ULL;
    dec->high = dec->low + (range * (uint64_t)hi_freq) / TOTAL_FREQ - 1ULL;
    dec->low  = dec->low + (range * (uint64_t)lo_freq) / TOTAL_FREQ;

    for (;;) {
        if (dec->high < HALF) {
            /* nothing */
        } else if (dec->low >= HALF) {
            dec->value -= HALF;
            dec->low   -= HALF;
            dec->high  -= HALF;
        } else if (dec->low >= QUARTER && dec->high < 3ULL * QUARTER) {
            dec->value -= QUARTER;
            dec->low   -= QUARTER;
            dec->high  -= QUARTER;
        } else {
            break;
        }
        dec->low   = (dec->low << 1) & MASK;
        dec->high  = ((dec->high << 1) | 1ULL) & MASK;
        dec->value = ((dec->value << 1) | br_get_bit(dec)) & MASK;
    }
}

/*
 * Fast batch decode given precomputed cdf table for a step (cdf has length vocab_size + 1,
 * monotonically increasing from 0 to TOTAL_FREQ). Binary searches for symbol, advances state,
 * and returns decoded symbol index.
 */
int32_t ac_decoder_decode_from_cdf(ACDecoder *dec, const uint32_t *cdf, int32_t vocab_size) {
    uint32_t target = ac_decoder_get_target(dec);
    int32_t lo = 0, hi = vocab_size;
    while (lo + 1 < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (cdf[mid] <= target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    ac_decoder_advance(dec, cdf[lo], cdf[lo + 1]);
    return lo;
}
