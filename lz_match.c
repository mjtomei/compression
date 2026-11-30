/*
 * Hardware-exact, strictly causal 1-byte/cycle LZ77 match-feature extractor.
 *
 * Models a tiny 6 KB on-chip BRAM block (4 KB block history + 1024-entry x 16-bit
 * direct-mapped 3-byte hash table). Resets cleanly at every 4 KB block boundary
 * so blocks remain 100% independent for random-access filesystem reads.
 *
 * At each byte t (strictly before observing b[t]):
 *   - If the active match pointer or 3-byte hash table points to prev < t with
 *     exact preceding 3-byte match, emits:
 *       match_pred[t] = b[prev]  (predicted next byte, 0..255)
 *       match_len[t]  = 1..15    (current streak / match confidence bucket)
 *   - Otherwise match_len[t] = 0, match_pred[t] = 0.
 *   - Updates hash table with current position t after observing b[t].
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define HT_SIZE 1024
#define HT_MASK (HT_SIZE - 1)

void extract_lz_features_blocks(
    const uint8_t *data,
    size_t len,
    size_t block_size,
    uint8_t *out_pred,
    uint8_t *out_mlen
) {
    int32_t ht[HT_SIZE];
    int32_t ht4[HT_SIZE];

    for (size_t blk_start = 0; blk_start < len; blk_start += block_size) {
        size_t n = len - blk_start;
        if (n > block_size) n = block_size;
        const uint8_t *b = data + blk_start;
        uint8_t *pred = out_pred + blk_start;
        uint8_t *mlen = out_mlen + blk_start;

        for (int i = 0; i < HT_SIZE; i++) {
            ht[i] = -1;
            ht4[i] = -1;
        }

        int32_t active_pos = -1;
        int32_t streak = 0;

        for (size_t t = 0; t < n; t++) {
            uint8_t p = 0;
            uint8_t m = 0;

            /* 1. Continue active match if valid */
            if (active_pos >= 0 && (size_t)active_pos < t) {
                p = b[active_pos];
                m = (uint8_t)(streak > 15 ? 15 : (streak < 1 ? 1 : streak));
            } else {
                /* 2. Check 4-byte hash first, then 3-byte hash */
                int32_t cand = -1;
                if (t >= 4) {
                    uint32_t h4 = ((((uint32_t)b[t-4] * 131u + b[t-3]) * 131u + b[t-2]) * 131u + b[t-1]) & HT_MASK;
                    int32_t prev = ht4[h4];
                    if (prev >= 4 && (size_t)prev < t &&
                        b[prev-4] == b[t-4] && b[prev-3] == b[t-3] &&
                        b[prev-2] == b[t-2] && b[prev-1] == b[t-1]) {
                        cand = prev;
                        m = 4;
                    }
                }
                if (cand < 0 && t >= 3) {
                    uint32_t h3 = (((uint32_t)b[t-3] * 131u + b[t-2]) * 131u + b[t-1]) & HT_MASK;
                    int32_t prev = ht[h3];
                    if (prev >= 3 && (size_t)prev < t &&
                        b[prev-3] == b[t-3] && b[prev-2] == b[t-2] && b[prev-1] == b[t-1]) {
                        cand = prev;
                        m = 3;
                    }
                }
                if (cand >= 0) {
                    p = b[cand];
                    active_pos = cand;
                    streak = m;
                }
            }

            pred[t] = p;
            mlen[t] = m;

            /* Now observe true b[t] and update state */
            if (active_pos >= 0 && b[active_pos] == b[t]) {
                active_pos++;
                streak++;
            } else {
                active_pos = -1;
                streak = 0;
            }
            if (t >= 3) {
                uint32_t h3 = (((uint32_t)b[t-3] * 131u + b[t-2]) * 131u + b[t-1]) & HT_MASK;
                ht[h3] = (int32_t)t;
            }
            if (t >= 4) {
                uint32_t h4 = ((((uint32_t)b[t-4] * 131u + b[t-3]) * 131u + b[t-2]) * 131u + b[t-1]) & HT_MASK;
                ht4[h4] = (int32_t)t;
            }
        }
    }
}

/*
 * Hardware-exact multi-order context hashes computed in 1 cycle using simple
 * shift/XOR/multiply (zero future leakage, resets per 4 KB block).
 * Produces `n_hashes` integer hash indices per byte position.
 *
 * Hash channels:
 *   0: order-1  (b[t-1])                    mod 256
 *   1: order-2  (b[t-2], b[t-1])            mod mask[1]
 *   2: order-3  (b[t-3..t-1])               mod mask[2]
 *   3: order-4  (b[t-4..t-1])               mod mask[3]
 *   4: order-6  (b[t-6..t-1])               mod mask[4]
 *   5: skip-1,3 (b[t-1], b[t-3])            mod mask[5]
 *   6: word-hash (rolling hash since space/punct/newline) mod mask[6]
 *   7: order-8  (b[t-8..t-1])               mod mask[7]
 */
void extract_context_hashes_blocks(
    const uint8_t *data,
    size_t len,
    size_t block_size,
    const uint32_t *masks,
    int32_t *out_hashes  /* shape [len, 8] row-major */
) {
    for (size_t blk_start = 0; blk_start < len; blk_start += block_size) {
        size_t n = len - blk_start;
        if (n > block_size) n = block_size;
        const uint8_t *b = data + blk_start;
        int32_t *h_out = out_hashes + blk_start * 8;

        uint32_t word_h = 0;
        for (size_t t = 0; t < n; t++) {
            uint32_t b1 = t >= 1 ? b[t-1] : 0;
            uint32_t b2 = t >= 2 ? b[t-2] : 0;
            uint32_t b3 = t >= 3 ? b[t-3] : 0;
            uint32_t b4 = t >= 4 ? b[t-4] : 0;
            uint32_t b5 = t >= 5 ? b[t-5] : 0;
            uint32_t b6 = t >= 6 ? b[t-6] : 0;
            uint32_t b7 = t >= 7 ? b[t-7] : 0;
            uint32_t b8 = t >= 8 ? b[t-8] : 0;

            uint32_t h0 = b1 & masks[0];
            uint32_t h1 = (b2 * 257u ^ b1) & masks[1];
            uint32_t h2 = ((b3 * 131u + b2) * 131u + b1) & masks[2];
            uint32_t h3 = ((((b4 * 131u + b3) * 131u + b2) * 131u + b1) * 2654435761u >> 12) & masks[3];
            uint32_t h4 = ((((((b6 * 131u + b5) * 131u + b4) * 131u + b3) * 131u + b2) * 131u + b1) * 2654435761u >> 12) & masks[4];
            uint32_t h5 = ((b3 * 257u + b1) * 2654435761u >> 12) & masks[5];
            uint32_t h6 = (word_h * 2654435761u >> 12) & masks[6];
            uint32_t h7 = ((((((((b8 * 131u + b7) * 131u + b6) * 131u + b5) * 131u + b4) * 131u + b3) * 131u + b2) * 131u + b1) * 2654435761u >> 12) & masks[7];

            int32_t *row = h_out + t * 8;
            row[0] = (int32_t)h0;
            row[1] = (int32_t)h1;
            row[2] = (int32_t)h2;
            row[3] = (int32_t)h3;
            row[4] = (int32_t)h4;
            row[5] = (int32_t)h5;
            row[6] = (int32_t)h6;
            row[7] = (int32_t)h7;

            /* Update rolling word hash with true b[t] */
            uint8_t c = b[t];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
                word_h = word_h * 131u + c;
            } else {
                word_h = (uint32_t)c * 31u;
            }
        }
    }
}
