/*
 * Exact Lossless Hardware Cache-Line Compression Baselines (64 B & 128 B)
 * 100% bit-exact round-trip verified (encode -> decode -> memcmp == 0)
 *
 * Implements:
 *   1. BDI    (Base-Delta-Immediate — Pekhimenko et al., PACT '12, 2-base Zero+Dynamic)
 *   2. FPC    (Frequent Pattern Compression — Alameldeen & Wood, ISCA '04)
 *   3. BPC    (Bit-Plane Compression — Kim et al., ISCA '16, Delta + DBP + DBX)
 *   4. C-Pack (Chen et al., IEEE TVLSI '10, 16-entry 32-bit dynamic dictionary)
 *   5. LZ4    (Raw LZ4 block token format + 1-bit uncompressed bypass)
 *
 * Every *_bench_block() returns exact compressed bit count (including all framing/mode bits)
 * or -1 on any round-trip verification failure.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ===================== Minimal Exact BitWriter / BitReader ===================== */
typedef struct {
    uint8_t *buf;
    int bitpos;
    int cap_bits;
} BitWriter;

static inline void bw_init(BitWriter *bw, uint8_t *buf, int cap_bytes) {
    bw->buf = buf;
    bw->bitpos = 0;
    bw->cap_bits = cap_bytes * 8;
    memset(buf, 0, (size_t)cap_bytes);
}

static inline void bw_put(BitWriter *bw, uint64_t val, int nbits) {
    for (int i = nbits - 1; i >= 0; --i) {
        if (bw->bitpos < bw->cap_bits) {
            if ((val >> i) & 1ULL) {
                bw->buf[bw->bitpos >> 3] |= (uint8_t)(1u << (7 - (bw->bitpos & 7)));
            }
        }
        bw->bitpos++;
    }
}

typedef struct {
    const uint8_t *buf;
    int bitpos;
} BitReader;

static inline void br_init(BitReader *br, const uint8_t *buf) {
    br->buf = buf;
    br->bitpos = 0;
}

static inline uint64_t br_get(BitReader *br, int nbits) {
    uint64_t v = 0;
    for (int i = 0; i < nbits; ++i) {
        uint8_t b = (br->buf[br->bitpos >> 3] >> (7 - (br->bitpos & 7))) & 1u;
        v = (v << 1) | (uint64_t)b;
        br->bitpos++;
    }
    return v;
}

static inline uint16_t rd16(const uint8_t *p) {
    uint16_t v; memcpy(&v, p, 2); return v;
}
static inline uint32_t rd32(const uint8_t *p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}
static inline uint64_t rd64(const uint8_t *p) {
    uint64_t v; memcpy(&v, p, 8); return v;
}
static inline void wr16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static inline void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static inline int fits_signed(int64_t v, int nbits) {
    int64_t lo = -(1LL << (nbits - 1));
    int64_t hi = (1LL << (nbits - 1)) - 1;
    return v >= lo && v <= hi;
}

static inline int64_t sext64(uint64_t v, int nbits) {
    int sh = 64 - nbits;
    return (int64_t)(v << sh) >> sh;
}

/* ===============================================================================
 * 1. BDI (Base-Delta-Immediate — Pekhimenko et al., PACT '12)
 * Modes (4-bit header):
 *   0: All zeros
 *   1: Repeated 8-byte word (8 B)
 *   2: Base8 + Delta1 (2-base: 0 + first non-zero base; 1-bit/word base mask + 8B base + N/8 * 1B)
 *   3: Base8 + Delta2
 *   4: Base8 + Delta4
 *   5: Base4 + Delta1
 *   6: Base4 + Delta2
 *   7: Base2 + Delta1
 *   8: Base8 + Delta1 (single base = word[0], no zero-mask overhead)
 *   9: Base8 + Delta2 (single base)
 *  10: Base4 + Delta1 (single base)
 *  11: Base4 + Delta2 (single base)
 *  12: Base2 + Delta1 (single base)
 *  15: Uncompressed
 * =============================================================================== */
static int bdi_try_encode(const uint8_t *in, int nbytes, int mode, uint8_t *out_buf, int cap) {
    BitWriter bw;
    bw_init(&bw, out_buf, cap);
    bw_put(&bw, (uint64_t)mode, 4);

    if (mode == 0) {
        for (int i = 0; i < nbytes; ++i) if (in[i] != 0) return -1;
        return bw.bitpos;
    }
    if (mode == 1) {
        uint64_t w0 = rd64(in);
        for (int i = 8; i < nbytes; i += 8) if (rd64(in + i) != w0) return -1;
        bw_put(&bw, w0, 64);
        return bw.bitpos;
    }
    if (mode == 15) {
        for (int i = 0; i < nbytes; ++i) bw_put(&bw, in[i], 8);
        return bw.bitpos;
    }

    int k = 8, d = 1, two_base = 0;
    switch (mode) {
        case 2:  k = 8; d = 1; two_base = 1; break;
        case 3:  k = 8; d = 2; two_base = 1; break;
        case 4:  k = 8; d = 4; two_base = 1; break;
        case 5:  k = 4; d = 1; two_base = 1; break;
        case 6:  k = 4; d = 2; two_base = 1; break;
        case 7:  k = 2; d = 1; two_base = 1; break;
        case 8:  k = 8; d = 1; two_base = 0; break;
        case 9:  k = 8; d = 2; two_base = 0; break;
        case 10: k = 4; d = 1; two_base = 0; break;
        case 11: k = 4; d = 2; two_base = 0; break;
        case 12: k = 2; d = 1; two_base = 0; break;
        default: return -1;
    }

    int nwords = nbytes / k;
    int dbits = d * 8;
    uint64_t vals[128];
    for (int i = 0; i < nwords; ++i) {
        if (k == 8) vals[i] = rd64(in + i * 8);
        else if (k == 4) vals[i] = rd32(in + i * 4);
        else vals[i] = rd16(in + i * 2);
    }

    uint64_t base = 0;
    if (!two_base) {
        base = vals[0];
        bw_put(&bw, base, k * 8);
        for (int i = 1; i < nwords; ++i) {
            uint64_t diff_u = vals[i] - base;
            int64_t diff = (k == 8) ? (int64_t)diff_u :
                           (k == 4) ? (int64_t)(int32_t)diff_u :
                                      (int64_t)(int16_t)diff_u;
            if (!fits_signed(diff, dbits)) return -1;
            bw_put(&bw, (uint64_t)diff & ((1ULL << dbits) - 1ULL), dbits);
        }
        return bw.bitpos;
    } else {
        /* 2-base: Base0 = 0, Base1 = first word that does NOT fit delta from 0 */
        int found = 0;
        for (int i = 0; i < nwords; ++i) {
            int64_t s0 = (k == 8) ? (int64_t)vals[i] :
                         (k == 4) ? (int64_t)(int32_t)vals[i] :
                                    (int64_t)(int16_t)vals[i];
            if (!fits_signed(s0, dbits)) {
                base = vals[i];
                found = 1;
                break;
            }
        }
        if (!found) base = 0;
        uint8_t bmask[128];
        uint64_t deltas[128];
        for (int i = 0; i < nwords; ++i) {
            int64_t s0 = (k == 8) ? (int64_t)vals[i] :
                         (k == 4) ? (int64_t)(int32_t)vals[i] :
                                    (int64_t)(int16_t)vals[i];
            if (fits_signed(s0, dbits)) {
                bmask[i] = 0;
                deltas[i] = (uint64_t)s0 & ((1ULL << dbits) - 1ULL);
            } else {
                uint64_t diff_u = vals[i] - base;
                int64_t diff = (k == 8) ? (int64_t)diff_u :
                               (k == 4) ? (int64_t)(int32_t)diff_u :
                                          (int64_t)(int16_t)diff_u;
                if (!fits_signed(diff, dbits)) return -1;
                bmask[i] = 1;
                deltas[i] = (uint64_t)diff & ((1ULL << dbits) - 1ULL);
            }
        }
        bw_put(&bw, base, k * 8);
        for (int i = 0; i < nwords; ++i) bw_put(&bw, bmask[i], 1);
        for (int i = 0; i < nwords; ++i) bw_put(&bw, deltas[i], dbits);
        return bw.bitpos;
    }
}

static void bdi_decode(const uint8_t *enc, int nbytes, uint8_t *out) {
    BitReader br;
    br_init(&br, enc);
    int mode = (int)br_get(&br, 4);
    if (mode == 0) {
        memset(out, 0, (size_t)nbytes);
        return;
    }
    if (mode == 1) {
        uint64_t w0 = br_get(&br, 64);
        for (int i = 0; i < nbytes; i += 8) wr64(out + i, w0);
        return;
    }
    if (mode == 15) {
        for (int i = 0; i < nbytes; ++i) out[i] = (uint8_t)br_get(&br, 8);
        return;
    }
    int k = 8, d = 1, two_base = 0;
    switch (mode) {
        case 2:  k = 8; d = 1; two_base = 1; break;
        case 3:  k = 8; d = 2; two_base = 1; break;
        case 4:  k = 8; d = 4; two_base = 1; break;
        case 5:  k = 4; d = 1; two_base = 1; break;
        case 6:  k = 4; d = 2; two_base = 1; break;
        case 7:  k = 2; d = 1; two_base = 1; break;
        case 8:  k = 8; d = 1; two_base = 0; break;
        case 9:  k = 8; d = 2; two_base = 0; break;
        case 10: k = 4; d = 1; two_base = 0; break;
        case 11: k = 4; d = 2; two_base = 0; break;
        case 12: k = 2; d = 1; two_base = 0; break;
    }
    int nwords = nbytes / k;
    int dbits = d * 8;
    uint64_t base = br_get(&br, k * 8);
    if (!two_base) {
        for (int i = 0; i < nwords; ++i) {
            uint64_t v = (i == 0) ? base : (base + (uint64_t)sext64(br_get(&br, dbits), dbits));
            if (k == 8) wr64(out + i * 8, v);
            else if (k == 4) wr32(out + i * 4, (uint32_t)v);
            else wr16(out + i * 2, (uint16_t)v);
        }
    } else {
        uint8_t bmask[128];
        for (int i = 0; i < nwords; ++i) bmask[i] = (uint8_t)br_get(&br, 1);
        for (int i = 0; i < nwords; ++i) {
            uint64_t b = bmask[i] ? base : 0ULL;
            uint64_t v = b + (uint64_t)sext64(br_get(&br, dbits), dbits);
            if (k == 8) wr64(out + i * 8, v);
            else if (k == 4) wr32(out + i * 4, (uint32_t)v);
            else wr16(out + i * 2, (uint16_t)v);
        }
    }
}

int bdi_bench_line(const uint8_t *in, int nbytes) {
    uint8_t best_buf[512], tmp_buf[512], dec[256];
    const int modes[] = {0, 1, 8, 2, 10, 5, 9, 3, 12, 7, 11, 6, 4, 15};
    int nmodes = (int)(sizeof(modes) / sizeof(modes[0]));
    int best_bits = 1 << 30;
    for (int m = 0; m < nmodes; ++m) {
        int bits = bdi_try_encode(in, nbytes, modes[m], tmp_buf, sizeof(tmp_buf));
        if (bits > 0 && bits < best_bits) {
            best_bits = bits;
            memcpy(best_buf, tmp_buf, (size_t)((bits + 7) >> 3));
        }
    }
    bdi_decode(best_buf, nbytes, dec);
    if (memcmp(in, dec, (size_t)nbytes) != 0) return -1;
    return best_bits;
}

/* ===============================================================================
 * 2. FPC (Frequent Pattern Compression — Alameldeen & Wood, ISCA '04)
 * 1-bit uncompressed line bypass + per-32b-word 3-bit prefix codes
 * =============================================================================== */
int fpc_bench_line(const uint8_t *in, int nbytes) {
    uint8_t buf[512], dec[256];
    BitWriter bw;
    bw_init(&bw, buf, sizeof(buf));
    bw_put(&bw, 1, 1); /* 1 = compressed */

    int nwords = nbytes / 4;
    int i = 0;
    while (i < nwords) {
        uint32_t w = rd32(in + i * 4);
        if (w == 0) {
            int run = 1;
            while (i + run < nwords && run < 8 && rd32(in + (i + run) * 4) == 0) run++;
            bw_put(&bw, 0, 3);
            bw_put(&bw, (uint64_t)(run - 1), 3);
            i += run;
            continue;
        }
        int32_t sw = (int32_t)w;
        uint16_t lo16 = (uint16_t)(w & 0xFFFFu);
        uint16_t hi16 = (uint16_t)(w >> 16);
        uint8_t b0 = (uint8_t)(w & 0xFFu);
        if (sw >= -8 && sw <= 7) {
            bw_put(&bw, 1, 3);
            bw_put(&bw, (uint64_t)(w & 0xFu), 4);
        } else if (sw >= -128 && sw <= 127) {
            bw_put(&bw, 2, 3);
            bw_put(&bw, (uint64_t)(w & 0xFFu), 8);
        } else if (sw >= -32768 && sw <= 32767) {
            bw_put(&bw, 3, 3);
            bw_put(&bw, (uint64_t)lo16, 16);
        } else if (lo16 == 0) {
            bw_put(&bw, 4, 3);
            bw_put(&bw, (uint64_t)hi16, 16);
        } else if ((int16_t)lo16 >= -128 && (int16_t)lo16 <= 127 &&
                   (int16_t)hi16 >= -128 && (int16_t)hi16 <= 127) {
            bw_put(&bw, 5, 3);
            bw_put(&bw, (uint64_t)(hi16 & 0xFFu), 8);
            bw_put(&bw, (uint64_t)(lo16 & 0xFFu), 8);
        } else if (w == ((uint32_t)b0 * 0x01010101u)) {
            bw_put(&bw, 6, 3);
            bw_put(&bw, (uint64_t)b0, 8);
        } else {
            bw_put(&bw, 7, 3);
            bw_put(&bw, (uint64_t)w, 32);
        }
        i++;
    }

    int raw_bits = nbytes * 8 + 1;
    if (bw.bitpos >= raw_bits) {
        bw_init(&bw, buf, sizeof(buf));
        bw_put(&bw, 0, 1); /* 0 = raw bypass */
        for (int j = 0; j < nbytes; ++j) bw_put(&bw, in[j], 8);
    }

    /* Bit-exact decode verification */
    BitReader br;
    br_init(&br, buf);
    int comp = (int)br_get(&br, 1);
    if (!comp) {
        for (int j = 0; j < nbytes; ++j) dec[j] = (uint8_t)br_get(&br, 8);
    } else {
        int idx = 0;
        while (idx < nwords) {
            int pfx = (int)br_get(&br, 3);
            if (pfx == 0) {
                int run = (int)br_get(&br, 3) + 1;
                for (int r = 0; r < run; ++r) wr32(dec + (idx++) * 4, 0u);
            } else if (pfx == 1) {
                uint32_t v = (uint32_t)sext64(br_get(&br, 4), 4);
                wr32(dec + (idx++) * 4, v);
            } else if (pfx == 2) {
                uint32_t v = (uint32_t)sext64(br_get(&br, 8), 8);
                wr32(dec + (idx++) * 4, v);
            } else if (pfx == 3) {
                uint32_t v = (uint32_t)sext64(br_get(&br, 16), 16);
                wr32(dec + (idx++) * 4, v);
            } else if (pfx == 4) {
                uint32_t hi = (uint32_t)br_get(&br, 16);
                wr32(dec + (idx++) * 4, hi << 16);
            } else if (pfx == 5) {
                uint16_t hi = (uint16_t)(int16_t)sext64(br_get(&br, 8), 8);
                uint16_t lo = (uint16_t)(int16_t)sext64(br_get(&br, 8), 8);
                wr32(dec + (idx++) * 4, ((uint32_t)hi << 16) | (uint32_t)lo);
            } else if (pfx == 6) {
                uint32_t b = (uint32_t)br_get(&br, 8);
                wr32(dec + (idx++) * 4, b * 0x01010101u);
            } else {
                uint32_t v = (uint32_t)br_get(&br, 32);
                wr32(dec + (idx++) * 4, v);
            }
        }
    }
    if (memcmp(in, dec, (size_t)nbytes) != 0) return -1;
    return bw.bitpos;
}

/* ===============================================================================
 * 3. BPC (Bit-Plane Compression — Kim et al., ISCA '16)
 * Exact 32b base (with ISCA'16 compact base prefix) + 33-bit signed delta
 * + DBP + DBX bit-planes + exact Table-1 run-length / single-1 / consec-11 / all-1 / DBP==0
 * =============================================================================== */
static inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }

int bpc_bench_line(const uint8_t *in, int nbytes) {
    uint8_t buf[512], dec[256];
    int nwords = nbytes / 4;          /* 16 for 64B, 32 for 128B, 64 for 256B */
    int w_plane = nwords - 1;         /* 15 for 64B, 31 for 128B, 63 for 256B */
    int pos_bits = (nwords <= 16) ? 4 : ((nwords <= 32) ? 5 : 6);
    uint64_t plane_mask = (w_plane == 64) ? ~0ULL : ((1ULL << w_plane) - 1ULL);

    uint32_t words[64];
    for (int i = 0; i < nwords; ++i) words[i] = rd32(in + i * 4);

    /* 33-bit signed deltas */
    uint64_t deltas[64];
    for (int i = 0; i < w_plane; ++i) {
        int64_t d = (int64_t)(int32_t)words[i + 1] - (int64_t)(int32_t)words[i];
        deltas[i] = (uint64_t)d & ((1ULL << 33) - 1ULL);
    }

    uint64_t dbp[33], dbx[33];
    for (int b = 0; b < 33; ++b) {
        uint64_t p = 0;
        for (int i = 0; i < w_plane; ++i) {
            if ((deltas[i] >> b) & 1ULL) p |= (1ULL << i);
        }
        dbp[b] = p;
    }
    dbx[32] = dbp[32];
    for (int b = 31; b >= 0; --b) dbx[b] = dbp[b] ^ dbp[b + 1];

    BitWriter bw;
    bw_init(&bw, buf, sizeof(buf));
    bw_put(&bw, 1, 1); /* 1 = compressed */

    /* Compact Base encoding (ISCA'16: 00->0, 010->4b sext, 011->8b sext, 10->16b sext, 11->32b) */
    int32_t sb = (int32_t)words[0];
    if (sb == 0) {
        bw_put(&bw, 0, 2);
    } else if (sb >= -8 && sb <= 7) {
        bw_put(&bw, 2, 3); bw_put(&bw, words[0] & 0xFu, 4);
    } else if (sb >= -128 && sb <= 127) {
        bw_put(&bw, 3, 3); bw_put(&bw, words[0] & 0xFFu, 8);
    } else if (sb >= -32768 && sb <= 32767) {
        bw_put(&bw, 2, 2); bw_put(&bw, words[0] & 0xFFFFu, 16);
    } else {
        bw_put(&bw, 3, 2); bw_put(&bw, words[0], 32);
    }

    /* Encode 33 planes MSB (32) down to LSB (0) */
    int b = 32;
    while (b >= 0) {
        if (dbx[b] == 0) {
            int run = 1;
            while (b - run >= 0 && dbx[b - run] == 0) run++;
            if (run == 1) {
                bw_put(&bw, 0x1, 3); /* 001: single all-0 DBX */
            } else {
                bw_put(&bw, 0x1, 2); /* 01 + 5-bit (run-2) */
                bw_put(&bw, (uint64_t)(run - 2), 5);
            }
            b -= run;
        } else {
            uint64_t x = dbx[b];
            int pc = popcnt64(x);
            if (x == plane_mask) {
                bw_put(&bw, 0x0, 5); /* 00000: all-1 DBX */
            } else if (dbp[b] == 0) {
                bw_put(&bw, 0x1, 5); /* 00001: DBP==0 */
            } else if (pc == 2 && ((x & (x >> 1)) != 0)) {
                int pos = __builtin_ctzll(x);
                bw_put(&bw, 0x2, 5); /* 00010 + pos: two consecutive 1s */
                bw_put(&bw, (uint64_t)pos, pos_bits);
            } else if (pc == 1) {
                int pos = __builtin_ctzll(x);
                bw_put(&bw, 0x3, 5); /* 00011 + pos: single 1 */
                bw_put(&bw, (uint64_t)pos, pos_bits);
            } else {
                bw_put(&bw, 1, 1); /* 1 + raw w_plane bits */
                bw_put(&bw, x, w_plane);
            }
            b--;
        }
    }

    int raw_bits = nbytes * 8 + 1;
    if (bw.bitpos >= raw_bits) {
        bw_init(&bw, buf, sizeof(buf));
        bw_put(&bw, 0, 1);
        for (int j = 0; j < nbytes; ++j) bw_put(&bw, in[j], 8);
    }

    /* Bit-exact decode verification */
    BitReader br;
    br_init(&br, buf);
    int comp = (int)br_get(&br, 1);
    if (!comp) {
        for (int j = 0; j < nbytes; ++j) dec[j] = (uint8_t)br_get(&br, 8);
    } else {
        uint32_t base_w = 0;
        int b0 = (int)br_get(&br, 2);
        if (b0 == 0) base_w = 0;
        else if (b0 == 1) {
            int sub = (int)br_get(&br, 1);
            base_w = (sub == 0) ? (uint32_t)sext64(br_get(&br, 4), 4)
                                : (uint32_t)sext64(br_get(&br, 8), 8);
        } else if (b0 == 2) {
            base_w = (uint32_t)sext64(br_get(&br, 16), 16);
        } else {
            base_w = (uint32_t)br_get(&br, 32);
        }

        uint64_t dec_dbp[33];
        int p = 32;
        while (p >= 0) {
            int first = (int)br_get(&br, 1);
            if (first == 1) {
                uint64_t x = br_get(&br, w_plane);
                dec_dbp[p] = (p == 32) ? x : (x ^ dec_dbp[p + 1]);
                p--;
            } else {
                int second = (int)br_get(&br, 1);
                if (second == 1) {
                    int run = (int)br_get(&br, 5) + 2;
                    for (int r = 0; r < run; ++r) {
                        dec_dbp[p] = (p == 32) ? 0ULL : dec_dbp[p + 1];
                        p--;
                    }
                } else {
                    int third = (int)br_get(&br, 1);
                    if (third == 1) {
                        dec_dbp[p] = (p == 32) ? 0ULL : dec_dbp[p + 1];
                        p--;
                    } else {
                        int sub = (int)br_get(&br, 2);
                        if (sub == 0) {
                            dec_dbp[p] = (p == 32) ? plane_mask : (plane_mask ^ dec_dbp[p + 1]);
                        } else if (sub == 1) {
                            dec_dbp[p] = 0ULL;
                        } else if (sub == 2) {
                            int pos = (int)br_get(&br, pos_bits);
                            uint64_t x = 3ULL << pos;
                            dec_dbp[p] = (p == 32) ? x : (x ^ dec_dbp[p + 1]);
                        } else {
                            int pos = (int)br_get(&br, pos_bits);
                            uint64_t x = 1ULL << pos;
                            dec_dbp[p] = (p == 32) ? x : (x ^ dec_dbp[p + 1]);
                        }
                        p--;
                    }
                }
            }
        }

        wr32(dec, base_w);
        int64_t acc = (int64_t)(int32_t)base_w;
        for (int i = 0; i < w_plane; ++i) {
            uint64_t dv = 0;
            for (int bit = 0; bit < 33; ++bit) {
                if ((dec_dbp[bit] >> i) & 1ULL) dv |= (1ULL << bit);
            }
            int64_t ds = sext64(dv, 33);
            acc += ds;
            wr32(dec + (i + 1) * 4, (uint32_t)(int32_t)acc);
        }
    }
    if (memcmp(in, dec, (size_t)nbytes) != 0) return -1;
    return bw.bitpos;
}

/* ===============================================================================
 * 4. C-Pack (Chen et al., IEEE TVLSI '10 — 16-entry 32-bit dynamic dictionary)
 * =============================================================================== */
int cpack_bench_line(const uint8_t *in, int nbytes) {
    uint8_t buf[512], dec[256];
    int nwords = nbytes / 4;
    uint32_t dict[16];
    int dsize = 0, dhead = 0;

    BitWriter bw;
    bw_init(&bw, buf, sizeof(buf));
    bw_put(&bw, 1, 1); /* 1 = compressed */

    for (int i = 0; i < nwords; ++i) {
        uint32_t w = rd32(in + i * 4);
        if (w == 0) {
            bw_put(&bw, 0x0, 2); /* 00: zero */
            continue;
        }
        if ((w & 0xFFFFFF00u) == 0) {
            bw_put(&bw, 0xE, 4); /* 1110 + 8b: zzzz -> 000B */
            bw_put(&bw, w & 0xFFu, 8);
            continue;
        }
        int m_full = -1, m_3b = -1, m_2b = -1;
        for (int j = 0; j < dsize; ++j) {
            if (dict[j] == w) { m_full = j; break; }
            if (m_3b < 0 && (dict[j] & 0xFFFFFF00u) == (w & 0xFFFFFF00u)) m_3b = j;
            if (m_2b < 0 && (dict[j] & 0xFFFF0000u) == (w & 0xFFFF0000u)) m_2b = j;
        }
        if (m_full >= 0) {
            bw_put(&bw, 0x2, 2); /* 10 + 4b idx */
            bw_put(&bw, (uint64_t)m_full, 4);
        } else if (m_3b >= 0) {
            bw_put(&bw, 0xC, 4); /* 1100 + 4b idx + 8b */
            bw_put(&bw, (uint64_t)m_3b, 4);
            bw_put(&bw, w & 0xFFu, 8);
            dict[dhead] = w; dhead = (dhead + 1) & 15; if (dsize < 16) dsize++;
        } else if (m_2b >= 0) {
            bw_put(&bw, 0xD, 4); /* 1101 + 4b idx + 16b */
            bw_put(&bw, (uint64_t)m_2b, 4);
            bw_put(&bw, w & 0xFFFFu, 16);
            dict[dhead] = w; dhead = (dhead + 1) & 15; if (dsize < 16) dsize++;
        } else {
            bw_put(&bw, 0x1, 2); /* 01 + 32b literal */
            bw_put(&bw, w, 32);
            dict[dhead] = w; dhead = (dhead + 1) & 15; if (dsize < 16) dsize++;
        }
    }

    int raw_bits = nbytes * 8 + 1;
    if (bw.bitpos >= raw_bits) {
        bw_init(&bw, buf, sizeof(buf));
        bw_put(&bw, 0, 1);
        for (int j = 0; j < nbytes; ++j) bw_put(&bw, in[j], 8);
    }

    /* Decode verification */
    BitReader br;
    br_init(&br, buf);
    int comp = (int)br_get(&br, 1);
    if (!comp) {
        for (int j = 0; j < nbytes; ++j) dec[j] = (uint8_t)br_get(&br, 8);
    } else {
        dsize = 0; dhead = 0;
        for (int i = 0; i < nwords; ++i) {
            int p2 = (int)br_get(&br, 2);
            uint32_t w = 0;
            if (p2 == 0) {
                w = 0;
            } else if (p2 == 1) {
                w = (uint32_t)br_get(&br, 32);
                dict[dhead] = w; dhead = (dhead + 1) & 15; if (dsize < 16) dsize++;
            } else if (p2 == 2) {
                int idx = (int)br_get(&br, 4);
                w = dict[idx];
            } else {
                int s2 = (int)br_get(&br, 2);
                if (s2 == 0) {
                    int idx = (int)br_get(&br, 4);
                    uint32_t b = (uint32_t)br_get(&br, 8);
                    w = (dict[idx] & 0xFFFFFF00u) | b;
                    dict[dhead] = w; dhead = (dhead + 1) & 15; if (dsize < 16) dsize++;
                } else if (s2 == 1) {
                    int idx = (int)br_get(&br, 4);
                    uint32_t hw = (uint32_t)br_get(&br, 16);
                    w = (dict[idx] & 0xFFFF0000u) | hw;
                    dict[dhead] = w; dhead = (dhead + 1) & 15; if (dsize < 16) dsize++;
                } else {
                    w = (uint32_t)br_get(&br, 8);
                }
            }
            wr32(dec + i * 4, w);
        }
    }
    if (memcmp(in, dec, (size_t)nbytes) != 0) return -1;
    return bw.bitpos;
}

/* ===============================================================================
 * 5. Exact Raw LZ4-Block (optimal greedy match search within 64B/128B line,
 *    1-byte offset for <=128B line, + 1-bit uncompressed bypass)
 * =============================================================================== */
int lz4block_bench_line(const uint8_t *in, int nbytes) {
    uint8_t out[512], dec[256];
    int op = 0;
    int anchor = 0;
    int pos = 0;

    while (pos < nbytes) {
        int best_len = 0, best_off = 0;
        if (pos + 4 <= nbytes) {
            for (int off = 1; off <= pos; ++off) {
                int len = 0;
                while (pos + len < nbytes && in[pos + len] == in[pos - off + len]) len++;
                if (len >= 4 && len > best_len) {
                    best_len = len;
                    best_off = off;
                }
            }
        }
        if (best_len >= 4) {
            int lit_len = pos - anchor;
            int mlen_code = best_len - 4;
            uint8_t tok = (uint8_t)(((lit_len < 15 ? lit_len : 15) << 4) | (mlen_code < 15 ? mlen_code : 15));
            out[op++] = tok;
            if (lit_len >= 15) {
                int rem = lit_len - 15;
                while (rem >= 255) { out[op++] = 255; rem -= 255; }
                out[op++] = (uint8_t)rem;
            }
            for (int j = 0; j < lit_len; ++j) out[op++] = in[anchor + j];
            /* Standard LZ4 uses 2-byte little-endian offset */
            out[op++] = (uint8_t)(best_off & 0xFF);
            out[op++] = (uint8_t)((best_off >> 8) & 0xFF);
            if (mlen_code >= 15) {
                int rem = mlen_code - 15;
                while (rem >= 255) { out[op++] = 255; rem -= 255; }
                out[op++] = (uint8_t)rem;
            }
            pos += best_len;
            anchor = pos;
        } else {
            pos++;
        }
    }
    /* Trailing literals */
    int lit_len = nbytes - anchor;
    if (lit_len > 0 || op == 0) {
        uint8_t tok = (uint8_t)((lit_len < 15 ? lit_len : 15) << 4);
        out[op++] = tok;
        if (lit_len >= 15) {
            int rem = lit_len - 15;
            while (rem >= 255) { out[op++] = 255; rem -= 255; }
            out[op++] = (uint8_t)rem;
        }
        for (int j = 0; j < lit_len; ++j) out[op++] = in[anchor + j];
    }

    /* Decode verification */
    int ip = 0, dp = 0;
    while (ip < op) {
        uint8_t tok = out[ip++];
        int ll = tok >> 4;
        if (ll == 15) { uint8_t b; do { b = out[ip++]; ll += b; } while (b == 255); }
        for (int j = 0; j < ll; ++j) dec[dp++] = out[ip++];
        if (ip >= op) break;
        int off = (int)out[ip] | ((int)out[ip + 1] << 8);
        ip += 2;
        int ml = (tok & 0xF) + 4;
        if ((tok & 0xF) == 15) { uint8_t b; do { b = out[ip++]; ml += b; } while (b == 255); }
        for (int j = 0; j < ml; ++j) { dec[dp] = dec[dp - off]; dp++; }
    }
    if (dp != nbytes || memcmp(in, dec, (size_t)nbytes) != 0) return -1;

    int comp_bits = op * 8 + 1; /* +1 bypass flag bit */
    int raw_bits = nbytes * 8 + 1;
    return comp_bits < raw_bits ? comp_bits : raw_bits;
}

/* Batch helper: returns total bits across nlines, or -1 if ANY line failed round-trip */
int64_t bench_batch(
    const uint8_t *data, int nlines, int line_bytes, int codec_id,
    int64_t *out_byte_framed_bits, int64_t *out_sector8_bits
) {
    int64_t tot_stream = 0, tot_framed = 0, tot_sec8 = 0;
    for (int i = 0; i < nlines; ++i) {
        const uint8_t *line = data + (size_t)i * (size_t)line_bytes;
        int bits = -1;
        switch (codec_id) {
            case 0: bits = bdi_bench_line(line, line_bytes); break;
            case 1: bits = fpc_bench_line(line, line_bytes); break;
            case 2: bits = bpc_bench_line(line, line_bytes); break;
            case 3: bits = cpack_bench_line(line, line_bytes); break;
            case 4: bits = lz4block_bench_line(line, line_bytes); break;
            default: return -1;
        }
        if (bits < 0) return -1;
        tot_stream += bits;
        /* Byte-aligned + 1-byte length header (capped at line_bytes + 1B raw) */
        int aligned_bytes = (bits + 7) >> 3;
        if (aligned_bytes > line_bytes) aligned_bytes = line_bytes;
        tot_framed += (aligned_bytes + 1) * 8;
        /* 8-byte sector-quantized cache storage (+4b tag overhead) */
        int sec8_bytes = ((bits + 63) >> 6) * 8;
        if (sec8_bytes > line_bytes) sec8_bytes = line_bytes;
        tot_sec8 += sec8_bytes * 8 + 4;
    }
    if (out_byte_framed_bits) *out_byte_framed_bits = tot_framed;
    if (out_sector8_bits) *out_sector8_bits = tot_sec8;
    return tot_stream;
}
