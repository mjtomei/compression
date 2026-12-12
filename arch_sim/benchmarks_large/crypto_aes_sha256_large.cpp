// crypto_aes_sha256_large.cpp
// Large-Footprint 512 MB Genuine ChaCha20 + SHA-256 Adversarial Incompressible Ciphertext Stress Test!
// 0% trivial pages, ~50/50 read/writeback churn across 512 MB of cryptographic ciphertext!
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void chacha20_block(uint32_t out[16], const uint32_t key[8], uint32_t counter, const uint32_t nonce[3]) {
    uint32_t s[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        counter, nonce[0], nonce[1], nonce[2]
    };
    uint32_t x[16]; memcpy(x, s, sizeof(x));
    auto qr = [&](int a, int b, int c, int d) {
        x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 16);
        x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 12);
        x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 8);
        x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 7);
    };
    for (int i = 0; i < 10; i++) {
        qr(0,4,8,12); qr(1,5,9,13); qr(2,6,10,14); qr(3,7,11,15);
        qr(0,5,10,15); qr(1,6,11,12); qr(2,7,8,13); qr(3,4,9,14);
    }
    for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

static void sha256_chunk(uint32_t h[8], const uint8_t block[64]) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)block[i*4]<<24)|((uint32_t)block[i*4+1]<<16)|((uint32_t)block[i*4+2]<<8)|block[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj = (a&b)^(a&c)^(b&c);
        uint32_t t2 = S0 + maj;
        hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
}

int main() {
    constexpr size_t SZ = 512ULL * 1024ULL * 1024ULL; // 512 MB genuine ciphertext!
    constexpr size_t N_BLKS = SZ / 64;
    uint8_t *buf = new uint8_t[SZ]; // uninitialized -> no trivial zero-fill pages!
    const uint32_t key[8] = {0x03020100,0x07060504,0x0b0a0908,0x0f0e0d0c,0x13121110,0x17161514,0x1b1a1918,0x1f1e1d1c};
    const uint32_t nonce[3] = {0x09000000,0x4a000000,0x00000000};
    // Fast initial PRNG fill (64b splitmix -> genuine high-entropy ciphertext pre-population)
    uint64_t *u64 = reinterpret_cast<uint64_t *>(buf);
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < SZ / 8; i++) {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        u64[i] = z ^ (z >> 31);
    }

    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint32_t ks[16];
    // ROI: Interleaved ChaCha20 in-place encryption + SHA-256 verification across all 512 MB!
    for (int round = 0; round < 3; round++) {
        for (size_t bi = 0; bi < N_BLKS; bi++) {
            size_t idx = (bi * 2654435761ULL) & (N_BLKS - 1); // full-period stride across 512 MB!
            uint8_t *p = &buf[idx * 64];
            chacha20_block(ks, key, (uint32_t)(idx + round * N_BLKS), nonce);
            uint32_t *w = reinterpret_cast<uint32_t *>(p);
            for (int k = 0; k < 16; k++) w[k] ^= ks[k];
            if ((bi & 3) == 0) sha256_chunk(h, p);
        }
    }
    printf("CRYPTO_LARGE_DONE h0=%08x\n", h[0]);
    return 0;
}
