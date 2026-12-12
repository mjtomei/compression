// media_proc_bench_large.cpp
// Large-Footprint 4K Multi-Frame Image Processing (Gaussian + YCbCr + Sobel) + 192 MB PCM16 Audio FIR (~525 MB!)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static std::vector<uint8_t> read_file_bytes(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read((char *)buf.data(), (std::streamsize)sz);
    return buf;
}

int main(int argc, char **argv) {
    const char *img_path = (argc > 1) ? argv[1] : "/home/matt/arch_sim/benchmarks/inputs/heldout_highres_img.bin";
    const char *aud_path = (argc > 2) ? argv[2] : "/home/matt/arch_sim/benchmarks/inputs/heldout_audio_pcm16.bin";
    auto raw_img = read_file_bytes(img_path);
    auto raw_aud = read_file_bytes(aud_path);

    // 4 x 4K UHD frames: 3840 x 2160 x 3 = 24.88 MB per frame x 4 frames = 99.5 MB per buffer x 3 + 33 MB edges = 332 MB!
    constexpr int W = 3840, H = 2160 * 4;
    constexpr size_t FRAME_BYTES = (size_t)W * H * 3;
    uint8_t *frame_in = new uint8_t[FRAME_BYTES];
    uint8_t *frame_blur = new uint8_t[FRAME_BYTES];
    uint8_t *frame_ycbcr = new uint8_t[FRAME_BYTES];
    uint8_t *edges = new uint8_t[(size_t)W * H];

    // Fast bulk memcpy initialization (no slow scalar byte loop / zero-fill!)
    size_t rsz = raw_img.size();
    for (size_t off = 0; off < FRAME_BYTES; off += rsz) {
        size_t chunk = (off + rsz <= FRAME_BYTES) ? rsz : (FRAME_BYTES - off);
        memcpy(frame_in + off, raw_img.data(), chunk);
        memcpy(frame_blur + off, raw_img.data(), chunk);
        memcpy(frame_ycbcr + off, raw_img.data(), chunk);
    }
    memcpy(edges, raw_img.data(), std::min(rsz, (size_t)W * H));

    // 96 MB input + 96 MB output PCM16 audio (~192 MB!) -> total ~524 MB!
    constexpr size_t N_SAMPLES = 48 * 1024 * 1024;
    int16_t *pcm_in = new int16_t[N_SAMPLES];
    int16_t *pcm_out = new int16_t[N_SAMPLES];
    size_t asz = raw_aud.size() & ~1ULL;
    for (size_t off = 0; off < N_SAMPLES * 2; off += asz) {
        size_t chunk = (off + asz <= N_SAMPLES * 2) ? asz : (N_SAMPLES * 2 - off);
        memcpy((uint8_t *)pcm_in + off, raw_aud.data(), chunk);
        memcpy((uint8_t *)pcm_out + off, raw_aud.data(), chunk);
    }

    static const int16_t fir_taps[16] = {
        120, -240, 480, -960, 1800, 3200, 5400, 7200,
        7200, 5400, 3200, 1800, -960, 480, -240, 120
    };
    fprintf(stderr, "MEDIA_PROC_LARGE ready: %.1f MB\n", (double)(FRAME_BYTES * 3 + (size_t)W * H + N_SAMPLES * 4) / 1e6);

    uint64_t checksum = 0;
    // Process in 16 strided strip pipelines so all 5 buffers (~524 MB) are swept within 10M LLC records!
    constexpr int N_STRIPS = 16;
    const int strip_h = (H - 2) / N_STRIPS;
    const size_t strip_aud = (N_SAMPLES - 16) / N_STRIPS;
    for (int pass = 0; pass < 6; pass++) {
        for (int sidx = 0; sidx < N_STRIPS; sidx++) {
            int st = (sidx * 5) & (N_STRIPS - 1); // strided strip order across all 4 frames!
            int y0 = 1 + st * strip_h;
            int y1 = (st == N_STRIPS - 1) ? (H - 1) : (y0 + strip_h);
            for (int y = y0; y < y1; y++) {
                const uint8_t *r0 = &frame_in[(size_t)(y - 1) * W * 3];
                const uint8_t *r1 = &frame_in[(size_t)y * W * 3];
                const uint8_t *r2 = &frame_in[(size_t)(y + 1) * W * 3];
                uint8_t *dst = &frame_blur[(size_t)y * W * 3];
                for (int x = 1; x < W - 1; x++) {
                    int c = x * 3;
                    for (int ch = 0; ch < 3; ch++) {
                        int s = r0[c - 3 + ch] + 2 * r0[c + ch] + r0[c + 3 + ch]
                              + 2 * r1[c - 3 + ch] + 4 * r1[c + ch] + 2 * r1[c + 3 + ch]
                              + r2[c - 3 + ch] + 2 * r2[c + ch] + r2[c + 3 + ch];
                        dst[c + ch] = (uint8_t)(s >> 4);
                    }
                }
            }
            for (int y = y0; y < y1; y++) {
                const uint8_t *src = &frame_blur[(size_t)y * W * 3];
                uint8_t *dst = &frame_ycbcr[(size_t)y * W * 3];
                for (int x = 0; x < W; x++) {
                    int r = src[x * 3], g = src[x * 3 + 1], b = src[x * 3 + 2];
                    dst[x * 3]     = (uint8_t)((77 * r + 150 * g + 29 * b) >> 8);
                    dst[x * 3 + 1] = (uint8_t)(128 + ((-43 * r - 85 * g + 128 * b) >> 8));
                    dst[x * 3 + 2] = (uint8_t)(128 + ((128 * r - 107 * g - 21 * b) >> 8));
                }
            }
            for (int y = y0 + 1; y < y1 - 1; y++) {
                const uint8_t *r0 = &frame_ycbcr[(size_t)(y - 1) * W * 3];
                const uint8_t *r1 = &frame_ycbcr[(size_t)y * W * 3];
                const uint8_t *r2 = &frame_ycbcr[(size_t)(y + 1) * W * 3];
                uint8_t *e = &edges[(size_t)y * W];
                for (int x = 1; x < W - 1; x++) {
                    int gx = -r0[(x - 1) * 3] + r0[(x + 1) * 3] - 2 * r1[(x - 1) * 3] + 2 * r1[(x + 1) * 3] - r2[(x - 1) * 3] + r2[(x + 1) * 3];
                    int gy = -r0[(x - 1) * 3] - 2 * r0[x * 3] - r0[(x + 1) * 3] + r2[(x - 1) * 3] + 2 * r2[x * 3] + r2[(x + 1) * 3];
                    int mag = (abs(gx) + abs(gy)) >> 2;
                    e[x] = (uint8_t)(mag > 255 ? 255 : mag);
                    checksum += e[x];
                }
            }
            size_t a0 = 16 + (size_t)st * strip_aud;
            size_t a1 = (st == N_STRIPS - 1) ? N_SAMPLES : (a0 + strip_aud);
            for (size_t i = a0; i < a1; i++) {
                int32_t acc = 0;
                for (int t = 0; t < 16; t++) acc += (int32_t)pcm_in[i - t] * fir_taps[t];
                pcm_out[i] = (int16_t)(acc >> 15);
                checksum += (uint16_t)pcm_out[i];
            }
        }
        std::swap(frame_in, frame_blur);
        std::swap(pcm_in, pcm_out);
    }
    printf("MEDIA_PROC_LARGE_DONE checksum=%llu\n", (unsigned long long)checksum);
    return 0;
}
