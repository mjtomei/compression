// media_proc_bench.cpp
// Realistic 4K Image Frame Processing (Separable Gaussian + Sobel + YCbCr) & PCM16 Audio FIR Filter.
// Operates on real high-res image pixels and real PCM16 audio samples (~36 MB working set!).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static std::vector<uint8_t> read_file_bytes(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path);
        exit(1);
    }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read((char *)buf.data(), (std::streamsize)sz);
    return buf;
}

int main(int argc, char **argv) {
    const char *img_path = (argc > 1) ? argv[1] : "/home/matt/arch_sim/benchmarks/inputs/heldout_highres_img.bin";
    const char *aud_path = (argc > 2) ? argv[2] : "/home/matt/arch_sim/benchmarks/inputs/heldout_audio_pcm16.bin";

    auto raw_img = read_file_bytes(img_path);
    auto raw_aud = read_file_bytes(aud_path);

    // Tile real high-res image into a 2560 x 1440 x 3 RGB frame (~11 MB per buffer, 3 buffers = 33 MB!)
    constexpr int W = 2560;
    constexpr int H = 1440;
    constexpr size_t FRAME_BYTES = (size_t)W * H * 3;
    std::vector<uint8_t> frame_in(FRAME_BYTES);
    std::vector<uint8_t> frame_blur(FRAME_BYTES);
    std::vector<uint8_t> frame_ycbcr(FRAME_BYTES);
    std::vector<uint8_t> edges((size_t)W * H);

    for (size_t i = 0; i < FRAME_BYTES; i++) {
        frame_in[i] = raw_img[i % raw_img.size()];
    }

    // Tile real PCM16 audio into ~4 MB stereo buffer
    constexpr size_t N_SAMPLES = 2 * 1024 * 1024;
    std::vector<int16_t> pcm_in(N_SAMPLES);
    std::vector<int16_t> pcm_out(N_SAMPLES);
    const int16_t *src_s16 = reinterpret_cast<const int16_t *>(raw_aud.data());
    size_t src_ns = raw_aud.size() / 2;
    for (size_t i = 0; i < N_SAMPLES; i++) {
        pcm_in[i] = src_s16[i % src_ns];
    }

    static const int16_t fir_taps[16] = {
        120, -240, 480, -960, 1800, 3200, 5400, 7200,
        7200, 5400, 3200, 1800, -960, 480, -240, 120
    };

    uint64_t checksum = 0;
    for (int pass = 0; pass < 3; pass++) {
        // 1. 3x3 Gaussian blur on RGB frame
        for (int y = 1; y < H - 1; y++) {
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
        // 2. RGB -> YCbCr conversion + Sobel luma gradient
        for (int y = 1; y < H - 1; y++) {
            const uint8_t *src = &frame_blur[(size_t)y * W * 3];
            uint8_t *dst = &frame_ycbcr[(size_t)y * W * 3];
            for (int x = 0; x < W; x++) {
                int r = src[x * 3 + 0], g = src[x * 3 + 1], b = src[x * 3 + 2];
                int Y  = (77 * r + 150 * g + 29 * b) >> 8;
                int Cb = 128 + ((-43 * r - 85 * g + 128 * b) >> 8);
                int Cr = 128 + ((128 * r - 107 * g - 21 * b) >> 8);
                dst[x * 3 + 0] = (uint8_t)Y;
                dst[x * 3 + 1] = (uint8_t)Cb;
                dst[x * 3 + 2] = (uint8_t)Cr;
            }
        }
        for (int y = 1; y < H - 1; y++) {
            const uint8_t *r0 = &frame_ycbcr[(size_t)(y - 1) * W * 3];
            const uint8_t *r1 = &frame_ycbcr[(size_t)y * W * 3];
            const uint8_t *r2 = &frame_ycbcr[(size_t)(y + 1) * W * 3];
            uint8_t *e = &edges[(size_t)y * W];
            for (int x = 1; x < W - 1; x++) {
                int gx = -r0[(x - 1) * 3] + r0[(x + 1) * 3]
                         - 2 * r1[(x - 1) * 3] + 2 * r1[(x + 1) * 3]
                         - r2[(x - 1) * 3] + r2[(x + 1) * 3];
                int gy = -r0[(x - 1) * 3] - 2 * r0[x * 3] - r0[(x + 1) * 3]
                         + r2[(x - 1) * 3] + 2 * r2[x * 3] + r2[(x + 1) * 3];
                int mag = (abs(gx) + abs(gy)) >> 2;
                e[x] = (uint8_t)(mag > 255 ? 255 : mag);
                checksum += e[x];
            }
        }
        // 3. 16-tap FIR filter on real PCM16 audio
        for (size_t i = 16; i < N_SAMPLES; i++) {
            int32_t acc = 0;
            for (int t = 0; t < 16; t++) {
                acc += (int32_t)pcm_in[i - t] * fir_taps[t];
            }
            pcm_out[i] = (int16_t)(acc >> 15);
            checksum += (uint16_t)pcm_out[i];
        }
        std::swap(frame_in, frame_blur);
        std::swap(pcm_in, pcm_out);
    }

    printf("MEDIA_PROC_DONE checksum=%llu\n", (unsigned long long)checksum);
    return 0;
}
