#include <cstdint>
#include <cstring>
#include <vector>
#include "svdpi.h"
#include "verilated.h"

#include "Vtile_L0_outp_r0_c0.h"
#include "Vtile_L0_outp_r1_c0.h"
#include "Vtile_L0_outp_r2_c0.h"
#include "Vtile_L0_outp_r3_c0.h"
#include "Vtile_L0_qv_r0_c0.h"
#include "Vtile_L0_qv_r1_c0.h"
#include "Vtile_L0_qv_r2_c0.h"
#include "Vtile_L0_qv_r3_c0.h"
#include "Vtile_L0_qv_r4_c0.h"
#include "Vtile_L0_qv_r5_c0.h"
#include "Vtile_L0_qv_r6_c0.h"
#include "Vtile_L0_rec_k_r0_c0.h"
#include "Vtile_L0_rec_k_r1_c0.h"
#include "Vtile_L0_rec_k_r2_c0.h"
#include "Vtile_L0_rec_k_r3_c0.h"
#include "Vtile_L0_rec_k_r4_c0.h"
#include "Vtile_L0_rec_k_r5_c0.h"
#include "Vtile_L0_rec_k_r6_c0.h"
#include "Vtile_L0_rec_k_r7_c0.h"
#include "Vtile_L0_rec_k_r8_c0.h"
#include "Vtile_L0_rec_out_r0_c0.h"
#include "Vtile_L0_rec_out_r1_c0.h"
#include "Vtile_L0_rec_out_r2_c0.h"
#include "Vtile_L0_rec_out_r3_c0.h"
#include "Vtile_L0_rec_out_r4_c0.h"
#include "Vtile_L0_rec_out_r5_c0.h"
#include "Vtile_L0_rec_out_r6_c0.h"
#include "Vtile_L0_rec_out_r7_c0.h"
#include "Vtile_L0_rec_out_r8_c0.h"
#include "Vtile_L0_rec_v_r0_c0.h"
#include "Vtile_L0_rec_v_r1_c0.h"
#include "Vtile_L0_rec_v_r2_c0.h"
#include "Vtile_L0_rec_v_r3_c0.h"
#include "Vtile_L0_rec_v_r4_c0.h"
#include "Vtile_L0_rec_v_r5_c0.h"
#include "Vtile_L0_rec_v_r6_c0.h"
#include "Vtile_L0_rec_v_r7_c0.h"
#include "Vtile_L0_rec_v_r8_c0.h"
#include "Vtile_L0_w1_r0_c0.h"
#include "Vtile_L0_w1_r10_c0.h"
#include "Vtile_L0_w1_r11_c0.h"
#include "Vtile_L0_w1_r12_c0.h"
#include "Vtile_L0_w1_r13_c0.h"
#include "Vtile_L0_w1_r14_c0.h"
#include "Vtile_L0_w1_r15_c0.h"
#include "Vtile_L0_w1_r16_c0.h"
#include "Vtile_L0_w1_r17_c0.h"
#include "Vtile_L0_w1_r18_c0.h"
#include "Vtile_L0_w1_r19_c0.h"
#include "Vtile_L0_w1_r1_c0.h"
#include "Vtile_L0_w1_r20_c0.h"
#include "Vtile_L0_w1_r21_c0.h"
#include "Vtile_L0_w1_r22_c0.h"
#include "Vtile_L0_w1_r23_c0.h"
#include "Vtile_L0_w1_r24_c0.h"
#include "Vtile_L0_w1_r25_c0.h"
#include "Vtile_L0_w1_r26_c0.h"
#include "Vtile_L0_w1_r27_c0.h"
#include "Vtile_L0_w1_r28_c0.h"
#include "Vtile_L0_w1_r29_c0.h"
#include "Vtile_L0_w1_r2_c0.h"
#include "Vtile_L0_w1_r30_c0.h"
#include "Vtile_L0_w1_r31_c0.h"
#include "Vtile_L0_w1_r32_c0.h"
#include "Vtile_L0_w1_r33_c0.h"
#include "Vtile_L0_w1_r34_c0.h"
#include "Vtile_L0_w1_r3_c0.h"
#include "Vtile_L0_w1_r4_c0.h"
#include "Vtile_L0_w1_r5_c0.h"
#include "Vtile_L0_w1_r6_c0.h"
#include "Vtile_L0_w1_r7_c0.h"
#include "Vtile_L0_w1_r8_c0.h"
#include "Vtile_L0_w1_r9_c0.h"
#include "Vtile_L0_w2_r0_c0.h"
#include "Vtile_L0_w2_r0_c1.h"
#include "Vtile_L0_w2_r0_c2.h"
#include "Vtile_L0_w2_r0_c3.h"
#include "Vtile_L0_w2_r1_c0.h"
#include "Vtile_L0_w2_r1_c1.h"
#include "Vtile_L0_w2_r1_c2.h"
#include "Vtile_L0_w2_r1_c3.h"
#include "Vtile_L0_w2_r2_c0.h"
#include "Vtile_L0_w2_r2_c1.h"
#include "Vtile_L0_w2_r2_c2.h"
#include "Vtile_L0_w2_r2_c3.h"
#include "Vtile_L0_w2_r3_c0.h"
#include "Vtile_L0_w2_r3_c1.h"
#include "Vtile_L0_w2_r3_c2.h"
#include "Vtile_L0_w2_r3_c3.h"
#include "Vtile_L0_w2_r4_c0.h"
#include "Vtile_L0_w2_r4_c1.h"
#include "Vtile_L0_w2_r4_c2.h"
#include "Vtile_L0_w2_r4_c3.h"
#include "Vtile_L0_w2_r5_c0.h"
#include "Vtile_L0_w2_r5_c1.h"
#include "Vtile_L0_w2_r5_c2.h"
#include "Vtile_L0_w2_r5_c3.h"
#include "Vtile_L0_w2_r6_c0.h"
#include "Vtile_L0_w2_r6_c1.h"
#include "Vtile_L0_w2_r6_c2.h"
#include "Vtile_L0_w2_r6_c3.h"
#include "Vtile_L0_w2_r7_c0.h"
#include "Vtile_L0_w2_r7_c1.h"
#include "Vtile_L0_w2_r7_c2.h"
#include "Vtile_L0_w2_r7_c3.h"
#include "Vtile_L0_w2_r8_c0.h"
#include "Vtile_L0_w2_r8_c1.h"
#include "Vtile_L0_w2_r8_c2.h"
#include "Vtile_L0_w2_r8_c3.h"
#include "Vtile_L1_outp_r0_c0.h"
#include "Vtile_L1_outp_r1_c0.h"
#include "Vtile_L1_outp_r2_c0.h"
#include "Vtile_L1_outp_r3_c0.h"
#include "Vtile_L1_qv_r0_c0.h"
#include "Vtile_L1_qv_r1_c0.h"
#include "Vtile_L1_qv_r2_c0.h"
#include "Vtile_L1_qv_r3_c0.h"
#include "Vtile_L1_qv_r4_c0.h"
#include "Vtile_L1_qv_r5_c0.h"
#include "Vtile_L1_qv_r6_c0.h"
#include "Vtile_L1_rec_k_r0_c0.h"
#include "Vtile_L1_rec_k_r1_c0.h"
#include "Vtile_L1_rec_k_r2_c0.h"
#include "Vtile_L1_rec_k_r3_c0.h"
#include "Vtile_L1_rec_k_r4_c0.h"
#include "Vtile_L1_rec_k_r5_c0.h"
#include "Vtile_L1_rec_k_r6_c0.h"
#include "Vtile_L1_rec_k_r7_c0.h"
#include "Vtile_L1_rec_k_r8_c0.h"
#include "Vtile_L1_rec_out_r0_c0.h"
#include "Vtile_L1_rec_out_r1_c0.h"
#include "Vtile_L1_rec_out_r2_c0.h"
#include "Vtile_L1_rec_out_r3_c0.h"
#include "Vtile_L1_rec_out_r4_c0.h"
#include "Vtile_L1_rec_out_r5_c0.h"
#include "Vtile_L1_rec_out_r6_c0.h"
#include "Vtile_L1_rec_out_r7_c0.h"
#include "Vtile_L1_rec_out_r8_c0.h"
#include "Vtile_L1_rec_v_r0_c0.h"
#include "Vtile_L1_rec_v_r1_c0.h"
#include "Vtile_L1_rec_v_r2_c0.h"
#include "Vtile_L1_rec_v_r3_c0.h"
#include "Vtile_L1_rec_v_r4_c0.h"
#include "Vtile_L1_rec_v_r5_c0.h"
#include "Vtile_L1_rec_v_r6_c0.h"
#include "Vtile_L1_rec_v_r7_c0.h"
#include "Vtile_L1_rec_v_r8_c0.h"
#include "Vtile_L1_w1_r0_c0.h"
#include "Vtile_L1_w1_r10_c0.h"
#include "Vtile_L1_w1_r11_c0.h"
#include "Vtile_L1_w1_r12_c0.h"
#include "Vtile_L1_w1_r13_c0.h"
#include "Vtile_L1_w1_r14_c0.h"
#include "Vtile_L1_w1_r15_c0.h"
#include "Vtile_L1_w1_r16_c0.h"
#include "Vtile_L1_w1_r17_c0.h"
#include "Vtile_L1_w1_r18_c0.h"
#include "Vtile_L1_w1_r19_c0.h"
#include "Vtile_L1_w1_r1_c0.h"
#include "Vtile_L1_w1_r20_c0.h"
#include "Vtile_L1_w1_r21_c0.h"
#include "Vtile_L1_w1_r22_c0.h"
#include "Vtile_L1_w1_r23_c0.h"
#include "Vtile_L1_w1_r24_c0.h"
#include "Vtile_L1_w1_r25_c0.h"
#include "Vtile_L1_w1_r26_c0.h"
#include "Vtile_L1_w1_r27_c0.h"
#include "Vtile_L1_w1_r28_c0.h"
#include "Vtile_L1_w1_r29_c0.h"
#include "Vtile_L1_w1_r2_c0.h"
#include "Vtile_L1_w1_r30_c0.h"
#include "Vtile_L1_w1_r31_c0.h"
#include "Vtile_L1_w1_r32_c0.h"
#include "Vtile_L1_w1_r33_c0.h"
#include "Vtile_L1_w1_r34_c0.h"
#include "Vtile_L1_w1_r3_c0.h"
#include "Vtile_L1_w1_r4_c0.h"
#include "Vtile_L1_w1_r5_c0.h"
#include "Vtile_L1_w1_r6_c0.h"
#include "Vtile_L1_w1_r7_c0.h"
#include "Vtile_L1_w1_r8_c0.h"
#include "Vtile_L1_w1_r9_c0.h"
#include "Vtile_L1_w2_r0_c0.h"
#include "Vtile_L1_w2_r0_c1.h"
#include "Vtile_L1_w2_r0_c2.h"
#include "Vtile_L1_w2_r0_c3.h"
#include "Vtile_L1_w2_r1_c0.h"
#include "Vtile_L1_w2_r1_c1.h"
#include "Vtile_L1_w2_r1_c2.h"
#include "Vtile_L1_w2_r1_c3.h"
#include "Vtile_L1_w2_r2_c0.h"
#include "Vtile_L1_w2_r2_c1.h"
#include "Vtile_L1_w2_r2_c2.h"
#include "Vtile_L1_w2_r2_c3.h"
#include "Vtile_L1_w2_r3_c0.h"
#include "Vtile_L1_w2_r3_c1.h"
#include "Vtile_L1_w2_r3_c2.h"
#include "Vtile_L1_w2_r3_c3.h"
#include "Vtile_L1_w2_r4_c0.h"
#include "Vtile_L1_w2_r4_c1.h"
#include "Vtile_L1_w2_r4_c2.h"
#include "Vtile_L1_w2_r4_c3.h"
#include "Vtile_L1_w2_r5_c0.h"
#include "Vtile_L1_w2_r5_c1.h"
#include "Vtile_L1_w2_r5_c2.h"
#include "Vtile_L1_w2_r5_c3.h"
#include "Vtile_L1_w2_r6_c0.h"
#include "Vtile_L1_w2_r6_c1.h"
#include "Vtile_L1_w2_r6_c2.h"
#include "Vtile_L1_w2_r6_c3.h"
#include "Vtile_L1_w2_r7_c0.h"
#include "Vtile_L1_w2_r7_c1.h"
#include "Vtile_L1_w2_r7_c2.h"
#include "Vtile_L1_w2_r7_c3.h"
#include "Vtile_L1_w2_r8_c0.h"
#include "Vtile_L1_w2_r8_c1.h"
#include "Vtile_L1_w2_r8_c2.h"
#include "Vtile_L1_w2_r8_c3.h"
#include "Vtile_head_r0_c0.h"
#include "Vtile_head_r1_c0.h"
#include "Vtile_head_r2_c0.h"
#include "Vtile_head_r3_c0.h"
#include "Vtile_head_r4_c0.h"
#include "Vtile_head_r5_c0.h"
#include "Vtile_head_r6_c0.h"
#include "Vtile_head_r7_c0.h"

static inline int32_t sext_n(uint32_t v, int bits) {
  uint32_t mask = (1u << bits) - 1u;
  v &= mask;
  return (v & (1u << (bits - 1))) ? static_cast<int32_t>(v | ~mask) : static_cast<int32_t>(v);
}

static inline uint32_t get_bits(const svBitVecVal* src, int bit_off, int width) {
  int w0 = bit_off >> 5;
  int b0 = bit_off & 31;
  uint64_t val = src[w0] >> b0;
  if (b0 + width > 32) val |= (static_cast<uint64_t>(src[w0 + 1]) << (32 - b0));
  return static_cast<uint32_t>(val & ((1ULL << width) - 1ULL));
}

template <typename T>
static inline void copy_slice_to_wide(T& dst, const svBitVecVal* src, int start_bit, int n_bits) {
  int n_words = (n_bits + 31) / 32;
  for (int w = 0; w < n_words; w++) {
    int rem = n_bits - w * 32;
    int take = rem < 32 ? rem : 32;
    dst[w] = get_bits(src, start_bit + w * 32, take);
  }
}

template <typename T>
static inline uint32_t get_wide_bits(const T& src, int bit_off, int width) {
  int w0 = bit_off >> 5;
  int b0 = bit_off & 31;
  uint64_t val = src[w0] >> b0;
  if (b0 + width > 32) val |= (static_cast<uint64_t>(src[w0 + 1]) << (32 - b0));
  return static_cast<uint32_t>(val & ((1ULL << width) - 1ULL));
}

extern "C" {

void dpi_eval_L0_rec_k(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L0_rec_k_r0_c0* inst_tile_L0_rec_k_r0_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r0_c0) inst_tile_L0_rec_k_r0_c0 = new Vtile_L0_rec_k_r0_c0("tile_L0_rec_k_r0_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r1_c0* inst_tile_L0_rec_k_r1_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r1_c0) inst_tile_L0_rec_k_r1_c0 = new Vtile_L0_rec_k_r1_c0("tile_L0_rec_k_r1_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r2_c0* inst_tile_L0_rec_k_r2_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r2_c0) inst_tile_L0_rec_k_r2_c0 = new Vtile_L0_rec_k_r2_c0("tile_L0_rec_k_r2_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r3_c0* inst_tile_L0_rec_k_r3_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r3_c0) inst_tile_L0_rec_k_r3_c0 = new Vtile_L0_rec_k_r3_c0("tile_L0_rec_k_r3_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r4_c0* inst_tile_L0_rec_k_r4_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r4_c0) inst_tile_L0_rec_k_r4_c0 = new Vtile_L0_rec_k_r4_c0("tile_L0_rec_k_r4_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r5_c0* inst_tile_L0_rec_k_r5_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r5_c0) inst_tile_L0_rec_k_r5_c0 = new Vtile_L0_rec_k_r5_c0("tile_L0_rec_k_r5_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r6_c0* inst_tile_L0_rec_k_r6_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r6_c0) inst_tile_L0_rec_k_r6_c0 = new Vtile_L0_rec_k_r6_c0("tile_L0_rec_k_r6_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r7_c0* inst_tile_L0_rec_k_r7_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r7_c0) inst_tile_L0_rec_k_r7_c0 = new Vtile_L0_rec_k_r7_c0("tile_L0_rec_k_r7_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_k_r8_c0* inst_tile_L0_rec_k_r8_c0 = nullptr;
  if (!inst_tile_L0_rec_k_r8_c0) inst_tile_L0_rec_k_r8_c0 = new Vtile_L0_rec_k_r8_c0("tile_L0_rec_k_r8_c0");
  copy_slice_to_wide(inst_tile_L0_rec_k_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_k_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_k_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L0_rec_v(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L0_rec_v_r0_c0* inst_tile_L0_rec_v_r0_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r0_c0) inst_tile_L0_rec_v_r0_c0 = new Vtile_L0_rec_v_r0_c0("tile_L0_rec_v_r0_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r1_c0* inst_tile_L0_rec_v_r1_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r1_c0) inst_tile_L0_rec_v_r1_c0 = new Vtile_L0_rec_v_r1_c0("tile_L0_rec_v_r1_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r2_c0* inst_tile_L0_rec_v_r2_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r2_c0) inst_tile_L0_rec_v_r2_c0 = new Vtile_L0_rec_v_r2_c0("tile_L0_rec_v_r2_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r3_c0* inst_tile_L0_rec_v_r3_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r3_c0) inst_tile_L0_rec_v_r3_c0 = new Vtile_L0_rec_v_r3_c0("tile_L0_rec_v_r3_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r4_c0* inst_tile_L0_rec_v_r4_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r4_c0) inst_tile_L0_rec_v_r4_c0 = new Vtile_L0_rec_v_r4_c0("tile_L0_rec_v_r4_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r5_c0* inst_tile_L0_rec_v_r5_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r5_c0) inst_tile_L0_rec_v_r5_c0 = new Vtile_L0_rec_v_r5_c0("tile_L0_rec_v_r5_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r6_c0* inst_tile_L0_rec_v_r6_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r6_c0) inst_tile_L0_rec_v_r6_c0 = new Vtile_L0_rec_v_r6_c0("tile_L0_rec_v_r6_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r7_c0* inst_tile_L0_rec_v_r7_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r7_c0) inst_tile_L0_rec_v_r7_c0 = new Vtile_L0_rec_v_r7_c0("tile_L0_rec_v_r7_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_v_r8_c0* inst_tile_L0_rec_v_r8_c0 = nullptr;
  if (!inst_tile_L0_rec_v_r8_c0) inst_tile_L0_rec_v_r8_c0 = new Vtile_L0_rec_v_r8_c0("tile_L0_rec_v_r8_c0");
  copy_slice_to_wide(inst_tile_L0_rec_v_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_v_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_v_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L0_rec_out(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L0_rec_out_r0_c0* inst_tile_L0_rec_out_r0_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r0_c0) inst_tile_L0_rec_out_r0_c0 = new Vtile_L0_rec_out_r0_c0("tile_L0_rec_out_r0_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r1_c0* inst_tile_L0_rec_out_r1_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r1_c0) inst_tile_L0_rec_out_r1_c0 = new Vtile_L0_rec_out_r1_c0("tile_L0_rec_out_r1_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r2_c0* inst_tile_L0_rec_out_r2_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r2_c0) inst_tile_L0_rec_out_r2_c0 = new Vtile_L0_rec_out_r2_c0("tile_L0_rec_out_r2_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r3_c0* inst_tile_L0_rec_out_r3_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r3_c0) inst_tile_L0_rec_out_r3_c0 = new Vtile_L0_rec_out_r3_c0("tile_L0_rec_out_r3_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r4_c0* inst_tile_L0_rec_out_r4_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r4_c0) inst_tile_L0_rec_out_r4_c0 = new Vtile_L0_rec_out_r4_c0("tile_L0_rec_out_r4_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r5_c0* inst_tile_L0_rec_out_r5_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r5_c0) inst_tile_L0_rec_out_r5_c0 = new Vtile_L0_rec_out_r5_c0("tile_L0_rec_out_r5_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r6_c0* inst_tile_L0_rec_out_r6_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r6_c0) inst_tile_L0_rec_out_r6_c0 = new Vtile_L0_rec_out_r6_c0("tile_L0_rec_out_r6_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r7_c0* inst_tile_L0_rec_out_r7_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r7_c0) inst_tile_L0_rec_out_r7_c0 = new Vtile_L0_rec_out_r7_c0("tile_L0_rec_out_r7_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_rec_out_r8_c0* inst_tile_L0_rec_out_r8_c0 = nullptr;
  if (!inst_tile_L0_rec_out_r8_c0) inst_tile_L0_rec_out_r8_c0 = new Vtile_L0_rec_out_r8_c0("tile_L0_rec_out_r8_c0");
  copy_slice_to_wide(inst_tile_L0_rec_out_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_rec_out_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_rec_out_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L0_qv(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[200];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[200];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L0_qv_r0_c0* inst_tile_L0_qv_r0_c0 = nullptr;
  if (!inst_tile_L0_qv_r0_c0) inst_tile_L0_qv_r0_c0 = new Vtile_L0_qv_r0_c0("tile_L0_qv_r0_c0");
  copy_slice_to_wide(inst_tile_L0_qv_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_qv_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_qv_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_qv_r1_c0* inst_tile_L0_qv_r1_c0 = nullptr;
  if (!inst_tile_L0_qv_r1_c0) inst_tile_L0_qv_r1_c0 = new Vtile_L0_qv_r1_c0("tile_L0_qv_r1_c0");
  copy_slice_to_wide(inst_tile_L0_qv_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_qv_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_qv_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_qv_r2_c0* inst_tile_L0_qv_r2_c0 = nullptr;
  if (!inst_tile_L0_qv_r2_c0) inst_tile_L0_qv_r2_c0 = new Vtile_L0_qv_r2_c0("tile_L0_qv_r2_c0");
  copy_slice_to_wide(inst_tile_L0_qv_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_qv_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_qv_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_qv_r3_c0* inst_tile_L0_qv_r3_c0 = nullptr;
  if (!inst_tile_L0_qv_r3_c0) inst_tile_L0_qv_r3_c0 = new Vtile_L0_qv_r3_c0("tile_L0_qv_r3_c0");
  copy_slice_to_wide(inst_tile_L0_qv_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_qv_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_qv_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_qv_r4_c0* inst_tile_L0_qv_r4_c0 = nullptr;
  if (!inst_tile_L0_qv_r4_c0) inst_tile_L0_qv_r4_c0 = new Vtile_L0_qv_r4_c0("tile_L0_qv_r4_c0");
  copy_slice_to_wide(inst_tile_L0_qv_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_qv_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_qv_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_qv_r5_c0* inst_tile_L0_qv_r5_c0 = nullptr;
  if (!inst_tile_L0_qv_r5_c0) inst_tile_L0_qv_r5_c0 = new Vtile_L0_qv_r5_c0("tile_L0_qv_r5_c0");
  copy_slice_to_wide(inst_tile_L0_qv_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_qv_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_qv_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_qv_r6_c0* inst_tile_L0_qv_r6_c0 = nullptr;
  if (!inst_tile_L0_qv_r6_c0) inst_tile_L0_qv_r6_c0 = new Vtile_L0_qv_r6_c0("tile_L0_qv_r6_c0");
  copy_slice_to_wide(inst_tile_L0_qv_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_qv_r6_c0->eval();
  for (int lr = 0; lr < 8; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_qv_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 200; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L0_outp(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[16];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L0_outp_r0_c0* inst_tile_L0_outp_r0_c0 = nullptr;
  if (!inst_tile_L0_outp_r0_c0) inst_tile_L0_outp_r0_c0 = new Vtile_L0_outp_r0_c0("tile_L0_outp_r0_c0");
  copy_slice_to_wide(inst_tile_L0_outp_r0_c0->x_flat, x_flat, 0, 512);
  inst_tile_L0_outp_r0_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_outp_r0_c0->y_flat, lr * 11, 11);
    acc[0 + lr] += sext_n(raw, 11);
  }
  static Vtile_L0_outp_r1_c0* inst_tile_L0_outp_r1_c0 = nullptr;
  if (!inst_tile_L0_outp_r1_c0) inst_tile_L0_outp_r1_c0 = new Vtile_L0_outp_r1_c0("tile_L0_outp_r1_c0");
  copy_slice_to_wide(inst_tile_L0_outp_r1_c0->x_flat, x_flat, 0, 512);
  inst_tile_L0_outp_r1_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_outp_r1_c0->y_flat, lr * 11, 11);
    acc[72 + lr] += sext_n(raw, 11);
  }
  static Vtile_L0_outp_r2_c0* inst_tile_L0_outp_r2_c0 = nullptr;
  if (!inst_tile_L0_outp_r2_c0) inst_tile_L0_outp_r2_c0 = new Vtile_L0_outp_r2_c0("tile_L0_outp_r2_c0");
  copy_slice_to_wide(inst_tile_L0_outp_r2_c0->x_flat, x_flat, 0, 512);
  inst_tile_L0_outp_r2_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_outp_r2_c0->y_flat, lr * 11, 11);
    acc[144 + lr] += sext_n(raw, 11);
  }
  static Vtile_L0_outp_r3_c0* inst_tile_L0_outp_r3_c0 = nullptr;
  if (!inst_tile_L0_outp_r3_c0) inst_tile_L0_outp_r3_c0 = new Vtile_L0_outp_r3_c0("tile_L0_outp_r3_c0");
  copy_slice_to_wide(inst_tile_L0_outp_r3_c0->x_flat, x_flat, 0, 512);
  inst_tile_L0_outp_r3_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_outp_r3_c0->y_flat, lr * 11, 11);
    acc[216 + lr] += sext_n(raw, 11);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L0_w1(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[1104];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[1104];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L0_w1_r0_c0* inst_tile_L0_w1_r0_c0 = nullptr;
  if (!inst_tile_L0_w1_r0_c0) inst_tile_L0_w1_r0_c0 = new Vtile_L0_w1_r0_c0("tile_L0_w1_r0_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r1_c0* inst_tile_L0_w1_r1_c0 = nullptr;
  if (!inst_tile_L0_w1_r1_c0) inst_tile_L0_w1_r1_c0 = new Vtile_L0_w1_r1_c0("tile_L0_w1_r1_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r2_c0* inst_tile_L0_w1_r2_c0 = nullptr;
  if (!inst_tile_L0_w1_r2_c0) inst_tile_L0_w1_r2_c0 = new Vtile_L0_w1_r2_c0("tile_L0_w1_r2_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r3_c0* inst_tile_L0_w1_r3_c0 = nullptr;
  if (!inst_tile_L0_w1_r3_c0) inst_tile_L0_w1_r3_c0 = new Vtile_L0_w1_r3_c0("tile_L0_w1_r3_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r4_c0* inst_tile_L0_w1_r4_c0 = nullptr;
  if (!inst_tile_L0_w1_r4_c0) inst_tile_L0_w1_r4_c0 = new Vtile_L0_w1_r4_c0("tile_L0_w1_r4_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r5_c0* inst_tile_L0_w1_r5_c0 = nullptr;
  if (!inst_tile_L0_w1_r5_c0) inst_tile_L0_w1_r5_c0 = new Vtile_L0_w1_r5_c0("tile_L0_w1_r5_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r6_c0* inst_tile_L0_w1_r6_c0 = nullptr;
  if (!inst_tile_L0_w1_r6_c0) inst_tile_L0_w1_r6_c0 = new Vtile_L0_w1_r6_c0("tile_L0_w1_r6_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r7_c0* inst_tile_L0_w1_r7_c0 = nullptr;
  if (!inst_tile_L0_w1_r7_c0) inst_tile_L0_w1_r7_c0 = new Vtile_L0_w1_r7_c0("tile_L0_w1_r7_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r8_c0* inst_tile_L0_w1_r8_c0 = nullptr;
  if (!inst_tile_L0_w1_r8_c0) inst_tile_L0_w1_r8_c0 = new Vtile_L0_w1_r8_c0("tile_L0_w1_r8_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r9_c0* inst_tile_L0_w1_r9_c0 = nullptr;
  if (!inst_tile_L0_w1_r9_c0) inst_tile_L0_w1_r9_c0 = new Vtile_L0_w1_r9_c0("tile_L0_w1_r9_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r9_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r9_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r9_c0->y_flat, lr * 12, 12);
    acc[288 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r10_c0* inst_tile_L0_w1_r10_c0 = nullptr;
  if (!inst_tile_L0_w1_r10_c0) inst_tile_L0_w1_r10_c0 = new Vtile_L0_w1_r10_c0("tile_L0_w1_r10_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r10_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r10_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r10_c0->y_flat, lr * 12, 12);
    acc[320 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r11_c0* inst_tile_L0_w1_r11_c0 = nullptr;
  if (!inst_tile_L0_w1_r11_c0) inst_tile_L0_w1_r11_c0 = new Vtile_L0_w1_r11_c0("tile_L0_w1_r11_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r11_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r11_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r11_c0->y_flat, lr * 12, 12);
    acc[352 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r12_c0* inst_tile_L0_w1_r12_c0 = nullptr;
  if (!inst_tile_L0_w1_r12_c0) inst_tile_L0_w1_r12_c0 = new Vtile_L0_w1_r12_c0("tile_L0_w1_r12_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r12_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r12_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r12_c0->y_flat, lr * 12, 12);
    acc[384 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r13_c0* inst_tile_L0_w1_r13_c0 = nullptr;
  if (!inst_tile_L0_w1_r13_c0) inst_tile_L0_w1_r13_c0 = new Vtile_L0_w1_r13_c0("tile_L0_w1_r13_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r13_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r13_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r13_c0->y_flat, lr * 12, 12);
    acc[416 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r14_c0* inst_tile_L0_w1_r14_c0 = nullptr;
  if (!inst_tile_L0_w1_r14_c0) inst_tile_L0_w1_r14_c0 = new Vtile_L0_w1_r14_c0("tile_L0_w1_r14_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r14_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r14_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r14_c0->y_flat, lr * 12, 12);
    acc[448 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r15_c0* inst_tile_L0_w1_r15_c0 = nullptr;
  if (!inst_tile_L0_w1_r15_c0) inst_tile_L0_w1_r15_c0 = new Vtile_L0_w1_r15_c0("tile_L0_w1_r15_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r15_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r15_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r15_c0->y_flat, lr * 12, 12);
    acc[480 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r16_c0* inst_tile_L0_w1_r16_c0 = nullptr;
  if (!inst_tile_L0_w1_r16_c0) inst_tile_L0_w1_r16_c0 = new Vtile_L0_w1_r16_c0("tile_L0_w1_r16_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r16_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r16_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r16_c0->y_flat, lr * 12, 12);
    acc[512 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r17_c0* inst_tile_L0_w1_r17_c0 = nullptr;
  if (!inst_tile_L0_w1_r17_c0) inst_tile_L0_w1_r17_c0 = new Vtile_L0_w1_r17_c0("tile_L0_w1_r17_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r17_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r17_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r17_c0->y_flat, lr * 12, 12);
    acc[544 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r18_c0* inst_tile_L0_w1_r18_c0 = nullptr;
  if (!inst_tile_L0_w1_r18_c0) inst_tile_L0_w1_r18_c0 = new Vtile_L0_w1_r18_c0("tile_L0_w1_r18_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r18_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r18_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r18_c0->y_flat, lr * 12, 12);
    acc[576 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r19_c0* inst_tile_L0_w1_r19_c0 = nullptr;
  if (!inst_tile_L0_w1_r19_c0) inst_tile_L0_w1_r19_c0 = new Vtile_L0_w1_r19_c0("tile_L0_w1_r19_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r19_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r19_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r19_c0->y_flat, lr * 12, 12);
    acc[608 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r20_c0* inst_tile_L0_w1_r20_c0 = nullptr;
  if (!inst_tile_L0_w1_r20_c0) inst_tile_L0_w1_r20_c0 = new Vtile_L0_w1_r20_c0("tile_L0_w1_r20_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r20_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r20_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r20_c0->y_flat, lr * 12, 12);
    acc[640 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r21_c0* inst_tile_L0_w1_r21_c0 = nullptr;
  if (!inst_tile_L0_w1_r21_c0) inst_tile_L0_w1_r21_c0 = new Vtile_L0_w1_r21_c0("tile_L0_w1_r21_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r21_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r21_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r21_c0->y_flat, lr * 12, 12);
    acc[672 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r22_c0* inst_tile_L0_w1_r22_c0 = nullptr;
  if (!inst_tile_L0_w1_r22_c0) inst_tile_L0_w1_r22_c0 = new Vtile_L0_w1_r22_c0("tile_L0_w1_r22_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r22_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r22_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r22_c0->y_flat, lr * 12, 12);
    acc[704 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r23_c0* inst_tile_L0_w1_r23_c0 = nullptr;
  if (!inst_tile_L0_w1_r23_c0) inst_tile_L0_w1_r23_c0 = new Vtile_L0_w1_r23_c0("tile_L0_w1_r23_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r23_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r23_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r23_c0->y_flat, lr * 12, 12);
    acc[736 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r24_c0* inst_tile_L0_w1_r24_c0 = nullptr;
  if (!inst_tile_L0_w1_r24_c0) inst_tile_L0_w1_r24_c0 = new Vtile_L0_w1_r24_c0("tile_L0_w1_r24_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r24_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r24_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r24_c0->y_flat, lr * 12, 12);
    acc[768 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r25_c0* inst_tile_L0_w1_r25_c0 = nullptr;
  if (!inst_tile_L0_w1_r25_c0) inst_tile_L0_w1_r25_c0 = new Vtile_L0_w1_r25_c0("tile_L0_w1_r25_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r25_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r25_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r25_c0->y_flat, lr * 12, 12);
    acc[800 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r26_c0* inst_tile_L0_w1_r26_c0 = nullptr;
  if (!inst_tile_L0_w1_r26_c0) inst_tile_L0_w1_r26_c0 = new Vtile_L0_w1_r26_c0("tile_L0_w1_r26_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r26_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r26_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r26_c0->y_flat, lr * 12, 12);
    acc[832 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r27_c0* inst_tile_L0_w1_r27_c0 = nullptr;
  if (!inst_tile_L0_w1_r27_c0) inst_tile_L0_w1_r27_c0 = new Vtile_L0_w1_r27_c0("tile_L0_w1_r27_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r27_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r27_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r27_c0->y_flat, lr * 12, 12);
    acc[864 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r28_c0* inst_tile_L0_w1_r28_c0 = nullptr;
  if (!inst_tile_L0_w1_r28_c0) inst_tile_L0_w1_r28_c0 = new Vtile_L0_w1_r28_c0("tile_L0_w1_r28_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r28_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r28_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r28_c0->y_flat, lr * 12, 12);
    acc[896 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r29_c0* inst_tile_L0_w1_r29_c0 = nullptr;
  if (!inst_tile_L0_w1_r29_c0) inst_tile_L0_w1_r29_c0 = new Vtile_L0_w1_r29_c0("tile_L0_w1_r29_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r29_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r29_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r29_c0->y_flat, lr * 12, 12);
    acc[928 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r30_c0* inst_tile_L0_w1_r30_c0 = nullptr;
  if (!inst_tile_L0_w1_r30_c0) inst_tile_L0_w1_r30_c0 = new Vtile_L0_w1_r30_c0("tile_L0_w1_r30_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r30_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r30_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r30_c0->y_flat, lr * 12, 12);
    acc[960 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r31_c0* inst_tile_L0_w1_r31_c0 = nullptr;
  if (!inst_tile_L0_w1_r31_c0) inst_tile_L0_w1_r31_c0 = new Vtile_L0_w1_r31_c0("tile_L0_w1_r31_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r31_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r31_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r31_c0->y_flat, lr * 12, 12);
    acc[992 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r32_c0* inst_tile_L0_w1_r32_c0 = nullptr;
  if (!inst_tile_L0_w1_r32_c0) inst_tile_L0_w1_r32_c0 = new Vtile_L0_w1_r32_c0("tile_L0_w1_r32_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r32_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r32_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r32_c0->y_flat, lr * 12, 12);
    acc[1024 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r33_c0* inst_tile_L0_w1_r33_c0 = nullptr;
  if (!inst_tile_L0_w1_r33_c0) inst_tile_L0_w1_r33_c0 = new Vtile_L0_w1_r33_c0("tile_L0_w1_r33_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r33_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r33_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r33_c0->y_flat, lr * 12, 12);
    acc[1056 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w1_r34_c0* inst_tile_L0_w1_r34_c0 = nullptr;
  if (!inst_tile_L0_w1_r34_c0) inst_tile_L0_w1_r34_c0 = new Vtile_L0_w1_r34_c0("tile_L0_w1_r34_c0");
  copy_slice_to_wide(inst_tile_L0_w1_r34_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L0_w1_r34_c0->eval();
  for (int lr = 0; lr < 16; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w1_r34_c0->y_flat, lr * 12, 12);
    acc[1088 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 1104; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L0_w2(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[104];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L0_w2_r0_c0* inst_tile_L0_w2_r0_c0 = nullptr;
  if (!inst_tile_L0_w2_r0_c0) inst_tile_L0_w2_r0_c0 = new Vtile_L0_w2_r0_c0("tile_L0_w2_r0_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r0_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r0_c1* inst_tile_L0_w2_r0_c1 = nullptr;
  if (!inst_tile_L0_w2_r0_c1) inst_tile_L0_w2_r0_c1 = new Vtile_L0_w2_r0_c1("tile_L0_w2_r0_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r0_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r0_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r0_c1->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r0_c2* inst_tile_L0_w2_r0_c2 = nullptr;
  if (!inst_tile_L0_w2_r0_c2) inst_tile_L0_w2_r0_c2 = new Vtile_L0_w2_r0_c2("tile_L0_w2_r0_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r0_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r0_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r0_c2->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r0_c3* inst_tile_L0_w2_r0_c3 = nullptr;
  if (!inst_tile_L0_w2_r0_c3) inst_tile_L0_w2_r0_c3 = new Vtile_L0_w2_r0_c3("tile_L0_w2_r0_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r0_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r0_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r0_c3->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r1_c0* inst_tile_L0_w2_r1_c0 = nullptr;
  if (!inst_tile_L0_w2_r1_c0) inst_tile_L0_w2_r1_c0 = new Vtile_L0_w2_r1_c0("tile_L0_w2_r1_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r1_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r1_c1* inst_tile_L0_w2_r1_c1 = nullptr;
  if (!inst_tile_L0_w2_r1_c1) inst_tile_L0_w2_r1_c1 = new Vtile_L0_w2_r1_c1("tile_L0_w2_r1_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r1_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r1_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r1_c1->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r1_c2* inst_tile_L0_w2_r1_c2 = nullptr;
  if (!inst_tile_L0_w2_r1_c2) inst_tile_L0_w2_r1_c2 = new Vtile_L0_w2_r1_c2("tile_L0_w2_r1_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r1_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r1_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r1_c2->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r1_c3* inst_tile_L0_w2_r1_c3 = nullptr;
  if (!inst_tile_L0_w2_r1_c3) inst_tile_L0_w2_r1_c3 = new Vtile_L0_w2_r1_c3("tile_L0_w2_r1_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r1_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r1_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r1_c3->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r2_c0* inst_tile_L0_w2_r2_c0 = nullptr;
  if (!inst_tile_L0_w2_r2_c0) inst_tile_L0_w2_r2_c0 = new Vtile_L0_w2_r2_c0("tile_L0_w2_r2_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r2_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r2_c1* inst_tile_L0_w2_r2_c1 = nullptr;
  if (!inst_tile_L0_w2_r2_c1) inst_tile_L0_w2_r2_c1 = new Vtile_L0_w2_r2_c1("tile_L0_w2_r2_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r2_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r2_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r2_c1->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r2_c2* inst_tile_L0_w2_r2_c2 = nullptr;
  if (!inst_tile_L0_w2_r2_c2) inst_tile_L0_w2_r2_c2 = new Vtile_L0_w2_r2_c2("tile_L0_w2_r2_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r2_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r2_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r2_c2->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r2_c3* inst_tile_L0_w2_r2_c3 = nullptr;
  if (!inst_tile_L0_w2_r2_c3) inst_tile_L0_w2_r2_c3 = new Vtile_L0_w2_r2_c3("tile_L0_w2_r2_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r2_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r2_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r2_c3->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r3_c0* inst_tile_L0_w2_r3_c0 = nullptr;
  if (!inst_tile_L0_w2_r3_c0) inst_tile_L0_w2_r3_c0 = new Vtile_L0_w2_r3_c0("tile_L0_w2_r3_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r3_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r3_c1* inst_tile_L0_w2_r3_c1 = nullptr;
  if (!inst_tile_L0_w2_r3_c1) inst_tile_L0_w2_r3_c1 = new Vtile_L0_w2_r3_c1("tile_L0_w2_r3_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r3_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r3_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r3_c1->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r3_c2* inst_tile_L0_w2_r3_c2 = nullptr;
  if (!inst_tile_L0_w2_r3_c2) inst_tile_L0_w2_r3_c2 = new Vtile_L0_w2_r3_c2("tile_L0_w2_r3_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r3_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r3_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r3_c2->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r3_c3* inst_tile_L0_w2_r3_c3 = nullptr;
  if (!inst_tile_L0_w2_r3_c3) inst_tile_L0_w2_r3_c3 = new Vtile_L0_w2_r3_c3("tile_L0_w2_r3_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r3_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r3_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r3_c3->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r4_c0* inst_tile_L0_w2_r4_c0 = nullptr;
  if (!inst_tile_L0_w2_r4_c0) inst_tile_L0_w2_r4_c0 = new Vtile_L0_w2_r4_c0("tile_L0_w2_r4_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r4_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r4_c1* inst_tile_L0_w2_r4_c1 = nullptr;
  if (!inst_tile_L0_w2_r4_c1) inst_tile_L0_w2_r4_c1 = new Vtile_L0_w2_r4_c1("tile_L0_w2_r4_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r4_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r4_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r4_c1->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r4_c2* inst_tile_L0_w2_r4_c2 = nullptr;
  if (!inst_tile_L0_w2_r4_c2) inst_tile_L0_w2_r4_c2 = new Vtile_L0_w2_r4_c2("tile_L0_w2_r4_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r4_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r4_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r4_c2->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r4_c3* inst_tile_L0_w2_r4_c3 = nullptr;
  if (!inst_tile_L0_w2_r4_c3) inst_tile_L0_w2_r4_c3 = new Vtile_L0_w2_r4_c3("tile_L0_w2_r4_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r4_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r4_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r4_c3->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r5_c0* inst_tile_L0_w2_r5_c0 = nullptr;
  if (!inst_tile_L0_w2_r5_c0) inst_tile_L0_w2_r5_c0 = new Vtile_L0_w2_r5_c0("tile_L0_w2_r5_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r5_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r5_c1* inst_tile_L0_w2_r5_c1 = nullptr;
  if (!inst_tile_L0_w2_r5_c1) inst_tile_L0_w2_r5_c1 = new Vtile_L0_w2_r5_c1("tile_L0_w2_r5_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r5_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r5_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r5_c1->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r5_c2* inst_tile_L0_w2_r5_c2 = nullptr;
  if (!inst_tile_L0_w2_r5_c2) inst_tile_L0_w2_r5_c2 = new Vtile_L0_w2_r5_c2("tile_L0_w2_r5_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r5_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r5_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r5_c2->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r5_c3* inst_tile_L0_w2_r5_c3 = nullptr;
  if (!inst_tile_L0_w2_r5_c3) inst_tile_L0_w2_r5_c3 = new Vtile_L0_w2_r5_c3("tile_L0_w2_r5_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r5_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r5_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r5_c3->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r6_c0* inst_tile_L0_w2_r6_c0 = nullptr;
  if (!inst_tile_L0_w2_r6_c0) inst_tile_L0_w2_r6_c0 = new Vtile_L0_w2_r6_c0("tile_L0_w2_r6_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r6_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r6_c1* inst_tile_L0_w2_r6_c1 = nullptr;
  if (!inst_tile_L0_w2_r6_c1) inst_tile_L0_w2_r6_c1 = new Vtile_L0_w2_r6_c1("tile_L0_w2_r6_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r6_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r6_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r6_c1->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r6_c2* inst_tile_L0_w2_r6_c2 = nullptr;
  if (!inst_tile_L0_w2_r6_c2) inst_tile_L0_w2_r6_c2 = new Vtile_L0_w2_r6_c2("tile_L0_w2_r6_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r6_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r6_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r6_c2->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r6_c3* inst_tile_L0_w2_r6_c3 = nullptr;
  if (!inst_tile_L0_w2_r6_c3) inst_tile_L0_w2_r6_c3 = new Vtile_L0_w2_r6_c3("tile_L0_w2_r6_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r6_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r6_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r6_c3->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r7_c0* inst_tile_L0_w2_r7_c0 = nullptr;
  if (!inst_tile_L0_w2_r7_c0) inst_tile_L0_w2_r7_c0 = new Vtile_L0_w2_r7_c0("tile_L0_w2_r7_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r7_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r7_c1* inst_tile_L0_w2_r7_c1 = nullptr;
  if (!inst_tile_L0_w2_r7_c1) inst_tile_L0_w2_r7_c1 = new Vtile_L0_w2_r7_c1("tile_L0_w2_r7_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r7_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r7_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r7_c1->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r7_c2* inst_tile_L0_w2_r7_c2 = nullptr;
  if (!inst_tile_L0_w2_r7_c2) inst_tile_L0_w2_r7_c2 = new Vtile_L0_w2_r7_c2("tile_L0_w2_r7_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r7_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r7_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r7_c2->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r7_c3* inst_tile_L0_w2_r7_c3 = nullptr;
  if (!inst_tile_L0_w2_r7_c3) inst_tile_L0_w2_r7_c3 = new Vtile_L0_w2_r7_c3("tile_L0_w2_r7_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r7_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r7_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r7_c3->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r8_c0* inst_tile_L0_w2_r8_c0 = nullptr;
  if (!inst_tile_L0_w2_r8_c0) inst_tile_L0_w2_r8_c0 = new Vtile_L0_w2_r8_c0("tile_L0_w2_r8_c0");
  copy_slice_to_wide(inst_tile_L0_w2_r8_c0->x_flat, x_flat, 0, 828);
  inst_tile_L0_w2_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r8_c1* inst_tile_L0_w2_r8_c1 = nullptr;
  if (!inst_tile_L0_w2_r8_c1) inst_tile_L0_w2_r8_c1 = new Vtile_L0_w2_r8_c1("tile_L0_w2_r8_c1");
  copy_slice_to_wide(inst_tile_L0_w2_r8_c1->x_flat, x_flat, 828, 828);
  inst_tile_L0_w2_r8_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r8_c1->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r8_c2* inst_tile_L0_w2_r8_c2 = nullptr;
  if (!inst_tile_L0_w2_r8_c2) inst_tile_L0_w2_r8_c2 = new Vtile_L0_w2_r8_c2("tile_L0_w2_r8_c2");
  copy_slice_to_wide(inst_tile_L0_w2_r8_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L0_w2_r8_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r8_c2->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L0_w2_r8_c3* inst_tile_L0_w2_r8_c3 = nullptr;
  if (!inst_tile_L0_w2_r8_c3) inst_tile_L0_w2_r8_c3 = new Vtile_L0_w2_r8_c3("tile_L0_w2_r8_c3");
  copy_slice_to_wide(inst_tile_L0_w2_r8_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L0_w2_r8_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L0_w2_r8_c3->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L1_rec_k(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L1_rec_k_r0_c0* inst_tile_L1_rec_k_r0_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r0_c0) inst_tile_L1_rec_k_r0_c0 = new Vtile_L1_rec_k_r0_c0("tile_L1_rec_k_r0_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r1_c0* inst_tile_L1_rec_k_r1_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r1_c0) inst_tile_L1_rec_k_r1_c0 = new Vtile_L1_rec_k_r1_c0("tile_L1_rec_k_r1_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r2_c0* inst_tile_L1_rec_k_r2_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r2_c0) inst_tile_L1_rec_k_r2_c0 = new Vtile_L1_rec_k_r2_c0("tile_L1_rec_k_r2_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r3_c0* inst_tile_L1_rec_k_r3_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r3_c0) inst_tile_L1_rec_k_r3_c0 = new Vtile_L1_rec_k_r3_c0("tile_L1_rec_k_r3_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r4_c0* inst_tile_L1_rec_k_r4_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r4_c0) inst_tile_L1_rec_k_r4_c0 = new Vtile_L1_rec_k_r4_c0("tile_L1_rec_k_r4_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r5_c0* inst_tile_L1_rec_k_r5_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r5_c0) inst_tile_L1_rec_k_r5_c0 = new Vtile_L1_rec_k_r5_c0("tile_L1_rec_k_r5_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r6_c0* inst_tile_L1_rec_k_r6_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r6_c0) inst_tile_L1_rec_k_r6_c0 = new Vtile_L1_rec_k_r6_c0("tile_L1_rec_k_r6_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r7_c0* inst_tile_L1_rec_k_r7_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r7_c0) inst_tile_L1_rec_k_r7_c0 = new Vtile_L1_rec_k_r7_c0("tile_L1_rec_k_r7_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_k_r8_c0* inst_tile_L1_rec_k_r8_c0 = nullptr;
  if (!inst_tile_L1_rec_k_r8_c0) inst_tile_L1_rec_k_r8_c0 = new Vtile_L1_rec_k_r8_c0("tile_L1_rec_k_r8_c0");
  copy_slice_to_wide(inst_tile_L1_rec_k_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_k_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_k_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L1_rec_v(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L1_rec_v_r0_c0* inst_tile_L1_rec_v_r0_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r0_c0) inst_tile_L1_rec_v_r0_c0 = new Vtile_L1_rec_v_r0_c0("tile_L1_rec_v_r0_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r1_c0* inst_tile_L1_rec_v_r1_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r1_c0) inst_tile_L1_rec_v_r1_c0 = new Vtile_L1_rec_v_r1_c0("tile_L1_rec_v_r1_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r2_c0* inst_tile_L1_rec_v_r2_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r2_c0) inst_tile_L1_rec_v_r2_c0 = new Vtile_L1_rec_v_r2_c0("tile_L1_rec_v_r2_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r3_c0* inst_tile_L1_rec_v_r3_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r3_c0) inst_tile_L1_rec_v_r3_c0 = new Vtile_L1_rec_v_r3_c0("tile_L1_rec_v_r3_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r4_c0* inst_tile_L1_rec_v_r4_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r4_c0) inst_tile_L1_rec_v_r4_c0 = new Vtile_L1_rec_v_r4_c0("tile_L1_rec_v_r4_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r5_c0* inst_tile_L1_rec_v_r5_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r5_c0) inst_tile_L1_rec_v_r5_c0 = new Vtile_L1_rec_v_r5_c0("tile_L1_rec_v_r5_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r6_c0* inst_tile_L1_rec_v_r6_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r6_c0) inst_tile_L1_rec_v_r6_c0 = new Vtile_L1_rec_v_r6_c0("tile_L1_rec_v_r6_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r7_c0* inst_tile_L1_rec_v_r7_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r7_c0) inst_tile_L1_rec_v_r7_c0 = new Vtile_L1_rec_v_r7_c0("tile_L1_rec_v_r7_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_v_r8_c0* inst_tile_L1_rec_v_r8_c0 = nullptr;
  if (!inst_tile_L1_rec_v_r8_c0) inst_tile_L1_rec_v_r8_c0 = new Vtile_L1_rec_v_r8_c0("tile_L1_rec_v_r8_c0");
  copy_slice_to_wide(inst_tile_L1_rec_v_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_v_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_v_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L1_rec_out(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L1_rec_out_r0_c0* inst_tile_L1_rec_out_r0_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r0_c0) inst_tile_L1_rec_out_r0_c0 = new Vtile_L1_rec_out_r0_c0("tile_L1_rec_out_r0_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r1_c0* inst_tile_L1_rec_out_r1_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r1_c0) inst_tile_L1_rec_out_r1_c0 = new Vtile_L1_rec_out_r1_c0("tile_L1_rec_out_r1_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r2_c0* inst_tile_L1_rec_out_r2_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r2_c0) inst_tile_L1_rec_out_r2_c0 = new Vtile_L1_rec_out_r2_c0("tile_L1_rec_out_r2_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r3_c0* inst_tile_L1_rec_out_r3_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r3_c0) inst_tile_L1_rec_out_r3_c0 = new Vtile_L1_rec_out_r3_c0("tile_L1_rec_out_r3_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r4_c0* inst_tile_L1_rec_out_r4_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r4_c0) inst_tile_L1_rec_out_r4_c0 = new Vtile_L1_rec_out_r4_c0("tile_L1_rec_out_r4_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r5_c0* inst_tile_L1_rec_out_r5_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r5_c0) inst_tile_L1_rec_out_r5_c0 = new Vtile_L1_rec_out_r5_c0("tile_L1_rec_out_r5_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r6_c0* inst_tile_L1_rec_out_r6_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r6_c0) inst_tile_L1_rec_out_r6_c0 = new Vtile_L1_rec_out_r6_c0("tile_L1_rec_out_r6_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r7_c0* inst_tile_L1_rec_out_r7_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r7_c0) inst_tile_L1_rec_out_r7_c0 = new Vtile_L1_rec_out_r7_c0("tile_L1_rec_out_r7_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_rec_out_r8_c0* inst_tile_L1_rec_out_r8_c0 = nullptr;
  if (!inst_tile_L1_rec_out_r8_c0) inst_tile_L1_rec_out_r8_c0 = new Vtile_L1_rec_out_r8_c0("tile_L1_rec_out_r8_c0");
  copy_slice_to_wide(inst_tile_L1_rec_out_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_rec_out_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_rec_out_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L1_qv(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[200];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[200];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L1_qv_r0_c0* inst_tile_L1_qv_r0_c0 = nullptr;
  if (!inst_tile_L1_qv_r0_c0) inst_tile_L1_qv_r0_c0 = new Vtile_L1_qv_r0_c0("tile_L1_qv_r0_c0");
  copy_slice_to_wide(inst_tile_L1_qv_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_qv_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_qv_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_qv_r1_c0* inst_tile_L1_qv_r1_c0 = nullptr;
  if (!inst_tile_L1_qv_r1_c0) inst_tile_L1_qv_r1_c0 = new Vtile_L1_qv_r1_c0("tile_L1_qv_r1_c0");
  copy_slice_to_wide(inst_tile_L1_qv_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_qv_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_qv_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_qv_r2_c0* inst_tile_L1_qv_r2_c0 = nullptr;
  if (!inst_tile_L1_qv_r2_c0) inst_tile_L1_qv_r2_c0 = new Vtile_L1_qv_r2_c0("tile_L1_qv_r2_c0");
  copy_slice_to_wide(inst_tile_L1_qv_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_qv_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_qv_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_qv_r3_c0* inst_tile_L1_qv_r3_c0 = nullptr;
  if (!inst_tile_L1_qv_r3_c0) inst_tile_L1_qv_r3_c0 = new Vtile_L1_qv_r3_c0("tile_L1_qv_r3_c0");
  copy_slice_to_wide(inst_tile_L1_qv_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_qv_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_qv_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_qv_r4_c0* inst_tile_L1_qv_r4_c0 = nullptr;
  if (!inst_tile_L1_qv_r4_c0) inst_tile_L1_qv_r4_c0 = new Vtile_L1_qv_r4_c0("tile_L1_qv_r4_c0");
  copy_slice_to_wide(inst_tile_L1_qv_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_qv_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_qv_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_qv_r5_c0* inst_tile_L1_qv_r5_c0 = nullptr;
  if (!inst_tile_L1_qv_r5_c0) inst_tile_L1_qv_r5_c0 = new Vtile_L1_qv_r5_c0("tile_L1_qv_r5_c0");
  copy_slice_to_wide(inst_tile_L1_qv_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_qv_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_qv_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_qv_r6_c0* inst_tile_L1_qv_r6_c0 = nullptr;
  if (!inst_tile_L1_qv_r6_c0) inst_tile_L1_qv_r6_c0 = new Vtile_L1_qv_r6_c0("tile_L1_qv_r6_c0");
  copy_slice_to_wide(inst_tile_L1_qv_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_qv_r6_c0->eval();
  for (int lr = 0; lr < 8; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_qv_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 200; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L1_outp(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[16];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L1_outp_r0_c0* inst_tile_L1_outp_r0_c0 = nullptr;
  if (!inst_tile_L1_outp_r0_c0) inst_tile_L1_outp_r0_c0 = new Vtile_L1_outp_r0_c0("tile_L1_outp_r0_c0");
  copy_slice_to_wide(inst_tile_L1_outp_r0_c0->x_flat, x_flat, 0, 512);
  inst_tile_L1_outp_r0_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_outp_r0_c0->y_flat, lr * 11, 11);
    acc[0 + lr] += sext_n(raw, 11);
  }
  static Vtile_L1_outp_r1_c0* inst_tile_L1_outp_r1_c0 = nullptr;
  if (!inst_tile_L1_outp_r1_c0) inst_tile_L1_outp_r1_c0 = new Vtile_L1_outp_r1_c0("tile_L1_outp_r1_c0");
  copy_slice_to_wide(inst_tile_L1_outp_r1_c0->x_flat, x_flat, 0, 512);
  inst_tile_L1_outp_r1_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_outp_r1_c0->y_flat, lr * 11, 11);
    acc[72 + lr] += sext_n(raw, 11);
  }
  static Vtile_L1_outp_r2_c0* inst_tile_L1_outp_r2_c0 = nullptr;
  if (!inst_tile_L1_outp_r2_c0) inst_tile_L1_outp_r2_c0 = new Vtile_L1_outp_r2_c0("tile_L1_outp_r2_c0");
  copy_slice_to_wide(inst_tile_L1_outp_r2_c0->x_flat, x_flat, 0, 512);
  inst_tile_L1_outp_r2_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_outp_r2_c0->y_flat, lr * 11, 11);
    acc[144 + lr] += sext_n(raw, 11);
  }
  static Vtile_L1_outp_r3_c0* inst_tile_L1_outp_r3_c0 = nullptr;
  if (!inst_tile_L1_outp_r3_c0) inst_tile_L1_outp_r3_c0 = new Vtile_L1_outp_r3_c0("tile_L1_outp_r3_c0");
  copy_slice_to_wide(inst_tile_L1_outp_r3_c0->x_flat, x_flat, 0, 512);
  inst_tile_L1_outp_r3_c0->eval();
  for (int lr = 0; lr < 72; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_outp_r3_c0->y_flat, lr * 11, 11);
    acc[216 + lr] += sext_n(raw, 11);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L1_w1(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[1104];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[1104];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L1_w1_r0_c0* inst_tile_L1_w1_r0_c0 = nullptr;
  if (!inst_tile_L1_w1_r0_c0) inst_tile_L1_w1_r0_c0 = new Vtile_L1_w1_r0_c0("tile_L1_w1_r0_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r1_c0* inst_tile_L1_w1_r1_c0 = nullptr;
  if (!inst_tile_L1_w1_r1_c0) inst_tile_L1_w1_r1_c0 = new Vtile_L1_w1_r1_c0("tile_L1_w1_r1_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r2_c0* inst_tile_L1_w1_r2_c0 = nullptr;
  if (!inst_tile_L1_w1_r2_c0) inst_tile_L1_w1_r2_c0 = new Vtile_L1_w1_r2_c0("tile_L1_w1_r2_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r3_c0* inst_tile_L1_w1_r3_c0 = nullptr;
  if (!inst_tile_L1_w1_r3_c0) inst_tile_L1_w1_r3_c0 = new Vtile_L1_w1_r3_c0("tile_L1_w1_r3_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r4_c0* inst_tile_L1_w1_r4_c0 = nullptr;
  if (!inst_tile_L1_w1_r4_c0) inst_tile_L1_w1_r4_c0 = new Vtile_L1_w1_r4_c0("tile_L1_w1_r4_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r5_c0* inst_tile_L1_w1_r5_c0 = nullptr;
  if (!inst_tile_L1_w1_r5_c0) inst_tile_L1_w1_r5_c0 = new Vtile_L1_w1_r5_c0("tile_L1_w1_r5_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r6_c0* inst_tile_L1_w1_r6_c0 = nullptr;
  if (!inst_tile_L1_w1_r6_c0) inst_tile_L1_w1_r6_c0 = new Vtile_L1_w1_r6_c0("tile_L1_w1_r6_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r7_c0* inst_tile_L1_w1_r7_c0 = nullptr;
  if (!inst_tile_L1_w1_r7_c0) inst_tile_L1_w1_r7_c0 = new Vtile_L1_w1_r7_c0("tile_L1_w1_r7_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r8_c0* inst_tile_L1_w1_r8_c0 = nullptr;
  if (!inst_tile_L1_w1_r8_c0) inst_tile_L1_w1_r8_c0 = new Vtile_L1_w1_r8_c0("tile_L1_w1_r8_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r8_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r9_c0* inst_tile_L1_w1_r9_c0 = nullptr;
  if (!inst_tile_L1_w1_r9_c0) inst_tile_L1_w1_r9_c0 = new Vtile_L1_w1_r9_c0("tile_L1_w1_r9_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r9_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r9_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r9_c0->y_flat, lr * 12, 12);
    acc[288 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r10_c0* inst_tile_L1_w1_r10_c0 = nullptr;
  if (!inst_tile_L1_w1_r10_c0) inst_tile_L1_w1_r10_c0 = new Vtile_L1_w1_r10_c0("tile_L1_w1_r10_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r10_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r10_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r10_c0->y_flat, lr * 12, 12);
    acc[320 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r11_c0* inst_tile_L1_w1_r11_c0 = nullptr;
  if (!inst_tile_L1_w1_r11_c0) inst_tile_L1_w1_r11_c0 = new Vtile_L1_w1_r11_c0("tile_L1_w1_r11_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r11_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r11_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r11_c0->y_flat, lr * 12, 12);
    acc[352 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r12_c0* inst_tile_L1_w1_r12_c0 = nullptr;
  if (!inst_tile_L1_w1_r12_c0) inst_tile_L1_w1_r12_c0 = new Vtile_L1_w1_r12_c0("tile_L1_w1_r12_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r12_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r12_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r12_c0->y_flat, lr * 12, 12);
    acc[384 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r13_c0* inst_tile_L1_w1_r13_c0 = nullptr;
  if (!inst_tile_L1_w1_r13_c0) inst_tile_L1_w1_r13_c0 = new Vtile_L1_w1_r13_c0("tile_L1_w1_r13_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r13_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r13_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r13_c0->y_flat, lr * 12, 12);
    acc[416 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r14_c0* inst_tile_L1_w1_r14_c0 = nullptr;
  if (!inst_tile_L1_w1_r14_c0) inst_tile_L1_w1_r14_c0 = new Vtile_L1_w1_r14_c0("tile_L1_w1_r14_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r14_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r14_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r14_c0->y_flat, lr * 12, 12);
    acc[448 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r15_c0* inst_tile_L1_w1_r15_c0 = nullptr;
  if (!inst_tile_L1_w1_r15_c0) inst_tile_L1_w1_r15_c0 = new Vtile_L1_w1_r15_c0("tile_L1_w1_r15_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r15_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r15_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r15_c0->y_flat, lr * 12, 12);
    acc[480 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r16_c0* inst_tile_L1_w1_r16_c0 = nullptr;
  if (!inst_tile_L1_w1_r16_c0) inst_tile_L1_w1_r16_c0 = new Vtile_L1_w1_r16_c0("tile_L1_w1_r16_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r16_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r16_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r16_c0->y_flat, lr * 12, 12);
    acc[512 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r17_c0* inst_tile_L1_w1_r17_c0 = nullptr;
  if (!inst_tile_L1_w1_r17_c0) inst_tile_L1_w1_r17_c0 = new Vtile_L1_w1_r17_c0("tile_L1_w1_r17_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r17_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r17_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r17_c0->y_flat, lr * 12, 12);
    acc[544 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r18_c0* inst_tile_L1_w1_r18_c0 = nullptr;
  if (!inst_tile_L1_w1_r18_c0) inst_tile_L1_w1_r18_c0 = new Vtile_L1_w1_r18_c0("tile_L1_w1_r18_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r18_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r18_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r18_c0->y_flat, lr * 12, 12);
    acc[576 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r19_c0* inst_tile_L1_w1_r19_c0 = nullptr;
  if (!inst_tile_L1_w1_r19_c0) inst_tile_L1_w1_r19_c0 = new Vtile_L1_w1_r19_c0("tile_L1_w1_r19_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r19_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r19_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r19_c0->y_flat, lr * 12, 12);
    acc[608 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r20_c0* inst_tile_L1_w1_r20_c0 = nullptr;
  if (!inst_tile_L1_w1_r20_c0) inst_tile_L1_w1_r20_c0 = new Vtile_L1_w1_r20_c0("tile_L1_w1_r20_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r20_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r20_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r20_c0->y_flat, lr * 12, 12);
    acc[640 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r21_c0* inst_tile_L1_w1_r21_c0 = nullptr;
  if (!inst_tile_L1_w1_r21_c0) inst_tile_L1_w1_r21_c0 = new Vtile_L1_w1_r21_c0("tile_L1_w1_r21_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r21_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r21_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r21_c0->y_flat, lr * 12, 12);
    acc[672 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r22_c0* inst_tile_L1_w1_r22_c0 = nullptr;
  if (!inst_tile_L1_w1_r22_c0) inst_tile_L1_w1_r22_c0 = new Vtile_L1_w1_r22_c0("tile_L1_w1_r22_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r22_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r22_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r22_c0->y_flat, lr * 12, 12);
    acc[704 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r23_c0* inst_tile_L1_w1_r23_c0 = nullptr;
  if (!inst_tile_L1_w1_r23_c0) inst_tile_L1_w1_r23_c0 = new Vtile_L1_w1_r23_c0("tile_L1_w1_r23_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r23_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r23_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r23_c0->y_flat, lr * 12, 12);
    acc[736 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r24_c0* inst_tile_L1_w1_r24_c0 = nullptr;
  if (!inst_tile_L1_w1_r24_c0) inst_tile_L1_w1_r24_c0 = new Vtile_L1_w1_r24_c0("tile_L1_w1_r24_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r24_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r24_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r24_c0->y_flat, lr * 12, 12);
    acc[768 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r25_c0* inst_tile_L1_w1_r25_c0 = nullptr;
  if (!inst_tile_L1_w1_r25_c0) inst_tile_L1_w1_r25_c0 = new Vtile_L1_w1_r25_c0("tile_L1_w1_r25_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r25_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r25_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r25_c0->y_flat, lr * 12, 12);
    acc[800 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r26_c0* inst_tile_L1_w1_r26_c0 = nullptr;
  if (!inst_tile_L1_w1_r26_c0) inst_tile_L1_w1_r26_c0 = new Vtile_L1_w1_r26_c0("tile_L1_w1_r26_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r26_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r26_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r26_c0->y_flat, lr * 12, 12);
    acc[832 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r27_c0* inst_tile_L1_w1_r27_c0 = nullptr;
  if (!inst_tile_L1_w1_r27_c0) inst_tile_L1_w1_r27_c0 = new Vtile_L1_w1_r27_c0("tile_L1_w1_r27_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r27_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r27_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r27_c0->y_flat, lr * 12, 12);
    acc[864 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r28_c0* inst_tile_L1_w1_r28_c0 = nullptr;
  if (!inst_tile_L1_w1_r28_c0) inst_tile_L1_w1_r28_c0 = new Vtile_L1_w1_r28_c0("tile_L1_w1_r28_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r28_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r28_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r28_c0->y_flat, lr * 12, 12);
    acc[896 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r29_c0* inst_tile_L1_w1_r29_c0 = nullptr;
  if (!inst_tile_L1_w1_r29_c0) inst_tile_L1_w1_r29_c0 = new Vtile_L1_w1_r29_c0("tile_L1_w1_r29_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r29_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r29_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r29_c0->y_flat, lr * 12, 12);
    acc[928 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r30_c0* inst_tile_L1_w1_r30_c0 = nullptr;
  if (!inst_tile_L1_w1_r30_c0) inst_tile_L1_w1_r30_c0 = new Vtile_L1_w1_r30_c0("tile_L1_w1_r30_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r30_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r30_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r30_c0->y_flat, lr * 12, 12);
    acc[960 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r31_c0* inst_tile_L1_w1_r31_c0 = nullptr;
  if (!inst_tile_L1_w1_r31_c0) inst_tile_L1_w1_r31_c0 = new Vtile_L1_w1_r31_c0("tile_L1_w1_r31_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r31_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r31_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r31_c0->y_flat, lr * 12, 12);
    acc[992 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r32_c0* inst_tile_L1_w1_r32_c0 = nullptr;
  if (!inst_tile_L1_w1_r32_c0) inst_tile_L1_w1_r32_c0 = new Vtile_L1_w1_r32_c0("tile_L1_w1_r32_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r32_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r32_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r32_c0->y_flat, lr * 12, 12);
    acc[1024 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r33_c0* inst_tile_L1_w1_r33_c0 = nullptr;
  if (!inst_tile_L1_w1_r33_c0) inst_tile_L1_w1_r33_c0 = new Vtile_L1_w1_r33_c0("tile_L1_w1_r33_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r33_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r33_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r33_c0->y_flat, lr * 12, 12);
    acc[1056 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w1_r34_c0* inst_tile_L1_w1_r34_c0 = nullptr;
  if (!inst_tile_L1_w1_r34_c0) inst_tile_L1_w1_r34_c0 = new Vtile_L1_w1_r34_c0("tile_L1_w1_r34_c0");
  copy_slice_to_wide(inst_tile_L1_w1_r34_c0->x_flat, x_flat, 0, 1152);
  inst_tile_L1_w1_r34_c0->eval();
  for (int lr = 0; lr < 16; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w1_r34_c0->y_flat, lr * 12, 12);
    acc[1088 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 1104; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_L1_w2(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[104];
  static svBitVecVal prev_acc[288];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[288];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_L1_w2_r0_c0* inst_tile_L1_w2_r0_c0 = nullptr;
  if (!inst_tile_L1_w2_r0_c0) inst_tile_L1_w2_r0_c0 = new Vtile_L1_w2_r0_c0("tile_L1_w2_r0_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r0_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r0_c1* inst_tile_L1_w2_r0_c1 = nullptr;
  if (!inst_tile_L1_w2_r0_c1) inst_tile_L1_w2_r0_c1 = new Vtile_L1_w2_r0_c1("tile_L1_w2_r0_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r0_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r0_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r0_c1->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r0_c2* inst_tile_L1_w2_r0_c2 = nullptr;
  if (!inst_tile_L1_w2_r0_c2) inst_tile_L1_w2_r0_c2 = new Vtile_L1_w2_r0_c2("tile_L1_w2_r0_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r0_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r0_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r0_c2->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r0_c3* inst_tile_L1_w2_r0_c3 = nullptr;
  if (!inst_tile_L1_w2_r0_c3) inst_tile_L1_w2_r0_c3 = new Vtile_L1_w2_r0_c3("tile_L1_w2_r0_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r0_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r0_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r0_c3->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r1_c0* inst_tile_L1_w2_r1_c0 = nullptr;
  if (!inst_tile_L1_w2_r1_c0) inst_tile_L1_w2_r1_c0 = new Vtile_L1_w2_r1_c0("tile_L1_w2_r1_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r1_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r1_c1* inst_tile_L1_w2_r1_c1 = nullptr;
  if (!inst_tile_L1_w2_r1_c1) inst_tile_L1_w2_r1_c1 = new Vtile_L1_w2_r1_c1("tile_L1_w2_r1_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r1_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r1_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r1_c1->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r1_c2* inst_tile_L1_w2_r1_c2 = nullptr;
  if (!inst_tile_L1_w2_r1_c2) inst_tile_L1_w2_r1_c2 = new Vtile_L1_w2_r1_c2("tile_L1_w2_r1_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r1_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r1_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r1_c2->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r1_c3* inst_tile_L1_w2_r1_c3 = nullptr;
  if (!inst_tile_L1_w2_r1_c3) inst_tile_L1_w2_r1_c3 = new Vtile_L1_w2_r1_c3("tile_L1_w2_r1_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r1_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r1_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r1_c3->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r2_c0* inst_tile_L1_w2_r2_c0 = nullptr;
  if (!inst_tile_L1_w2_r2_c0) inst_tile_L1_w2_r2_c0 = new Vtile_L1_w2_r2_c0("tile_L1_w2_r2_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r2_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r2_c1* inst_tile_L1_w2_r2_c1 = nullptr;
  if (!inst_tile_L1_w2_r2_c1) inst_tile_L1_w2_r2_c1 = new Vtile_L1_w2_r2_c1("tile_L1_w2_r2_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r2_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r2_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r2_c1->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r2_c2* inst_tile_L1_w2_r2_c2 = nullptr;
  if (!inst_tile_L1_w2_r2_c2) inst_tile_L1_w2_r2_c2 = new Vtile_L1_w2_r2_c2("tile_L1_w2_r2_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r2_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r2_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r2_c2->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r2_c3* inst_tile_L1_w2_r2_c3 = nullptr;
  if (!inst_tile_L1_w2_r2_c3) inst_tile_L1_w2_r2_c3 = new Vtile_L1_w2_r2_c3("tile_L1_w2_r2_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r2_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r2_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r2_c3->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r3_c0* inst_tile_L1_w2_r3_c0 = nullptr;
  if (!inst_tile_L1_w2_r3_c0) inst_tile_L1_w2_r3_c0 = new Vtile_L1_w2_r3_c0("tile_L1_w2_r3_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r3_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r3_c1* inst_tile_L1_w2_r3_c1 = nullptr;
  if (!inst_tile_L1_w2_r3_c1) inst_tile_L1_w2_r3_c1 = new Vtile_L1_w2_r3_c1("tile_L1_w2_r3_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r3_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r3_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r3_c1->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r3_c2* inst_tile_L1_w2_r3_c2 = nullptr;
  if (!inst_tile_L1_w2_r3_c2) inst_tile_L1_w2_r3_c2 = new Vtile_L1_w2_r3_c2("tile_L1_w2_r3_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r3_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r3_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r3_c2->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r3_c3* inst_tile_L1_w2_r3_c3 = nullptr;
  if (!inst_tile_L1_w2_r3_c3) inst_tile_L1_w2_r3_c3 = new Vtile_L1_w2_r3_c3("tile_L1_w2_r3_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r3_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r3_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r3_c3->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r4_c0* inst_tile_L1_w2_r4_c0 = nullptr;
  if (!inst_tile_L1_w2_r4_c0) inst_tile_L1_w2_r4_c0 = new Vtile_L1_w2_r4_c0("tile_L1_w2_r4_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r4_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r4_c1* inst_tile_L1_w2_r4_c1 = nullptr;
  if (!inst_tile_L1_w2_r4_c1) inst_tile_L1_w2_r4_c1 = new Vtile_L1_w2_r4_c1("tile_L1_w2_r4_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r4_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r4_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r4_c1->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r4_c2* inst_tile_L1_w2_r4_c2 = nullptr;
  if (!inst_tile_L1_w2_r4_c2) inst_tile_L1_w2_r4_c2 = new Vtile_L1_w2_r4_c2("tile_L1_w2_r4_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r4_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r4_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r4_c2->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r4_c3* inst_tile_L1_w2_r4_c3 = nullptr;
  if (!inst_tile_L1_w2_r4_c3) inst_tile_L1_w2_r4_c3 = new Vtile_L1_w2_r4_c3("tile_L1_w2_r4_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r4_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r4_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r4_c3->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r5_c0* inst_tile_L1_w2_r5_c0 = nullptr;
  if (!inst_tile_L1_w2_r5_c0) inst_tile_L1_w2_r5_c0 = new Vtile_L1_w2_r5_c0("tile_L1_w2_r5_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r5_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r5_c1* inst_tile_L1_w2_r5_c1 = nullptr;
  if (!inst_tile_L1_w2_r5_c1) inst_tile_L1_w2_r5_c1 = new Vtile_L1_w2_r5_c1("tile_L1_w2_r5_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r5_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r5_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r5_c1->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r5_c2* inst_tile_L1_w2_r5_c2 = nullptr;
  if (!inst_tile_L1_w2_r5_c2) inst_tile_L1_w2_r5_c2 = new Vtile_L1_w2_r5_c2("tile_L1_w2_r5_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r5_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r5_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r5_c2->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r5_c3* inst_tile_L1_w2_r5_c3 = nullptr;
  if (!inst_tile_L1_w2_r5_c3) inst_tile_L1_w2_r5_c3 = new Vtile_L1_w2_r5_c3("tile_L1_w2_r5_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r5_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r5_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r5_c3->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r6_c0* inst_tile_L1_w2_r6_c0 = nullptr;
  if (!inst_tile_L1_w2_r6_c0) inst_tile_L1_w2_r6_c0 = new Vtile_L1_w2_r6_c0("tile_L1_w2_r6_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r6_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r6_c1* inst_tile_L1_w2_r6_c1 = nullptr;
  if (!inst_tile_L1_w2_r6_c1) inst_tile_L1_w2_r6_c1 = new Vtile_L1_w2_r6_c1("tile_L1_w2_r6_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r6_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r6_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r6_c1->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r6_c2* inst_tile_L1_w2_r6_c2 = nullptr;
  if (!inst_tile_L1_w2_r6_c2) inst_tile_L1_w2_r6_c2 = new Vtile_L1_w2_r6_c2("tile_L1_w2_r6_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r6_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r6_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r6_c2->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r6_c3* inst_tile_L1_w2_r6_c3 = nullptr;
  if (!inst_tile_L1_w2_r6_c3) inst_tile_L1_w2_r6_c3 = new Vtile_L1_w2_r6_c3("tile_L1_w2_r6_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r6_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r6_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r6_c3->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r7_c0* inst_tile_L1_w2_r7_c0 = nullptr;
  if (!inst_tile_L1_w2_r7_c0) inst_tile_L1_w2_r7_c0 = new Vtile_L1_w2_r7_c0("tile_L1_w2_r7_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r7_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r7_c1* inst_tile_L1_w2_r7_c1 = nullptr;
  if (!inst_tile_L1_w2_r7_c1) inst_tile_L1_w2_r7_c1 = new Vtile_L1_w2_r7_c1("tile_L1_w2_r7_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r7_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r7_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r7_c1->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r7_c2* inst_tile_L1_w2_r7_c2 = nullptr;
  if (!inst_tile_L1_w2_r7_c2) inst_tile_L1_w2_r7_c2 = new Vtile_L1_w2_r7_c2("tile_L1_w2_r7_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r7_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r7_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r7_c2->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r7_c3* inst_tile_L1_w2_r7_c3 = nullptr;
  if (!inst_tile_L1_w2_r7_c3) inst_tile_L1_w2_r7_c3 = new Vtile_L1_w2_r7_c3("tile_L1_w2_r7_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r7_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r7_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r7_c3->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r8_c0* inst_tile_L1_w2_r8_c0 = nullptr;
  if (!inst_tile_L1_w2_r8_c0) inst_tile_L1_w2_r8_c0 = new Vtile_L1_w2_r8_c0("tile_L1_w2_r8_c0");
  copy_slice_to_wide(inst_tile_L1_w2_r8_c0->x_flat, x_flat, 0, 828);
  inst_tile_L1_w2_r8_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r8_c0->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r8_c1* inst_tile_L1_w2_r8_c1 = nullptr;
  if (!inst_tile_L1_w2_r8_c1) inst_tile_L1_w2_r8_c1 = new Vtile_L1_w2_r8_c1("tile_L1_w2_r8_c1");
  copy_slice_to_wide(inst_tile_L1_w2_r8_c1->x_flat, x_flat, 828, 828);
  inst_tile_L1_w2_r8_c1->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r8_c1->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r8_c2* inst_tile_L1_w2_r8_c2 = nullptr;
  if (!inst_tile_L1_w2_r8_c2) inst_tile_L1_w2_r8_c2 = new Vtile_L1_w2_r8_c2("tile_L1_w2_r8_c2");
  copy_slice_to_wide(inst_tile_L1_w2_r8_c2->x_flat, x_flat, 1656, 828);
  inst_tile_L1_w2_r8_c2->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r8_c2->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  static Vtile_L1_w2_r8_c3* inst_tile_L1_w2_r8_c3 = nullptr;
  if (!inst_tile_L1_w2_r8_c3) inst_tile_L1_w2_r8_c3 = new Vtile_L1_w2_r8_c3("tile_L1_w2_r8_c3");
  copy_slice_to_wide(inst_tile_L1_w2_r8_c3->x_flat, x_flat, 2484, 828);
  inst_tile_L1_w2_r8_c3->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_L1_w2_r8_c3->y_flat, lr * 12, 12);
    acc[256 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 288; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

void dpi_eval_head(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {
  static bool init = false;
  static svBitVecVal prev_x[36];
  static svBitVecVal prev_acc[256];
  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {
    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));
    return;
  }
  std::memcpy(prev_x, x_flat, sizeof(prev_x));
  init = true;
  int32_t acc[256];
  std::memset(acc, 0, sizeof(acc));
  static Vtile_head_r0_c0* inst_tile_head_r0_c0 = nullptr;
  if (!inst_tile_head_r0_c0) inst_tile_head_r0_c0 = new Vtile_head_r0_c0("tile_head_r0_c0");
  copy_slice_to_wide(inst_tile_head_r0_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r0_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r0_c0->y_flat, lr * 12, 12);
    acc[0 + lr] += sext_n(raw, 12);
  }
  static Vtile_head_r1_c0* inst_tile_head_r1_c0 = nullptr;
  if (!inst_tile_head_r1_c0) inst_tile_head_r1_c0 = new Vtile_head_r1_c0("tile_head_r1_c0");
  copy_slice_to_wide(inst_tile_head_r1_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r1_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r1_c0->y_flat, lr * 12, 12);
    acc[32 + lr] += sext_n(raw, 12);
  }
  static Vtile_head_r2_c0* inst_tile_head_r2_c0 = nullptr;
  if (!inst_tile_head_r2_c0) inst_tile_head_r2_c0 = new Vtile_head_r2_c0("tile_head_r2_c0");
  copy_slice_to_wide(inst_tile_head_r2_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r2_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r2_c0->y_flat, lr * 12, 12);
    acc[64 + lr] += sext_n(raw, 12);
  }
  static Vtile_head_r3_c0* inst_tile_head_r3_c0 = nullptr;
  if (!inst_tile_head_r3_c0) inst_tile_head_r3_c0 = new Vtile_head_r3_c0("tile_head_r3_c0");
  copy_slice_to_wide(inst_tile_head_r3_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r3_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r3_c0->y_flat, lr * 12, 12);
    acc[96 + lr] += sext_n(raw, 12);
  }
  static Vtile_head_r4_c0* inst_tile_head_r4_c0 = nullptr;
  if (!inst_tile_head_r4_c0) inst_tile_head_r4_c0 = new Vtile_head_r4_c0("tile_head_r4_c0");
  copy_slice_to_wide(inst_tile_head_r4_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r4_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r4_c0->y_flat, lr * 12, 12);
    acc[128 + lr] += sext_n(raw, 12);
  }
  static Vtile_head_r5_c0* inst_tile_head_r5_c0 = nullptr;
  if (!inst_tile_head_r5_c0) inst_tile_head_r5_c0 = new Vtile_head_r5_c0("tile_head_r5_c0");
  copy_slice_to_wide(inst_tile_head_r5_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r5_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r5_c0->y_flat, lr * 12, 12);
    acc[160 + lr] += sext_n(raw, 12);
  }
  static Vtile_head_r6_c0* inst_tile_head_r6_c0 = nullptr;
  if (!inst_tile_head_r6_c0) inst_tile_head_r6_c0 = new Vtile_head_r6_c0("tile_head_r6_c0");
  copy_slice_to_wide(inst_tile_head_r6_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r6_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r6_c0->y_flat, lr * 12, 12);
    acc[192 + lr] += sext_n(raw, 12);
  }
  static Vtile_head_r7_c0* inst_tile_head_r7_c0 = nullptr;
  if (!inst_tile_head_r7_c0) inst_tile_head_r7_c0 = new Vtile_head_r7_c0("tile_head_r7_c0");
  copy_slice_to_wide(inst_tile_head_r7_c0->x_flat, x_flat, 0, 1152);
  inst_tile_head_r7_c0->eval();
  for (int lr = 0; lr < 32; lr++) {
    uint32_t raw = get_wide_bits(inst_tile_head_r7_c0->y_flat, lr * 12, 12);
    acc[224 + lr] += sext_n(raw, 12);
  }
  for (int r = 0; r < 256; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);
}

} // extern "C"
