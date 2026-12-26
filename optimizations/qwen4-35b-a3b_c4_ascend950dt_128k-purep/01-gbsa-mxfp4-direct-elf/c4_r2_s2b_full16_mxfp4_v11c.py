"""Manual-scheduled mixed AIC/AIV MXFP4 (A4C4) G=4 Union Direct-ELF kernel (R2-S2B-C4).

Key design deltas vs C8 (MXFP8 full16 mt44_dks_v2_chunk11):
- Q/K/V data: DT_FLOAT4_E2M1 (packed float4_e2m1x2_t, 128 B/token = 4 stripes x 32 B).
- KKVV-NZ-FP4 shadow slab (SHADOW_SLAB=1): (PAGES, Hkv=2, 8, 4096) uint8 = 64 KB/page
  (4 K stripes + 4 V stripes, 4096 B/stripe = 128 tokens x 32 B; 2x fewer GM->UB bursts).
- Stage2B (c4_r2_s2b_meta_kkvv_fp4_v8_noksg.patch): pg_shift = 16 (Hkv=2, 64 KB/page),
  128-token page table (--block-size 2304 = 18 x 128), zero KSG materialization.
- Direct K-scale L2 load: AIV in-place 6x vintlv (identical 8 B/token E8M0 layout).
- UB budget: kb halves 128 KB -> 64 KB, freeing 64 KB UB so full MT=44 mask_ub
  (2 x 5632 x 2 B = 22.5 KB) preloads once per task with ZERO loop T.copy (total UB ~182 KB / 256 KB).
- P quantization: exact ops-transformer_9934 A4C4 group-32 dynamic MXFP4
  (CX = 6.0, log2Cx = 2.5849625f, log2CxCeil = 3.0f, ln(1.5) shift, E8M0 scale).
- V scale: confirmed static per-channel (per-Hkv, per-D=256) in ops-transformer_9934
  gbsa_block_mmad_pv_arch35_mxfp4.hpp; PV uses unit 0x7f7f L1 scale while exact
  FP32 VSCALE (2^(e8m0 - 127)) is applied once at final output epilogue (zero
  cross-page 4-token vs 32-token misalignment).
"""

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:  # Allow host-side import/AST/unit-test inspection without NPU TileLang
    tilelang = None
    T = None

C4_DEFAULT_CFG = dict(
    Tq=8192,
    G=4,
    Hq=16,
    Hkv=2,
    HPB=8,
    D=256,
    NT=128,
    PAGES=4096,
    NG=2048,
    MAXTILES=44,
    PROGS=28,
    CX=6.0,
)

HELPER_TMPL_C4 = r'''
#include <tl_templates/ascend/simd_inst.h>
#include <tl_templates/ascend/gemm.h>

#ifndef TL_FP4_T
#define TL_FP4_T float4_e2m1x2_t
#endif

static constexpr float C4_LN2 = 0.6931471805599453f;
static constexpr float C4_INV_LN2 = 1.4426950408889634f;
static constexpr float C4_LN1P5 = 0.4054651081081644f;
static constexpr float C4_LOG2_CX = 2.584962500721156f;   // log2(6.0)
static constexpr float C4_LOG2_CX_CEIL = 3.0f;            // ceil(log2(6.0))
static constexpr float C4_SCALE_OFFSET = -3.0f;
static constexpr float C4_SCALE_BIAS = 124.0f;            // 127.0f - 3.0f

// 8-stripe (4 K + 4 V) KKVV-NZ-FP4 GM->UB gather: 4096 B/stripe per page, 2048 B/stripe in UB.
__aicore__ inline void tl_gm2ub_nz_fp4(__ubuf__ void* dst, int64_t dst_off, __gm__ void* src,
                                       int64_t src_off, int32_t nblk) {
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)dst + dst_off, ((__gm__ uint8_t*)src) + src_off,
                       8U, (uint32_t)(nblk * 128), 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), (uint64_t)4096, (uint32_t)2048);
}

__aicore__ inline void tl_load_tile_nz_fp4(__ubuf__ void* kb_base, int64_t kb_off, __gm__ void* kv_base,
                                           __ubuf__ void* meta_base, __ubuf__ void* cnt_base,
                                           int32_t tile, int32_t hk_byte_off) {
  __ubuf__ int32_t* cnt = (__ubuf__ int32_t*)cnt_base;
  __ubuf__ int64_t* meta = (__ubuf__ int64_t*)meta_base;
  int32_t npc = cnt[tile];
  __ubuf__ int64_t* mp = meta + (int64_t)tile * __NBH__;
  for (int32_t i = 0; i < npc; ++i) {
    int64_t dsc = mp[i];
    int64_t src_off = (dsc & 0xffffffffLL) + hk_byte_off;
    int32_t dst_off = (int32_t)((dsc >> 32) & 0xffff);
    int32_t nblk = (int32_t)((dsc >> 48) & 0xff) + 1;
    tl_gm2ub_nz_fp4(kb_base, kb_off + dst_off, kv_base, src_off, nblk);
  }
}

// Copy ND p_row [rows, 64 B] -> NZ p_l1 [2 stripes, dst_rows, 32 B] directly (zero scatter)
__aicore__ inline void tl_ub2l1_p_fp4(__cbuf__ void* dst, int32_t dst_off_bytes,
                                      __ubuf__ void* src, int32_t src_off_bytes, int32_t rows, int32_t dst_rows) {
  __ubuf__ uint8_t* sp = (__ubuf__ uint8_t*)src + src_off_bytes;
  asc_copy_ub2l1((__cbuf__ uint8_t*)dst + dst_off_bytes, sp,
                 (uint16_t)rows, 1U, 1U, 0U);
  asc_copy_ub2l1((__cbuf__ uint8_t*)dst + dst_off_bytes + dst_rows * 32, sp + 32,
                 (uint16_t)rows, 1U, 1U, 0U);
}

// Bit-exact 64-tok x 256-ch FP4 transpose (8 KB -> 8 KB):
// Input:  4 stripes x [64 tok, 32 B (64 ch)] in kb_v
// Output: [256 ch, 32 B (64 tok)] in v_tr (exact 1 stripe of NZ V^T for TRANS_B=true PV!)
// Pure-vector 5-stage vintlv<uint8_t> transpose (20 insts/stripe = 80 insts total, ZERO scalar code!):
// Input kb_v is 4 stripes x [32 tok-pairs, 64 ch] (pre-repacked by Stage 1);
// Output v_tr is 4 stripes x [64 ch, 32 tok-pairs] = exact [256 ch, 64 tok] NZ V^T stripe!
// v11c: Fused ks_transpose_64x4 + transpose_v_fp4_64x256 (1 VF launch/tile, ZERO mem_bar(VST_VLD);
// both ks_ub and kb come from MTE2 already synced by tl_kb_loaded_wait).
__simd_vf__ inline void tl_ks_and_v_transpose_vf(
    __ubuf__ void* ks_base, int32_t ks_slot,
    __ubuf__ void* dst_vtr, int32_t dst_off,
    __ubuf__ void* src_kb_base, int32_t src_off) {
  __ubuf__ uint16_t* kbuf = (__ubuf__ uint16_t*)ks_base + ks_slot * 256;
  vector_bool all16 = asc_create_mask_b16(PAT_ALL);
  auto kx = simd_inst::vlds_norm<uint16_t>(kbuf, 0);
  auto ky = simd_inst::vlds_norm<uint16_t>(kbuf + 128, 0);
  auto kp0 = simd_inst::vintlv(kx, ky);
  auto kp1 = simd_inst::vintlv(kp0.v0, kp0.v1);
  auto kp2 = simd_inst::vintlv(kp1.v0, kp1.v1);
  auto kp3 = simd_inst::vintlv(kp2.v0, kp2.v1);
  auto kp4 = simd_inst::vintlv(kp3.v0, kp3.v1);
  auto kp5 = simd_inst::vintlv(kp4.v0, kp4.v1);
  simd_inst::vsts_norm(kp5.v0, kbuf, 0, all16);
  simd_inst::vsts_norm(kp5.v1, kbuf + 128, 0, all16);
  __ubuf__ uint8_t* src = (__ubuf__ uint8_t*)src_kb_base + src_off;
  __ubuf__ uint8_t* dst = (__ubuf__ uint8_t*)dst_vtr + dst_off;
  vector_bool all8 = asc_create_mask_b8(PAT_ALL);
  for (int32_t st = 0; st < 4; ++st) {
    __ubuf__ uint8_t* sb = src + st * 2048;
    __ubuf__ uint8_t* db = dst + st * 2048;
    auto r0 = simd_inst::vlds_norm<uint8_t>(sb + 0, 0);
    auto r1 = simd_inst::vlds_norm<uint8_t>(sb + 256, 0);
    auto r2 = simd_inst::vlds_norm<uint8_t>(sb + 512, 0);
    auto r3 = simd_inst::vlds_norm<uint8_t>(sb + 768, 0);
    auto r4 = simd_inst::vlds_norm<uint8_t>(sb + 1024, 0);
    auto r5 = simd_inst::vlds_norm<uint8_t>(sb + 1280, 0);
    auto r6 = simd_inst::vlds_norm<uint8_t>(sb + 1536, 0);
    auto r7 = simd_inst::vlds_norm<uint8_t>(sb + 1792, 0);
    // Stage 1
    auto a0 = simd_inst::vintlv(r0, r4); auto a1 = simd_inst::vintlv(r1, r5);
    auto a2 = simd_inst::vintlv(r2, r6); auto a3 = simd_inst::vintlv(r3, r7);
    // Stage 2
    auto b0 = simd_inst::vintlv(a0.v0, a2.v0); auto b1 = simd_inst::vintlv(a0.v1, a2.v1);
    auto b2 = simd_inst::vintlv(a1.v0, a3.v0); auto b3 = simd_inst::vintlv(a1.v1, a3.v1);
    // Stage 3
    auto c0 = simd_inst::vintlv(b0.v0, b2.v0); auto c1 = simd_inst::vintlv(b0.v1, b2.v1);
    auto c2 = simd_inst::vintlv(b1.v0, b3.v0); auto c3 = simd_inst::vintlv(b1.v1, b3.v1);
    // Stage 4
    auto d0 = simd_inst::vintlv(c0.v0, c2.v0); auto d1 = simd_inst::vintlv(c0.v1, c2.v1);
    auto d2 = simd_inst::vintlv(c1.v0, c3.v0); auto d3 = simd_inst::vintlv(c1.v1, c3.v1);
    // Stage 5
    auto e0 = simd_inst::vintlv(d0.v0, d2.v0); auto e1 = simd_inst::vintlv(d0.v1, d2.v1);
    auto e2 = simd_inst::vintlv(d1.v0, d3.v0); auto e3 = simd_inst::vintlv(d1.v1, d3.v1);
    simd_inst::vsts_norm(e0.v0, db + 0, 0, all8);
    simd_inst::vsts_norm(e0.v1, db + 256, 0, all8);
    simd_inst::vsts_norm(e1.v0, db + 512, 0, all8);
    simd_inst::vsts_norm(e1.v1, db + 768, 0, all8);
    simd_inst::vsts_norm(e2.v0, db + 1024, 0, all8);
    simd_inst::vsts_norm(e2.v1, db + 1280, 0, all8);
    simd_inst::vsts_norm(e3.v0, db + 1536, 0, all8);
    simd_inst::vsts_norm(e3.v1, db + 1792, 0, all8);
  }
}

// Load 64-token dynamic E8M0 k_scale directly from K_SCALE_CACHE [PAGES, Hkv, 128, 8] using PIECES
__aicore__ inline void tl_load_kscale_from_pieces(__ubuf__ void* ks_ub, int32_t ks_slot, __gm__ void* ksc_gm,
                                                  __ubuf__ void* meta_base, __ubuf__ void* cnt_base,
                                                  int32_t tile, int32_t hk, int32_t Hkv) {
  __ubuf__ int32_t* cnt = (__ubuf__ int32_t*)cnt_base;
  __ubuf__ int64_t* meta = (__ubuf__ int64_t*)meta_base;
  __ubuf__ uint8_t* dst = (__ubuf__ uint8_t*)ks_ub + ks_slot * 512;
  __gm__ uint8_t* src = (__gm__ uint8_t*)ksc_gm;
  int32_t npc = cnt[tile];
  __ubuf__ int64_t* mp = meta + (int64_t)tile * __NBH__;
  for (int32_t i = 0; i < npc; ++i) {
    int64_t dsc = mp[i];
    uint32_t lo32 = (uint32_t)(dsc & 0xffffffffLL);
    uint32_t pg = lo32 >> 16;
    uint32_t blk = (lo32 >> 7) & 31u;
    int32_t dst_blk = (int32_t)(((dsc >> 32) & 0xffff) >> 7);
    int32_t nblk = (int32_t)((dsc >> 48) & 0xff) + 1;
    int64_t src_off = ((int64_t)pg * Hkv + hk) * 1024LL + (int64_t)blk * 32LL;
    asc_copy_gm2ub_align(dst + dst_blk * 32, src + src_off, 1U, (uint32_t)(nblk * 32), 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
  }
}

// Push transposed 4-stripe x 64-tok (512 B) k_scale from UB -> ks_l1[slot, 4 stripes, 128 tok]
__aicore__ inline void tl_ub2l1_ks_half(__cbuf__ void* ks_l1, int32_t slot, int32_t sid, __ubuf__ void* ks_ub, int32_t ks_slot) {
  // Each stripe is 64 uint16 = 128 B = 4 blocks of 32 B; dstGap = 4 blocks (skip other half-tile)
  asc_copy_ub2l1((__cbuf__ uint8_t*)ks_l1 + slot * 1024 + sid * 128, (__ubuf__ uint8_t*)ks_ub + ks_slot * 512,
                 4U, 4U, 0U, 4U);
}

__aicore__ inline void tl_ub2l1_kv_half_fp4(__cbuf__ void* dst, int32_t dst_off_bytes, __ubuf__ void* src,
                                            int32_t src_off_bytes, int32_t stripes, int32_t rows, int32_t dst_rows) {
  asc_copy_ub2l1((__cbuf__ uint8_t*)dst + dst_off_bytes, (__ubuf__ uint8_t*)src + src_off_bytes,
                 (uint16_t)stripes, (uint16_t)rows, (uint16_t)0, (uint16_t)(dst_rows - rows));
}

// Direct L2 K-scale loader (identical E8M0 8 B/token layout to C8 v8d_noksg).
__simd_vf__ inline void tl_ks_transpose_64x4(__ubuf__ void* base, int32_t ks_slot) {
  __ubuf__ uint16_t* buf = (__ubuf__ uint16_t*)base + ks_slot * 256;
  simd_inst::mem_bar(VST_VLD);
  vector_bool all16 = asc_create_mask_b16(PAT_ALL);
  auto x = simd_inst::vlds_norm<uint16_t>(buf, 0);
  auto y = simd_inst::vlds_norm<uint16_t>(buf + 128, 0);
  auto p0 = simd_inst::vintlv(x, y);
  auto p1 = simd_inst::vintlv(p0.v0, p0.v1);
  auto p2 = simd_inst::vintlv(p1.v0, p1.v1);
  auto p3 = simd_inst::vintlv(p2.v0, p2.v1);
  auto p4 = simd_inst::vintlv(p3.v0, p3.v1);
  auto p5 = simd_inst::vintlv(p4.v0, p4.v1);
  simd_inst::vsts_norm(p5.v0, buf, 0, all16);
  simd_inst::vsts_norm(p5.v1, buf + 128, 0, all16);
}

__aicore__ inline void tl_load_kscale_half(__ubuf__ void* ks_ub, __gm__ void* ksc_gm,
                                           __ubuf__ void* uidx_ub, __ubuf__ void* btab_ub,
                                           int32_t tile, int32_t sid, int32_t hk, int32_t Hkv,
                                           int32_t U, int32_t bt_cap) {
  __ubuf__ int32_t* uidx = (__ubuf__ int32_t*)uidx_ub;
  __ubuf__ int32_t* btab = (__ubuf__ int32_t*)btab_ub;
  __ubuf__ uint8_t* dst = (__ubuf__ uint8_t*)ks_ub;
  __gm__ uint8_t* src = (__gm__ uint8_t*)ksc_gm;
  int32_t blk_base = tile * 32 + sid * 16;
  int32_t pg0 = btab[0];
  for (int32_t b = 0; b < 16; ++b) {
    int32_t gidx = blk_base + b;
    int32_t lb = (gidx < U) ? uidx[gidx] : -1;
    int32_t pg = pg0;
    int32_t blk_in_pg = 0;
    if (lb >= 0) {
      int32_t pg_idx = lb >> 5;
      if (pg_idx < bt_cap) {
        pg = btab[pg_idx];
        blk_in_pg = lb & 31;
      }
    }
    int64_t off = (((int64_t)pg * Hkv + hk) * 128LL + (int64_t)blk_in_pg * 4LL) * 8LL;
    asc_copy_gm2ub_align(dst + b * 32, src + off, 1U, 32U, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
  }
}

__aicore__ inline void tl_load_qsg_c4(__cbuf__ void* base, __gm__ void* src, int64_t src_bytes) {
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(__SF__), 0);
  asc_copy_gm2l1_dn2nz((__cbuf__ uint16_t*)base,
                       (__gm__ uint16_t*)((__gm__ uint8_t*)src + src_bytes),
                       __SF__ * 2, static_cast<asc_load_l2_cache_mode>(0), __SF__, __M__, 0, 0);
}

__aicore__ inline void tl_aiv_init_vsunit_l1(__ubuf__ void* tmp_ub, __cbuf__ void* vs_l1, __cbuf__ void* ps_l1) {
  __ubuf__ uint16_t* u = (__ubuf__ uint16_t*)tmp_ub;
  for (int32_t i = 0; i < (__NT__ / 64) * __D__; ++i) {
    u[i] = 0x7f7fu;
  }
  asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(5));
  asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(5));
  asc_copy_ub2l1((__cbuf__ uint8_t*)vs_l1, (__ubuf__ uint8_t*)tmp_ub, 1, 32, 0, 0);
  asc_copy_ub2l1((__cbuf__ uint8_t*)ps_l1, (__ubuf__ uint8_t*)tmp_ub, 1, 32, 0, 0);
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
  asc_sync_intra_arrive(PIPE_MTE3, 15);
}
__simd_vf__ inline void tl_init_task_stats_c4(__ubuf__ void* mv, __ubuf__ void* lv, __ubuf__ void* Ov) {
  __ubuf__ float* m = (__ubuf__ float*)mv;
  __ubuf__ float* l = (__ubuf__ float*)lv;
  __ubuf__ float* O = (__ubuf__ float*)Ov;
  simd_inst::mem_bar(VST_VLD);
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto neg = simd_inst::vdup<float>(-1.0e30f, all32, MODE_ZEROING);
  simd_inst::vsts_norm(neg, m, 0, all32);
  simd_inst::vsts_norm(zero, l, 0, all32);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    for (int32_t c = 0; c < __D__; c += 64) {
      simd_inst::vsts_norm(zero, O + r * __D__ + c, 0, all32);
    }
  }
}
__aicore__ inline void tl_aic_wait_vsunit() {
  asc_sync_intra_wait(PIPE_MTE1, 15);
}

__aicore__ inline void tl_qk_gemm_mxfp4(__cc__ void* cc, __cbuf__ void* a, __cbuf__ void* kb, int32_t slot,
                                        __cbuf__ void* sfa, __cbuf__ void* ksb, int32_t kslot) {
  ascend_blockscaled_gemm_l1<__M__, __D__, __NT__, __D__, true, __SF__, TL_FP4_T, uint16_t, float>(
      (__cc__ float*)cc,
      (__cbuf__ TL_FP4_T*)a,
      (__cbuf__ TL_FP4_T*)(((__cbuf__ uint8_t*)kb) + slot * (__NT__ * (__D__ / 2))),
      (__cbuf__ uint16_t*)sfa,
      ((__cbuf__ uint16_t*)ksb) + kslot * (__NT__ * __SF__),
      1, 0, 0, 0);
}

__aicore__ inline void tl_pv_gemm_mxfp4(__cc__ void* cc, __cbuf__ void* pb, int32_t pslot,
                                        __cbuf__ void* vb, int32_t vslot,
                                        __cbuf__ void* psb, __cbuf__ void* vs_unit) {
  ascend_blockscaled_gemm_l1<__M__, __NT__, __D__, __NT__, true, __NT__ / 64, TL_FP4_T, uint16_t, float>(
      (__cc__ float*)cc,
      (__cbuf__ TL_FP4_T*)(((__cbuf__ uint8_t*)pb) + pslot * (__M__ * (__NT__ / 2))),
      (__cbuf__ TL_FP4_T*)(((__cbuf__ uint8_t*)vb) + vslot * (__NT__ * (__D__ / 2))),
      ((__cbuf__ uint16_t*)psb) + pslot * 256,
      (__cbuf__ uint16_t*)vs_unit,
      1, 0, 0, 0);
}

// Group-32 dynamic MXFP4 online softmax (bit-aligned with ops-transformer_9934 vf_softmax_nd_fp32_mxfp4.h):
//   c_g = ceil(max(S_g) / ln2 - log2(6.0))
//   P_fp32 = exp(S - c_g * ln2 - ln(1.5))
//   P_fp4  = vcvt<float4_e2m1x2_t>(P_fp32)
//   P_scale_e8m0 = clamp(c_g - row_max_c + 127 - 3, 0, 254)
__simd_vf__ inline void tl_softmax_mxfp4_vf(
    __ubuf__ void* S0v, __ubuf__ void* S1v, int32_t sslot,
    __ubuf__ void* maskv, int32_t mask_off,
    __ubuf__ void* mv, __ubuf__ void* lv,
    __ubuf__ void* a0v, __ubuf__ void* a1v, __ubuf__ void* a2v, int32_t aslot,
    __ubuf__ void* prowv, int32_t prow_off, __ubuf__ void* rmaxv, __ubuf__ void* scratchv) {
  __ubuf__ float* S = (sslot == 0) ? (__ubuf__ float*)S0v : (__ubuf__ float*)S1v;
  __ubuf__ bfloat16_t* M = (__ubuf__ bfloat16_t*)maskv + mask_off;
  __ubuf__ float* m = (__ubuf__ float*)mv;
  __ubuf__ float* l = (__ubuf__ float*)lv;
  __ubuf__ float* ab = (aslot == 0) ? (__ubuf__ float*)a0v : ((aslot == 1) ? (__ubuf__ float*)a1v : (__ubuf__ float*)a2v);
  __ubuf__ uint8_t* p_row = (__ubuf__ uint8_t*)prowv + prow_off;
  __ubuf__ float* rmax = (__ubuf__ float*)rmaxv;
  __ubuf__ float* rsum = (__ubuf__ float*)rmaxv + 64;
  __ubuf__ bfloat16_t* bftmp = (__ubuf__ bfloat16_t*)scratchv;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  vector_bool v8 = asc_create_mask_b8(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  for (int32_t q = 0; q < __G__ / 2; ++q) {
    auto msrc = simd_inst::vlds_norm<bfloat16_t>(M + q * __MAXTOK__, 0);
    auto lo = simd_inst::vcvt<float>(msrc, bf16mask, PART_EVEN, MODE_ZEROING);
    auto hi = simd_inst::vcvt<float>(msrc, bf16mask, PART_ODD, MODE_ZEROING);
    auto mpair = simd_inst::vintlv(lo, hi);
    for (int32_t rr = 0; rr < __HPB__; ++rr) {
      int32_t r = q * __HPB__ + rr;
      auto s0 = simd_inst::vadd(simd_inst::vlds_norm<float>(S + r * __NT__, 0), mpair.v0, all32, MODE_ZEROING);
      auto s1 = simd_inst::vadd(simd_inst::vlds_norm<float>(S + r * __NT__ + 64, 0), mpair.v1, all32, MODE_ZEROING);
      simd_inst::vsts_norm(s0, S + r * __NT__, 0, all32);
      simd_inst::vsts_norm(s1, S + r * __NT__ + 64, 0, all32);
      auto rmx = simd_inst::vcmax(simd_inst::vmax(s0, s1, all32, MODE_ZEROING), all32, MODE_ZEROING);
      simd_inst::vsts_1st(rmx, rmax + r, 0, one32);
    }
  }
  simd_inst::mem_bar(VST_VLD);
  auto old_m = simd_inst::vlds_norm<float>(m, 0);
  auto rmxv = simd_inst::vlds_norm<float>(rmax, 0);
  auto new_m = simd_inst::vmax(old_m, rmxv, all32, MODE_ZEROING);
  auto is_minf = simd_inst::vcmps_lt(new_m, -1.0e30f, all32);
  auto new_m_s = simd_inst::vsel(zero, new_m, is_minf);
  auto alpha_v = simd_inst::vexpdif(old_m, new_m_s, all32);
  auto old_l = simd_inst::vlds_norm<float>(l, 0);
  auto l_scaled = simd_inst::vmul(old_l, alpha_v, all32, MODE_ZEROING);
  simd_inst::vsts_norm(new_m_s, m, 0, all32);
  simd_inst::vsts_norm(alpha_v, ab, 0, all32);
  simd_inst::mem_bar(VST_VLD);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto mb = simd_inst::vlds_brc_elem<float>(m + r, 0);
    auto s0 = simd_inst::vlds_norm<float>(S + r * __NT__, 0);
    auto s1 = simd_inst::vlds_norm<float>(S + r * __NT__ + 64, 0);
    auto p0 = simd_inst::vexpdif(s0, mb, all32);
    auto p1 = simd_inst::vexpdif(s1, mb, all32);
    auto rs = simd_inst::vcadd(simd_inst::vadd(p0, p1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    simd_inst::vsts_1st(rs, rsum + r, 0, one32);
    auto bf0 = simd_inst::vcvt<bfloat16_t>(simd_inst::vmuls(p0, 4.0f, all32, MODE_ZEROING), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto bf1 = simd_inst::vcvt<bfloat16_t>(simd_inst::vmuls(p1, 4.0f, all32, MODE_ZEROING), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(bf0, bftmp + r * __NT__, 0, all32);
    simd_inst::vsts_pack_b32(bf1, bftmp + r * __NT__ + 64, 0, all32);
  }
  // v11b: ONE single VST_VLD barrier for all ROWS bf16 + rsum (eliminates 16 per-row barriers/tile!)
  simd_inst::mem_bar(VST_VLD);
  auto rsv = simd_inst::vlds_norm<float>(rsum, 0);
  simd_inst::vsts_norm(simd_inst::vadd(l_scaled, rsv, all32, MODE_ZEROING), l, 0, all32);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto bf_all = simd_inst::vlds_norm<bfloat16_t>(bftmp + r * __NT__, 0);
    auto fp4 = simd_inst::vcvt<float4_e2m1x2_t>(bf_all, bf16mask, ROUND_R, PART_P0, MODE_ZEROING);
    simd_inst::vsts_pack_quarter(fp4, (__ubuf__ float4_e2m1x2_t*)(p_row + r * (__NT__ / 2)), 0, v8);
  }
}
'''


def compute_resource_budget(cfg=None):
    """Exact AIC L1 / AIV UB / HBM Shadow Slab resource budget for R2-S2B-C4."""
    c = dict(C4_DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    M = c["G"] * c["HPB"]
    ROWS = M // 2
    D = c["D"]
    NT = c["NT"]
    MAXTILES = c["MAXTILES"]
    MAXTOK = MAXTILES * NT
    NBH = (NT // 4) // 2
    SF = D // 64

    ub = {
        "kb_4x16KB": 4 * NBH * 1024,                       # 65,536 B (half of C8's 128 KB)
        "S_ub0_1": 2 * ROWS * NT * 4,                      # 16,384 B
        "O_tmp0_1_2": 3 * ROWS * D * 4,                    # 49,152 B
        "O_ub": ROWS * D * 4,                              # 16,384 B
        "mask_ub_full_mt44": (c["G"] // 2) * MAXTOK * 2,   # 22,528 B (0 loop T.copy!)
        "p_row_p_nz_ps": 2 * (ROWS + 2) * (NT // 2) + ROWS * NT * 2 + ROWS * 4,  # 6,464 B
        "ks_ub": 4 * 64 * 8,                               # 2,048 B (4-slot co-prefetched)
        "v_tr_ub_2x8KB": 2 * 256 * 32,                     # 16,384 B (double-buffered V->V^T)
        "meta_cnt": MAXTILES * NBH * 8 + MAXTILES * 4,     # 5,808 B
        "stats_vs": (7 * 64 + D) * 4,                      # 2,816 B
    }
    l1 = {
        "q_l1": M * (D // 2),                              # 4,096 B
        "qs_l1": M * SF * 2,                               # 256 B
        "ks_l1": 2 * NT * SF * 2,                          # 2,048 B
        "kv_l1_k": 6 * NT * (D // 2),                      # 98,304 B
        "kv_l1_v": 6 * NT * (D // 2),                      # 98,304 B
        "p_l1": 2 * M * (NT // 2),                         # 4,096 B
        "ps_l1": 2 * M * (NT // 64) * 2,                   # 256 B
        "vs_unit_l1": (NT // 64) * D * 2,                  # 1,024 B
    }
    hbm_per_page = c["Hkv"] * 8 * 4096                     # 65,536 B = 64 KB
    hbm_10_layers = 10 * c["PAGES"] * hbm_per_page         # 2,684,354,560 B = 2.50 GiB
    return {
        "ub_breakdown": ub,
        "ub_total_bytes": sum(ub.values()),
        "ub_limit_bytes": 256 * 1024,
        "l1_breakdown": l1,
        "l1_total_bytes": sum(l1.values()),
        "l1_limit_bytes": 512 * 1024,
        "hbm_per_page_bytes": hbm_per_page,
        "hbm_10_layers_bytes": hbm_10_layers,
    }


SYNC_AND_EPILOGUE_TMPL_C4 = r'''
__aicore__ inline void tl_kv_arrive(int32_t slot) {
  if (slot == 0) asc_sync_intra_arrive(PIPE_MTE3, 9);
  else if (slot == 1) asc_sync_intra_arrive(PIPE_MTE3, 10);
  else if (slot == 2) asc_sync_intra_arrive(PIPE_MTE3, 11);
  else if (slot == 3) asc_sync_intra_arrive(PIPE_MTE3, 12);
  else if (slot == 4) asc_sync_intra_arrive(PIPE_MTE3, 1);
  else asc_sync_intra_arrive(PIPE_MTE3, 7);
}
__aicore__ inline void tl_kv_wait(int32_t slot) {
  if (slot == 0) { asc_sync_intra_wait(PIPE_MTE1, 9); asc_sync_intra_wait(PIPE_MTE1, 25); }
  else if (slot == 1) { asc_sync_intra_wait(PIPE_MTE1, 10); asc_sync_intra_wait(PIPE_MTE1, 26); }
  else if (slot == 2) { asc_sync_intra_wait(PIPE_MTE1, 11); asc_sync_intra_wait(PIPE_MTE1, 27); }
  else if (slot == 3) { asc_sync_intra_wait(PIPE_MTE1, 12); asc_sync_intra_wait(PIPE_MTE1, 28); }
  else if (slot == 4) { asc_sync_intra_wait(PIPE_MTE1, 1); asc_sync_intra_wait(PIPE_MTE1, 17); }
  else { asc_sync_intra_wait(PIPE_MTE1, 7); asc_sync_intra_wait(PIPE_MTE1, 23); }
}
__aicore__ inline void tl_aic_arrive_sready(int32_t slot) {
  if (slot == 0) { asc_sync_intra_arrive(PIPE_FIX, 0); asc_sync_intra_arrive(PIPE_FIX, 16); }
  else { asc_sync_intra_arrive(PIPE_FIX, 3); asc_sync_intra_arrive(PIPE_FIX, 19); }
}
__aicore__ inline void tl_aic_wait_sfree(int32_t slot) {
  if (slot == 0) { asc_sync_intra_wait(PIPE_FIX, 13); asc_sync_intra_wait(PIPE_FIX, 29); }
  else { asc_sync_intra_wait(PIPE_FIX, 14); asc_sync_intra_wait(PIPE_FIX, 30); }
}
__aicore__ inline void tl_aic_wait_pready(int32_t slot) {
  if (slot == 0) { asc_sync_intra_wait(PIPE_MTE1, 6); asc_sync_intra_wait(PIPE_MTE1, 22); }
  else { asc_sync_intra_wait(PIPE_MTE1, 8); asc_sync_intra_wait(PIPE_MTE1, 24); }
}
__aicore__ inline void tl_aic_arrive_oready(int32_t slot) {
  if (slot == 0) { asc_sync_intra_arrive(PIPE_FIX, 2); asc_sync_intra_arrive(PIPE_FIX, 18); }
  else if (slot == 1) { asc_sync_intra_arrive(PIPE_FIX, 4); asc_sync_intra_arrive(PIPE_FIX, 20); }
  else { asc_sync_intra_arrive(PIPE_FIX, 5); asc_sync_intra_arrive(PIPE_FIX, 21); }
}
__aicore__ inline void tl_aiv_wait_sready(int32_t slot) {
  if (slot == 0) asc_sync_intra_wait(PIPE_V, 0);
  else asc_sync_intra_wait(PIPE_V, 3);
}
__aicore__ inline void tl_aiv_arrive_sfree(int32_t slot) {
  if (slot == 0) asc_sync_intra_arrive(PIPE_V, 13);
  else asc_sync_intra_arrive(PIPE_V, 14);
}
__aicore__ inline void tl_aiv_arrive_pready(int32_t slot) {
  if (slot == 0) asc_sync_intra_arrive(PIPE_MTE3, 6);
  else asc_sync_intra_arrive(PIPE_MTE3, 8);
}
__aicore__ inline void tl_aiv_wait_oready(int32_t slot) {
  if (slot == 0) asc_sync_intra_wait(PIPE_V, 2);
  else if (slot == 1) asc_sync_intra_wait(PIPE_V, 4);
  else asc_sync_intra_wait(PIPE_V, 5);
}
__aicore__ inline void tl_kb_loaded_wait(int32_t s) {
  if (s == 0) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0)); }
  else if (s == 1) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1)); }
  else if (s == 2) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2)); }
  else { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(3)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(3)); }
}
__aicore__ inline void tl_kb_loaded_set(int32_t s) {
  if (s == 0) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0)); }
  else if (s == 1) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1)); }
  else if (s == 2) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(2)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2)); }
  else { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(3)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(3)); }
}
__aicore__ inline void tl_kb_free_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  else if (s == 1) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
  else if (s == 2) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  else asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
}
__aicore__ inline void tl_kb_free_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  else if (s == 1) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
  else if (s == 2) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  else asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
}
__aicore__ inline void tl_vtr_wait_free(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  else asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
}
__aicore__ inline void tl_vtr_set_free(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  else asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
}
__aicore__ inline void tl_vtr_notify_ready(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
  else asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
}
__aicore__ inline void tl_vtr_wait_ready(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
  else asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
}
__aicore__ inline void tl_prow_wait_free(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  else asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void tl_prow_set_free(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  else asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void tl_prow_notify_ready(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
  else asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void tl_prow_wait_ready(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
  else asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void tl_meta_notify() { asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(3)); }
__aicore__ inline void tl_meta_wait() { asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(3)); }
__simd_vf__ inline void tl_accum_vf_c4(
    __ubuf__ void* Ov, __ubuf__ void* Ot0v, __ubuf__ void* Ot1v, __ubuf__ void* Ot2v,
    __ubuf__ void* a0v, __ubuf__ void* a1v, __ubuf__ void* a2v, int32_t slot) {
  __ubuf__ float* O = (__ubuf__ float*)Ov;
  __ubuf__ float* Ot = (slot == 0) ? (__ubuf__ float*)Ot0v : ((slot == 1) ? (__ubuf__ float*)Ot1v : (__ubuf__ float*)Ot2v);
  __ubuf__ float* ab = (slot == 0) ? (__ubuf__ float*)a0v : ((slot == 1) ? (__ubuf__ float*)a1v : (__ubuf__ float*)a2v);
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto alpha = simd_inst::vlds_brc_elem<float>(ab + r, 0);
    for (int32_t c = 0; c < __D__; c += 64) {
      auto cur = simd_inst::vlds_norm<float>(O + r * __D__ + c, 0);
      auto add = simd_inst::vlds_norm<float>(Ot + r * __D__ + c, 0);
      auto nxt = simd_inst::vadd(simd_inst::vmul(cur, alpha, all32, MODE_ZEROING), add, all32, MODE_ZEROING);
      simd_inst::vsts_norm(nxt, O + r * __D__ + c, 0, all32);
    }
  }
}
__simd_vf__ inline void tl_epilogue_vscale_bf16_c4(
    __ubuf__ void* Ov, __ubuf__ void* lv, __ubuf__ void* vsv, __ubuf__ void* Ocastv) {
  __ubuf__ float* O = (__ubuf__ float*)Ov;
  __ubuf__ float* l = (__ubuf__ float*)lv;
  __ubuf__ float* vs = (__ubuf__ float*)vsv;
  __ubuf__ bfloat16_t* Oc = (__ubuf__ bfloat16_t*)Ocastv;
  simd_inst::mem_bar(VST_VLD);
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);
  auto eps = simd_inst::vdup<float>(1.0e-30f, all32, MODE_ZEROING);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto lv_v = simd_inst::vmax(simd_inst::vlds_brc_elem<float>(l + r, 0), eps, all32, MODE_ZEROING);
    auto denom = simd_inst::vmuls(lv_v, 4.0f, all32, MODE_ZEROING);
    auto inv_v = simd_inst::vdiv_0ulp_ftz_true(one, denom, all32, MODE_ZEROING);
    for (int32_t c = 0; c < __D__; c += 64) {
      auto o = simd_inst::vlds_norm<float>(O + r * __D__ + c, 0);
      auto s = simd_inst::vlds_norm<float>(vs + c, 0);
      auto out = simd_inst::vmul(simd_inst::vmul(o, inv_v, all32, MODE_ZEROING), s, all32, MODE_ZEROING);
      auto bf = simd_inst::vcvt<bfloat16_t>(out, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(bf, Oc + r * __D__ + c, 0, all32);
    }
  }
}
'''


def make_kernel_c4(*, Tq=8192, G=4, Hq=16, Hkv=2, HPB=8, D=256, NT=128,
                   PAGES=4096, NG=2048, MAXTILES=44, PROGS=28):
    """Build TileLang + inline AscendC Direct-ELF kernel for C4 A4C4 G=4 Union."""
    if tilelang is None or T is None:
        raise RuntimeError("tilelang.ascend is required on NPU container to compile Direct-ELF")

    NB = NT // 4
    NBH = NB // 2
    M = G * HPB
    ROWS = M // 2
    MAXTOK = MAXTILES * NT
    TASKS = NG * Hkv
    WAVES = (TASKS + PROGS - 1) // PROGS
    SF = D // 64
    KB_BYTES = NBH * 1024  # 16 KB per buffer (half of C8's 32 KB)

    helper_code = (
        (HELPER_TMPL_C4 + SYNC_AND_EPILOGUE_TMPL_C4)
        .replace("__M__", str(M))
        .replace("__D__", str(D))
        .replace("__NT__", str(NT))
        .replace("__SF__", str(SF))
        .replace("__ROWS__", str(ROWS))
        .replace("__HPB__", str(HPB))
        .replace("__MAXTOK__", str(MAXTOK))
        .replace("__G__", str(G))
        .replace("__NBH__", str(NBH))
    )

    @tilelang.jit(
        target="ascend",
        out_idx=[12],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def kern_c4_mxfp4(
            Q2: T.Tensor((Tq * Hq, D // 2), "uint8"),            # float4_e2m1x2_t (128 B/tok)
            QSG: T.Tensor((NG, Hkv, M, SF), "uint16"),           # E8M0 (8 B/tok)
            KV: T.Tensor((PAGES, Hkv, 8, 4096), "uint8"),        # KKVV-NZ-FP4 (64 KB/page)
            K_SCALE_CACHE: T.Tensor((PAGES, Hkv, 128, 8), "uint8"),  # direct L2 E8M0
            MASK: T.Tensor((NG, G, MAXTOK), "bfloat16"),         # full MT=44 preload
            PIECES: T.Tensor((NG, 2, MAXTILES, NBH), "int64"),   # Stage2B C4 (pg_shift=16)
            PIECE_CNT: T.Tensor((NG, 2, MAXTILES), "int32"),
            UIDX: T.Tensor((NG, MAXTILES * 32), "int32"),        # direct k_scale gather
            BTAB: T.Tensor((PAGES,), "int32"),
            VSCALE: T.Tensor((Hkv, D), "float32"),               # static per-channel 2^(e-127)
            NTILES_T: T.Tensor((NG,), "int32"),
            QSTART: T.Tensor((NG,), "int32"),
            OUT: T.Tensor((Tq * Hq, D), "bfloat16"),
        ) -> None:
            with T.Kernel(PROGS) as bx:
                T.import_source(helper_code)
                # AIC L1 (~203.5 KB / 512 KB)
                q_l1 = T.alloc_l1((M, D // 2), "uint8")
                qs_l1 = T.alloc_l1((256,), "uint16")
                ks_l1 = T.alloc_l1((6, NT, SF), "uint16")
                kv_l1_k = T.alloc_l1((6, NT, D // 2), "uint8")
                kv_l1_v = T.alloc_l1((6, NT, D // 2), "uint8")
                p_l1 = T.alloc_l1((2, M, NT // 2), "uint8")
                ps_l1 = T.alloc_l1((2, 256), "uint16")
                vs_unit_l1 = T.alloc_l1((NT // 64, D), "uint16")
                qk_l0c = T.alloc_l0c((M, NT), "float32")
                pv_l0c = T.alloc_l0c((M, D), "float32")

                # AIV UB (~177.7 KB / 256 KB; full MT=44 mask_ub preloaded once)
                kb = T.alloc_shared((4, NBH, 1024), "uint8")
                S_ub0 = T.alloc_shared((ROWS, NT), "float32")
                S_ub1 = T.alloc_shared((ROWS, NT), "float32")
                O_tmp0 = T.alloc_shared((ROWS, D), "float32")
                O_tmp1 = T.alloc_shared((ROWS, D), "float32")
                O_tmp2 = T.alloc_shared((ROWS, D), "float32")
                O_ub = T.alloc_shared((ROWS, D), "float32")
                O_cast = T.view(O_ub, (ROWS * 2, D), dtype="bfloat16")
                p_row = T.alloc_shared((2 * (ROWS + 2) * (NT // 2),), "uint8")
                p_nz = T.alloc_shared((ROWS * NT * 2,), "uint8")
                rmax_rsum_ub = T.alloc_shared((128,), "float32")
                ks_ub = T.alloc_shared((4, 64, SF), "uint16")
                v_tr_ub = T.alloc_shared((2, 256, 32), "uint8")
                mask_ub = T.alloc_shared((G // 2, MAXTOK), "bfloat16")
                m_ub = T.alloc_shared((64,), "float32")
                l_ub = T.alloc_shared((64,), "float32")
                alpha_ub0 = T.alloc_shared((64,), "float32")
                alpha_ub1 = T.alloc_shared((64,), "float32")
                alpha_ub2 = T.alloc_shared((64,), "float32")
                vs_ub = T.alloc_shared((D,), "float32")
                meta_ub = T.alloc_shared((MAXTILES, NBH), "int64")
                cnt_ub = T.alloc_shared((MAXTILES,), "int32")

                with T.Cube():
                    T.evaluate(T.call_extern("handle", "tl_aic_wait_vsunit"))
                    T.ascend_set_flag("MTE1_MTE2", 2)
                    T.ascend_set_flag("FIX_M", 0)
                    T.ascend_set_flag("FIX_M", 1)
                    for wave in T.serial(WAVES):
                        task = wave * PROGS + bx
                        if task < TASKS:
                            g = task // Hkv
                            hk = task % Hkv
                            qstart = QSTART[g]
                            ntiles = NTILES_T[g]
                            T.assume(qstart >= 0)
                            T.assume(ntiles >= 1)
                            T.assume(ntiles <= MAXTILES)
                            T.ascend_wait_flag("MTE1_MTE2", 2)
                            for t in T.unroll(G):
                                qt = T.min(qstart + t, Tq - 1)
                                T.copy(Q2[qt * Hq + hk * HPB : qt * Hq + hk * HPB + HPB, 0 : D // 2],
                                       q_l1[t * HPB : (t + 1) * HPB, 0 : D // 2])
                            T.evaluate(T.call_extern("handle", "tl_load_qsg_c4", T.access_ptr(qs_l1, "w"),
                                                     T.access_ptr(QSG, "r"),
                                                     T.Cast("int64", (g * Hkv + hk) * M * SF * 2)))
                            T.ascend_set_flag("MTE2_MTE1", 2)
                            T.ascend_wait_flag("MTE2_MTE1", 2)
                            for ti in T.serial(ntiles):
                                slot6 = ti % 6
                                slot2 = ti % 2
                                T.evaluate(T.call_extern("handle", "tl_kv_wait", slot6))
                                T.ascend_wait_flag("FIX_M", 0)
                                T.evaluate(T.call_extern("handle", "tl_qk_gemm_mxfp4",
                                                         T.access_ptr(qk_l0c, "w"), T.access_ptr(q_l1, "r"),
                                                         T.access_ptr(kv_l1_k, "r"), slot6,
                                                         T.access_ptr(qs_l1, "r"), T.access_ptr(ks_l1, "r"), slot6))
                                T.ascend_set_flag("M_FIX", 0)
                                if ti >= 2:
                                    T.evaluate(T.call_extern("handle", "tl_aic_wait_sfree", slot2))
                                T.ascend_wait_flag("M_FIX", 0)
                                if slot2 == 0:
                                    T.dual_copy(qk_l0c, S_ub0)
                                else:
                                    T.dual_copy(qk_l0c, S_ub1)
                                T.evaluate(T.call_extern("handle", "tl_aic_arrive_sready", slot2))
                                T.ascend_set_flag("FIX_M", 0)
                                if ti > 0:
                                    pslot = (ti - 1) % 2
                                    vslot = (ti - 1) % 6
                                    oslot = (ti - 1) % 3
                                    T.evaluate(T.call_extern("handle", "tl_aic_wait_pready", pslot))
                                    T.ascend_wait_flag("FIX_M", 1)
                                    T.evaluate(T.call_extern("handle", "tl_pv_gemm_mxfp4",
                                                             T.access_ptr(pv_l0c, "w"),
                                                             T.access_ptr(p_l1, "r"), pslot,
                                                             T.access_ptr(kv_l1_v, "r"), vslot,
                                                             T.access_ptr(ps_l1, "r"), T.access_ptr(vs_unit_l1, "r")))
                                    T.ascend_set_flag("M_FIX", 1)
                                    T.ascend_wait_flag("M_FIX", 1)
                                    if oslot == 0:
                                        T.dual_copy(pv_l0c, O_tmp0)
                                    elif oslot == 1:
                                        T.dual_copy(pv_l0c, O_tmp1)
                                    else:
                                        T.dual_copy(pv_l0c, O_tmp2)
                                    T.evaluate(T.call_extern("handle", "tl_aic_arrive_oready", oslot))
                                    T.ascend_set_flag("FIX_M", 1)
                            T.ascend_set_flag("MTE1_MTE2", 2)
                            # Final tile PV
                            pslot = (ntiles - 1) % 2
                            vslot = (ntiles - 1) % 6
                            oslot = (ntiles - 1) % 3
                            T.evaluate(T.call_extern("handle", "tl_aic_wait_pready", pslot))
                            T.ascend_wait_flag("FIX_M", 1)
                            T.evaluate(T.call_extern("handle", "tl_pv_gemm_mxfp4",
                                                     T.access_ptr(pv_l0c, "w"),
                                                     T.access_ptr(p_l1, "r"), pslot,
                                                     T.access_ptr(kv_l1_v, "r"), vslot,
                                                     T.access_ptr(ps_l1, "r"), T.access_ptr(vs_unit_l1, "r")))
                            T.ascend_set_flag("M_FIX", 1)
                            T.ascend_wait_flag("M_FIX", 1)
                            if oslot == 0:
                                T.dual_copy(pv_l0c, O_tmp0)
                            elif oslot == 1:
                                T.dual_copy(pv_l0c, O_tmp1)
                            else:
                                T.dual_copy(pv_l0c, O_tmp2)
                            T.evaluate(T.call_extern("handle", "tl_aic_arrive_oready", oslot))
                            T.ascend_set_flag("FIX_M", 1)

                with T.Vector(2) as sid:
                    if sid == 0:
                        T.evaluate(T.call_extern("handle", "tl_aiv_init_vsunit_l1",
                                                 T.access_ptr(p_nz, "rw"), T.access_ptr(vs_unit_l1, "w"),
                                                 T.access_ptr(ps_l1, "w")))
                    for b in T.unroll(4):
                        T.evaluate(T.call_extern("handle", "tl_kb_free_set", b))
                    T.ascend_set_flag("MTE3_V", 2)
                    T.ascend_set_flag("MTE3_V", 5)
                    T.ascend_set_flag("MTE3_V", 1)
                    T.ascend_set_flag("MTE3_V", 3)
                    T.ascend_set_flag("MTE3_V", 4)
                    T.ascend_set_flag("V_MTE2", 6)
                    for wave in T.serial(WAVES):
                        task = wave * PROGS + bx
                        if task < TASKS:
                            g = task // Hkv
                            hk = task % Hkv
                            qstart = QSTART[g]
                            ntiles = NTILES_T[g]
                            T.assume(qstart >= 0)
                            T.assume(ntiles >= 1)
                            T.assume(ntiles <= MAXTILES)
                            T.ascend_wait_flag("V_MTE2", 6)
                            T.copy(VSCALE[hk, 0:D], vs_ub)
                            T.ascend_set_flag("MTE2_V", 5)
                            T.copy(PIECES[g, sid, 0:MAXTILES, 0:NBH], meta_ub)
                            T.copy(PIECE_CNT[g, sid, 0:MAXTILES], cnt_ub)
                            T.evaluate(T.call_extern("handle", "tl_meta_notify"))
                            T.evaluate(T.call_extern("handle", "tl_meta_wait"))
                            # Full MT=44 mask preload (22 KB fits in UB; ZERO loop T.copy!)
                            T.copy(MASK[g, sid * (G // 2) : (sid + 1) * (G // 2), 0:MAXTOK], mask_ub)
                            T.ascend_set_flag("MTE2_V", 4)
                            T.ascend_wait_flag("MTE3_V", 1)
                            T.evaluate(T.call_extern("handle", "tl_init_task_stats_c4",
                                                     T.access_ptr(m_ub, "w"), T.access_ptr(l_ub, "w"),
                                                     T.access_ptr(O_ub, "w")))
                            # Prefetch initial 4 half-tiles into 64 KB kb (hk stride = 32768 B)
                            for k in T.unroll(4):
                                if k < ntiles:
                                    T.assume(k < MAXTILES)
                                    T.evaluate(T.call_extern("handle", "tl_kb_free_wait", k))
                                    T.evaluate(T.call_extern("handle", "tl_load_tile_nz_fp4",
                                                             T.access_ptr(kb, "w"), T.Cast("int64", k * KB_BYTES),
                                                             T.access_ptr(KV, "r"), T.access_ptr(meta_ub, "r"),
                                                             T.access_ptr(cnt_ub, "r"), k, hk * 32768))
                                    T.evaluate(T.call_extern("handle", "tl_load_kscale_from_pieces",
                                                             T.access_ptr(ks_ub, "w"), k, T.access_ptr(K_SCALE_CACHE, "r"),
                                                             T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"), k, hk, Hkv))
                                    T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", k))
                            # Push initial tiles 0..1 (4 stripes K + 4 stripes V) and prefetch 4..5
                            for k in T.unroll(2):
                                if k < ntiles:
                                    T.evaluate(T.call_extern("handle", "tl_kb_loaded_wait", k))
                                    T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                             T.access_ptr(kv_l1_k, "w"), k * NT * (D // 2) + sid * (NT // 2) * 32,
                                                             T.access_ptr(kb, "r"), k * KB_BYTES, D // 64, NT // 2, NT))
                                    T.evaluate(T.call_extern("handle", "tl_vtr_wait_free", k))
                                    T.evaluate(T.call_extern("handle", "tl_ks_and_v_transpose_vf",
                                                             T.access_ptr(ks_ub, "rw"), k,
                                                             T.access_ptr(v_tr_ub, "w"), k * 8192, T.access_ptr(kb, "r"), k * KB_BYTES + 4 * (NT // 2) * 32))
                                    T.evaluate(T.call_extern("handle", "tl_vtr_notify_ready", k))
                                    T.evaluate(T.call_extern("handle", "tl_vtr_wait_ready", k))
                                    T.evaluate(T.call_extern("handle", "tl_ub2l1_ks_half", T.access_ptr(ks_l1, "w"), k, sid, T.access_ptr(ks_ub, "r"), k))
                                    T.evaluate(T.call_extern("handle", "tl_kb_free_set", k))
                                    T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                             T.access_ptr(kv_l1_v, "w"), k * NT * (D // 2) + sid * 8192,
                                                             T.access_ptr(v_tr_ub, "r"), k * 8192, 1, 256, 256))
                                    T.evaluate(T.call_extern("handle", "tl_vtr_set_free", k))
                                    T.evaluate(T.call_extern("handle", "tl_kv_arrive", k))
                                    if k + 4 < ntiles:
                                        T.assume(k + 4 < MAXTILES)
                                        T.evaluate(T.call_extern("handle", "tl_kb_free_wait", k))
                                        T.evaluate(T.call_extern("handle", "tl_load_tile_nz_fp4",
                                                                 T.access_ptr(kb, "w"), T.Cast("int64", k * KB_BYTES),
                                                                 T.access_ptr(KV, "r"), T.access_ptr(meta_ub, "r"),
                                                                 T.access_ptr(cnt_ub, "r"), k + 4, hk * 32768))
                                        T.evaluate(T.call_extern("handle", "tl_load_kscale_from_pieces",
                                                                 T.access_ptr(ks_ub, "w"), k, T.access_ptr(K_SCALE_CACHE, "r"),
                                                                 T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"), k + 4, hk, Hkv))
                                        T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", k))
                            T.ascend_wait_flag("MTE2_V", 4)
                            for ti in T.serial(ntiles):
                                T.assume(ti >= 0)
                                T.assume(ti < MAXTILES)
                                slot2 = ti % 2
                                slot3 = ti % 3
                                prow_off = slot2 * ((ROWS + 2) * (NT // 2))
                                T.evaluate(T.call_extern("handle", "tl_prow_wait_free", slot2))
                                T.evaluate(T.call_extern("handle", "tl_aiv_wait_sready", slot2))
                                T.evaluate(T.call_extern("handle", "tl_softmax_mxfp4_vf",
                                                         T.access_ptr(S_ub0, "rw"), T.access_ptr(S_ub1, "rw"), slot2,
                                                         T.access_ptr(mask_ub, "r"), ti * NT,
                                                         T.access_ptr(m_ub, "rw"), T.access_ptr(l_ub, "rw"),
                                                         T.access_ptr(alpha_ub0, "rw"), T.access_ptr(alpha_ub1, "rw"),
                                                         T.access_ptr(alpha_ub2, "rw"), slot3,
                                                         T.access_ptr(p_row, "w"), prow_off, T.access_ptr(rmax_rsum_ub, "rw"), T.access_ptr(p_nz, "rw")))
                                if ti + 2 < ntiles:
                                    T.evaluate(T.call_extern("handle", "tl_aiv_arrive_sfree", slot2))
                                T.evaluate(T.call_extern("handle", "tl_prow_notify_ready", slot2))
                                T.evaluate(T.call_extern("handle", "tl_prow_wait_ready", slot2))
                                T.evaluate(T.call_extern("handle", "tl_ub2l1_p_fp4",
                                                         T.access_ptr(p_l1, "w"), slot2 * M * (NT // 2) + sid * ROWS * 32,
                                                         T.access_ptr(p_row, "r"), prow_off, ROWS, M))
                                T.evaluate(T.call_extern("handle", "tl_prow_set_free", slot2))
                                T.evaluate(T.call_extern("handle", "tl_aiv_arrive_pready", slot2))
                                # v11: Hoist previous-tile O accumulation BEFORE HBM kb_loaded_wait to hide MTE2 latency
                                if ti > 0:
                                    oslot = (ti - 1) % 3
                                    T.evaluate(T.call_extern("handle", "tl_aiv_wait_oready", oslot))
                                    T.evaluate(T.call_extern("handle", "tl_accum_vf_c4",
                                                             T.access_ptr(O_ub, "rw"), T.access_ptr(O_tmp0, "r"),
                                                             T.access_ptr(O_tmp1, "r"), T.access_ptr(O_tmp2, "r"),
                                                             T.access_ptr(alpha_ub0, "r"), T.access_ptr(alpha_ub1, "r"),
                                                             T.access_ptr(alpha_ub2, "r"), oslot))
                                # Push remaining KV tiles (2, 3 at ti==0; ti+3 at ti>=1) so 1:1 with Cube tl_kv_wait
                                if ti == 0:
                                    for u in T.unroll(2):
                                        p_tile = 2 + u
                                        if p_tile < ntiles:
                                            T.assume(p_tile < MAXTILES)
                                            kb_slot = p_tile % 4
                                            l1_slot = p_tile % 6
                                            vslot = p_tile % 2
                                            T.evaluate(T.call_extern("handle", "tl_kb_loaded_wait", kb_slot))
                                            T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                                     T.access_ptr(kv_l1_k, "w"), l1_slot * NT * (D // 2) + sid * (NT // 2) * 32,
                                                                     T.access_ptr(kb, "r"), kb_slot * KB_BYTES, D // 64, NT // 2, NT))
                                            T.evaluate(T.call_extern("handle", "tl_vtr_wait_free", vslot))
                                            T.evaluate(T.call_extern("handle", "tl_ks_and_v_transpose_vf",
                                                                     T.access_ptr(ks_ub, "rw"), kb_slot,
                                                                     T.access_ptr(v_tr_ub, "w"), vslot * 8192, T.access_ptr(kb, "r"), kb_slot * KB_BYTES + 4 * (NT // 2) * 32))
                                            T.evaluate(T.call_extern("handle", "tl_vtr_notify_ready", vslot))
                                            T.evaluate(T.call_extern("handle", "tl_vtr_wait_ready", vslot))
                                            T.evaluate(T.call_extern("handle", "tl_ub2l1_ks_half", T.access_ptr(ks_l1, "w"), l1_slot, sid, T.access_ptr(ks_ub, "r"), kb_slot))
                                            T.evaluate(T.call_extern("handle", "tl_kb_free_set", kb_slot))
                                            T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                                     T.access_ptr(kv_l1_v, "w"), l1_slot * NT * (D // 2) + sid * 8192,
                                                                     T.access_ptr(v_tr_ub, "r"), vslot * 8192, 1, 256, 256))
                                            T.evaluate(T.call_extern("handle", "tl_vtr_set_free", vslot))
                                            T.evaluate(T.call_extern("handle", "tl_kv_arrive", l1_slot))
                                    q_tile = 6
                                    if q_tile < ntiles:
                                        T.assume(q_tile < MAXTILES)
                                        q_slot = q_tile % 4
                                        T.evaluate(T.call_extern("handle", "tl_kb_free_wait", q_slot))
                                        T.evaluate(T.call_extern("handle", "tl_load_tile_nz_fp4",
                                                                 T.access_ptr(kb, "w"), T.Cast("int64", q_slot * KB_BYTES),
                                                                 T.access_ptr(KV, "r"), T.access_ptr(meta_ub, "r"),
                                                                 T.access_ptr(cnt_ub, "r"), q_tile, hk * 32768))
                                        T.evaluate(T.call_extern("handle", "tl_load_kscale_from_pieces",
                                                                 T.access_ptr(ks_ub, "w"), q_slot, T.access_ptr(K_SCALE_CACHE, "r"),
                                                                 T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"), q_tile, hk, Hkv))
                                        T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", q_slot))
                                else:
                                    p_tile = ti + 3
                                    if p_tile < ntiles:
                                        T.assume(p_tile < MAXTILES)
                                        kb_slot = p_tile % 4
                                        l1_slot = p_tile % 6
                                        vslot = p_tile % 2
                                        T.evaluate(T.call_extern("handle", "tl_kb_loaded_wait", kb_slot))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                                 T.access_ptr(kv_l1_k, "w"), l1_slot * NT * (D // 2) + sid * (NT // 2) * 32,
                                                                 T.access_ptr(kb, "r"), kb_slot * KB_BYTES, D // 64, NT // 2, NT))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_wait_free", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_ks_and_v_transpose_vf",
                                                                 T.access_ptr(ks_ub, "rw"), kb_slot,
                                                                 T.access_ptr(v_tr_ub, "w"), vslot * 8192, T.access_ptr(kb, "r"), kb_slot * KB_BYTES + 4 * (NT // 2) * 32))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_notify_ready", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_wait_ready", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_ks_half", T.access_ptr(ks_l1, "w"), l1_slot, sid, T.access_ptr(ks_ub, "r"), kb_slot))
                                        T.evaluate(T.call_extern("handle", "tl_kb_free_set", kb_slot))
                                        # v11: Fire q_tile=ti+6 MTE2 prefetch BEFORE MTE3(V) so HBM read overlaps with V UB->L1!
                                        q_tile = ti + 6
                                        if q_tile < ntiles:
                                            T.assume(q_tile < MAXTILES)
                                            q_slot = q_tile % 4
                                            T.evaluate(T.call_extern("handle", "tl_kb_free_wait", q_slot))
                                            T.evaluate(T.call_extern("handle", "tl_load_tile_nz_fp4",
                                                                     T.access_ptr(kb, "w"), T.Cast("int64", q_slot * KB_BYTES),
                                                                     T.access_ptr(KV, "r"), T.access_ptr(meta_ub, "r"),
                                                                     T.access_ptr(cnt_ub, "r"), q_tile, hk * 32768))
                                            T.evaluate(T.call_extern("handle", "tl_load_kscale_from_pieces",
                                                                     T.access_ptr(ks_ub, "w"), q_slot, T.access_ptr(K_SCALE_CACHE, "r"),
                                                                     T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"), q_tile, hk, Hkv))
                                            T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", q_slot))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                                 T.access_ptr(kv_l1_v, "w"), l1_slot * NT * (D // 2) + sid * 8192,
                                                                 T.access_ptr(v_tr_ub, "r"), vslot * 8192, 1, 256, 256))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_set_free", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_kv_arrive", l1_slot))
                            # Final tile accumulation + static per-channel FP32 VSCALE epilogue
                            oslot = (ntiles - 1) % 3
                            T.evaluate(T.call_extern("handle", "tl_aiv_wait_oready", oslot))
                            T.evaluate(T.call_extern("handle", "tl_accum_vf_c4",
                                                     T.access_ptr(O_ub, "rw"), T.access_ptr(O_tmp0, "r"),
                                                     T.access_ptr(O_tmp1, "r"), T.access_ptr(O_tmp2, "r"),
                                                     T.access_ptr(alpha_ub0, "r"), T.access_ptr(alpha_ub1, "r"),
                                                     T.access_ptr(alpha_ub2, "r"), oslot))
                            T.ascend_wait_flag("MTE2_V", 5)
                            T.evaluate(T.call_extern("handle", "tl_epilogue_vscale_bf16_c4",
                                                     T.access_ptr(O_ub, "r"), T.access_ptr(l_ub, "r"),
                                                     T.access_ptr(vs_ub, "r"), T.access_ptr(O_cast, "w")))
                            T.ascend_set_flag("V_MTE3", 1)
                            T.ascend_wait_flag("V_MTE3", 1)
                            for t in T.unroll(G // 2):
                                qt = T.min(qstart + sid * (G // 2) + t, Tq - 1)
                                T.copy(O_cast[t * HPB : (t + 1) * HPB, 0:D],
                                       OUT[qt * Hq + hk * HPB : qt * Hq + hk * HPB + HPB, 0:D])
                            T.ascend_set_flag("MTE3_V", 1)
                            T.ascend_set_flag("V_MTE2", 6)
        return kern_c4_mxfp4
    return mk
