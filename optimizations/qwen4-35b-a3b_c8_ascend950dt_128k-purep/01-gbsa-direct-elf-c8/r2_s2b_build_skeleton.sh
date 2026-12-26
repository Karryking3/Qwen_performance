#!/usr/bin/env bash
# R2-S2B / R1 (KKVV 16-Stripe NZ, KV > 16K) standalone Direct-ELF build skeleton.
# Zero changes to ops-transformer; outputs 3 .elf kernels + elf_launch_tq.so.
set -euo pipefail

PKG_DIR="${PKG_DIR:-${GBSA_PKG_DIR}}"
OUT_DIR="${OUT_DIR:-./build_r2_s2b_kkvv_nz}"
NPU_ARCH="${NPU_ARCH:-dav-3510}"
mkdir -p "${OUT_DIR}"

echo "[1/3] Build Stage-1 KV Write kernel (kimi_qsa_mxfp8_write.asc -> KKVV-NZ target)"
bisheng --npu-arch="${NPU_ARCH}" --cce-aicore-only -std=c++20 -O2 -lineinfo \
    -mllvm -cce-aicore-dcpreload-args=false -DMINDIE_TARGET_ARCH_A5_9582=1 \
    -c "${PKG_DIR}/companion_cleanroom_meta_write/kimi_qsa_mxfp8_write.asc" \
    -o "${OUT_DIR}/qsa_mxfp8_kv_write_kkvv_nz.o"
ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "${OUT_DIR}/qsa_mxfp8_kv_write_kkvv_nz.o" -o "${OUT_DIR}/qsa_mxfp8_kv_write_kkvv_nz.elf"

echo "[2/3] Build Stage-2 Device Union Meta kernel (cc_meta_union_kernel.asc)"
bisheng --npu-arch="${NPU_ARCH}" --cce-aicore-only -std=c++20 -O2 -lineinfo \
    -mllvm -cce-aicore-dcpreload-args=false -DMINDIE_TARGET_ARCH_A5_9582=1 \
    -c "${PKG_DIR}/companion_cleanroom_meta_write/cc_meta_union_kernel.asc" \
    -o "${OUT_DIR}/gbsa_union_meta_kkvv.o"
ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "${OUT_DIR}/gbsa_union_meta_kkvv.o" -o "${OUT_DIR}/gbsa_union_meta_kkvv.elf"

echo "[3/3] Export Stage-4 Attention kernel (full16 88.43% MBU: kb=4, O_tmp=3, Tq=8192/6144)"
echo "  Run on A5 container: python3 ${PKG_DIR}/kernel_omp_mbu88/dump_src.py -> bisheng + ld.lld -> ${OUT_DIR}/gbsa_mxfp8_kkvv_nz_full16.elf"
echo "  Build launcher: g++ -shared -fPIC -O2 ${PKG_DIR}/framework_vllm_ascend_ref/elf_launch_tq.cpp -o ${OUT_DIR}/elf_launch_tq.so"
