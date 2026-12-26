#!/usr/bin/env python3
"""Export & compile Wave 2 C4 R2-S2B-C4 Direct-ELF 3-kernel suite (exact C8 dav-3510 pipeline):
  1. stage2b_c4_fp4.elf            (c4_r2_s2b_meta_kkvv_fp4_v8_noksg.patch -> bisheng + ld.lld)
  2. write_kkvv_fp4_c4.elf         (c4_r2_s2b_write_kkvv_fp4.patch -> bisheng + ld.lld)
  3. full16_mxfp4_c4_p28_mt44.elf  (c4_r2_s2b_full16_mxfp4.py -> tilelang.contrib.bisheng.compile_ascend)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c4_r2_s2b_full16_mxfp4 import compute_resource_budget, make_kernel_c4


def _bisheng_compile_asc_to_elf(src_asc: Path, out_elf: Path, npu_arch: str = "dav-3510") -> None:
    obj_path = out_elf.with_suffix(".o")
    cmd_cc = [
        "bisheng",
        f"--npu-arch={npu_arch}",
        "--cce-aicore-only",
        "-std=c++20",
        "-O2",
        "-lineinfo",
        "-mllvm", "-cce-aicore-dcpreload-args=false",
        "-DMINDIE_TARGET_ARCH_A5_9582=1",
        "-c", str(src_asc),
        "-o", str(obj_path),
    ]
    cmd_ld = [
        "ld.lld",
        "-m", "aicorelinux",
        "-Ttext", "0",
        "--no-mmap-output-file",
        str(obj_path),
        "-o", str(out_elf),
    ]
    print("[CC] ", " ".join(cmd_cc))
    subprocess.run(cmd_cc, check=True)
    print("[LD] ", " ".join(cmd_ld))
    subprocess.run(cmd_ld, check=True)
    print(f"[ELF] {out_elf} ({out_elf.stat().st_size} B, sha256={hashlib.sha256(out_elf.read_bytes()).hexdigest()[:16]})")


def _build_companions(pkg_dir: Path, patch_dir: Path, out_dir: Path, do_compile: bool, npu_arch: str) -> None:
    comp_dir = pkg_dir / "companion_cleanroom_meta_write"
    jobs = [
        ("cc_meta_union_kernel.asc", "c4_r2_s2b_meta_kkvv_fp4_v8_noksg.patch", "stage2b_c4_fp4.elf"),
        ("kimi_qsa_mxfp8_write.asc", "c4_r2_s2b_write_kkvv_fp4.patch", "write_kkvv_fp4_c4.elf"),
    ]
    with tempfile.TemporaryDirectory(prefix="c4_comp_") as td:
        for base_name, patch_name, elf_name in jobs:
            base_src = comp_dir / base_name
            patch_file = patch_dir / patch_name
            work_src = Path(td) / base_name
            shutil.copy2(base_src, work_src)
            subprocess.run(["patch", "-p1", "--fuzz=0", "-i", str(patch_file)], cwd=td, check=True)
            patched_copy = out_dir / f"patched_{base_name}"
            shutil.copy2(work_src, patched_copy)
            print(f"[PATCHED] {patched_copy} (sha256={hashlib.sha256(patched_copy.read_bytes()).hexdigest()[:16]})")
            if do_compile:
                _bisheng_compile_asc_to_elf(patched_copy, out_dir / elf_name, npu_arch=npu_arch)


def _find_tl_and_cann_inc(cann_inc_arg: str | None) -> tuple[str, str]:
    import tilelang
    tl_root = Path(tilelang.__file__).resolve().parent
    tl_inc = tl_root / "src"
    if not tl_inc.is_dir():
        tl_inc = tl_root.parent / "src"
    if cann_inc_arg and Path(cann_inc_arg).is_dir():
        cann_inc = Path(cann_inc_arg)
    else:
        ascend_home = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
        candidates = [
            ascend_home / "aarch64-linux" / "include",
            ascend_home / "include",
            Path("/usr/local/Ascend/cann-9.3.0.P253/aarch64-linux/include"),
        ]
        cann_inc = next((c for c in candidates if c.is_dir()), candidates[0])
    return str(tl_inc), str(cann_inc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-dir", required=True)
    ap.add_argument("--patch-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tq", type=int, default=8192)
    ap.add_argument("--progs", type=int, default=28)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--maxtiles", type=int, default=44)
    ap.add_argument("--pages", type=int, default=4096)
    ap.add_argument("--npu-arch", default="dav-3510")
    ap.add_argument("--fp4-type", default="float4_e2m1x2_t")
    ap.add_argument("--cann-inc", default=None)
    ap.add_argument("--build-companions", action="store_true")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budget = compute_resource_budget(dict(Tq=args.tq, PROGS=args.progs, MAXTILES=args.maxtiles, PAGES=args.pages))
    print(
        f"[BUDGET] C4 R2-S2B: UB={budget['ub_total_bytes']/1024:.2f}/256 KB, "
        f"L1={budget['l1_total_bytes']/1024:.2f}/512 KB, "
        f"SHADOW_SLAB={budget['hbm_10_layers_bytes']/(1024**3):.2f} GiB"
    )
    assert budget["ub_total_bytes"] <= budget["ub_limit_bytes"]
    assert budget["l1_total_bytes"] <= budget["l1_limit_bytes"]

    if args.build_companions:
        _build_companions(Path(args.pkg_dir), Path(args.patch_dir), out_dir, args.compile, args.npu_arch)

    if args.compile:
        t0 = time.time()
        kern = make_kernel_c4(
            Tq=args.tq, PROGS=args.progs, MAXTILES=args.maxtiles,
            NG=args.tq // 4, PAGES=args.pages,
        )()
        src = kern.get_kernel_source()
        if args.fp4_type != "float4_e2m1x2_t":
            src = f"#define TL_FP4_T {args.fp4_type}\n" + src
        cpp_path = out_dir / f"full16_mxfp4_c4_p{args.progs}_mt{args.maxtiles}.cpp"
        cpp_path.write_text(src, encoding="utf-8")
        m = re.search(r'extern "C"[^{]+kern_c4_mxfp4_kernel\([^)]+\)', src)
        print(f"[EXPORT] {cpp_path} ({len(src)} B) in {time.time()-t0:.2f}s")
        print(f"[SIG]    {m.group(0) if m else '<not found>'}")

        from tilelang.contrib.bisheng import compile_ascend
        tl_inc, cann_inc = _find_tl_and_cann_inc(args.cann_inc)
        print(f"[INC]    tl_inc={tl_inc}, cann_inc={cann_inc}")
        out_bin = compile_ascend(
            src, target_format="aibin",
            options=[f"-I{tl_inc}", f"-I{cann_inc}"],
        )
        elf_path = out_dir / f"full16_mxfp4_c4_p{args.progs}_mt{args.maxtiles}.elf"
        if isinstance(out_bin, (bytes, bytearray)):
            elf_path.write_bytes(out_bin)
        elif isinstance(out_bin, str) and os.path.isfile(out_bin):
            shutil.copy2(out_bin, elf_path)
        else:
            raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")
        print(f"[ELF]    {elf_path} ({elf_path.stat().st_size} B, sha256={hashlib.sha256(elf_path.read_bytes()).hexdigest()[:16]})")


if __name__ == "__main__":
    main()
