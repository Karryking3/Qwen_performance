#!/usr/bin/env python3
"""Export & compile full16 (88.43% MBU: kb=4, O_tmp=3) KKVV 16-Stripe NZ kernel.

Supports:
  - PROGS=28 (exact 28-AIC wave match, 1.70x faster than PROGS=32)
  - --direct-kscale (AIV loads persistent L2-resident k_scale directly via PIECES/PIECE_CNT; eliminates Stage2B KSG gather!)
  - --maxtiles 24 (U_cap=768) or --maxtiles 44 (U_cap=1408, UB=246.80 KB <= 256 KB)

Examples on A5 container:
  # P0: Direct-k_scale, PROGS=28, MAXTILES=24
  python3 export_r2_s2b_tq8192.py \
    --pkg-dir ${OPT_ROOT}/r2_s2b/gbsa_mbu88_package \
    --out-dir ${OPT_ROOT}/r2_s2b/build \
    --tq 8192 --progs 28 --maxtiles 24 --direct-kscale --compile

  # P1: Direct-k_scale, PROGS=28, MAXTILES=44 (U_cap=1408, zero truncation comparison)
  python3 export_r2_s2b_tq8192.py \
    --pkg-dir ${OPT_ROOT}/r2_s2b/gbsa_mbu88_package \
    --out-dir ${OPT_ROOT}/r2_s2b/build \
    --tq 8192 --progs 28 --maxtiles 44 --direct-kscale --compile
"""
from __future__ import annotations
import argparse, atexit, importlib.util, inspect, os, re, shutil, subprocess, sys, tempfile, time


def _check_budget(maxtiles: int, direct_kscale: bool) -> None:
    G, Hkv, HPB, D, NT = 4, 2, 8, 256, 128
    NBH = (NT // 4) // 2
    ROWS = (G * HPB) // 2
    MAXTOK = maxtiles * NT
    ub = (
        4 * NBH * 2048
        + 2 * ROWS * NT * 4
        + 4 * ROWS * D * 4
        + (ROWS + 2) * NT + (ROWS + 1) * NT
        + ((2 * (G // 2) * NT * 2) if maxtiles > 24 else ((G // 2) * MAXTOK * 2))
        + 7 * 64 * 4 + D * 4
        + maxtiles * NBH * 8 + maxtiles * 4
        + (2048 if direct_kscale else 0)
    )
    l1 = 32 * 256 + 32 * 8 + (6 if direct_kscale else 2) * 128 * 8 + 12 * 128 * 256 + 2 * 32 * 128
    print(f"[BUDGET] MAXTILES={maxtiles} (U_cap={maxtiles*32}, MAXTOK={MAXTOK}) direct_kscale={direct_kscale}: "
          f"UB={ub/1024:.2f}/256.00 KB, L1={l1/1024:.2f}/512.00 KB")
    if ub > 256 * 1024:
        raise ValueError(f"UB overflow: {ub} B > 262144 B")


def _load_full16_module(mod_path: str, patch_path: str | None, need_direct: bool):
    def _load(p: str):
        spec = importlib.util.spec_from_file_location("manual_attn_full16", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    mod = _load(mod_path)
    sig = inspect.signature(mod.make_kernel)
    if not need_direct or "DIRECT_KSCALE" in sig.parameters:
        return mod

    if not patch_path or not os.path.isfile(patch_path):
        default_patch = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_s2b_full16_direct_kscale.patch")
        if os.path.isfile(default_patch):
            patch_path = default_patch
        else:
            raise RuntimeError("manual_attn_peak_88p43_full16.py lacks DIRECT_KSCALE and --direct-patch not found")

    td = tempfile.mkdtemp(prefix="full16_dks_")
    atexit.register(shutil.rmtree, td, True)
    tmp_py = os.path.join(td, "manual_attn_peak_88p43_full16.py")
    shutil.copy2(mod_path, tmp_py)
    subprocess.run(["patch", "-p1", "--fuzz=0", "-i", patch_path], cwd=td, check=True)
    print(f"[PATCH]  Applied {patch_path} in isolated temp copy {td}")
    return _load(tmp_py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tq", type=int, default=8192)
    ap.add_argument("--progs", type=int, default=28)
    ap.add_argument("--pages", type=int, default=1028)
    ap.add_argument("--maxtiles", type=int, default=24)
    ap.add_argument("--direct-kscale", action="store_true", help="Enable AIV direct k_scale load (no KSG pre-gather)")
    ap.add_argument("--direct-patch", default=None, help="Path to r2_s2b_full16_direct_kscale.patch")
    ap.add_argument("--elf-name", default=None, help="Override output .elf filename")
    ap.add_argument("--compile", action="store_true", help="Also compile .cpp -> .elf via tilelang.contrib.bisheng")
    ap.add_argument("--cann-inc", default="/usr/local/Ascend/ascend-toolkit/latest/include")
    args = ap.parse_args()

    _check_budget(args.maxtiles, args.direct_kscale)
    os.makedirs(args.out_dir, exist_ok=True)
    mod_path = os.path.join(args.pkg_dir, "kernel_omp_mbu88", "manual_attn_peak_88p43_full16.py")
    mod = _load_full16_module(mod_path, args.direct_patch, args.direct_kscale)

    G = 4
    assert args.tq % G == 0
    NG = args.tq // G
    t0 = time.time()
    kw = dict(
        Tq=args.tq, G=G, Hq=16, Hkv=2, HPB=8, D=256, NT=128,
        PAGES=args.pages, NG=NG, MAXTILES=args.maxtiles, PROGS=args.progs,
    )
    if args.direct_kscale:
        kw["DIRECT_KSCALE"] = True
    k = mod.make_kernel(**kw)
    src = k.get_kernel_source()
    tag = f"tq{args.tq}_p{args.progs}_mt{args.maxtiles}" + ("_dks" if args.direct_kscale else "")
    cpp_path = os.path.join(args.out_dir, f"full16_{tag}.cpp")
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write(src)
    m = re.search(r'extern "C"[^{]+kern_kernel\([^)]+\)', src)
    sig = m.group(0) if m else "<not found>"
    print(f"[EXPORT] {cpp_path} ({len(src)} B) in {time.time()-t0:.2f}s")
    print(f"[SIG]    {sig}")

    if args.compile:
        import tilelang
        from tilelang.contrib.bisheng import compile_ascend
        tl_inc = os.path.join(os.path.dirname(tilelang.__file__), "src")
        elf_name = args.elf_name or f"gbsa_mxfp8_kkvv_nz_full16_{tag}.elf"
        elf_path = os.path.join(args.out_dir, elf_name)
        out_bin = compile_ascend(
            src, target_format="aibin",
            options=[f"-I{tl_inc}", f"-I{args.cann_inc}"],
        )
        if isinstance(out_bin, (bytes, bytearray)):
            with open(elf_path, "wb") as f:
                f.write(out_bin)
        elif isinstance(out_bin, str) and os.path.isfile(out_bin):
            shutil.copy2(out_bin, elf_path)
        print(f"[ELF]    {elf_path} ({os.path.getsize(elf_path)} B)")


if __name__ == "__main__":
    main()
