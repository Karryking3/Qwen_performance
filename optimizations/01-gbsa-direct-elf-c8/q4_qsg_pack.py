"""Fused Triton kernel: q_sc [NG*4, 2, 8, 8] uint8 -> qsg [NG, 2, 32, 8] uint8 with clamped -4 bias."""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _qsg_pack_kernel(
    src_ptr,
    dst_ptr,
    NG,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    g_offs = pid * BLOCK_G + tl.arange(0, BLOCK_G)
    g_mask = g_offs < NG
    # Flatten the inner 2*4*8*8 = 512 bytes per group via vectorized loads:
    # src layout: [NG, g=4, hkv=2, hpb=8, s=8] -> stride(g)=128, stride(hkv)=64, stride(hpb)=8, stride(s)=1
    # dst layout: [NG, hkv=2, g=4, hpb=8, s=8] -> stride(hkv)=256, stride(g)=64, stride(hpb)=8, stride(s)=1
    inner = tl.arange(0, 64)  # hpb*8 = 64 contiguous bytes!
    for q in tl.static_range(4):
        for hk in tl.static_range(2):
            s_idx = g_offs[:, None] * 512 + (q * 128 + hk * 64) + inner[None, :]
            d_idx = g_offs[:, None] * 512 + (hk * 256 + q * 64) + inner[None, :]
            x = tl.load(src_ptr + s_idx, mask=g_mask[:, None], other=0).to(tl.int16)
            y = tl.maximum(x - 4, 0).to(tl.uint8)
            tl.store(dst_ptr + d_idx, y, mask=g_mask[:, None])


def pack_qsg_fused(q_sc: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    # q_sc: (Tq=NG*4, Hq=16, 4, 2) or (NG*4, 16, 8) float8_e8m0fnu / uint8, contiguous
    ng = q_sc.numel() // 512
    src = q_sc.view(torch.uint8).reshape(-1)
    if out is None:
        out = torch.empty((ng, 2, 32, 8), dtype=torch.uint8, device=src.device)
    else:
        out = out.view(torch.uint8)
    BLOCK_G = 8
    grid = (triton.cdiv(ng, BLOCK_G),)
    _qsg_pack_kernel[grid](src, out.reshape(-1), ng, BLOCK_G=BLOCK_G)
    return out.view(torch.uint16)
