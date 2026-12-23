# SPDX-License-Identifier: Apache-2.0
"""P2-S3 Hot-Swap & framework bridge for TextGatedResidual V2 (fused V0 combine_and_mix)."""
from __future__ import annotations
import ctypes, glob, os
from typing import Any
import torch

_ACL_DT = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 27}
_ACL_FORMAT_ND = 2
_LARGE_PATH_MIN_TOKENS = 896
_STATS = {"hits": 0, "fallbacks": 0, "errors": 0}
_BRIDGE = None
_BRIDGE_TRIED = False
_ORIG_COMBINE_AND_MIX = None

def get_hc_fused_v2_stats() -> dict[str, int]:
    return dict(_STATS)

def reset_hc_fused_v2_stats() -> None:
    _STATS.update(hits=0, fallbacks=0, errors=0)

def _is_enabled() -> bool:
    if os.environ.get("Q4_TGR_DISABLE_V0_COMBINE", "0") == "1":
        return False
    return os.environ.get("VLLM_ASCEND_Q4_TGR_FUSE_COMBINE", "1") != "0"

def _can_use_v0_combine(mod: Any, x: torch.Tensor, prev_out: torch.Tensor | None, prev_inj: torch.Tensor | None) -> bool:
    if not _is_enabled() or prev_out is None or prev_inj is None:
        return False
    if not getattr(mod, "_textgr_enabled", False) or getattr(mod, "_textgr_gamma", None) is None:
        return False
    if x.ndim != 2 or prev_out.ndim != 2 or prev_inj.ndim != 2 or not x.is_contiguous():
        return False
    t, d = int(x.shape[0]), int(x.shape[1])
    c = int(getattr(mod, "hc_count", 0))
    if t < _LARGE_PATH_MIN_TOKENS or c != 4 or d % c != 0:
        return False
    h = d // c
    r = int(getattr(mod.config, "hc_lowrank", 0))
    if not ((x.dtype == torch.bfloat16 and h == 2048 and r == 256) or (r == 320 and h in (2048, 2560))):
        return False
    return (prev_out.shape == (t, h) and prev_inj.shape == (t, c)
            and prev_out.dtype == x.dtype and prev_inj.dtype == x.dtype
            and prev_out.device == x.device and prev_inj.device == x.device)

def _find_lib(env_var: str, patterns: list[str]) -> str | None:
    ov = os.environ.get(env_var)
    if ov and os.path.isfile(ov):
        return ov
    for pat in patterns:
        for hit in glob.glob(pat, recursive=True):
            if os.path.isfile(hit):
                return hit
    return None

class _AclnnV2Bridge:
    def __init__(self, opapi: ctypes.CDLL, cust: ctypes.CDLL) -> None:
        self._ws: dict[int, torch.Tensor] = {}
        vp, i64p = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)
        self._mk = opapi.aclCreateTensor
        self._mk.argtypes = [i64p, ctypes.c_uint64, ctypes.c_int32, i64p, ctypes.c_int64, ctypes.c_int32, i64p, ctypes.c_uint64, vp]
        self._mk.restype = vp
        self._rm = opapi.aclDestroyTensor
        self._rm.argtypes, self._rm.restype = [vp], ctypes.c_int32
        self._ws_fn = cust.aclnnTextGatedResidualV2GetWorkspaceSize
        self._ws_fn.argtypes = [vp]*7 + [ctypes.c_int64, ctypes.c_double, ctypes.c_bool, ctypes.c_bool] + [vp]*5 + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(vp)]
        self._ws_fn.restype = ctypes.c_int32
        self._run = cust.aclnnTextGatedResidual
        self._run.argtypes, self._run.restype = [vp, ctypes.c_uint64, vp, vp], ctypes.c_int32

    def _wrap(self, t: torch.Tensor | None, handles: list[ctypes.c_void_p]) -> ctypes.c_void_p:
        if t is None:
            return ctypes.c_void_p(0)
        sh = (ctypes.c_int64 * t.ndim)(*t.shape)
        st = (ctypes.c_int64 * t.ndim)(*t.stride())
        h = self._mk(sh, t.ndim, _ACL_DT[t.dtype], st, 0, _ACL_FORMAT_ND, sh, t.ndim, ctypes.c_void_p(t.data_ptr()))
        if not h:
            raise RuntimeError("aclCreateTensor returned NULL")
        hp = ctypes.c_void_p(h)
        handles.append(hp)
        return hp

    def call(self, x3: torch.Tensor, wd: torch.Tensor, wu: torch.Tensor, wg: torch.Tensor | None,
             gamma: torch.Tensor, pout3: torch.Tensor, pinj3: torch.Tensor, c: int, eps: float,
             mix3: torch.Tensor, inj3: torch.Tensor | None) -> int:
        hs: list[ctypes.c_void_p] = []
        try:
            wsz, exe = ctypes.c_uint64(0), ctypes.c_void_p(0)
            rc = self._ws_fn(
                self._wrap(x3, hs), self._wrap(wd, hs), self._wrap(wu, hs), self._wrap(wg, hs),
                self._wrap(gamma, hs), self._wrap(pout3, hs), self._wrap(pinj3, hs),
                int(c), float(eps), False, True, self._wrap(mix3, hs), self._wrap(inj3, hs),
                ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.byref(wsz), ctypes.byref(exe),
            )
            if rc != 0:
                return int(rc)
            n = int(wsz.value)
            wptr = ctypes.c_void_p(0)
            if n > 0:
                dev = x3.device.index or 0
                buf = self._ws.get(dev)
                if buf is None or buf.numel() < n:
                    buf = torch.empty(n, dtype=torch.uint8, device=x3.device)
                    self._ws[dev] = buf
                wptr = ctypes.c_void_p(buf.data_ptr())
            stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            return int(self._run(wptr, n, exe, stream))
        finally:
            for h in hs:
                self._rm(h)

def _get_bridge() -> _AclnnV2Bridge | None:
    global _BRIDGE, _BRIDGE_TRIED
    if _BRIDGE_TRIED:
        return _BRIDGE
    _BRIDGE_TRIED = True
    try:
        cands = [os.path.join(e, sub) for e in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if e for sub in ("op_api/lib/libcust_opapi.so", "lib/libcust_opapi.so")]
        cands += ["/opt/qwen4-*/**/libcust_opapi.so", "/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/**/libcust_opapi.so"]
        cp = _find_lib("Q4_TGR_OPAPI_SO", cands)
        if not cp:
            return None
        cust = ctypes.CDLL(cp)
        if not hasattr(cust, "aclnnTextGatedResidualV2GetWorkspaceSize"):
            return None
        _BRIDGE = _AclnnV2Bridge(ctypes.CDLL("libopapi.so"), cust)
    except OSError:
        _BRIDGE = None
    return _BRIDGE

def fused_combine_and_mix(mod: Any, x: torch.Tensor, prev_out: torch.Tensor, prev_inj: torch.Tensor):
    if not _can_use_v0_combine(mod, x, prev_out, prev_inj):
        _STATS["fallbacks"] += 1
        return None
    down = mod.input_mix_weight_down_block_inject if mod.use_combine else mod.input_mix_weight_down
    if mod.use_combine:
        m = down.weight.detach()
        wd, wg = m[: mod.config.hc_lowrank], m[mod.config.hc_lowrank : mod.config.hc_lowrank + mod.hc_count]
    else:
        wd, wg = down.weight.detach(), None
    wu = mod.input_mix_weight_up.weight.detach()
    ns = getattr(torch.ops, "cann_ops_transformer", None)
    v2 = getattr(ns, "text_gated_residual_v2", None) if ns is not None else None
    if v2 is not None:
        outs = v2(x.unsqueeze(0), wd, wu, w_gate=wg, channels=mod.hc_count, gamma=mod._textgr_gamma,
                  eps=mod.config.rms_norm_eps, need_backward=False,
                  prev_block_out=prev_out.unsqueeze(0), prev_inject=prev_inj.unsqueeze(0), fuse_combine=True)
        _STATS["hits"] += 1
        return x, outs[0].squeeze(0), (outs[1].squeeze(0) if mod.use_combine else None)
    br = _get_bridge()
    if br is None:
        _STATS["fallbacks"] += 1
        return None
    t, h = x.shape[0], x.shape[1] // mod.hc_count
    mix3 = x.new_empty((1, t, h))
    inj3 = x.new_empty((1, t, mod.hc_count)) if mod.use_combine else None
    rc = br.call(x.unsqueeze(0), wd, wu, wg, mod._textgr_gamma,
                 prev_out.contiguous().unsqueeze(0), prev_inj.contiguous().unsqueeze(0),
                 mod.hc_count, mod.config.rms_norm_eps, mix3, inj3)
    if rc != 0:
        _STATS["errors"] += 1
        _STATS["fallbacks"] += 1
        return None
    _STATS["hits"] += 1
    return x, mix3.squeeze(0), (inj3.squeeze(0) if inj3 is not None else None)

def install_hc_fused_v2(target_cls: type) -> bool:
    global _ORIG_COMBINE_AND_MIX
    if _ORIG_COMBINE_AND_MIX is not None:
        return True
    orig = target_cls.combine_and_mix
    _ORIG_COMBINE_AND_MIX = orig
    def _wrapped(self, hidden_states, prev_block_output, prev_injection):
        res = fused_combine_and_mix(self, hidden_states, prev_block_output, prev_injection)
        return res if res is not None else orig(self, hidden_states, prev_block_output, prev_injection)
    target_cls.combine_and_mix = _wrapped
    return True

def uninstall_hc_fused_v2(target_cls: type) -> bool:
    global _ORIG_COMBINE_AND_MIX
    if _ORIG_COMBINE_AND_MIX is None:
        return False
    target_cls.combine_and_mix = _ORIG_COMBINE_AND_MIX
    _ORIG_COMBINE_AND_MIX = None
    return True
