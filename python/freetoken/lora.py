"""Per-request GGUF LoRA adapters for ruskinfer (FreeToken fork).

Supports:
- Qwen4-35B-A3B (``qwen4exp``): GDN (``attn_qkv_gate``, ``ssm_out``), QSA (``attn_{q,k,v,output}``),
  PLE (``ple_{key,value}``), shared expert (``ffn_{gate,up,down}_shexp``), and routed experts
  (``ffn_{gate,up,down}_exps``, full or sparse ``.lora_map``).
- Inkling 2 Mini (``inkling2_loop``): attention (``attn_{q,k,v,output,rel,gate}``) and routed experts
  (merged ``ffn_gate_up_exps`` + ``ffn_down_exps``, full or sparse ``.lora_map``).
- Qwen3.5 / 3.6 / 3-Next / 3-MoE: GDN, attention, shared expert, dense MLP, and routed experts.

Requests with different adapters (or none: ``"lora": []``) share a batch and stay CUDA-graph capturable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

# Set by load_adapters in the engine process; the scheduler writes per-row scales before each forward.
STATE: "LoraState | None" = None


@dataclass
class _Seg:
    lo: int
    hi: int
    A: torch.Tensor  # [n * r, in]
    B: torch.Tensor  # [hi - lo, n * r]


@dataclass
class _ExpertLora:
    """Compact GPU-resident routed-expert LoRA for one MoE layer (zero row at index ``zero_slot``)."""

    emap: torch.Tensor  # int32 [num_experts] -> 0..K_eff (K_eff = zero_slot)
    zero_slot: int
    A_gu: torch.Tensor | None  # [K_eff + 1, n * r_gu, H]
    B_gu: torch.Tensor | None  # [K_eff + 1, 2 * I, n * r_gu]
    A_d: torch.Tensor | None  # [K_eff + 1, n * r_d, I]
    B_d: torch.Tensor | None  # [K_eff + 1, H, n * r_d]
    r_gu: int = 0
    r_d: int = 0


class LoraState:
    def __init__(
        self,
        n: int,
        rank: int,
        base_scales: list[float],
        max_rows: int,
        device: torch.device,
        *,
        has_expert_lora: bool = False,
    ):
        self.n, self.rank = n, rank
        self.base = torch.tensor(base_scales, dtype=torch.float32)  # alpha / rank per adapter
        self.scales = torch.zeros(max_rows, n, dtype=torch.float32, device=device)
        self.max_rows = max_rows
        self.has_expert_lora = has_expert_lora
        self._cache: dict = {}

    def row_scales(self, lora) -> torch.Tensor:
        """``lora`` is a request's ``[[id, scale], ...]``; returns its ``[n]`` row of effective scales."""
        key = tuple(tuple(x) for x in lora or ())
        s = self._cache.get(key)
        if s is None:
            s = torch.zeros(self.n, dtype=torch.float32)
            for i, sc in key:
                s[int(i)] += float(sc) * self.base[int(i)]
            self._cache[key] = s
        return s

    def set_batch(self, batch) -> None:
        """Write the per-row scales of ``batch`` (padded, in forward row order) into the static buffer."""
        rows = []
        if batch.is_prefill:
            for req in batch.padded_reqs:
                rows.append((self.row_scales(_req_lora(req)), req.extend_len))
        else:
            r = getattr(batch, "rows_per_req", None) or 1
            for req in batch.padded_reqs:
                rows.append((self.row_scales(_req_lora(req)), r))
        total = sum(k for _, k in rows)
        if total > self.max_rows:
            raise RuntimeError(f"LoRA row buffer holds {self.max_rows} rows, the batch has {total}")
        if total == 0:
            return
        h = torch.cat([s.expand(k, -1) for s, k in rows])
        if self.scales.is_cuda:
            h = h.pin_memory()
        self.scales[:total].copy_(h, non_blocking=True)


def _req_lora(req):
    sp = getattr(req, "sampling_params", None)  # CUDA-graph padding requests have none
    return getattr(sp, "lora", None)


def apply(op, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``y +=`` dense adapters' deltas for ``op`` (its ``_lora`` segments) on input ``x``."""
    st = STATE
    if st is None:
        return y
    orig_shape = y.shape
    x2 = x.reshape(-1, x.shape[-1])
    y2 = y.reshape(-1, y.shape[-1])
    t = x2.shape[0]
    s = st.scales[:t].unsqueeze(-1)  # [t, n, 1]
    for seg in op._lora:
        xa = (x2 @ seg.A.t()).view(t, st.n, -1)
        xa = (xa.float() * s).to(x2.dtype).view(t, -1)
        y2[:, seg.lo : seg.hi] += xa @ seg.B.t()
    return y2.view(orig_shape)


def _expert_slots(el: _ExpertLora, orig_ids: torch.Tensor) -> torch.Tensor:
    ids = orig_ids.to(torch.long)
    safe = ids.clamp_min(0)
    slots = el.emap[safe]
    return torch.where(ids >= 0, slots, el.zero_slot)


def apply_expert_gu(
    el: _ExpertLora,
    x: torch.Tensor,
    h: torch.Tensor,
    orig_ids: torch.Tensor,
    *,
    is_prefill: bool = False,
) -> None:
    """In-place ``h +=`` routed-expert gate_up LoRA delta (``x [T, H]``, ``h [T, k, 2I]``, ``orig_ids [T, k]``)."""
    st = STATE
    if st is None or el.A_gu is None or el.B_gu is None:
        return
    t, k, _ = h.shape
    H = x.shape[-1]
    slots = _expert_slots(el, orig_ids)
    if is_prefill and t > 64:
        mask = slots < el.zero_slot
        if not mask.any():
            return
        for s_id in range(el.zero_slot):
            sel = slots == s_id
            if not sel.any():
                continue
            ti, ki = sel.nonzero(as_tuple=True)
            xa = (x[ti] @ el.A_gu[s_id].t()).view(ti.shape[0], st.n, el.r_gu)
            xa = (xa.float() * st.scales[ti].unsqueeze(-1)).to(x.dtype).view(ti.shape[0], -1)
            h[ti, ki] += xa @ el.B_gu[s_id].t()
        return
    tk = t * k
    s_flat = slots.reshape(tk)
    x_exp = x.unsqueeze(1).expand(t, k, H).reshape(tk, 1, H)
    xa = torch.bmm(x_exp, el.A_gu[s_flat].transpose(1, 2)).view(t, k, st.n, el.r_gu)
    xa = (xa.float() * st.scales[:t, None, :, None]).to(x.dtype).reshape(tk, 1, -1)
    delta = torch.bmm(xa, el.B_gu[s_flat].transpose(1, 2)).view(t, k, -1)
    h.add_(delta)


def apply_expert_down(
    el: _ExpertLora,
    inter: torch.Tensor,
    y: torch.Tensor,
    orig_ids: torch.Tensor,
    *,
    is_prefill: bool = False,
) -> None:
    """In-place ``y +=`` routed-expert down LoRA delta (``inter [T, k, I]``, ``y [T, k, H]``, ``orig_ids [T, k]``)."""
    st = STATE
    if st is None or el.A_d is None or el.B_d is None:
        return
    t, k, I = inter.shape
    slots = _expert_slots(el, orig_ids)
    if is_prefill and t > 64:
        mask = slots < el.zero_slot
        if not mask.any():
            return
        for s_id in range(el.zero_slot):
            sel = slots == s_id
            if not sel.any():
                continue
            ti, ki = sel.nonzero(as_tuple=True)
            xa = (inter[ti, ki] @ el.A_d[s_id].t()).view(ti.shape[0], st.n, el.r_d)
            xa = (xa.float() * st.scales[ti].unsqueeze(-1)).to(inter.dtype).view(ti.shape[0], -1)
            y[ti, ki] += xa @ el.B_d[s_id].t()
        return
    tk = t * k
    s_flat = slots.reshape(tk)
    in_flat = inter.reshape(tk, 1, I)
    xa = torch.bmm(in_flat, el.A_d[s_flat].transpose(1, 2)).view(t, k, st.n, el.r_d)
    xa = (xa.float() * st.scales[:t, None, :, None]).to(inter.dtype).reshape(tk, 1, -1)
    delta = torch.bmm(xa, el.B_d[s_flat].transpose(1, 2)).view(t, k, -1)
    y.add_(delta)


def _untile(t: torch.Tensor, num_k_heads: int, head_dim: int) -> torch.Tensor:
    from freetoken.models.qwen3_5_moe.gguf import _untile as u

    return u(t, num_k_heads, head_dim, 0)


def _plan(model_config, op_names: dict[str, object]):
    """GGUF tensor base name -> ``(op, lo, hi, transform_of_B_rows)`` for dense projections across all supported families."""
    plan = {}
    cfg = model_config
    g = cfg.linear_attention_group() if hasattr(cfg, "linear_attention_group") and cfg.linear_attention_group is not None else None
    is_inkling2 = getattr(cfg, "inkling2_args", None) is not None
    stage = getattr(cfg, "stage", None)
    first = 0 if stage is None else stage.first_layer

    for local in range(cfg.num_layers):
        i = local + first  # a pipeline stage's config counts its layers from 0; module prefixes and GGUF names do not
        pre = f"model.layers.{i}"

        def op(*names):
            for n in names:
                if f"{pre}.{n}" in op_names:
                    return op_names[f"{pre}.{n}"]
            return None

        if is_inkling2:
            ia = cfg.inkling2_args
            q_side = op("self_attn.q_side")
            k_side = op("self_attn.k_side")
            v_side = op("self_attn.v_side")
            o_proj = op("self_attn.o_proj")
            if q_side is not None:
                qo = q_side.output_sizes[0] if getattr(q_side, "output_sizes", None) else ia.num_heads * ia.head_dim
                rel_dim = q_side.output_sizes[1] if getattr(q_side, "output_sizes", None) else ia.num_heads * ia.d_rel
                gate_dim = q_side.output_sizes[2] if getattr(q_side, "output_sizes", None) else qo
                plan[f"blk.{i}.attn_q"] = (q_side, 0, qo, None)
                plan[f"blk.{i}.attn_rel"] = (q_side, qo, qo + rel_dim, None)
                plan[f"blk.{i}.attn_gate"] = (q_side, qo + rel_dim, qo + rel_dim + gate_dim, None)
            if k_side is not None:
                kv = k_side.output_sizes[0] if getattr(k_side, "output_sizes", None) else ia.num_kv_heads * ia.head_dim
                plan[f"blk.{i}.attn_k"] = (k_side, 0, kv, None)
            if v_side is not None:
                kv = v_side.output_sizes[0] if getattr(v_side, "output_sizes", None) else ia.num_kv_heads * ia.head_dim
                plan[f"blk.{i}.attn_v"] = (v_side, 0, kv, None)
            if o_proj is not None:
                plan[f"blk.{i}.attn_output"] = (o_proj, 0, cfg.hidden_size, None)
            continue

        if g is not None and cfg.is_linear_layer(local):
            nk, dk, dv = g.num_key_heads, g.key_head_dim, g.value_head_dim
            nv = g.num_value_heads
            conv_dim = 2 * nk * dk + nv * dv
            value_dim = nv * dv
            ip = op("linear_attn.in_proj_qkvz", "linear_attn.in_proj")
            v0 = 2 * nk * dk
            z0 = v0 + value_dim
            if ip is not None:
                plan[f"blk.{i}.attn_qkv"] = (
                    ip, 0, conv_dim,
                    lambda B, v0=v0, nk=nk, dv=dv: torch.cat([B[:v0], _untile(B[v0:], nk, dv)]),
                )
                plan[f"blk.{i}.attn_gate"] = (
                    ip, conv_dim, conv_dim + value_dim,
                    lambda B, nk=nk, dv=dv: _untile(B, nk, dv),
                )
                # Qwen4 merged GDN projection (attn_qkv_gate)
                plan[f"blk.{i}.attn_qkv_gate"] = (
                    ip, 0, conv_dim + value_dim,
                    lambda B, v0=v0, z0=z0, nk=nk, dv=dv: torch.cat([
                        B[:v0],
                        _untile(B[v0:z0], nk, dv),
                        _untile(B[z0:], nk, dv),
                    ]),
                )
            # out_proj's input is already in the GGUF's tiled column order (GatedDeltaNet permutes it)
            plan[f"blk.{i}.ssm_out"] = (op("linear_attn.out_proj"), 0, cfg.hidden_size, None)
        else:
            qkv = op("self_attn.qkv_proj")
            if qkv is not None:
                q2, kv = qkv.output_sizes[0], qkv.output_sizes[1]
                plan[f"blk.{i}.attn_q"] = (qkv, 0, q2, None)
                plan[f"blk.{i}.attn_k"] = (qkv, q2, q2 + kv, None)
                plan[f"blk.{i}.attn_v"] = (qkv, q2 + kv, q2 + 2 * kv, None)
                plan[f"blk.{i}.attn_output"] = (op("self_attn.o_proj"), 0, cfg.hidden_size, None)

        # Qwen4 PLE projections (if this layer carries a PLE block)
        ple_k = op("ple.key_proj")
        if ple_k is not None:
            plan[f"blk.{i}.ple_key"] = (ple_k, 0, ple_k.out_features, None)
        ple_v = op("ple.value_proj")
        if ple_v is not None:
            plan[f"blk.{i}.ple_value"] = (ple_v, 0, ple_v.out_features, None)

        for suffix, mod in (("_shexp", "mlp.shared_expert"), ("", "mlp")):
            gu = op(f"{mod}.gate_up_proj")
            if gu is None:
                continue
            inter = gu.output_sizes[0]
            plan[f"blk.{i}.ffn_gate{suffix}"] = (gu, 0, inter, None)
            plan[f"blk.{i}.ffn_up{suffix}"] = (gu, inter, 2 * inter, None)
            plan[f"blk.{i}.ffn_down{suffix}"] = (op(f"{mod}.down_proj"), 0, cfg.hidden_size, None)
    return plan


def _view_float_tensor(info) -> torch.Tensor:
    """Zero-copy view of a float GGUF tensor in its file dtype (no full float32 copy)."""
    from freetoken.models.gguf.tensors import table_matrix

    return table_matrix(info)


def _drop_gguf_mmap_cache(path: str) -> None:
    """Drop page-cache backing of a loaded LoRA GGUF shard after copying weights to device."""
    import ctypes
    import os

    from freetoken.models.gguf.reader import _reader, gguf_split_paths

    try:
        paths = gguf_split_paths(path)
    except Exception:
        paths = (path,)
    libc = ctypes.CDLL(None, use_errno=True)
    for sp in paths:
        try:
            mm = _reader(sp).data
            libc.madvise(ctypes.c_void_p(mm.ctypes.data), ctypes.c_size_t(mm.nbytes), 4)  # MADV_DONTNEED
        except (OSError, AttributeError, ValueError):
            pass
        try:
            fd = os.open(sp, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def _unpack_expert_ab_info(
    info_dict: dict[str, object],
    num_experts: int,
    *,
    adj: float,
    dtype: torch.dtype,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Decode one adapter's routed-expert ``(lora_a, lora_b[, lora_map])`` infos directly into ``dtype`` (non-zero only)."""
    A = _view_float_tensor(info_dict["a"])  # [K_or_E, r, in]
    B = _view_float_tensor(info_dict["b"])  # [K_or_E, out, r]
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    scale = adj != 1.0

    def _convert(a_e: torch.Tensor, b_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a_out = a_e.to(dtype=dtype)
        b_out = (b_e.float() * adj).to(dtype=dtype) if scale else b_e.to(dtype=dtype)
        return a_out, b_out

    if "map" in info_dict:
        emap = _view_float_tensor(info_dict["map"])  # [E, 2] -> (slot, is_zero)
        for e in range(min(num_experts, emap.shape[0])):
            if float(emap[e, 1].item()) == 0.0:
                slot = int(round(float(emap[e, 0].item())))
                a_e, b_e = A[slot], B[slot]
                if a_e.any() or b_e.any():
                    out[e] = _convert(a_e, b_e)
    else:
        for e in range(min(num_experts, A.shape[0])):
            a_e, b_e = A[e], B[e]
            if a_e.any() or b_e.any():
                out[e] = _convert(a_e, b_e)
    return out


def _attach_expert_adapters(
    model,
    adapters_exp_infos: list[dict[tuple[int, str], dict[str, object]]],
    ref_ranks: list[int],
    device: torch.device,
    dtype: torch.dtype,
    expert_range: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Stream ``_ExpertLora`` layer-by-layer directly into ``dtype`` on ``device``. Returns ``(n_layers, nbytes)``.

    ``expert_range``: load only these experts' adapters; the others' routes belong to other GPUs."""
    from freetoken.layers.base import iter_ops
    from freetoken.layers.moe import MoELayer

    moe_by_layer: dict[int, MoELayer] = {
        op.layer_id: op for op in iter_ops(model) if isinstance(op, MoELayer) and op.layer_id is not None
    }
    n_adapters = len(adapters_exp_infos)
    layers_adapted = sorted({l for ad in adapters_exp_infos for (l, _) in ad})
    total_bytes = 0
    attached_layers = 0

    for l in layers_adapted:
        if l not in moe_by_layer:
            raise NotImplementedError(f"expert LoRA targets layer {l}, which has no MoELayer")
        moe = moe_by_layer[l]
        E = moe.num_experts
        H = moe.hidden_size
        I = moe.intermediate_size

        # Unpack only layer l across adapters directly in target dtype
        per_ad_gu: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
        per_ad_d: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
        r_gu = 0
        r_d = 0
        active_experts: set[int] = set()

        for k_ad, ad in enumerate(adapters_exp_infos):
            gu_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if (l, "ffn_gate_up_exps") in ad:
                info_gu = ad[(l, "ffn_gate_up_exps")]
                r_cur = tuple(reversed(info_gu["a"].ne))[1]
                adj = float(ref_ranks[k_ad]) / float(r_cur)
                gu_map = _unpack_expert_ab_info(info_gu, E, adj=adj, dtype=dtype)
            else:
                g_raw: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                u_raw: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                if (l, "ffn_gate_exps") in ad:
                    info_g = ad[(l, "ffn_gate_exps")]
                    g_raw = _unpack_expert_ab_info(info_g, E, adj=1.0, dtype=torch.float32)
                if (l, "ffn_up_exps") in ad:
                    info_u = ad[(l, "ffn_up_exps")]
                    u_raw = _unpack_expert_ab_info(info_u, E, adj=1.0, dtype=torch.float32)
                for e in sorted(set(g_raw) | set(u_raw)):
                    ag, bg = g_raw.get(e, (None, None))
                    au, bu = u_raw.get(e, (None, None))
                    if ag is not None and au is not None and ag.shape == au.shape and torch.equal(ag, au):
                        r_e = ag.shape[0]
                        adj = float(ref_ranks[k_ad]) / float(r_e)
                        b_cat = torch.cat([bg, bu], dim=0)
                        gu_map[e] = (
                            ag.to(dtype=dtype),
                            (b_cat * adj).to(dtype=dtype) if adj != 1.0 else b_cat.to(dtype=dtype),
                        )
                    else:
                        rg = ag.shape[0] if ag is not None else 0
                        ru = au.shape[0] if au is not None else 0
                        a_cat = torch.cat([t for t in (ag, au) if t is not None], dim=0)
                        b_cat = torch.zeros(2 * I, rg + ru, dtype=torch.float32)
                        if bg is not None:
                            b_cat[:I, :rg] = bg
                        if bu is not None:
                            b_cat[I:, rg:] = bu
                        r_e = a_cat.shape[0]
                        adj = float(ref_ranks[k_ad]) / float(r_e)
                        gu_map[e] = (
                            a_cat.to(dtype=dtype),
                            (b_cat * adj).to(dtype=dtype) if adj != 1.0 else b_cat.to(dtype=dtype),
                        )
                del g_raw, u_raw
            d_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if (l, "ffn_down_exps") in ad:
                info_d = ad[(l, "ffn_down_exps")]
                r_cur = tuple(reversed(info_d["a"].ne))[1]
                adj = float(ref_ranks[k_ad]) / float(r_cur)
                d_map = _unpack_expert_ab_info(info_d, E, adj=adj, dtype=dtype)
            for e, (a_e, _) in gu_map.items():
                r_gu = max(r_gu, a_e.shape[0])
                active_experts.add(e)
            for e, (a_e, _) in d_map.items():
                r_d = max(r_d, a_e.shape[0])
                active_experts.add(e)
            per_ad_gu.append(gu_map)
            per_ad_d.append(d_map)

        if expert_range is not None:
            active_experts = {e for e in active_experts if expert_range[0] <= e < expert_range[1]}
        if not active_experts:
            continue
        sorted_e = sorted(active_experts)
        K_eff = len(sorted_e)
        emap = torch.full((E,), K_eff, dtype=torch.int32)
        for slot, e in enumerate(sorted_e):
            emap[e] = slot

        A_gu_t = B_gu_t = A_d_t = B_d_t = None
        if r_gu > 0:
            A_gu = torch.zeros(K_eff + 1, n_adapters, r_gu, H, dtype=dtype, device=device)
            B_gu = torch.zeros(K_eff + 1, 2 * I, n_adapters, r_gu, dtype=dtype, device=device)
            for k_ad, gu_map in enumerate(per_ad_gu):
                for slot, e in enumerate(sorted_e):
                    if e not in gu_map:
                        continue
                    a_e, b_e = gu_map[e]
                    r = a_e.shape[0]
                    assert a_e.shape == (r, H), (l, e, a_e.shape, H)
                    assert b_e.shape == (2 * I, r), (l, e, b_e.shape, 2 * I)
                    A_gu[slot, k_ad, :r].copy_(a_e.to(device=device, dtype=dtype))
                    B_gu[slot, :, k_ad, :r].copy_(b_e.to(device=device, dtype=dtype))
            A_gu_t = A_gu.reshape(K_eff + 1, n_adapters * r_gu, H).contiguous()
            B_gu_t = B_gu.reshape(K_eff + 1, 2 * I, n_adapters * r_gu).contiguous()
            del A_gu, B_gu
            total_bytes += A_gu_t.nbytes + B_gu_t.nbytes

        if r_d > 0:
            A_d = torch.zeros(K_eff + 1, n_adapters, r_d, I, dtype=dtype, device=device)
            B_d = torch.zeros(K_eff + 1, H, n_adapters, r_d, dtype=dtype, device=device)
            for k_ad, d_map in enumerate(per_ad_d):
                for slot, e in enumerate(sorted_e):
                    if e not in d_map:
                        continue
                    a_e, b_e = d_map[e]
                    r = a_e.shape[0]
                    assert a_e.shape == (r, I), (l, e, a_e.shape, I)
                    assert b_e.shape == (H, r), (l, e, b_e.shape, H)
                    A_d[slot, k_ad, :r].copy_(a_e.to(device=device, dtype=dtype))
                    B_d[slot, :, k_ad, :r].copy_(b_e.to(device=device, dtype=dtype))
            A_d_t = A_d.reshape(K_eff + 1, n_adapters * r_d, I).contiguous()
            B_d_t = B_d.reshape(K_eff + 1, H, n_adapters * r_d).contiguous()
            del A_d, B_d
            total_bytes += A_d_t.nbytes + B_d_t.nbytes

        del per_ad_gu, per_ad_d

        moe._expert_lora = _ExpertLora(
            emap=emap.to(device),
            zero_slot=K_eff,
            A_gu=A_gu_t,
            B_gu=B_gu_t,
            A_d=A_d_t,
            B_d=B_d_t,
            r_gu=r_gu,
            r_d=r_d,
        )
        attached_layers += 1

    return attached_layers, total_bytes


# Version of Ruskin's sparse ``.lora_map`` extension that this reader understands (see ruskin/export.py).
LORA_MAP_VERSION_KEY = "ruskin.lora_map.version"
LORA_MAP_VERSION = 1


def check_lora_map_version(path: str, meta: dict) -> int:
    """The adapter's ``.lora_map`` version; refuses one newer than this reader. Files without the key are version 1."""
    raw = meta.get(LORA_MAP_VERSION_KEY, 1)
    try:
        version = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{path}: {LORA_MAP_VERSION_KEY} must be an integer, got {raw!r}") from None
    if version < 1 or version > LORA_MAP_VERSION:
        raise ValueError(
            f"{path}: sparse expert map version {version} is not supported by this RuskInfer "
            f"(supports 1..{LORA_MAP_VERSION}); upgrade ruskinfer"
        )
    return version


_EXP_RE = re.compile(r"^blk\.(\d+)\.(ffn_(?:gate|up|gate_up|down)_exps)$")


def load_adapters(
    model,
    model_config,
    paths: list[str],
    device: torch.device,
    max_rows: int,
    dtype: torch.dtype = torch.bfloat16,
    expert_range: tuple[int, int] | None = None,
) -> LoraState:
    """Stream GGUF LoRA adapters one module/layer at a time directly into ``dtype`` on ``device``, and initialize ``STATE``."""
    global STATE
    from freetoken.layers.base import iter_ops
    from freetoken.layers.linear import _LinearTPImpl
    from freetoken.models.gguf.reader import gguf_tensor_index, load_gguf_metadata

    op_names = {op.prefix: op for op in iter_ops(model) if isinstance(op, _LinearTPImpl)}
    plan = _plan(model_config, op_names)
    stage = getattr(model_config, "stage", None)
    adapters_dense_infos: list[tuple[dict[str, dict[str, object]], object]] = []
    adapters_exp_infos: list[dict[tuple[int, str], dict[str, object]]] = []
    rank = 0
    exp_rank = 0

    # Pass 1: metadata-only validation and shape discovery (zero tensor data read)
    for p in paths:
        meta = load_gguf_metadata(p)
        if meta.get("general.type") not in ("adapter", None) or meta.get("adapter.type", "lora") != "lora":
            raise ValueError(f"{p} is not a LoRA adapter GGUF")
        check_lora_map_version(p, meta)
        index = gguf_tensor_index(p)
        pairs: dict[str, dict[str, object]] = {}
        exp_pairs: dict[tuple[int, str], dict[str, object]] = {}
        for name, info in index.items():
            m = re.match(r"(.+)\.weight\.lora_(a|b|map)$", name)
            if m is None:
                continue
            base, kind = m.group(1), m.group(2)
            if stage is not None and (bm := re.match(r"blk\.(\d+)\.", base)) is not None:
                layer = int(bm.group(1))
                if layer < stage.total_layers and not stage.first_layer <= layer < stage.end_layer:
                    continue  # another pipeline stage's layer
            em = _EXP_RE.match(base)
            if em is not None:
                layer = int(em.group(1)) - (0 if stage is None else stage.first_layer)  # MoELayer.layer_id counts from 0 per stage
                exp_pairs.setdefault((layer, em.group(2)), {})[kind] = info
                continue
            if kind == "map":
                continue
            if base not in plan or plan[base][0] is None:
                raise NotImplementedError(f"{p}: no module for adapter tensor {base}")
            pairs.setdefault(base, {})[kind] = info
        for base, d in pairs.items():
            if set(d) != {"a", "b"}:
                raise ValueError(f"{p}: {base} has lora_{sorted(d)} only")
            rank = max(rank, tuple(reversed(d["a"].ne))[0])
        for key, d in exp_pairs.items():
            if not {"a", "b"} <= set(d):
                raise ValueError(f"{p}: {key} has lora_{sorted(d)} only")
            exp_rank = max(exp_rank, tuple(reversed(d["a"].ne))[1])
        alpha = meta.get("adapter.lora.alpha")
        adapters_dense_infos.append((pairs, alpha))
        adapters_exp_infos.append(exp_pairs)

    n = len(adapters_dense_infos)
    base_scales = []
    ref_ranks = []
    for (pairs, alpha), exp_pairs in zip(adapters_dense_infos, adapters_exp_infos):
        if pairs:
            r = tuple(reversed(next(iter(pairs.values()))["a"].ne))[0]
        elif exp_pairs:
            r = tuple(reversed(next(iter(exp_pairs.values()))["a"].ne))[1]
        else:
            r = max(1, rank, exp_rank)
        ref_ranks.append(r)
        base_scales.append(float(alpha) / r if alpha is not None else 1.0)

    # Pass 2: stream dense adapter tensors one module at a time directly into target dtype on device
    by_op: dict[int, list] = {}
    bases = sorted({b for pairs, _ in adapters_dense_infos for b in pairs})
    nbytes = 0
    for base in bases:
        op, lo, hi, tf = plan[base]
        in_f = op.in_features
        A = torch.zeros(n, rank, in_f, dtype=dtype, device=device)
        B = torch.zeros(hi - lo, n, rank, dtype=dtype, device=device)
        for k, (pairs, _) in enumerate(adapters_dense_infos):
            if base not in pairs:
                continue
            a = _view_float_tensor(pairs[base]["a"])
            b = _view_float_tensor(pairs[base]["b"])
            r = a.shape[0]
            assert a.shape == (r, in_f), (base, a.shape, in_f)
            assert b.shape == (hi - lo, r), (base, b.shape, hi - lo)
            adj = float(ref_ranks[k]) / float(r)
            A[k, :r].copy_(a.to(device=device, dtype=dtype))
            b_t = tf(b) if tf is not None else b
            if adj != 1.0:
                B[:, k, :r].copy_((b_t.float() * adj).to(device=device, dtype=dtype))
            else:
                B[:, k, :r].copy_(b_t.to(device=device, dtype=dtype))
            del a, b, b_t
        seg = _Seg(
            lo, hi,
            A.reshape(n * rank, in_f).contiguous(),
            B.reshape(hi - lo, n * rank).contiguous(),
        )
        del A, B
        nbytes += seg.A.nbytes + seg.B.nbytes
        by_op.setdefault(id(op), [op, []])[1].append(seg)
    for op, segs in by_op.values():
        op._lora = segs

    # Pass 3: stream routed-expert adapters one layer at a time directly into target dtype on device
    exp_layers, exp_bytes = _attach_expert_adapters(model, adapters_exp_infos, ref_ranks, device, dtype, expert_range)
    nbytes += exp_bytes

    for p in paths:
        _drop_gguf_mmap_cache(p)

    # every GPU that shares the experts must plan alike, even one whose own experts have no adapter
    has_expert_lora = exp_layers > 0 or (expert_range is not None and any(adapters_exp_infos))
    STATE = LoraState(n, max(rank, exp_rank), base_scales, max_rows, device, has_expert_lora=has_expert_lora)
    logger.info_rank0(
        f"LoRA: {n} adapter(s), rank {rank or exp_rank}, scales {['%.3g' % s for s in base_scales]}, "
        f"{len(bases)} dense tensors on {len(by_op)} linears + {exp_layers} MoE expert layers, "
        f"{nbytes / 2**20:.1f} MiB"
    )
    return STATE


def parse_request_lora(value, n: int, apply_all: bool):
    """Parse a request's ``lora`` field into ``[[id, scale], ...]``."""
    if value is None:
        return [[i, 1.0] for i in range(n)] if apply_all else []
    if not isinstance(value, list):
        raise ValueError('lora must be a list of {"id": int, "scale": float}')
    out = []
    for item in value:
        if not isinstance(item, dict) or "id" not in item:
            raise ValueError('lora entries must be {"id": int, "scale": float}')
        i = int(item["id"])
        if not 0 <= i < n:
            raise ValueError(f"lora id {i} is out of range: the server has {n} adapter(s)")
        sc = float(item.get("scale", 1.0))
        if sc != 0.0:
            out.append([i, sc])
    return out
