"""Runtime Humming quantization & kernel helpers for Inkling 2 Mini on SM12x."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from vllm.model_executor.layers.linear import LinearMethodBase


_SHARED_LOCKS: dict[torch.device, torch.Tensor] = {}


def _get_locks(device: torch.device) -> torch.Tensor:
    locks = _SHARED_LOCKS.get(device)
    if locks is None:
        locks = torch.zeros(2048, dtype=torch.int32, device=device)
        _SHARED_LOCKS[device] = locks
    return locks


class HummingDenseOp:
    """Online-quantized BF16->(MXFP8|NVFP4) dense W{4,8}A16 Humming linear op."""

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        mode: str,
        bias: torch.Tensor | None = None,
        *,
        use_stream_k: bool = False,
        pad_n_to: int = 256,
        pad_k_to: int = 128,
        slice_n: bool = True,
        tune_gb10: bool = True,
    ) -> None:
        from vllm.utils.humming import (
            GemmType,
            HummingInputSchema,
            HummingWeightSchema,
            WeightScale2Type,
            WeightScaleType,
            dtypes,
            get_heuristics_config,
            prepare_and_transform_humming_tensors,
            quantize_weight,
        )

        if mode not in ("mxfp8", "nvfp4"):
            raise ValueError(f"Unsupported Humming quantization mode: {mode!r}")
        if weight_bf16.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {weight_bf16.shape}")

        orig_n, orig_k = weight_bf16.shape
        self.orig_n = orig_n
        self.orig_k = orig_k
        self.mode = mode
        device = weight_bf16.device

        pad_n = ((orig_n + pad_n_to - 1) // pad_n_to) * pad_n_to
        pad_k = ((orig_k + pad_k_to - 1) // pad_k_to) * pad_k_to
        w = weight_bf16.detach()
        if pad_n != orig_n or pad_k != orig_k:
            w_pad = torch.zeros((pad_n, pad_k), dtype=w.dtype, device=device)
            w_pad[:orig_n, :orig_k].copy_(w)
            w = w_pad
        else:
            w = w.contiguous()

        if mode == "mxfp8":
            qw, ws, _, _ = quantize_weight(
                w,
                dtype=dtypes.float8e4m3,
                scale_dtype=dtypes.float8e8m0,
                group_size=32,
                pack=True,
            )
            schema = HummingWeightSchema(
                b_dtype=dtypes.float8e4m3,
                bs_dtype=dtypes.float8e8m0,
                weight_scale_group_size=32,
            )
            raw_tensors: dict[str, torch.Tensor] = {
                "weight": qw,
                "weight_scale": ws,
            }
        else:
            qw, ws, _, ws2 = quantize_weight(
                w,
                dtype=dtypes.float4e2m1,
                scale_dtype=dtypes.float8e4m3,
                group_size=16,
                weight_scale_2_type="channel",
                pack=True,
            )
            schema = HummingWeightSchema(
                b_dtype=dtypes.float4e2m1,
                bs_dtype=dtypes.float8e4m3,
                weight_scale_group_size=16,
                weight_scale_type=WeightScaleType.GROUP,
                weight_scale_2_type=WeightScale2Type.CHANNEL,
            )
            assert ws2 is not None
            raw_tensors = {
                "weight": qw,
                "weight_scale": ws,
                "weight_scale_2": ws2.to(torch.bfloat16),
            }

        if bias is not None:
            b = bias.detach().to(torch.bfloat16)
            if pad_n != orig_n:
                b_pad = torch.zeros((pad_n,), dtype=torch.bfloat16, device=device)
                b_pad[:orig_n].copy_(b)
                b = b_pad
            raw_tensors["bias"] = b

        cfg, tensors = prepare_and_transform_humming_tensors(
            tensors=raw_tensors,
            shape_n=pad_n,
            shape_k=pad_k,
            pad_n_to_multiple=pad_n_to,
            pad_k_to_multiple=pad_k_to,
            input_schema=HummingInputSchema(),
            weight_schema=schema,
            torch_dtype=torch.bfloat16,
            device=device,
        )
        tuning = get_heuristics_config(
            layer_config=cfg,
            use_f16_accum=False,
            use_batch_invariant=False,
            gemm_type=GemmType.DENSE,
        )
        if not use_stream_k:
            for _, _, kc in tuning:
                kc["use_stream_k"] = False
        if tune_gb10:
            _tune_dense_gb10(tuning, mode=mode, pad_n=pad_n, pad_k=pad_k)
        self.config = cfg
        self.tensors = tensors
        self.tuning_str = json.dumps(tuning)
        self.compute_config = json.dumps(
            {
                "use_batch_invariant": False,
                "use_f16_accum": False,
                "gemm_type": GemmType.DENSE.value,
            }
        )
        self.locks = _get_locks(device)
        self.pad_n = pad_n
        self.pad_k = pad_k
        self.slice_n = slice_n

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.utils.humming import humming_forward

        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        if self.pad_k != self.orig_k:
            x_pad = torch.zeros(
                (x2.shape[0], self.pad_k), dtype=torch.bfloat16, device=x2.device
            )
            x_pad[:, : self.orig_k].copy_(x2)
            x2 = x_pad
        out = humming_forward(
            self.config,
            inputs=x2,
            weight=self.tensors["weight"],
            weight_scale=self.tensors.get("weight_scale"),
            weight_scale_2=self.tensors.get("weight_scale_2"),
            bias=self.tensors.get("bias"),
            locks=self.locks,
            compute_config=self.compute_config,
            tuning_config=self.tuning_str,
        )
        if self.slice_n and self.pad_n != self.orig_n:
            out = out[:, : self.orig_n].contiguous()
            return out.reshape(*lead, self.orig_n)
        return out.reshape(*lead, self.pad_n)


class HummingOnlineLinearMethod(LinearMethodBase):
    """Drop-in vLLM LinearMethodBase backed by HummingDenseOp."""

    def __init__(self, op: HummingDenseOp) -> None:
        self.op = op

    def create_weights(self, *args: Any, **kwargs: Any) -> None:
        pass

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.op(x)


class HummingDraftLMHead(nn.Module):
    """Quantized draft-only LM head wrapper compatible with LogitsProcessor."""

    def __init__(self, target_lm_head: nn.Module, vocab_size: int, mode: str) -> None:
        super().__init__()
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=0,
            org_vocab_end_index=vocab_size,
            num_org_vocab_padding=0,
        )
        self.tp_size = getattr(target_lm_head, "tp_size", 1)
        self.org_vocab_size = vocab_size
        self.padding_size = 0
        self.bias = None
        w = target_lm_head.weight.data[:vocab_size]
        # Keep padded columns contiguous so radix_topk does not copy;
        # LogitsProcessor._mask_outside_vocab masks [vocab_size:pad_n] in-place.
        self.op = HummingDenseOp(w, mode=mode, use_stream_k=False, slice_n=False)
        self.quant_method = HummingOnlineLinearMethod(self.op)


def quantize_mxfp8_experts_to_nvfp4(
    w_fp8: torch.Tensor,
    ws_e8m0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize MXFP8 expert weights [E, N, K] + E8M0 [E, N, K//32] and
    re-quantize to ModelOpt NVFP4 format (packed uint8 [E, N, K//2],
    float8_e4m3fn scales [E, N, K//16], float32 per-expert global_scale [E]).
    """
    from vllm.utils.humming import dtypes, quantize_weight

    e_cnt, n, k = w_fp8.shape
    device = w_fp8.device
    out_w = torch.empty((e_cnt, n, k // 2), dtype=torch.uint8, device=device)
    out_ws = torch.empty((e_cnt, n, k // 16), dtype=torch.float8_e4m3fn, device=device)
    out_gs = torch.empty((e_cnt,), dtype=torch.float32, device=device)

    for e in range(e_cnt):
        exp_i32 = ws_e8m0[e].to(torch.int32)
        scale_f32 = (exp_i32 << 23).view(torch.float32)
        w_f32 = w_fp8[e].to(torch.float32).view(n, k // 32, 32) * scale_f32.unsqueeze(-1)
        w_bf16 = w_f32.view(n, k).to(torch.bfloat16)

        qw, ws, _, ws2 = quantize_weight(
            w_bf16,
            dtype=dtypes.float4e2m1,
            scale_dtype=dtypes.float8e4m3,
            group_size=16,
            weight_scale_2_type="tensor",
            pack=True,
        )
        out_w[e].copy_(qw.view(torch.uint8))
        out_ws[e].copy_(ws.view(torch.float8_e4m3fn))
        assert ws2 is not None
        out_gs[e] = ws2.reshape(()).to(torch.float32)
    return out_w, out_ws, out_gs


def _apply_kc_override(
    kc: dict[str, Any],
    *,
    block_shape: tuple[int, int, int],
    warp_shape: tuple[int, int, int],
    num_stages: int,
    num_ctas_per_sm: int,
    use_tma: bool,
    use_warp_spec: bool = False,
    evict_weights_first: bool = True,
) -> None:
    kc["block_shape"] = list(block_shape)
    kc["warp_shape"] = list(warp_shape)
    kc["num_stages"] = num_stages
    kc["num_ctas_per_sm"] = num_ctas_per_sm
    kc["use_tma"] = use_tma
    kc["use_warp_spec"] = use_warp_spec
    kc["evict_weights_first"] = evict_weights_first
    kc["use_stream_k"] = False


def _tune_dense_gb10(
    tuning: list[list[Any]], *, mode: str, pad_n: int, pad_k: int
) -> None:
    """Apply GB10 (SM121, 48 SMs) cold-DRAM CUDA-graph dense Humming tile overrides."""
    if mode == "nvfp4":
        # Mid-sized NVFP4 dense projections (e.g., target qkvr/wo_ud): M<=8 occupancy fix.
        if 2048 <= pad_n <= 32768 and pad_n % 128 == 0:
            for _, hi, kc in tuning:
                if hi <= 8:
                    kc["block_shape"] = [8, 128, 64]
                    kc["warp_shape"] = [8, 32, 64]
                    kc["num_stages"] = 4
                    kc["num_ctas_per_sm"] = 2
                    kc["use_stream_k"] = False
            return
        # Large-N NVFP4 dense projection (DFlash2 draft lm_head, N=200192, K=2304):
        # Disabling TMA/warp-spec and raising CTA residency gains +1%..+18.1% (diff=0.0000).
        if pad_n >= 131072 and pad_n % 256 == 0 and pad_k % 128 == 0:
            for _, hi, kc in tuning:
                if hi <= 8:
                    _apply_kc_override(
                        kc,
                        block_shape=(8, 256, 64),
                        warp_shape=(8, 32, 64),
                        num_stages=3,
                        num_ctas_per_sm=1,
                        use_tma=False,
                        evict_weights_first=False,
                    )
                elif hi <= 16:
                    _apply_kc_override(
                        kc,
                        block_shape=(16, 256, 128),
                        warp_shape=(16, 32, 128),
                        num_stages=4,
                        num_ctas_per_sm=2,
                        use_tma=False,
                        evict_weights_first=False,
                    )
                elif hi <= 32:
                    _apply_kc_override(
                        kc,
                        block_shape=(32, 128, 64),
                        warp_shape=(32, 32, 64),
                        num_stages=5,
                        num_ctas_per_sm=1,
                        use_tma=False,
                        evict_weights_first=False,
                    )
                elif hi <= 64:
                    _apply_kc_override(
                        kc,
                        block_shape=(64, 128, 128),
                        warp_shape=(64, 32, 128),
                        num_stages=3,
                        num_ctas_per_sm=2,
                        use_tma=False,
                        evict_weights_first=False,
                    )
        return

    if mode == "mxfp8" and pad_k % 128 == 0:
        # Cold-DRAM GB10 MXFP8 W8A16 dense schedules (DFlash2 5-layer backbone):
        # TMA + evict_weights_first + deeper pipelines hit 250-265 GB/s (+4%..+14%).
        mxfp8_table: dict[int, tuple[tuple[int, tuple[int, int, int], tuple[int, int, int], int, int], ...]] = {
            13824: (
                (8, (8, 256, 32), (8, 32, 32), 4, 3),
                (16, (16, 128, 64), (16, 32, 32), 5, 2),
                (32, (32, 128, 64), (32, 32, 32), 5, 2),
                (64, (64, 64, 128), (32, 32, 128), 3, 3),
            ),
            10240: (
                (8, (8, 256, 64), (8, 64, 64), 4, 3),
                (16, (16, 256, 64), (16, 64, 64), 3, 2),
                (32, (32, 256, 64), (16, 64, 64), 3, 3),
                (64, (64, 256, 128), (64, 32, 128), 2, 1),
            ),
            6144: (
                (8, (8, 128, 128), (8, 64, 64), 5, 2),
                (16, (16, 128, 64), (16, 32, 32), 5, 1),
                (32, (32, 128, 64), (32, 32, 32), 5, 1),
                (64, (64, 128, 64), (32, 32, 64), 5, 2),
            ),
            2304: (
                (8, (8, 64, 128), (8, 32, 64), 5, 2),
                (16, (16, 64, 128), (16, 32, 64), 5, 1),
                (32, (32, 64, 128), (32, 32, 64), 5, 1),
                (64, (64, 64, 64), (32, 32, 32), 5, 1),
            ),
        }
        entries = mxfp8_table.get(pad_n)
        if entries is None:
            return
        for _, hi, kc in tuning:
            for max_hi, bs, ws, stages, ctas in entries:
                if hi <= max_hi:
                    if pad_n % bs[1] == 0 and pad_k % bs[2] == 0:
                        _apply_kc_override(
                            kc,
                            block_shape=bs,
                            warp_shape=ws,
                            num_stages=stages,
                            num_ctas_per_sm=ctas,
                            use_tma=True,
                            evict_weights_first=True,
                        )
                    break


def _build_moe_tuning_table(
    template: dict[str, Any],
    prefix_buckets: list[Any],
    specs: list[tuple[int, int, tuple[int, int, int], tuple[int, int, int], int, int, bool, bool, bool]],
) -> list[list[Any]]:
    out: list[list[Any]] = [list(b) for b in prefix_buckets]
    for lo, hi, bs, ws, stages, ctas, use_tma, wspec, evict in specs:
        kc = dict(template)
        _apply_kc_override(
            kc,
            block_shape=bs,
            warp_shape=ws,
            num_stages=stages,
            num_ctas_per_sm=ctas,
            use_tma=use_tma,
            use_warp_spec=wspec,
            evict_weights_first=evict,
        )
        kc["use_tma_a"] = False
        kc["use_tma_as"] = False
        kc["use_tma_as2"] = False
        kc["use_tma_c"] = False
        kc["use_pdl"] = True
        out.append([lo, hi, kc])
    return out


def tune_humming_experts_gb10(humming_experts: Any, nvfp4: bool, is_w4a4: bool) -> None:
    """Apply GB10-measured cold-DRAM CUDA-graph Humming tuning overrides for MoE w13/w2."""
    tune_w4a4 = os.environ.get("INKLING2_OPT_W4A4_TUNE", "").strip() == "1"
    tune_mxfp8_moe = os.environ.get("INKLING2_OPT_MXFP8_MOE_TUNE", "").strip() == "1"
    tune_w4a16 = os.environ.get("INKLING2_OPT_W4A16_TUNE", "").strip() == "1"
    changed = False
    if is_w4a4 and tune_w4a4:
        # Keyed by actual routed rows (tokens * topk). w13 & w2 share block_m on decode
        # and prefill buckets so moe_align_block_size stays cached between w13 and w2.
        w4a4_specs: dict[str, list[tuple[int, int, tuple[int, int, int], tuple[int, int, int], int, int, bool, bool, bool]]] = {
            "w13": [
                (4, 160, (32, 256, 128), (32, 64, 128), 3, 1, True, False, True),
                (160, 384, (32, 256, 256), (32, 64, 128), 2, 2, True, False, True),
                (384, 768, (32, 256, 256), (32, 64, 256), 2, 1, False, False, False),
                (768, 2048, (16, 128, 256), (16, 32, 128), 2, 1, True, True, False),
                (2048, 8192, (48, 128, 256), (48, 32, 128), 3, 1, True, False, False),
                (8192, 1 << 30, (64, 256, 128), (32, 64, 128), 4, 1, True, True, False),
            ],
            "w2": [
                (4, 160, (32, 256, 128), (32, 64, 128), 3, 3, True, False, True),
                (160, 384, (32, 256, 128), (16, 64, 128), 2, 2, True, False, True),
                (384, 768, (32, 128, 128), (16, 64, 128), 3, 1, True, False, True),
                (768, 2048, (32, 256, 128), (16, 64, 128), 4, 1, True, True, True),
                (2048, 8192, (48, 128, 128), (48, 32, 128), 2, 3, True, False, False),
                (8192, 1 << 30, (64, 256, 128), (64, 64, 128), 2, 2, True, False, False),
            ],
        }
        for name in ("w13", "w2"):
            orig = humming_experts.tunings[name]
            if not orig:
                continue
            prefix = [b for b in orig if b[1] <= 4]
            if prefix and prefix[-1][1] < 4:
                prefix[-1] = [prefix[-1][0], 4, dict(prefix[-1][2])]
            template = orig[-1][2]
            humming_experts.tunings[name] = _build_moe_tuning_table(
                template, prefix, w4a4_specs[name]
            )
            changed = True
    if (not nvfp4) and (not is_w4a4) and tune_mxfp8_moe:
        # GB10-tuned MXFP8 W8A16 MoE (layers 20-23 coda, zero extra quantization):
        # +9.5% @ T=8, +4.5% @ T=32, +16.9% @ T=64, +11.8% @ T=512, +7.8% @ T=2048.
        mxfp8_specs: dict[str, list[tuple[int, int, tuple[int, int, int], tuple[int, int, int], int, int, bool, bool, bool]]] = {
            "w13": [
                (2, 160, (16, 256, 64), (16, 32, 64), 3, 1, False, False, True),
                (160, 384, (8, 256, 64), (8, 32, 64), 5, 1, True, False, True),
                (384, 1536, (16, 128, 64), (16, 32, 64), 5, 2, False, False, True),
                (1536, 8192, (16, 256, 64), (16, 32, 64), 5, 1, False, False, True),
                (8192, 1 << 30, (48, 256, 128), (48, 32, 128), 2, 1, True, False, False),
            ],
            "w2": [
                (2, 160, (16, 256, 128), (16, 64, 64), 2, 1, True, False, True),
                (160, 384, (8, 256, 32), (8, 64, 32), 4, 1, False, False, False),
                (384, 1536, (16, 256, 128), (16, 64, 128), 2, 1, True, True, True),
                (1536, 8192, (48, 256, 64), (48, 32, 64), 4, 1, False, False, False),
                (8192, 1 << 30, (64, 256, 128), (64, 32, 128), 2, 1, True, False, False),
            ],
        }
        for name in ("w13", "w2"):
            orig = humming_experts.tunings[name]
            if not orig:
                continue
            prefix = [b for b in orig if b[1] <= 2]
            template = orig[-1][2]
            humming_experts.tunings[name] = _build_moe_tuning_table(
                template, prefix, mxfp8_specs[name]
            )
            changed = True
    if nvfp4 and (not is_w4a4) and tune_w4a16:
        for name in ("w13", "w2"):
            for lo, hi, kc in humming_experts.tunings[name]:
                if lo >= 1 and hi <= 512:
                    kc["block_shape"] = [8, 256, 64]
                    kc["warp_shape"] = [8, 64, 64]
                    kc["num_stages"] = 4
                    kc["use_stream_k"] = False
                    changed = True
    if changed:
        for name in ("w13", "w2"):
            humming_experts.tuning_strs[name] = json.dumps(humming_experts.tunings[name])


def quantize_dflash_model_inplace(
    dflash_model: nn.Module, target_lm_head: nn.Module | None
) -> None:
    """Apply env-selected online Humming quantization to DFlash2 draft model."""
    lmhead_mode = os.environ.get("INKLING2_OPT_DFLASH_LMHEAD", "").strip().lower()
    backbone_mode = os.environ.get("INKLING2_OPT_DFLASH_BACKBONE", "").strip().lower()
    quant_conv = os.environ.get("INKLING2_OPT_DFLASH_CONV", "").strip() == "1"
    if not lmhead_mode and not backbone_mode:
        return

    t0 = time.perf_counter()
    if lmhead_mode and target_lm_head is not None:
        vocab_size = min(
            int(getattr(dflash_model.candidate_logits_processor, "vocab_size", 200058)),
            target_lm_head.weight.shape[0],
        )
        dflash_model.lm_head = HummingDraftLMHead(
            target_lm_head, vocab_size=vocab_size, mode=lmhead_mode
        )
        if hasattr(dflash_model, "candidate_logits_processor"):
            dflash_model.candidate_logits_processor.head_dtype = None
        print(
            f"[inkling2-perf-opt] Quantized DFlash2 draft lm_head ({vocab_size}x"
            f"{target_lm_head.weight.shape[1]}) -> Humming {lmhead_mode}",
            flush=True,
        )

    if backbone_mode:
        draft_inner = dflash_model.model
        count = 0
        targets: list[nn.Module] = []
        for layer in draft_inner.layers:
            targets.extend(
                [
                    layer.self_attn.qkv_proj,
                    layer.self_attn.o_proj,
                    layer.mlp.gate_up_proj,
                    layer.mlp.down_proj,
                ]
            )
            if quant_conv:
                for conv_attr in ("attention_conv", "mlp_conv"):
                    conv = getattr(layer, conv_attr, None)
                    kp = getattr(conv, "kernel_projection", None) if conv is not None else None
                    if kp is not None and hasattr(kp, "weight") and kp.weight.shape[0] >= 128:
                        targets.append(kp)
        if hasattr(draft_inner, "fc") and draft_inner.fc is not None:
            targets.append(draft_inner.fc)

        for mod in targets:
            if not hasattr(mod, "weight") or mod.weight.numel() == 0:
                continue
            bias = getattr(mod, "bias", None)
            op = HummingDenseOp(
                mod.weight.data, mode=backbone_mode, bias=bias, use_stream_k=False
            )
            mod.quant_method = HummingOnlineLinearMethod(op)
            mod.weight.data = mod.weight.data.new_empty((0,))
            if bias is not None:
                mod.bias = None
            count += 1

        fused_kv = getattr(draft_inner, "_fused_kv_weight", None)
        if fused_kv is not None and fused_kv.numel() > 0:
            fused_bias = getattr(draft_inner, "_fused_kv_bias", None)
            draft_inner._humming_fused_kv_op = HummingDenseOp(
                fused_kv, mode=backbone_mode, bias=fused_bias, use_stream_k=False
            )
            draft_inner._fused_kv_weight = fused_kv.new_empty((0,))
            count += 1

        torch.cuda.empty_cache()
        print(
            f"[inkling2-perf-opt] Quantized {count} DFlash2 backbone linears -> "
            f"Humming {backbone_mode} in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
