"""UnifiedFlowDiT plugin for diffusion-pipe (FLUX.2 32ch VAE + Lucia 2B/Qwen3.5 + AnimaCondBridge + Snappable Mask Experts).

Supports:
  - Pure Data Parallel (`pipeline_stages = 1`, zero-bubble DDP across 1-8x A40/H100/RTX6000)
    AND Pipeline Parallel (`pipeline_stages > 1`).
  - Raw unnormalized 32ch FLUX.2 VAE latent caching in `ParquetCache`, with checkpoint-specific
    32-channel OR 128-patch-channel normalization applied in `prepare_inputs()`.
  - Lucia 2B v1.2 / Qwen3.5 text encoding in strict `bfloat16` without nested autocast
    (bit-exact match between ParquetCache training embeds and `[samples]` preview embeds).
  - Exact algebraic `x0_weight` folding (`1 + x0_weight * t^2` or `1 + x0_weight * (1 - t) * t^2`)
    into `(target, mask)` + 2D spatial finite-difference `grad_weight` loss on 4D `(B, 32, H_lat, W_lat)`.
  - `muon_adam_readout` parameter-group routing (Muon on interior 2D matrices & `lora_A`;
    Adam on write-backs/readouts `out_proj`/`lora_B`/`patch_out`, norms, embeddings, `chord_alpha`).
  - Snappable `mask_experts` (`AddressServedMaskExpertBlock`) + `[samples]` Midpoint/Euler previews.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import BasePipeline, make_contiguous
from utils import common as utils_common
from utils.common import is_main_process
from utils.offloading import ModelOffloader


def _resolve_autocast_dtype(explicit: Optional[torch.dtype] = None) -> torch.dtype:
    if explicit is not None:
        return explicit
    return utils_common.AUTOCAST_DTYPE or torch.bfloat16


def _layer_autocast(device: torch.device, dtype: Optional[torch.dtype]):
    eff = _resolve_autocast_dtype(dtype)
    if device.type != 'cuda':
        return contextlib.nullcontext()
    if eff == torch.float32:
        return torch.autocast('cuda', enabled=False)
    return torch.autocast('cuda', dtype=eff)


KEEP_IN_HIGH_PRECISION = (
    'patch_in',
    'time_embed',
    'final_norm',
    'final_ada',
    'patch_out',
)

NO_DECAY_KEYWORDS = (
    'emb',
    'codebook',
    'norm',
    'bias',
    'gain',
    'scale',
    'gate',
    'alpha',
    'phase',
    'carrier',
    'chord',
)


def _patchify_4d(x: torch.Tensor, patch_size: int = 2) -> Tuple[torch.Tensor, int, int]:
    """`(B, C, H, W)` -> `(B, gh*gw, C*p*p)` + `(gh, gw)` supporting arbitrary rectangular AR."""
    B, C, H, W = x.shape
    p = int(patch_size)
    if H % p != 0 or W % p != 0:
        raise ValueError(f'Latent shape {(H, W)} must be divisible by patch_size={p}')
    gh, gw = H // p, W // p
    toks = x.view(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p)
    return toks, gh, gw


def _unpatchify_4d(toks: torch.Tensor, gh: int, gw: int, channels: int = 32, patch_size: int = 2) -> torch.Tensor:
    """`(B, gh*gw, C*p*p)` -> `(B, C, gh*p, gw*p)` supporting arbitrary rectangular AR."""
    B = toks.shape[0]
    p = int(patch_size)
    c = int(channels)
    return toks.view(B, gh, gw, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, c, gh * p, gw * p)


def _expand_stats_128(vec: Optional[torch.Tensor], channels: int = 32, patch_size: int = 2) -> Optional[torch.Tensor]:
    if vec is None:
        return None
    v = vec.detach().float().reshape(-1)
    p2 = patch_size * patch_size
    if v.numel() == channels * p2:
        return v
    if v.numel() == channels:
        return v.view(channels, 1).expand(channels, p2).reshape(channels * p2)
    raise ValueError(f'Expected latent stat length {channels} or {channels * p2}, got {v.numel()}')


def _resolve_pretrained_files(pretrained_path: str) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve `(config.json, model.safetensors)` from a local folder or HF Hub repo id."""
    p = Path(pretrained_path)
    if p.is_dir():
        cfg = p / 'config.json'
        wt = p / 'model.safetensors'
        return (cfg if cfg.exists() else None), (wt if wt.exists() else None)
    if p.is_file():
        cfg = p.parent / 'config.json'
        return (cfg if cfg.exists() else None), p
    from huggingface_hub import hf_hub_download
    cfg_p = Path(hf_hub_download(pretrained_path, 'config.json'))
    wt_p = Path(hf_hub_download(pretrained_path, 'model.safetensors'))
    return cfg_p, wt_p


class UnifiedFlowDiTPipeline(BasePipeline):
    name = 'unified_flow_dit'
    checkpointable_layers = ['CondBridgeLayer', 'TransformerLayer']
    adapter_target_modules = ['FlowDiTBlock']
    spatial_compression = 8
    channels = 32
    pixels_round_to_multiple = 16
    is_video_vae = False

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model_config = config['model']
        self.patch_size = int(self.model_config.get('patch_size', 2))
        self.channels = int(self.model_config.get('latent_channels', 32))
        self.pixels_round_to_multiple = self.spatial_compression * self.patch_size
        self.max_sequence_length = int(self.model_config.get('max_sequence_length', 128))
        self.text_encoder_kind = str(self.model_config.get('text_encoder_kind', 'qwen_lora')).lower()
        self.x0_weight = float(self.model_config.get('x0_weight', 0.25))
        self.x0_time_weighted = bool(self.model_config.get('x0_time_weighted', False))
        self.grad_weight = float(self.model_config.get('grad_weight', 0.15))
        self.flow_shift = float(self.model_config.get('shift', 2.5))
        self.normalize_spatial_mask = bool(self.model_config.get('normalize_spatial_mask', False))
        self.sample_method = str(self.model_config.get('sample_method', 'midpoint')).lower()
        self.sample_power = float(self.model_config.get('sample_power', 1.0))

        # Strict 1-GPU GA vs N-GPU DDP trajectory parity RNG (per-sample keyed, CPU Generator)
        self.deterministic_parity_rng = bool(config.get('deterministic_parity_rng', False))
        self.parity_seed = int(config.get('seed', 0) or 0)

        # Mask-expert storage precision (defaults to fp32 to prevent bf16 sub-ULP freeze on zero-born out_proj)
        me_dt_raw = self.model_config.get('mask_expert_dtype', 'float32')
        if isinstance(me_dt_raw, torch.dtype):
            self.mask_expert_dtype = me_dt_raw
        else:
            self.mask_expert_dtype = utils_common.DTYPE_MAP[str(me_dt_raw)]

        # Optional per-domain MaskGovernedFlowLoss configuration (per_sample_domain_norm=True for DDP invariance)
        self.mask_loss_domain_weights = {
            str(k): float(v) for k, v in (self.model_config.get('mask_loss_domain_weights') or {}).items()
        }
        self.mask_loss_domain_grad_weights = {
            str(k): float(v) for k, v in (self.model_config.get('mask_loss_domain_grad_weights') or {}).items()
        }
        self.mask_loss_min_domain_tokens = float(self.model_config.get('mask_loss_min_domain_tokens', 4.0))
        self.mask_loss_per_sample_norm = bool(self.model_config.get('mask_loss_per_sample_norm', True))

        # Lever 3: IDF token-weighted gradient balancer (global mean-1 per-sample loss weights)
        self.use_sample_weights = bool(self.model_config.get('use_sample_weights', True))

        # Lever 4: Flow-form masked abstention (KL(bare, armed) outside each mask)
        self.abstention_weight = float(self.model_config.get('abstention_weight', 0.0))
        self.abstention_mode = str(self.model_config.get('abstention_mode', 'union')).strip().lower()
        if self.abstention_mode not in ('union', 'per_member'):
            raise ValueError(f"Unknown abstention_mode={self.abstention_mode!r}; expected 'union' or 'per_member'")
        self.abstention_min_outside_tokens = float(self.model_config.get('abstention_min_outside_tokens', 1.0))

        self.use_mask_governed_loss = bool(
            self.model_config.get(
                'use_mask_governed_loss',
                bool(self.mask_loss_domain_weights) or self.abstention_weight > 0.0,
            )
        )
        self._last_micro_inputs = None
        self._in_abstention_ref_pass = False
        self._pipeline_layers = None
        self.last_loss_metrics: Dict[str, Any] = {}

        # Disambiguate cache namespace by text-encoder slug so Lucia-2B / 0.8B / T5 caches never collide
        te_slug = self.model_config.get('cache_name_suffix')
        if te_slug:
            self.name = f'unified_flow_dit_{te_slug}'
        elif self.model_config.get('text_encoder_lora'):
            lora_base = Path(str(self.model_config['text_encoder_lora'])).name.replace('.', '_')
            self.name = f'unified_flow_dit_{lora_base}'

        self._pretrained_cfg_dict: Dict[str, Any] = {}
        self._pretrained_weights_path: Optional[Path] = None
        if pretrained := self.model_config.get('pretrained_path'):
            cfg_p, wt_p = _resolve_pretrained_files(str(pretrained))
            self._pretrained_weights_path = wt_p
            if cfg_p is not None:
                self._pretrained_cfg_dict = json.loads(cfg_p.read_text(encoding='utf-8'))

        # Latent normalization stats (32ch or 128-patch-ch) stored on CPU float32
        raw_mean = self.model_config.get('latent_mean', self._pretrained_cfg_dict.get('latent_mean'))
        raw_std = self.model_config.get('latent_std', self._pretrained_cfg_dict.get('latent_std'))
        self.latent_mean: Optional[torch.Tensor] = (
            _expand_stats_128(torch.tensor(raw_mean, dtype=torch.float32), self.channels, self.patch_size)
            if raw_mean is not None else None
        )
        self.latent_std: Optional[torch.Tensor] = (
            _expand_stats_128(torch.tensor(raw_std, dtype=torch.float32), self.channels, self.patch_size).clamp_min(1e-5)
            if raw_std is not None else None
        )

        # Load VAE & text encoder on CPU only (never load DiT here so --cache_only stays lean)
        self.vae = None
        if self.model_config.get('load_vae', True):
            self.vae = self._load_vae()

        self.tokenizer = None
        self.text_encoder = None
        if self.model_config.get('load_text_encoder', True) and self.model_config.get('text_encoder_path'):
            self.tokenizer, self.text_encoder = self._load_text_encoder()

        self.transformer = None
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    @property
    def has_mask_experts(self) -> bool:
        return self.transformer is not None and len(self.transformer.mask_experts) > 0

    def _load_vae(self):
        from diffusers import AutoencoderKLFlux2
        vae_path = str(self.model_config.get('vae_path', 'black-forest-labs/FLUX.2-klein-4B'))
        vae_subfolder = self.model_config.get('vae_subfolder', 'vae')
        kwargs = {'torch_dtype': torch.float32}
        if vae_subfolder:
            kwargs['subfolder'] = vae_subfolder
        vae = AutoencoderKLFlux2.from_pretrained(vae_path, **kwargs)
        vae.eval().requires_grad_(False)
        return vae

    def _load_text_encoder(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        te_path = str(self.model_config['text_encoder_path'])
        te_lora = self.model_config.get('text_encoder_lora')

        if self.text_encoder_kind == 't5':
            from transformers import T5EncoderModel
            tok = AutoTokenizer.from_pretrained(te_path)
            enc = T5EncoderModel.from_pretrained(te_path, torch_dtype=torch.bfloat16)
            enc.eval().requires_grad_(False)
            return tok, enc

        # Qwen3.5 / Lucia VLM text encoder: STRICTLY bfloat16 (never fp16: token-0 attention sinks!)
        tok = AutoTokenizer.from_pretrained(te_path)
        tok.padding_side = 'right'
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        try:
            from transformers import AutoModelForImageTextToText
            base = AutoModelForImageTextToText.from_pretrained(te_path, torch_dtype=torch.bfloat16)
        except Exception:
            base = AutoModelForCausalLM.from_pretrained(te_path, torch_dtype=torch.bfloat16)

        if te_lora:
            from peft import PeftModel
            base = PeftModel.from_pretrained(base, str(te_lora)).merge_and_unload()

        # Extract inner language_model (skips 248k-vocab lm_head)
        inner = getattr(base, 'model', base)
        lm = getattr(inner, 'language_model', inner)
        lm.eval().requires_grad_(False)
        return tok, lm

    def get_vae(self):
        return self.vae

    def get_text_encoders(self):
        return [self.text_encoder] if self.text_encoder is not None else []

    def _normalize_latents_4d(self, latents: torch.Tensor) -> torch.Tensor:
        if self.latent_mean is None or self.latent_std is None:
            return latents.float()
        toks, gh, gw = _patchify_4d(latents.float(), self.patch_size)
        m = self.latent_mean.to(device=toks.device, dtype=torch.float32).view(1, 1, -1)
        s = self.latent_std.to(device=toks.device, dtype=torch.float32).view(1, 1, -1)
        toks_n = (toks - m) / s
        return _unpatchify_4d(toks_n, gh, gw, channels=self.channels, patch_size=self.patch_size)

    def _denormalize_latents_4d(self, latents: torch.Tensor) -> torch.Tensor:
        if self.latent_mean is None or self.latent_std is None:
            return latents.float()
        toks, gh, gw = _patchify_4d(latents.float(), self.patch_size)
        m = self.latent_mean.to(device=toks.device, dtype=torch.float32).view(1, 1, -1)
        s = self.latent_std.to(device=toks.device, dtype=torch.float32).view(1, 1, -1)
        toks_d = toks * s + m
        return _unpatchify_4d(toks_d, gh, gw, channels=self.channels, patch_size=self.patch_size)

    def get_call_vae_fn(self, vae):
        save_dtype = self.model_config['dtype']

        def fn(tensor):
            dev = next(vae.parameters()).device
            with torch.autocast('cuda', enabled=False):
                x = tensor.to(device=dev, dtype=torch.float32)
                latents = vae.encode(x).latent_dist.mode()
            # Cache RAW unnormalized 32ch mode latents so caches stay checkpoint-independent
            return {'latents': latents.to(dtype=save_dtype)}

        return fn

    @torch.no_grad()
    def vae_decode(self, latents):
        dev = next(self.vae.parameters()).device
        with torch.autocast('cuda', enabled=False):
            z = self._denormalize_latents_4d(latents).to(device=dev, dtype=torch.float32)
            img = self.vae.decode(z).sample
            img = ((img.float().clamp(-1.0, 1.0) + 1.0) * 0.5).movedim(1, -1)
        return img

    def get_call_text_encoder_fn(self, text_encoder):
        if text_encoder is not self.text_encoder:
            raise ValueError('Unknown text_encoder passed to UnifiedFlowDiTPipeline')

        def fn(captions, is_video):
            # Guard empty strings: Qwen3.5 tokenizes "" to 0 tokens
            cleaned = [c if (isinstance(c, str) and c.strip()) else ' ' for c in captions]
            dev = next(text_encoder.parameters()).device
            toks = self.tokenizer(
                cleaned,
                padding='max_length',
                truncation=True,
                max_length=self.max_sequence_length,
                return_tensors='pt',
            )
            input_ids = toks['input_ids'].to(dev)
            attn_mask = toks['attention_mask'].to(dev)
            empty_rows = attn_mask.sum(dim=1) == 0
            if bool(empty_rows.any()):
                attn_mask[empty_rows, 0] = 1

            # Strict autocast-off bfloat16 encoding -> matches [samples] previews bit-for-bit
            with torch.autocast('cuda', enabled=False):
                if self.text_encoder_kind == 't5':
                    out = text_encoder(input_ids=input_ids, attention_mask=attn_mask)
                    h = out.last_hidden_state.to(torch.bfloat16)
                else:
                    out = text_encoder(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        output_hidden_states=True,
                        use_cache=False,
                        return_dict=True,
                    )
                    h = out.hidden_states[-2].to(torch.bfloat16)
                mask_b = attn_mask.to(torch.bool)
                h = h * mask_b.unsqueeze(-1).to(h.dtype)
            return {'prompt_embeds': h, 'prompt_mask': mask_b}

        return fn

    def load_diffusion_model(self):
        try:
            from geofractal.model.unified_flow_dit import (
                UnifiedFlowDiT,
                UnifiedFlowDiTConfig,
                load_mask_expert_bundle,
            )
        except ImportError as exc:
            raise ImportError(
                'geofractal is required for model type="unified_flow_dit". '
                'Install with: pip install -e ../geofractal'
            ) from exc

        cfg_src = dict(self._pretrained_cfg_dict)
        if inline_cfg := self.model_config.get('dit_config'):
            cfg_src.update(inline_cfg)

        # Build UnifiedFlowDiTConfig from pretrained HF config.json or inline dit_config
        dit_fields = set(UnifiedFlowDiTConfig.__dataclass_fields__.keys())
        dit_kwargs = {}
        for k, v in cfg_src.items():
            if k in dit_fields:
                if k in ('layer_modes', 'find_layers') and isinstance(v, list):
                    v = tuple(v)
                dit_kwargs[k] = v
        if 'fast_sdpa' in self.model_config:
            dit_kwargs['fast_sdpa'] = bool(self.model_config['fast_sdpa'])
        dit_cfg = UnifiedFlowDiTConfig(**dit_kwargs)
        self.dit_config = dit_cfg
        if 'shift' not in self.model_config:
            self.flow_shift = float(dit_cfg.flow_shift)

        model = UnifiedFlowDiT(dit_cfg)

        # Auto-attach AnimaCondBridge if declared in pretrained config.json or model_config
        cb_cfg = self.model_config.get('cond_bridge', cfg_src.get('attached_cond_bridge'))
        if cb_cfg:
            if isinstance(cb_cfg, dict):
                model.attach_cond_bridge(
                    bridge_dim=cb_cfg.get('bridge_dim', dit_cfg.hidden_dim),
                    num_layers=cb_cfg.get('num_layers', 2),
                    num_heads=cb_cfg.get('num_heads', dit_cfg.num_heads),
                    mlp_ratio=cb_cfg.get('mlp_ratio', 2.0),
                    scene_fusion_dim=cb_cfg.get('scene_fusion_dim'),
                )
            else:
                model.attach_cond_bridge()

        # Load pretrained weights (strips leading 'model.' prefix from HF UnifiedFlowDiTForConditionalFlow)
        weights_path = self.model_config.get('transformer_path') or self._pretrained_weights_path
        if weights_path is not None:
            raw_sd = safetensors.torch.load_file(str(weights_path), device='cpu')
            cleaned = {(k[6:] if k.startswith('model.') else k): v for k, v in raw_sd.items()}
            # Auto-attach scene_conditioners & scene_encoder if checkpoint carries them
            sc_keys = [k for k in cleaned if k.startswith('scene_conditioners.')]
            if sc_keys and len(model.scene_conditioners) == 0:
                sc_meta = cfg_src.get('attached_scene_conditioner') or {}
                sc_layers = sorted({int(k.split('.')[1]) for k in sc_keys})
                sc_dim = int(sc_meta.get('scene_dim', cfg_src.get('attached_scene_dim', dit_cfg.hidden_dim)))
                sc_heads = int(sc_meta.get('num_heads', dit_cfg.num_heads))
                model.attach_scene_conditioner(scene_dim=sc_dim, layer_indices=sc_layers, num_heads=sc_heads)
            se_keys = [k for k in cleaned if k.startswith('scene_encoder.')]
            if se_keys and model.scene_encoder is None:
                from geofractal.model.unified_flow_dit import LuciaSceneDocumentEncoderConfig
                se_meta = cfg_src.get('attached_scene_encoder') or {}
                se_fields = set(LuciaSceneDocumentEncoderConfig.__dataclass_fields__.keys())
                se_kwargs = {k: v for k, v in se_meta.items() if k in se_fields}
                model.attach_scene_encoder(LuciaSceneDocumentEncoderConfig(**se_kwargs))
            i3d_keys = [k for k in cleaned if k.startswith(('imprint3d_encoder.', 'imprint3d_injectors.'))]
            if i3d_keys and not model.has_imprint3d:
                from geofractal.model.unified_flow_dit import CoreImprint3DConfig
                i3d_meta = cfg_src.get('attached_imprint3d') or {}
                i3d_fields = set(CoreImprint3DConfig.__dataclass_fields__.keys())
                i3d_kwargs = {k: v for k, v in i3d_meta.items() if k in i3d_fields}
                model.attach_imprint3d(CoreImprint3DConfig(**i3d_kwargs), dtype=torch.float32)
            sbb_keys = [k for k in cleaned if k.startswith('scene_blob_bridge.')]
            if sbb_keys and not model.has_scene_blob_bridge:
                from geofractal.model.unified_flow_dit import SceneBlobBridgeConfig
                sbb_meta = cfg_src.get('attached_scene_blob_bridge') or {}
                sbb_fields = set(SceneBlobBridgeConfig.__dataclass_fields__.keys())
                sbb_kwargs = {k: v for k, v in sbb_meta.items() if k in sbb_fields}
                model.attach_scene_blob_bridge(SceneBlobBridgeConfig(**sbb_kwargs), dtype=torch.float32)
            strict = bool(self.model_config.get('strict_load', True))
            model.load_state_dict(cleaned, strict=strict)

        # Optional snappable mask experts (fresh zero-born attach OR load from safetensors bundle)
        for spec in self.model_config.get('mask_experts', []):
            if spec.get('bundle_dir'):
                load_mask_expert_bundle(
                    model,
                    spec['bundle_dir'],
                    name=spec.get('name'),
                    verify_trunk=bool(spec.get('verify_trunk', True)),
                )
            else:
                model.attach_mask_expert(
                    name=spec['name'],
                    mask_domain=spec.get('mask_domain', spec['name']),
                    layer_indices=spec.get('layer_indices'),
                    num_heads=spec.get('num_heads'),
                    hidden_mult=float(spec.get('hidden_mult', 2.0)),
                    halo_min_tokens=int(spec.get('halo_min_tokens', 2)),
                    halo_radius=int(spec.get('halo_radius', 1)),
                    allow_unmasked=bool(spec.get('allow_unmasked', False)),
                    mask_mode=str(spec.get('mask_mode', 'true')),
                    member_dropout=float(spec.get('member_dropout', 0.0)),
                    use_cond=bool(spec.get('use_cond', True)),
                )

        # Apply storage dtypes while keeping readout, patch/time, and mask_experts in float32
        dtype = self.model_config['dtype']
        transformer_dtype = self.model_config.get('transformer_dtype', dtype)
        for name, p in model.named_parameters():
            if name.startswith('mask_experts.'):
                p.data = p.data.to(self.mask_expert_dtype)
            elif any(k in name for k in KEEP_IN_HIGH_PRECISION):
                p.data = p.data.to(torch.float32)
            elif p.ndim == 1:
                p.data = p.data.to(dtype)
            else:
                p.data = p.data.to(transformer_dtype)

        # DeepSpeed ManualPipelineModule owns activation checkpointing via checkpointable_layers
        model.gradient_checkpointing = False
        model.train()

        self.transformer = model
        for name, p in self.transformer.named_parameters():
            p.original_name = name

    def get_conds(self, inputs):
        storage_dt = self.model_config['dtype']
        pe = inputs['prompt_embeds']
        if pe.is_floating_point() and pe.dtype != storage_dt:
            pe = pe.to(dtype=storage_dt)
        return (pe, inputs['prompt_mask'])

    def _sample_parity_t_and_noise(
        self,
        latents: torch.Tensor,
        slots,
        epoch: int,
        t_method: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draw per-sample `(t, noise)` on CPU Generators keyed by `(parity_seed, epoch, slot)`.

        Guarantees bit-identical `(t, noise)` for every sample regardless of `world_size`,
        `gradient_accumulation_steps`, or `micro_batch_size_per_gpu`.
        """
        bs, c, h, w = latents.shape
        device = latents.device
        sigmoid_scale = float(self.model_config.get('sigmoid_scale', 1.0))
        t_list = []
        noise_list = []
        for b in range(bs):
            slot_val = int(slots[b].item()) if torch.is_tensor(slots) else int(slots[b])
            digest = hashlib.blake2b(
                f'ufdit:{self.parity_seed}:{int(epoch)}:{slot_val}'.encode('utf-8'),
                digest_size=8,
            ).digest()
            seed_b = int.from_bytes(digest, 'little') & 0x7FFFFFFFFFFFFFFF
            gen = torch.Generator(device='cpu').manual_seed(seed_b)
            if t_method == 'logit_normal':
                z_b = torch.randn((1,), dtype=torch.float32, generator=gen)
                t_b = torch.sigmoid(z_b * sigmoid_scale)
            elif t_method == 'uniform':
                t_b = torch.rand((1,), dtype=torch.float32, generator=gen)
            else:
                raise NotImplementedError(f'Unknown timestep_sample_method: {t_method}')
            n_b = torch.randn((1, c, h, w), dtype=torch.float32, generator=gen)
            t_list.append(t_b)
            noise_list.append(n_b)
        t = torch.cat(t_list, dim=0).to(device=device, dtype=torch.float32)
        noise = torch.cat(noise_list, dim=0).to(device=device, dtype=latents.dtype)
        return t, noise

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = self._normalize_latents_4d(inputs['latents'])
        bs, _, h, w = latents.shape
        device = latents.device

        # Sample continuous timestep t in (0, 1): t=0 clean data x0, t=1 pure noise eps
        t_method = self.model_config.get('timestep_sample_method', 'logit_normal')
        parity_slots = inputs.get('_parity_slot', None)
        parity_epoch = int(inputs.get('_parity_epoch', 1))
        if self.deterministic_parity_rng and timestep_quantile is None and parity_slots is not None:
            t, noise = self._sample_parity_t_and_noise(latents, parity_slots, parity_epoch, t_method)
        else:
            if t_method == 'logit_normal':
                dist_obj = torch.distributions.normal.Normal(0.0, 1.0)
                if timestep_quantile is not None:
                    z = dist_obj.icdf(torch.full((bs,), float(timestep_quantile), device=device))
                else:
                    z = dist_obj.sample((bs,)).to(device)
                sigmoid_scale = float(self.model_config.get('sigmoid_scale', 1.0))
                t = torch.sigmoid(z * sigmoid_scale)
            elif t_method == 'uniform':
                if timestep_quantile is not None:
                    t = torch.full((bs,), float(timestep_quantile), device=device)
                else:
                    t = torch.rand((bs,), device=device)
            else:
                raise NotImplementedError(f'Unknown timestep_sample_method: {t_method}')
            noise = torch.randn_like(latents)

        if self.flow_shift != 1.0:
            s = self.flow_shift
            t = (s * t) / (1.0 + (s - 1.0) * t)
        t = t.clamp(1e-3, 1.0 - 1e-3).float()

        t_exp = t.view(bs, 1, 1, 1)
        noisy_latents = (1.0 - t_exp) * latents + t_exp * noise
        target = noise - latents  # v_target = eps - x0

        # Spatial mask (unfolded raw mask kept separate when MaskGovernedFlowLoss owns x0 folding)
        raw_spatial = inputs.get('mask', None)
        mask = raw_spatial
        if mask is not None:
            mask = mask.float()
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            if mask.shape[-2:] != (h, w):
                mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')
        raw_spatial_4d = mask
        if self.x0_weight > 0.0:
            if self.x0_time_weighted:
                w_t = (1.0 + self.x0_weight * (1.0 - t) * (t ** 2)).view(bs, 1, 1, 1)
            else:
                w_t = (1.0 + self.x0_weight * (t ** 2)).view(bs, 1, 1, 1)
            mask = w_t if mask is None else (mask * w_t)

        conds = self.get_conds(inputs)
        storage_dt = self.model_config['dtype']
        features = [noisy_latents.to(dtype=storage_dt), t, *conds]

        # If snappable mask experts are attached, build [B, K, gh, gw] write gates (with tiny-mask halo)
        # and optional [B, K, h, w] latent-resolution domain masks for MaskGovernedFlowLoss.
        domain_masks_lat = None
        if self.transformer is not None and len(self.transformer.mask_experts) > 0:
            from geofractal.model.unified_flow_dit import (
                apply_mask_control_mode,
                downsample_pixel_mask_to_tokens,
                expand_tiny_mask_halo,
            )
            gh, gw = h // self.patch_size, w // self.patch_size
            expert_names = list(self.transformer.mask_experts.keys())
            gate_channels = []
            lat_mask_channels = []
            for ename in expert_names:
                cfg = self.transformer.mask_expert_configs[ename]
                raw = inputs.get(f'mask_{ename}')
                if raw is None:
                    raw = inputs.get(f'mask_{cfg.mask_domain}')
                if raw is None and len(expert_names) == 1:
                    raw = raw_spatial
                if raw is None or cfg.allow_unmasked or cfg.mask_mode == 'unmasked':
                    g2d = (
                        torch.ones((bs, gh, gw), device=device, dtype=torch.float32)
                        if (cfg.allow_unmasked or cfg.mask_mode == 'unmasked')
                        else torch.zeros((bs, gh, gw), device=device, dtype=torch.float32)
                    )
                else:
                    g2d = downsample_pixel_mask_to_tokens(raw.to(device=device), gh, gw, mode='area').view(bs, gh, gw)
                    if cfg.halo_min_tokens > 0 and cfg.halo_radius > 0:
                        g2d = expand_tiny_mask_halo(g2d, min_tokens=cfg.halo_min_tokens, halo_radius=cfg.halo_radius)
                    if cfg.mask_mode == 'wrong_mask':
                        g2d = apply_mask_control_mode(g2d, mode='wrong_mask')
                gate_channels.append(g2d)

                # Latent-resolution domain mask for MaskGovernedFlowLoss
                if raw is None:
                    m_lat = torch.zeros((bs, h, w), device=device, dtype=torch.float32)
                else:
                    m_lat = downsample_pixel_mask_to_tokens(raw.to(device=device), h, w, mode='area').view(bs, h, w)
                    if cfg.mask_mode == 'wrong_mask':
                        m_lat = apply_mask_control_mode(m_lat, mode='wrong_mask')
                lat_mask_channels.append(m_lat)

            expert_gates = torch.stack(gate_channels, dim=1)  # [B, K, gh, gw]
            features.append(expert_gates)
            if self.use_mask_governed_loss or self.abstention_weight > 0.0:
                domain_masks_lat = torch.stack(lat_mask_channels, dim=1)  # [B, K, h, w]

        sample_weights = None
        if self.use_sample_weights and inputs.get('sample_weight') is not None:
            raw_sw = inputs['sample_weight']
            if torch.is_tensor(raw_sw):
                sample_weights = raw_sw.to(device=device, dtype=torch.float32).reshape(bs)
            else:
                sample_weights = torch.tensor([float(x) for x in raw_sw], device=device, dtype=torch.float32).reshape(bs)

        if domain_masks_lat is not None:
            if sample_weights is not None:
                return tuple(features), (target, raw_spatial_4d, t, domain_masks_lat, sample_weights)
            return tuple(features), (target, raw_spatial_4d, t, domain_masks_lat)
        if sample_weights is not None:
            return tuple(features), (target, mask, sample_weights)
        return tuple(features), (target, mask)

    _INACTIVE_EXCLUDE_REGEX = (
        r'.*(?:^|\.)(?:scene_encoder|scene_conditioners|find_attn|scene_fusion)(?:\.|$).*'
    )

    def get_target_modules(self, target_model, adapter_config=None):
        """Exclude inactive subpaths (find_attn when find_enabled=False, cond_bridge.scene_fusion,
        scene_encoder, scene_conditioners) so DeepSpeed DDP never wraps unused trainable weights."""
        if adapter_config and adapter_config.get('target_modules'):
            return list(adapter_config['target_modules'])
        inactive_tokens = ('.find_attn.', '.scene_fusion.', 'scene_encoder.', 'scene_conditioners.')
        raw = super().get_target_modules(target_model, adapter_config)
        return [m for m in raw if not any(tok in m for tok in inactive_tokens)]

    def configure_adapter(self, adapter_config):
        """Prevent PEFT suffix matching (`blocks.0.qkv` -> `scene_encoder.blocks.0.qkv`) from
        attaching dead trainable LoRA layers onto inactive subpaths."""
        cfg = dict(adapter_config)
        if not cfg.get('exclude_modules') and not cfg.get('target_modules'):
            cfg['exclude_modules'] = self._INACTIVE_EXCLUDE_REGEX
        super().configure_adapter(cfg)
        if not adapter_config.get('target_modules'):
            inactive = ('.find_attn.', '.scene_fusion.', 'scene_encoder.', 'scene_conditioners.')
            for name, p in self.transformer.named_parameters():
                if p.requires_grad and any(tok in name for tok in inactive):
                    p.requires_grad_(False)

    def to_layers(self):
        t = self.transformer
        has_me = len(t.mask_experts) > 0
        if self.abstention_weight > 0.0 and int(self.config.get('pipeline_stages', 1)) > 1:
            raise ValueError('abstention_weight > 0 requires pipeline_stages == 1 (DDP mode)')
        expert_names = list(t.mask_experts.keys())
        ac_dt = _resolve_autocast_dtype(self.model_config.get('autocast_dtype'))
        capture_abst = has_me and self.abstention_weight > 0.0
        layers = [
            InitialLayer(
                t,
                self.patch_size,
                has_mask_experts=has_me,
                autocast_dtype=ac_dt,
                owner_pipeline=self,
                capture_abstention_inputs=capture_abst,
            )
        ]
        if t.cond_bridge is not None:
            layers.append(CondBridgeLayer(t, has_mask_experts=has_me, autocast_dtype=ac_dt))
        for idx, blk in enumerate(t.blocks):
            layers.append(TransformerLayer(t, idx, blk, self.offloader, expert_names=expert_names, autocast_dtype=ac_dt))
        layers.append(FinalLayer(t, self.channels, self.patch_size, has_mask_experts=has_me))
        self._pipeline_layers = layers
        return layers

    @torch.no_grad()
    def _forward_abstention_ref(
        self,
        x_mb: torch.Tensor,
        t_mb: torch.Tensor,
        cond_mb: torch.Tensor,
        cmask_mb: Optional[torch.Tensor],
        ref_gates: torch.Tensor,
    ) -> torch.Tensor:
        """Run the pipeline layers under `no_grad` with deterministic experts to obtain `v_bare` or `v_without_k`."""
        layers = self._pipeline_layers
        if layers is None:
            raise RuntimeError('Pipeline layers not initialized before abstention reference forward.')
        saved_train: List[Tuple[nn.Module, bool]] = []
        if self.transformer is not None:
            for mod_map in self.transformer.mask_experts.values():
                for blk in mod_map.values():
                    saved_train.append((blk, blk.training))
                    blk.eval()
        prev_flag = self._in_abstention_ref_pass
        self._in_abstention_ref_pass = True
        try:
            cur = (x_mb, t_mb, cond_mb, cmask_mb, ref_gates)
            for layer in layers:
                cur = layer(cur)
            return cur.detach()
        finally:
            self._in_abstention_ref_pass = prev_flag
            for blk, was_t in saved_train:
                blk.train(was_t)

    def get_loss_fn(self):
        grad_weight = self.grad_weight
        huber_delta = self.config.get('huber_delta', None)
        smooth_l1_beta = self.config.get('smooth_l1_beta', None)
        norm_mask = self.normalize_spatial_mask
        per_sample_norm = self.mask_loss_per_sample_norm
        abst_weight = self.abstention_weight
        abst_mode = self.abstention_mode

        mg_loss = None
        expert_names: List[str] = []
        if (self.use_mask_governed_loss or abst_weight > 0.0) and self.transformer is not None and len(self.transformer.mask_experts) > 0:
            from geofractal.model.unified_flow_dit import MaskGovernedFlowLoss
            expert_names = list(self.transformer.mask_experts.keys())
            dom_w = {
                ename: self.mask_loss_domain_weights.get(
                    ename,
                    self.mask_loss_domain_weights.get(self.transformer.mask_expert_configs[ename].mask_domain, 1.0),
                )
                for ename in expert_names
            }
            dom_gw = {
                ename: self.mask_loss_domain_grad_weights.get(
                    ename,
                    self.mask_loss_domain_grad_weights.get(
                        self.transformer.mask_expert_configs[ename].mask_domain, grad_weight
                    ),
                )
                for ename in expert_names
            }
            mg_loss = MaskGovernedFlowLoss(
                base_weight=float(self.model_config.get('mask_loss_base_weight', 1.0)),
                x0_weight=self.x0_weight,
                x0_time_weighted=self.x0_time_weighted,
                grad_weight=grad_weight,
                domain_weights=dom_w,
                domain_grad_weights=dom_gw,
                min_domain_tokens=self.mask_loss_min_domain_tokens,
                per_sample_domain_norm=per_sample_norm,
                abstention_weight=abst_weight,
                abstention_mode=abst_mode,
                min_outside_tokens=self.abstention_min_outside_tokens,
            )

        def loss_fn(output, label):
            if mg_loss is not None and len(label) >= 4:
                target, spatial_mask, t_batch, domain_masks_lat = label[:4]
                sw = label[4] if len(label) >= 5 else None
                sm = spatial_mask if (spatial_mask is not None and spatial_mask.numel() > 0) else None
                dm = {ename: domain_masks_lat[:, idx] for idx, ename in enumerate(expert_names)}

                v_bare = None
                v_ref_by_domain = None
                captured = self._last_micro_inputs
                self._last_micro_inputs = None
                if abst_weight > 0.0 and captured is not None:
                    x_mb, t_mb, cond_mb, cmask_mb, gates_mb = captured
                    zero_gates = torch.zeros_like(gates_mb)
                    v_bare = self._forward_abstention_ref(x_mb, t_mb, cond_mb, cmask_mb, zero_gates)
                    if abst_mode == 'per_member' and len(expert_names) > 1:
                        v_ref_by_domain = {}
                        for e_idx, ename in enumerate(expert_names):
                            wo_gates = gates_mb.clone()
                            wo_gates[:, e_idx] = 0.0
                            v_ref_by_domain[ename] = self._forward_abstention_ref(
                                x_mb, t_mb, cond_mb, cmask_mb, wo_gates
                            )

                res = mg_loss(
                    output,
                    target,
                    t_batch,
                    domain_masks=dm,
                    spatial_loss_mask=sm,
                    v_ref=v_bare,
                    v_ref_by_domain=v_ref_by_domain,
                    sample_weights=sw,
                )
                self.last_loss_metrics = {
                    'loss': float(res['loss'].detach().item()),
                    'base_loss': float(res['base_loss'].detach().item()),
                    'abstention_loss': float(res['abstention_loss'].detach().item()),
                    'outside_drift_l2': float(res['outside_drift_l2']),
                    'domain_losses': {k: float(v.detach().item()) for k, v in res['domain_losses'].items()},
                    'domain_abstention_losses': {
                        k: float(v.detach().item()) for k, v in res['domain_abstention_losses'].items()
                    },
                }
                return res['loss']

            target, mask = label[:2]
            sw = label[2] if len(label) >= 3 else None
            with torch.autocast('cuda', enabled=False):
                out_f = output.float()
                tgt_f = target.to(device=out_f.device, dtype=torch.float32)
                sw_f = sw.to(device=out_f.device, dtype=torch.float32).reshape(out_f.shape[0]) if sw is not None else None
                if huber_delta is not None:
                    per_elem = F.huber_loss(out_f, tgt_f, reduction='none', delta=float(huber_delta))
                elif smooth_l1_beta is not None:
                    per_elem = F.smooth_l1_loss(out_f, tgt_f, reduction='none', beta=float(smooth_l1_beta))
                else:
                    per_elem = F.mse_loss(out_f, tgt_f, reduction='none')

                if mask is not None and mask.numel() > 0:
                    m_f = mask.to(device=out_f.device, dtype=torch.float32)
                    per_elem = per_elem * m_f
                    if norm_mask:
                        if per_sample_norm or sw_f is not None:
                            loss_b = per_elem.mean(dim=(1, 2, 3)) / m_f.mean(dim=(1, 2, 3)).clamp_min(1e-6)
                            loss = (loss_b * sw_f).mean() if sw_f is not None else loss_b.mean()
                        else:
                            loss = per_elem.mean() / m_f.mean().clamp_min(1e-6)
                    else:
                        if sw_f is not None:
                            loss = (per_elem.mean(dim=(1, 2, 3)) * sw_f).mean()
                        else:
                            loss = per_elem.mean()
                else:
                    if sw_f is not None:
                        loss = (per_elem.mean(dim=(1, 2, 3)) * sw_f).mean()
                    else:
                        loss = per_elem.mean()

                if grad_weight > 0.0:
                    dx_b = ((out_f[:, :, :, 1:] - out_f[:, :, :, :-1]) - (tgt_f[:, :, :, 1:] - tgt_f[:, :, :, :-1])).pow(2).mean(dim=(1, 2, 3))
                    dy_b = ((out_f[:, :, 1:, :] - out_f[:, :, :-1, :]) - (tgt_f[:, :, 1:, :] - tgt_f[:, :, :-1, :])).pow(2).mean(dim=(1, 2, 3))
                    g_b = 0.5 * (dx_b + dy_b)
                    g_term = (g_b * sw_f).mean() if sw_f is not None else g_b.mean()
                    loss = loss + grad_weight * g_term
            return loss

        return loss_fn

    def save_mask_experts(self, save_dir: Path) -> List[Path]:
        """Export every attached snappable mask expert to `save_dir/mask_experts/<name>`."""
        if not self.has_mask_experts:
            return []
        from geofractal.model.unified_flow_dit import save_mask_expert_bundle
        out_dirs: List[Path] = []
        root = Path(save_dir) / 'mask_experts'
        for ename in self.transformer.mask_experts.keys():
            out_dirs.append(save_mask_expert_bundle(self.transformer, ename, root / ename))
        return out_dirs

    def get_param_groups(self, parameters):
        """Split parameters into clean `muon_adam_readout` & scoped zero-decay groups.

        Component Adam/base LR overrides in `[model]` (set `0` to freeze cleanly):
          `trunk_lr`, `cond_bridge_lr`, `mask_expert_lr`, `scene_lr`, `imprint3d_lr`, `coop_lr`.
        Component Muon LRs scale proportionally with `muon_lr / optimizer.lr` by default
        (so e.g. `trunk_lr = 0.25 * lr` also gives `trunk` 0.25x Muon LR while `imprint3d`,
        `scene`, and `scene_blob_bridge` run at 1.0x Muon LR!), and may be overridden explicitly via
        `trunk_muon_lr`, `cond_bridge_muon_lr`, `mask_expert_muon_lr`, `scene_muon_lr`,
        `imprint3d_muon_lr`, `coop_muon_lr`.
        """
        base_lr = float(self.config['optimizer']['lr'])
        muon_lr = self.model_config.get('muon_lr') or self.config['optimizer'].get('muon_lr')
        muon_ratio = (float(muon_lr) / max(base_lr, 1e-12)) if muon_lr is not None else 1.0
        trunk_lr = self.model_config.get('trunk_lr', None)
        cb_lr = self.model_config.get('cond_bridge_lr', None)
        me_lr = self.model_config.get('mask_expert_lr', None)
        sc_lr = self.model_config.get('scene_lr', None)
        i3d_lr = self.model_config.get('imprint3d_lr', None)
        coop_lr = self.model_config.get('coop_lr', None)
        comp_muon_overrides = {
            'trunk': self.model_config.get('trunk_muon_lr', None),
            'cond_bridge': self.model_config.get('cond_bridge_muon_lr', None),
            'mask_experts': self.model_config.get('mask_expert_muon_lr', None),
            'scene': self.model_config.get('scene_muon_lr', None),
            'imprint3d': self.model_config.get('imprint3d_muon_lr', None),
            'coop': self.model_config.get('coop_muon_lr', None),
        }
        default_wd = float(self.config['optimizer'].get('weight_decay', 0.0))

        buckets: Dict[Tuple[float, float, bool], List[nn.Parameter]] = {}

        for p in parameters:
            if not p.requires_grad:
                continue
            name = getattr(p, 'original_name', '')
            low = name.lower()

            # Freeze subpaths inactive in the pipeline forward (only .find_gain is unused when find_enabled=False!)
            if '.find_gain' in low:
                p.requires_grad_(False)
                continue
            if ('.scene_fusion.' in low or '.scene_fusers.' in low) and (sc_lr is None or float(sc_lr) == 0.0):
                p.requires_grad_(False)
                continue

            # Resolve component tag & base LR (0 -> freeze!)
            if low.startswith('cond_bridge.scene_fusers.'):
                comp_tag = 'scene'
                comp_lr = 0.0 if sc_lr is None else float(sc_lr)
            elif low.startswith('cond_bridge.'):
                comp_tag = 'cond_bridge'
                comp_lr = base_lr if cb_lr is None else float(cb_lr)
            elif low.startswith('mask_experts.'):
                comp_tag = 'mask_experts'
                comp_lr = base_lr if me_lr is None else float(me_lr)
            elif low.startswith(('scene_encoder.', 'scene_conditioners.')):
                comp_tag = 'scene'
                comp_lr = 0.0 if sc_lr is None else float(sc_lr)
            elif low.startswith('scene_blob_bridge.'):
                comp_tag = 'coop'
                comp_lr = base_lr if coop_lr is None else float(coop_lr)
            elif low.startswith(('imprint3d_encoder.', 'imprint3d_injectors.', 'imprint3d_subpredictor.', 'imprint3d_looseness_embed.')):
                comp_tag = 'imprint3d'
                comp_lr = base_lr if i3d_lr is None else float(i3d_lr)
            else:
                comp_tag = 'trunk'
                comp_lr = base_lr if trunk_lr is None else float(trunk_lr)

            if comp_lr == 0.0:
                p.requires_grad_(False)
                continue

            # Readout / write-back matrices & modulation heads MUST stay on Adam (prevents clip-blind Muon inflation)
            is_lora_a = low.endswith('.lora_a.weight') or low.endswith('.lora_a.default.weight') or low.endswith('.lora_a')
            is_lora_b = low.endswith('.lora_b.weight') or low.endswith('.lora_b.default.weight') or low.endswith('.lora_b')
            is_readout = (
                is_lora_b
                or low.endswith('.out_proj.weight')
                or low.endswith('.s2b_out_proj.weight')
                or low.endswith('.b2s_out_proj.weight')
                or low.endswith('.b2s_global_proj.weight')
                or low.endswith('.s2b_film.weight')
                or low.endswith('.global_ada.weight')
                or low.endswith('.head.weight')
                or low.startswith('patch_out.')
                or low.startswith('final_ada.')
                or '.time_mod.' in low
                or '.time_looseness_mod.' in low
                or '.looseness_mod.' in low
                or '.slot_geom_proj.' in low
            )
            is_no_decay = (
                p.ndim < 2
                or is_lora_a
                or is_lora_b
                or comp_tag in ('mask_experts', 'imprint3d', 'scene', 'coop')
                or any(k in low for k in NO_DECAY_KEYWORDS)
            )
            use_muon = (p.ndim == 2) and (not is_readout) and (
                is_lora_a or not any(k in low for k in NO_DECAY_KEYWORDS)
            )
            wd = 0.0 if is_no_decay else default_wd
            if use_muon:
                ov = comp_muon_overrides.get(comp_tag)
                eff_lr = float(ov) if ov is not None else float(comp_lr * muon_ratio)
            else:
                eff_lr = comp_lr
            buckets.setdefault((eff_lr, wd, use_muon), []).append(p)

        groups = []
        for (lr_val, wd_val, use_muon), plist in buckets.items():
            groups.append({
                'params': plist,
                'lr': lr_val,
                'weight_decay': wd_val,
                'muon': use_muon,
            })
        return groups

    def save_adapter(self, save_dir, peft_state_dict):
        self.peft_config.save_pretrained(save_dir)
        sd = {'model.' + k: v.contiguous() for k, v in peft_state_dict.items()}
        safetensors.torch.save_file(sd, save_dir / 'adapter_model.safetensors', metadata={'format': 'pt'})

    def load_adapter_weights(self, adapter_path):
        if is_main_process():
            print(f'Loading UnifiedFlowDiT adapter weights from {adapter_path}')
        safetensors_files = list(Path(adapter_path).glob('*.safetensors'))
        if len(safetensors_files) != 1:
            raise RuntimeError(f'Expected 1 safetensors file in {adapter_path}, found {len(safetensors_files)}')
        sd = safetensors.torch.load_file(str(safetensors_files[0]), device='cpu')
        new_sd = {}
        for k, v in sd.items():
            k = re.sub(r'^(model|transformer|diffusion_model)\.', '', k)
            k = re.sub(r'\.weight$', '.default.weight', k)
            new_sd[k] = v
        self.transformer.load_state_dict(new_sd, strict=False)

    def save_model(self, save_dir, state_dict):
        sd = {'model.' + k: v.contiguous() for k, v in state_dict.items()}
        safetensors.torch.save_file(sd, save_dir / 'model.safetensors', metadata={'format': 'pt'})
        # Export HuggingFace-compatible config.json (preserving latent_mean/latent_std)
        cfg_out = dict(self._pretrained_cfg_dict)
        if hasattr(self, 'dit_config'):
            from dataclasses import asdict
            cfg_out.update(asdict(self.dit_config))
        if self.latent_mean is not None:
            cfg_out['latent_mean'] = self.latent_mean.tolist()
        if self.latent_std is not None:
            cfg_out['latent_std'] = self.latent_std.tolist()
        (save_dir / 'config.json').write_text(json.dumps(cfg_out, indent=2) + '\n', encoding='utf-8')

    def enable_block_swap(self, blocks_to_swap):
        blocks = self.transformer.blocks
        num_blocks = len(blocks)
        assert blocks_to_swap <= num_blocks - 2, f'Cannot swap {blocks_to_swap} blocks of {num_blocks}'
        self.offloader = ModelOffloader('FlowDiTBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing'])
        self.transformer.blocks = None
        self.transformer.to('cuda')
        self.transformer.blocks = blocks
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_training(self):
        if hasattr(self.offloader, 'enable_block_swap'):
            self.offloader.enable_block_swap()
            self.offloader.set_forward_only(False)
            self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if hasattr(self.offloader, 'disable_block_swap'):
            if disable_block_swap:
                self.offloader.disable_block_swap()
            self.offloader.set_forward_only(True)
            self.offloader.prepare_block_devices_before_forward()

    @torch.no_grad()
    def sample(self, w=512, h=512, conds=None, unconds=None, cfg=None, generator=None, show_progress=True):
        """Midpoint or Euler ODE preview sampler matching `UnifiedFlowDiT.cfg_sample`."""
        if self.sample_method != 'midpoint':
            return super().sample(w=w, h=h, conds=conds, unconds=unconds, cfg=cfg, generator=generator, show_progress=show_progress)

        conds = getattr(self, 'conds', None) if conds is None else conds
        unconds = getattr(self, 'unconds', None) if unconds is None else unconds
        cfg = self.sample_cfg if cfg is None else float(cfg)
        steps = int(getattr(self, '_sample_steps', self.sample_steps))
        shift = float(getattr(self, '_sample_shift', self.sample_shift))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        storage_dt = self.model_config['dtype']

        def _move_conds(cs):
            return tuple(
                t.to(device=device, dtype=(storage_dt if t.is_floating_point() else t.dtype))
                for t in cs
            )

        conds = _move_conds(conds)
        if cfg != 1.0 and unconds is not None:
            unconds = _move_conds(unconds)

        gh = (h // self.spatial_compression) // self.patch_size
        gw = (w // self.spatial_compression) // self.patch_size
        x = torch.randn((1, self.channels, h // self.spatial_compression, w // self.spatial_compression), device=device, dtype=torch.float32, generator=generator)
        u = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
        ts = 1.0 - (u ** self.sample_power)
        if shift != 1.0:
            ts = (shift * ts) / (1.0 + (shift - 1.0) * ts)

        extra_gates = ()
        if self.transformer is not None and len(self.transformer.mask_experts) > 0:
            k_me = len(self.transformer.mask_experts)
            extra_gates = (torch.zeros((1, k_me, gh, gw), device=device, dtype=torch.float32),)

        def _vel(x_in, t_val):
            tb = torch.full((1,), float(t_val), device=device, dtype=torch.float32)
            vc = self.pipeline_model((x_in.to(dtype=storage_dt), tb, *conds, *extra_gates)).float()
            if cfg != 1.0 and unconds is not None:
                vu = self.pipeline_model((x_in.to(dtype=storage_dt), tb, *unconds, *extra_gates)).float()
                return vu + cfg * (vc - vu)
            return vc

        for k in range(steps):
            t0, t1 = float(ts[k]), float(ts[k + 1])
            dt = t1 - t0
            v0 = _vel(x, t0)
            x_mid = x + (0.5 * dt) * v0
            v_mid = _vel(x_mid, 0.5 * (t0 + t1))
            x = x + dt * v_mid

        vae_dev = next(self.vae.parameters()).device
        self.vae.to(device)
        try:
            img = self.vae_decode(x)
        finally:
            self.vae.to(vae_dev)
        return img[0].cpu()

    def set_sample_schedule(self, steps, shift):
        self._sample_steps = int(steps)
        self._sample_shift = float(shift)
        return super().set_sample_schedule(steps, shift)


class InitialLayer(nn.Module):
    def __init__(
        self,
        model,
        patch_size: int = 2,
        has_mask_experts: bool = False,
        autocast_dtype: Optional[torch.dtype] = None,
        owner_pipeline=None,
        capture_abstention_inputs: bool = False,
    ):
        super().__init__()
        self.patch_in = model.patch_in
        self.time_embed = model.time_embed
        self.patch_size = int(patch_size)
        self.has_mask_experts = bool(has_mask_experts)
        self.autocast_dtype = autocast_dtype
        self.model = [model]
        self._owner = [owner_pipeline] if owner_pipeline is not None else []
        self.capture_abstention_inputs = bool(capture_abstention_inputs)

    def forward(self, inputs):
        if self.has_mask_experts:
            x, t, cond, cond_mask, expert_gates = inputs
            if self.capture_abstention_inputs and self._owner:
                owner = self._owner[0]
                if not getattr(owner, '_in_abstention_ref_pass', False):
                    owner._last_micro_inputs = (
                        x.detach(),
                        t.detach(),
                        cond.detach(),
                        cond_mask.detach() if cond_mask is not None else None,
                        expert_gates.detach(),
                    )
        else:
            x, t, cond, cond_mask = inputs
            expert_gates = None
        with _layer_autocast(x.device, self.autocast_dtype):
            if torch.is_grad_enabled():
                x = x.detach().requires_grad_(True)
                cond = cond.detach().requires_grad_(True)
            x_tok, gh, gw = _patchify_4d(x, self.patch_size)
            if x.device.type != 'cuda' and x_tok.dtype != self.patch_in.weight.dtype:
                x_tok = x_tok.to(self.patch_in.weight.dtype)
            h = self.patch_in(x_tok)
            t_emb = self.time_embed(t)
            hw = torch.tensor([gh, gw], device=x.device, dtype=torch.int64)
            if self.has_mask_experts:
                return make_contiguous(h, t_emb, cond, cond_mask, hw, expert_gates)
            return make_contiguous(h, t_emb, cond, cond_mask, hw)


class CondBridgeLayer(nn.Module):
    def __init__(self, model, has_mask_experts: bool = False, autocast_dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.cond_bridge = model.cond_bridge
        self.has_mask_experts = bool(has_mask_experts)
        self.autocast_dtype = autocast_dtype
        self.model = [model]

    def forward(self, inputs):
        if self.has_mask_experts:
            h, t_emb, cond, cond_mask, hw, expert_gates = inputs
        else:
            h, t_emb, cond, cond_mask, hw = inputs
            expert_gates = None
        with _layer_autocast(h.device, self.autocast_dtype):
            scale = float(self.model[0].cond_bridge_scale)
            if self.cond_bridge is not None and scale != 0.0:
                cond = self.cond_bridge(cond, cond_valid_mask=cond_mask, scale=scale)
            if self.has_mask_experts:
                return make_contiguous(h, t_emb, cond, cond_mask, hw, expert_gates)
            return make_contiguous(h, t_emb, cond, cond_mask, hw)


class TransformerLayer(nn.Module):
    def __init__(self, model, block_idx: int, block: nn.Module, offloader, expert_names: Sequence[str] = (), autocast_dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.block = block
        self.axial_rope = model.axial_rope
        self.block_idx = int(block_idx)
        self.offloader = offloader
        self.model = [model]
        self.expert_names = list(expert_names)
        self.has_mask_experts = len(self.expert_names) > 0
        self.autocast_dtype = autocast_dtype
        sidx = str(block_idx)
        self.layer_mask_experts = nn.ModuleDict({
            ename: mod_map[sidx]
            for ename, mod_map in model.mask_experts.items()
            if sidx in mod_map
        })
        self.layer_specialists = nn.ModuleDict({
            sname: mod_map[sidx]
            for sname, mod_map in model.specialists.items()
            if sidx in mod_map
        })
        self.layer_sliders = nn.ModuleDict({
            lname: mod_map[sidx]
            for lname, mod_map in model.sliders.items()
            if sidx in mod_map
        })

    def forward(self, inputs):
        if self.has_mask_experts:
            h, t_emb, cond, cond_mask, hw, expert_gates = inputs
        else:
            h, t_emb, cond, cond_mask, hw = inputs
            expert_gates = None
        gh, gw = int(hw[0].item()), int(hw[1].item())
        self.offloader.wait_for_block(self.block_idx)
        m = self.model[0]
        with _layer_autocast(h.device, self.autocast_dtype):
            h, _ = self.block(
                h,
                t_emb,
                self.axial_rope,
                gh,
                gw,
                cond=cond,
                cond_valid_mask=cond_mask,
                find_enabled=False,
                return_find_attn=False,
            )
            for sname, smod in self.layer_specialists.items():
                sc = m.specialist_scales.get(sname, 1.0)
                if sc != 0.0:
                    h = smod(h, t_emb=t_emb, cond=cond, cond_valid_mask=cond_mask, scale=sc)
            for lname, lmod in self.layer_sliders.items():
                al = m.slider_alphas.get(lname, 1.0)
                if al != 0.0:
                    h = lmod(h, t_emb=t_emb, alpha=al)
            for e_idx, ename in enumerate(self.expert_names):
                if ename in self.layer_mask_experts:
                    es = m.mask_expert_scales.get(ename, 1.0)
                    if es != 0.0:
                        gate = expert_gates[:, e_idx].reshape(h.shape[0], gh * gw)
                        h = self.layer_mask_experts[ename](
                            h, t_emb=t_emb, cond=cond, cond_valid_mask=cond_mask, write_mask=gate, scale=es
                        )
        self.offloader.submit_move_blocks_forward(self.block_idx)
        if self.has_mask_experts:
            return make_contiguous(h, t_emb, cond, cond_mask, hw, expert_gates)
        return make_contiguous(h, t_emb, cond, cond_mask, hw)


class FinalLayer(nn.Module):
    def __init__(self, model, channels: int = 32, patch_size: int = 2, has_mask_experts: bool = False):
        super().__init__()
        self.final_norm = model.final_norm
        self.final_ada = model.final_ada
        self.patch_out = model.patch_out
        self.channels = int(channels)
        self.patch_size = int(patch_size)
        self.has_mask_experts = bool(has_mask_experts)
        self.model = [model]

    def forward(self, inputs):
        if self.has_mask_experts:
            h, t_emb, cond, cond_mask, hw, _ = inputs
        else:
            h, t_emb, cond, cond_mask, hw = inputs
        gh, gw = int(hw[0].item()), int(hw[1].item())
        # Strict fp32 readout matches UnifiedFlowDiT.forward (prevents FLUX.2 32ch quantization!)
        ctx = torch.autocast('cuda', enabled=False) if h.device.type == 'cuda' else contextlib.nullcontext()
        with ctx:
            hf = h.float()
            tf = t_emb.float()
            fa_b = self.final_ada.bias.float() if self.final_ada.bias is not None else None
            shift_f, scale_f = F.linear(F.silu(tf), self.final_ada.weight.float(), fa_b).chunk(2, dim=-1)
            hf = self.final_norm(hf) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
            po_b = self.patch_out.bias.float() if self.patch_out.bias is not None else None
            v_tok = F.linear(hf, self.patch_out.weight.float(), po_b)
            v_4d = _unpatchify_4d(v_tok, gh, gw, channels=self.channels, patch_size=self.patch_size)
        return v_4d
