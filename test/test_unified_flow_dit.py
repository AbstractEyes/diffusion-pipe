"""CPU parity & contract tests for models/unified_flow_dit.py, DualMuonAdamOptimizer, and PostHocEMA."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
# Ensure local geofractal checkout is importable if not installed editable
_gf_src = str(Path(__file__).resolve().parents[2] / 'geofractal' / 'src')
if os.path.isdir(_gf_src) and _gf_src not in sys.path:
    sys.path.insert(0, _gf_src)


def _install_cpu_stubs():
    if 'deepspeed' not in sys.modules:
        try:
            import deepspeed  # noqa: F401
        except ImportError:
            ds_stub = types.ModuleType('deepspeed')
            ds_utils = types.ModuleType('deepspeed.utils')
            ds_log = types.ModuleType('deepspeed.utils.logging')
            ds_log.logger = logging.getLogger('deepspeed_stub')
            ds_comm = types.ModuleType('deepspeed.comm')
            ds_comm.get_rank = lambda: 0
            ds_comm.get_world_size = lambda: 1
            ds_comm.barrier = lambda: None
            ds_comm.comm = ds_comm
            ds_stub.utils = ds_utils
            ds_stub.comm = ds_comm
            ds_utils.logging = ds_log
            sys.modules['deepspeed'] = ds_stub
            sys.modules['deepspeed.utils'] = ds_utils
            sys.modules['deepspeed.utils.logging'] = ds_log
            sys.modules['deepspeed.comm'] = ds_comm
            sys.modules['deepspeed.comm.comm'] = ds_comm
    import importlib.machinery
    for name in ('peft', 'accelerate', 'imageio', 'diffusers', 'torchvision'):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                m = types.ModuleType(name)
                m.__spec__ = importlib.machinery.ModuleSpec(name, None)
                if name == 'imageio':
                    m.config = types.SimpleNamespace(video_extensions=[])
                elif name == 'diffusers':
                    m.FlowMatchEulerDiscreteScheduler = lambda *a, **k: types.SimpleNamespace(
                        args=a, kwargs=k, set_timesteps=lambda *sa, **sk: None
                    )
                elif name == 'torchvision':
                    m.transforms = types.ModuleType('torchvision.transforms')
                    m.transforms.__spec__ = importlib.machinery.ModuleSpec('torchvision.transforms', None)
                    m.transforms.InterpolationMode = types.SimpleNamespace(BICUBIC=None, BILINEAR=None, LANCZOS=None)
                    m.transforms.functional = types.ModuleType('torchvision.transforms.functional')
                    m.transforms.functional.__spec__ = importlib.machinery.ModuleSpec('torchvision.transforms.functional', None)
                    sys.modules['torchvision.transforms'] = m.transforms
                    sys.modules['torchvision.transforms.functional'] = m.transforms.functional
                sys.modules[name] = m
    if 'comfy.model_management' not in sys.modules:
        try:
            import comfy.model_management  # noqa: F401
        except ImportError:
            c_pkg = types.ModuleType('comfy')
            for sub in ('utils', 'sd', 'sd1_clip', 'model_management'):
                sm = types.ModuleType(f'comfy.{sub}')
                if sub == 'sd1_clip':
                    sm.SD1Tokenizer = type('SD1Tokenizer', (), {})
                    sm.ClipTokenWeightEncoder = type('ClipTokenWeightEncoder', (), {})
                setattr(c_pkg, sub, sm)
                sys.modules[f'comfy.{sub}'] = sm
            sys.modules['comfy'] = c_pkg


_install_cpu_stubs()

import torch
import torch.nn.functional as F

from models.unified_flow_dit import UnifiedFlowDiTPipeline, _patchify_4d, _unpatchify_4d
from utils.phema import DualMuonAdamOptimizer, PostHocEMA


def _tiny_config(with_bridge=True, with_mask_expert=False, x0_weight=0.25, grad_weight=0.15):
    cfg = {
        'model': {
            'type': 'unified_flow_dit',
            'dtype': torch.float32,
            'autocast_dtype': torch.float32,
            'load_vae': False,
            'load_text_encoder': False,
            'latent_channels': 4,
            'patch_size': 2,
            'x0_weight': x0_weight,
            'grad_weight': grad_weight,
            'shift': 2.5,
            'dit_config': {
                'patch_dim': 16,
                'hidden_dim': 64,
                'cond_dim': 32,
                'num_layers': 4,
                'num_heads': 4,
                'mlp_ratio': 2.0,
                'phase_pairs': 8,
                'layer_modes': ['chordal', 'softmax', 'chordal', 'softmax'],
                'find_layers': [1, 3],
                'flow_shift': 2.5,
            },
        },
        'optimizer': {
            'type': 'muon_adam_readout',
            'lr': 2e-4,
            'muon_lr': 6e-4,
            'weight_decay': 0.05,
        },
    }
    if with_bridge:
        cfg['model']['cond_bridge'] = {'bridge_dim': 64, 'num_layers': 1, 'num_heads': 4, 'mlp_ratio': 2.0}
    if with_mask_expert:
        cfg['model']['mask_experts'] = [
            {'name': 'face', 'mask_domain': 'face', 'layer_indices': [2, 3], 'halo_min_tokens': 0}
        ]
    return cfg


def test_to_layers_matches_unified_flow_dit_forward_square_and_rect():
    torch.manual_seed(0)
    pipe = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=True, with_mask_expert=True))
    pipe.load_diffusion_model()
    pipe.transformer.eval()
    # Perturb face expert out_proj so mask gating parity is actually exercised (not trivially zero!)
    with torch.no_grad():
        pipe.transformer.mask_experts['face']['3'].out_proj.weight.normal_(std=0.05)

    layers = pipe.to_layers()
    for gh, gw in [(4, 4), (3, 5)]:
        B = 2
        x_4d = torch.randn(B, 4, gh * 2, gw * 2)
        t = torch.tensor([0.3, 0.7])
        cond = torch.randn(B, 6, 32)
        cond_m = torch.ones(B, 6, dtype=torch.bool)
        face_m = torch.zeros(B, 1, gh, gw)
        face_m[0, 0, 1:3, 1:3] = 1.0
        face_m[1, 0, 0:2, 2:4] = 1.0

        with torch.no_grad():
            x_tok, _, _ = _patchify_4d(x_4d, 2)
            v_ref_tok, _ = pipe.transformer(
                x_tok, t, gh, gw, cond=cond, cond_valid_mask=cond_m, find_enabled=False,
                domain_masks={'face': face_m.squeeze(1)},
            )
            v_ref_4d = _unpatchify_4d(v_ref_tok, gh, gw, channels=4, patch_size=2)

            cur = (x_4d, t, cond, cond_m, face_m)
            for layer in layers:
                cur = layer(cur)
            v_pipe_4d = cur

        max_err = (v_ref_4d - v_pipe_4d).abs().max().item()
        assert max_err < 1e-5, f'Forward parity mismatch at {(gh, gw)}: {max_err}'
    print('test_to_layers_matches_unified_flow_dit_forward_square_and_rect OK')


def test_algebraic_x0_and_grad_loss_equivalence():
    torch.manual_seed(11)
    pipe = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=False, x0_weight=0.25, grad_weight=0.15))
    pipe.load_diffusion_model()
    pipe.transformer.eval()

    B, C, H, W = 2, 4, 8, 8
    x0 = torch.randn(B, C, H, W)
    cond = torch.randn(B, 5, 32)
    cond_m = torch.ones(B, 5, dtype=torch.bool)

    torch.manual_seed(99)
    features, (target, mask) = pipe.prepare_inputs(
        {'latents': x0, 'prompt_embeds': cond, 'prompt_mask': cond_m, 'mask': None},
        timestep_quantile=0.4,
    )
    noisy_latents, t, _, _ = features
    layers = pipe.to_layers()
    cur = features
    for layer in layers:
        cur = layer(cur)
    v_pred_4d = cur

    loss_fn = pipe.get_loss_fn()
    pipe_loss = loss_fn(v_pred_4d, (target, mask))

    # Compare directly with UnifiedFlowDiT.rectified_flow_loss on the exact same (x0, noise, t)
    noise = target + x0
    x0_tok, gh, gw = _patchify_4d(x0, 2)
    noise_tok, _, _ = _patchify_4d(noise, 2)
    ref = pipe.transformer.rectified_flow_loss(
        x0_tok, gh, gw, cond=cond, cond_valid_mask=cond_m, find_enabled=False,
        t=t, noise=noise_tok, x0_weight=0.25, grad_weight=0.15, patch_size=2,
    )['loss']

    diff = abs(pipe_loss.item() - ref.item())
    assert diff < 1e-5, f'Loss mismatch: pipe={pipe_loss.item()} vs ref={ref.item()} (diff={diff})'
    print(f'test_algebraic_x0_and_grad_loss_equivalence OK (diff={diff:.2e})')


def test_param_groups_original_names_and_dual_muon_adam_step():
    pipe = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=True, with_mask_expert=True))
    pipe.config['model']['trunk_lr'] = 0.0  # freeze trunk, train bridge + face mask expert only!
    pipe.load_diffusion_model()

    # Every parameter must carry original_name
    for name, p in pipe.transformer.named_parameters():
        assert getattr(p, 'original_name', None) == name

    groups = pipe.get_param_groups(list(pipe.transformer.parameters()))
    # Verify trunk was frozen while mask_expert & cond_bridge stayed trainable
    assert not pipe.transformer.patch_in.weight.requires_grad
    assert pipe.transformer.mask_experts['face']['3'].q_proj.weight.requires_grad
    assert pipe.transformer.mask_experts['face']['3'].out_proj.weight.requires_grad

    # Verify out_proj went to muon=False and q_proj went to muon=True, with wd=0
    muon_ids = {id(p) for g in groups if g['muon'] for p in g['params']}
    adam_ids = {id(p) for g in groups if not g['muon'] for p in g['params']}
    assert id(pipe.transformer.mask_experts['face']['3'].q_proj.weight) in muon_ids
    assert id(pipe.transformer.mask_experts['face']['3'].out_proj.weight) in adam_ids

    # Verify DualMuonAdamOptimizer steps cleanly + integrates with PyTorch CosineAnnealingLR + PostHocEMA
    opt = DualMuonAdamOptimizer(groups, lr=2e-4, muon_lr=6e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-6)
    phema = PostHocEMA([(p.original_name, p) for p in pipe.transformer.parameters() if p.requires_grad])

    for p in pipe.transformer.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p) * 0.01
    opt.step()
    sched.step()
    phema.update()
    assert phema.step_count == 1
    # At k=1, beta=0 -> pHEMA shadow equals live weights identically
    sd_g8 = phema.state_dict_for_gamma(8.0)
    for p in pipe.transformer.parameters():
        if p.requires_grad:
            assert torch.allclose(sd_g8[p.original_name], p.detach().float())

    # Verify save_model writes model.safetensors + config.json
    with tempfile.TemporaryDirectory() as td:
        sd = {p.original_name: p.detach().cpu() for p in pipe.transformer.parameters()}
        pipe.save_model(Path(td), sd)
        assert (Path(td) / 'model.safetensors').exists()
        assert (Path(td) / 'config.json').exists()
    print('test_param_groups_original_names_and_dual_muon_adam_step OK')


def test_step1_grad_parity_fp32_vs_bf16_comms_and_muon_scale():
    """Verify Claude's step-1 parity gate: 1-card grad_accum=4 vs 4-card DDP average.

    With fp32 communication reduction, the gradient and DualMuonAdamOptimizer step-1
    update match to fp32 reduction order (~1e-6); under bf16-truncated comms the gap
    measurably exceeds 1e-4, proving the gate can fail when comms are degraded.
    """
    torch.manual_seed(123)
    base_pipe = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=False, with_mask_expert=False, x0_weight=0.25, grad_weight=0.15))
    base_pipe.load_diffusion_model()
    init_sd = {k: v.clone() for k, v in base_pipe.transformer.state_dict().items()}

    # Build 4 distinct micro-batches (identical across 1-card accum=4 and 4-card DDP)
    mbs = []
    for k in range(4):
        torch.manual_seed(1000 + k)
        x0 = torch.randn(2, 4, 8, 8)
        cond = torch.randn(2, 5, 32)
        cond_m = torch.ones(2, 5, dtype=torch.bool)
        features, label = base_pipe.prepare_inputs(
            {'latents': x0, 'prompt_embeds': cond, 'prompt_mask': cond_m, 'mask': None},
            timestep_quantile=(k + 0.5) / 4.0,
        )
        mbs.append((features, label))

    def _run_one_card_accum():
        p = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=False, with_mask_expert=False, x0_weight=0.25, grad_weight=0.15))
        p.load_diffusion_model()
        p.transformer.load_state_dict(init_sd)
        p.transformer.train()
        layers = p.to_layers()
        loss_fn = p.get_loss_fn()
        for feat, lbl in mbs:
            cur = feat
            for layer in layers:
                cur = layer(cur)
            (loss_fn(cur, lbl) / 4.0).backward()
        grads = {n: param.grad.detach().clone() for n, param in p.transformer.named_parameters() if param.grad is not None}
        groups = p.get_param_groups(list(p.transformer.parameters()))
        opt = DualMuonAdamOptimizer(groups, lr=2e-4, muon_lr=6e-4, weight_decay=0.0)
        opt.step()
        post_sd = {n: param.detach().clone() for n, param in p.transformer.named_parameters()}
        return grads, post_sd

    def _run_four_card_ddp(comms_bf16: bool):
        per_rank_grads = []
        for feat, lbl in mbs:
            p = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=False, with_mask_expert=False, x0_weight=0.25, grad_weight=0.15))
            p.load_diffusion_model()
            p.transformer.load_state_dict(init_sd)
            p.transformer.train()
            layers = p.to_layers()
            loss_fn = p.get_loss_fn()
            cur = feat
            for layer in layers:
                cur = layer(cur)
            loss_fn(cur, lbl).backward()
            gdict = {}
            for n, param in p.transformer.named_parameters():
                if param.grad is not None:
                    g = param.grad.detach().clone()
                    gdict[n] = g.to(torch.bfloat16).float() if comms_bf16 else g
            per_rank_grads.append(gdict)
        # All-reduce mean across 4 ranks
        avg_grads = {}
        for n in per_rank_grads[0]:
            s = sum(rg[n] for rg in per_rank_grads) / 4.0
            avg_grads[n] = s.to(torch.bfloat16).float() if comms_bf16 else s
        p = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=False, with_mask_expert=False, x0_weight=0.25, grad_weight=0.15))
        p.load_diffusion_model()
        p.transformer.load_state_dict(init_sd)
        for n, param in p.transformer.named_parameters():
            if n in avg_grads:
                param.grad = avg_grads[n].clone()
        groups = p.get_param_groups(list(p.transformer.parameters()))
        opt = DualMuonAdamOptimizer(groups, lr=2e-4, muon_lr=6e-4, weight_decay=0.0)
        opt.step()
        post_sd = {n: param.detach().clone() for n, param in p.transformer.named_parameters()}
        return avg_grads, post_sd

    g_1c, w_1c = _run_one_card_accum()
    g_4c_fp32, w_4c_fp32 = _run_four_card_ddp(comms_bf16=False)
    g_4c_bf16, _ = _run_four_card_ddp(comms_bf16=True)

    max_g_diff_fp32 = max((g_1c[n] - g_4c_fp32[n]).abs().max().item() for n in g_1c)
    max_g_diff_bf16 = max((g_1c[n] - g_4c_bf16[n]).abs().max().item() for n in g_1c)
    max_w_diff_fp32 = max((w_1c[n] - w_4c_fp32[n]).abs().max().item() for n in w_1c)

    assert max_g_diff_fp32 < 1e-5, f'fp32 step-1 grad drift too high: {max_g_diff_fp32}'
    assert max_w_diff_fp32 < 1e-5, f'fp32 step-1 DualMuonAdam weight drift too high: {max_w_diff_fp32}'
    assert max_g_diff_bf16 > max_g_diff_fp32 * 100.0, (
        f'Expected bf16 comms degradation to be clearly visible vs fp32 ({max_g_diff_bf16} vs {max_g_diff_fp32})'
    )
    print(
        f'test_step1_grad_parity_fp32_vs_bf16_comms_and_muon_scale OK '
        f'(fp32_grad_diff={max_g_diff_fp32:.2e}, fp32_step1_w_diff={max_w_diff_fp32:.2e}, bf16_grad_diff={max_g_diff_bf16:.2e})'
    )


def test_preview_sampling_and_dummy_offloader_safe():
    """Verify [samples] preview midpoint sampler + DummyOffloader block-swap hooks work cleanly."""
    pipe = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=True, with_mask_expert=False))
    pipe.load_diffusion_model()
    pipe.prepare_block_swap_inference(disable_block_swap=True)
    pipe.prepare_block_swap_training()

    layers = pipe.to_layers()
    def _pipe_fwd(inp):
        cur = inp
        for layer in layers:
            cur = layer(cur)
        return cur
    pipe.pipeline_model = _pipe_fwd

    class _DummyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
        def decode(self, z):
            b, _, h, w = z.shape
            out = torch.zeros((b, 3, h * 8, w * 8), device=z.device, dtype=torch.float32)
            return types.SimpleNamespace(sample=out)

    pipe.vae = _DummyVAE()
    pipe.set_sample_schedule(steps=2, shift=2.5)
    c = (torch.randn(1, 6, 32, dtype=torch.bfloat16), torch.ones(1, 6, dtype=torch.bool))
    u = (torch.zeros(1, 6, 32, dtype=torch.bfloat16), torch.ones(1, 6, dtype=torch.bool))
    gen = torch.Generator(device='cpu').manual_seed(42)
    img = pipe.sample(w=64, h=64, conds=c, unconds=u, cfg=4.0, generator=gen, show_progress=False)
    assert img.shape == (64, 64, 3), f'Unexpected preview shape: {img.shape}'
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
    print('test_preview_sampling_and_dummy_offloader_safe OK')


def test_parity_rng_invariant_across_world_size_ga_and_mbs():
    """Verify deterministic_parity_rng produces bit-identical (uncond, t, noise, target) per sample
    across 1-GPU GA=4, 2-GPU DDP GA=2, 4-GPU DDP GA=1, and 4-GPU DDP GA=2 (mbs=2).
    """
    from utils import dataset as ds_mod
    from utils.dataset import ConcatenatedBatchedDataset, Dataset, split_batch

    class _DummySizeBucket:
        def __init__(self, n=32):
            self.size_bucket = (64, 64, 1)
            self._n = n
            torch.manual_seed(7)
            self._latents = [torch.randn(4, 8, 8) for _ in range(n)]
            self._conds = [torch.randn(5, 32) for _ in range(n)]
            self._uncond = torch.zeros(5, 32)

        def __len__(self):
            return self._n

        def __getitem__(self, idx, parity_uncond_u=None):
            use_uncond = ds_mod.UNCOND_FRACTION > 0 and (
                float(parity_uncond_u) < ds_mod.UNCOND_FRACTION
                if parity_uncond_u is not None
                else False
            )
            return {
                'latents': self._latents[idx],
                'prompt_embeds': self._uncond if use_uncond else self._conds[idx],
                'prompt_mask': torch.ones(5, dtype=torch.bool),
                'mask': None,
                'mask_face': torch.ones(8, 8) if (idx % 2 == 0) else None,
                'caption': '' if use_uncond else f'cap_{idx}',
            }

    old_uf = ds_mod.UNCOND_FRACTION
    ds_mod.UNCOND_FRACTION = 0.5
    try:
        cfg = _tiny_config(with_bridge=False, with_mask_expert=False)
        cfg['deterministic_parity_rng'] = True
        cfg['seed'] = 42
        pipe = UnifiedFlowDiTPipeline(cfg)
        pipe.load_diffusion_model()
        dummy_sb = _DummySizeBucket(n=32)

        def _collect_global_step(dp_world: int, ga: int, epoch: int):
            gbs = 16
            all_noisy, all_t, all_tgt, all_caps, all_fmasks = [], [], [], [], []
            for rank in range(dp_world):
                cbd = ConcatenatedBatchedDataset([dummy_sb])
                cbd.post_init(
                    {None: gbs}, {None: gbs},
                    data_parallel_rank=rank,
                    data_parallel_world_size=dp_world,
                    scene_batch_mode='legacy',
                    base_seed=0,
                    bucket_id=0,
                    parity_rng_seed=42,
                )
                cbd.parity_epoch = epoch
                raw_items = cbd[0]
                batch = Dataset._collate(None, raw_items)
                # Verify mask_face missing entries zero-filled (never ones!)
                assert batch['mask_face'] is not None
                batch['_parity_epoch'] = epoch
                features, label = pipe.prepare_inputs(batch, timestep_quantile=None)
                mbs = split_batch((features, label), ga)
                for feat_mb, lbl_mb in mbs:
                    all_noisy.append(feat_mb[0])
                    all_t.append(feat_mb[1])
                    all_tgt.append(lbl_mb[0])
                all_caps.extend(batch['caption'])
                all_fmasks.append(batch['mask_face'])
            return (
                torch.cat(all_noisy, dim=0),
                torch.cat(all_t, dim=0),
                torch.cat(all_tgt, dim=0),
                all_caps,
                torch.cat(all_fmasks, dim=0),
            )

        ref_e1 = _collect_global_step(dp_world=1, ga=4, epoch=1)
        for dp_w, ga in [(2, 2), (4, 1), (4, 2), (1, 16)]:
            cur = _collect_global_step(dp_world=dp_w, ga=ga, epoch=1)
            assert torch.equal(cur[0], ref_e1[0]), f'noisy_latents mismatch for dp={dp_w}, ga={ga}'
            assert torch.equal(cur[1], ref_e1[1]), f't mismatch for dp={dp_w}, ga={ga}'
            assert torch.equal(cur[2], ref_e1[2]), f'target mismatch for dp={dp_w}, ga={ga}'
            assert cur[3] == ref_e1[3], f'uncond caption dropout mismatch for dp={dp_w}, ga={ga}'
            assert torch.equal(cur[4], ref_e1[4]), f'mask_face collation mismatch for dp={dp_w}, ga={ga}'

        # Epoch 2 must produce a fresh draw that ALSO matches bit-for-bit across 1-GPU GA=4 vs 4-GPU DDP
        ref_e2 = _collect_global_step(dp_world=1, ga=4, epoch=2)
        ddp_e2 = _collect_global_step(dp_world=4, ga=1, epoch=2)
        assert not torch.equal(ref_e2[1], ref_e1[1]), 'Epoch 2 should advance timestep RNG'
        assert torch.equal(ref_e2[0], ddp_e2[0]) and torch.equal(ref_e2[1], ddp_e2[1])
        assert ref_e2[3] == ddp_e2[3]
    finally:
        ds_mod.UNCOND_FRACTION = old_uf
    print('test_parity_rng_invariant_across_world_size_ga_and_mbs OK')


def test_mask_expert_1gpu_ga4_vs_4gpu_ddp_empty_mask_ranks_and_bundle_parity():
    """Verify multi-step (3 steps) 1-GPU GA=4 vs 4-GPU DDP parity WITH attached Mask-Experts
    (face + body), MaskGovernedFlowLoss(per_sample_domain_norm=True), DualMuonAdamOptimizer,
    and 2 of 4 ranks receiving ALL-ZERO face masks (ddp zero-touch + no gradient dilution).
    """
    from geofractal.model.unified_flow_dit import load_mask_expert_bundle

    def _me_cfg():
        cfg = _tiny_config(with_bridge=False, with_mask_expert=False, x0_weight=0.25, grad_weight=0.15)
        cfg['deterministic_parity_rng'] = True
        cfg['seed'] = 99
        cfg['model']['trunk_lr'] = 0.0  # freeze trunk, train face + body experts only
        cfg['model']['mask_expert_dtype'] = 'float32'
        cfg['model']['use_mask_governed_loss'] = True
        cfg['model']['mask_loss_per_sample_norm'] = True
        cfg['model']['mask_loss_min_domain_tokens'] = 4.0
        cfg['model']['mask_loss_domain_weights'] = {'face': 2.0, 'body': 1.5}
        cfg['model']['mask_experts'] = [
            {'name': 'face', 'mask_domain': 'face', 'layer_indices': [2, 3], 'halo_min_tokens': 2, 'halo_radius': 1},
            {'name': 'body', 'mask_domain': 'body', 'layer_indices': [2, 3], 'halo_min_tokens': 0},
        ]
        return cfg

    torch.manual_seed(321)
    base_pipe = UnifiedFlowDiTPipeline(_me_cfg())
    base_pipe.load_diffusion_model()
    init_sd = {k: v.clone() for k, v in base_pipe.transformer.state_dict().items()}

    # Build 3 steps x 4 microbatches (B=2 per microbatch -> global B=8 per step)
    # Ranks 2 & 3 have ZERO face pixels (and Rank 3 has ZERO body pixels too!)
    step_batches = []
    for step_idx in range(3):
        mbs = []
        for rank in range(4):
            torch.manual_seed(5000 + step_idx * 10 + rank)
            x0 = torch.randn(2, 4, 8, 8)
            cond = torch.randn(2, 5, 32)
            cond_m = torch.ones(2, 5, dtype=torch.bool)
            face_m = torch.zeros(2, 8, 8)
            body_m = torch.zeros(2, 8, 8)
            if rank == 0:
                face_m[0, 2:4, 2:4] = 1.0  # tiny 1-token face (triggers halo!)
                body_m[:, 1:6, 1:6] = 1.0
            elif rank == 1:
                face_m[:, 1:5, 1:5] = 1.0  # large face
                body_m[:, 0:7, 0:7] = 1.0
            elif rank == 2:
                # empty face on rank 2!
                body_m[0, 2:6, 2:6] = 1.0
            # rank 3: empty face AND empty body!
            slots = torch.tensor([step_idx * 8 + rank * 2, step_idx * 8 + rank * 2 + 1], dtype=torch.int64)
            mbs.append({
                'latents': x0,
                'prompt_embeds': cond,
                'prompt_mask': cond_m,
                'mask': None,
                'mask_face': face_m,
                'mask_body': body_m,
                '_parity_slot': slots,
                '_parity_epoch': 1,
            })
        step_batches.append(mbs)

    def _run_1gpu_ga4():
        p = UnifiedFlowDiTPipeline(_me_cfg())
        p.load_diffusion_model()
        p.transformer.load_state_dict(init_sd)
        p.transformer.train()
        groups = p.get_param_groups(list(p.transformer.parameters()))
        opt = DualMuonAdamOptimizer(groups, lr=2e-4, muon_lr=6e-4, weight_decay=0.0)
        layers = p.to_layers()
        loss_fn = p.get_loss_fn()
        losses = []
        for mbs in step_batches:
            opt.zero_grad()
            step_loss = 0.0
            for raw_mb in mbs:
                feat, lbl = p.prepare_inputs(raw_mb)
                cur = feat
                for layer in layers:
                    cur = layer(cur)
                l = loss_fn(cur, lbl)
                (l / 4.0).backward()
                step_loss += float(l.item()) / 4.0
            opt.step()
            losses.append(step_loss)
        return p, losses

    def _run_4gpu_ddp():
        # Maintain 4 independent rank replicas synchronized via exact fp32 all-reduce mean
        ranks = []
        for _ in range(4):
            p = UnifiedFlowDiTPipeline(_me_cfg())
            p.load_diffusion_model()
            p.transformer.load_state_dict(init_sd)
            p.transformer.train()
            groups = p.get_param_groups(list(p.transformer.parameters()))
            opt = DualMuonAdamOptimizer(groups, lr=2e-4, muon_lr=6e-4, weight_decay=0.0)
            ranks.append((p, opt, p.to_layers(), p.get_loss_fn()))
        losses = []
        for mbs in step_batches:
            rank_losses = []
            for r, (p, opt, layers, loss_fn) in enumerate(ranks):
                opt.zero_grad()
                feat, lbl = p.prepare_inputs(mbs[r])
                cur = feat
                for layer in layers:
                    cur = layer(cur)
                l = loss_fn(cur, lbl)
                l.backward()
                # Every trainable param on EVERY rank (including empty-mask ranks 2 & 3!) MUST have non-None grad!
                for name, param in p.transformer.named_parameters():
                    if param.requires_grad:
                        assert param.grad is not None, f'Rank {r} missing grad on {name}!'
                # Verify empty-mask ranks 2 & 3 produced exact 0.0 local grad on face expert
                if r in (2, 3):
                    for name, param in p.transformer.mask_experts['face'].named_parameters():
                        assert param.grad.abs().max().item() == 0.0, f'Rank {r} leaked non-zero face grad on {name}'
                rank_losses.append(float(l.item()))
            # Exact fp32 all-reduce mean across all 4 ranks
            trainable_names = [n for n, param in ranks[0][0].transformer.named_parameters() if param.requires_grad]
            for name in trainable_names:
                avg_g = sum(dict(r_p.transformer.named_parameters())[name].grad.float() for r_p, _, _, _ in ranks) / 4.0
                for r_p, _, _, _ in ranks:
                    dict(r_p.transformer.named_parameters())[name].grad.copy_(avg_g)
            for _, opt, _, _ in ranks:
                opt.step()
            losses.append(sum(rank_losses) / 4.0)
        return ranks[0][0], losses

    p_1g, losses_1g = _run_1gpu_ga4()
    p_4g, losses_4g = _run_4gpu_ddp()

    for s_idx, (l1, l4) in enumerate(zip(losses_1g, losses_4g)):
        assert abs(l1 - l4) < 1e-5, f'Step {s_idx+1} loss mismatch: 1g={l1} vs 4g={l4}'

    # Verify post-3-step parameter parity across all face + body expert weights
    max_w_diff = 0.0
    for name, p1 in p_1g.transformer.named_parameters():
        p4 = dict(p_4g.transformer.named_parameters())[name]
        max_w_diff = max(max_w_diff, (p1.detach() - p4.detach()).abs().max().item())
    assert max_w_diff < 1e-5, f'3-step Mask-Expert DDP weight drift too high: {max_w_diff}'

    # Verify save_mask_experts -> load_mask_expert_bundle roundtrip & 0.0 outside-mask write!
    with tempfile.TemporaryDirectory() as td:
        out_dirs = p_4g.save_mask_experts(Path(td))
        assert len(out_dirs) == 2
        fresh = UnifiedFlowDiTPipeline(_tiny_config(with_bridge=False, with_mask_expert=False))
        fresh.load_diffusion_model()
        trunk_sd = {k: v for k, v in init_sd.items() if not k.startswith('mask_experts.')}
        fresh.transformer.load_state_dict(trunk_sd, strict=True)
        for d in out_dirs:
            load_mask_expert_bundle(fresh.transformer, d, verify_trunk=True, verify_sha256=True)
        for ename in ('face', 'body'):
            for k, v in p_4g.transformer.mask_experts[ename].state_dict().items():
                assert torch.equal(v, fresh.transformer.mask_experts[ename].state_dict()[k])

    print(
        f'test_mask_expert_1gpu_ga4_vs_4gpu_ddp_empty_mask_ranks_and_bundle_parity OK '
        f'(3-step max_loss_gap={max(abs(a-b) for a,b in zip(losses_1g, losses_4g)):.2e}, '
        f'max_w_diff={max_w_diff:.2e})'
    )


def test_bfloat16_trunk_with_fp32_readout_and_mask_experts():
    """Verify model.dtype=bfloat16 keeps patch/time/final readout in float32 (no Float vs BFloat16 crash in FinalLayer)."""
    cfg = _tiny_config(with_bridge=False, with_mask_expert=False)
    cfg['model']['dtype'] = torch.bfloat16
    cfg['model']['autocast_dtype'] = torch.bfloat16
    cfg['model']['mask_expert_dtype'] = 'float32'
    cfg['model']['mask_experts'] = [
        {'name': 'face', 'mask_domain': 'face', 'layer_indices': [3], 'halo_min_tokens': 0}
    ]
    pipe = UnifiedFlowDiTPipeline(cfg)
    pipe.load_diffusion_model()
    assert pipe.transformer.final_ada.weight.dtype == torch.float32
    assert pipe.transformer.patch_out.weight.dtype == torch.float32
    assert pipe.transformer.patch_in.weight.dtype == torch.float32
    assert pipe.transformer.mask_experts['face']['3'].out_proj.weight.dtype == torch.float32
    assert pipe.transformer.blocks[0].qkv.weight.dtype == torch.bfloat16

    # Verify FinalLayer executes cleanly even if its weights are manually cast to bfloat16
    layers = pipe.to_layers()
    final_layer = layers[-1]
    final_layer.final_ada.to(torch.bfloat16)
    final_layer.patch_out.to(torch.bfloat16)
    h_bf16 = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    t_bf16 = torch.randn(2, 64, dtype=torch.bfloat16)
    hw = torch.tensor([4, 4], dtype=torch.int64)
    out = final_layer((h_bf16, t_bf16, None, None, hw, None))
    assert out.dtype == torch.float32 and out.shape == (2, 4, 8, 8)
    print('test_bfloat16_trunk_with_fp32_readout_and_mask_experts OK')


def test_differential_muon_lrs_for_core_imprint3d():
    """Verify differential Muon LR scaling (trunk_lr=0.25x, imprint3d_lr=1.0x) & readout Adam isolation."""
    from geofractal.model.unified_flow_dit import CoreImprint3DConfig

    cfg = _tiny_config(with_bridge=False, with_mask_expert=False)
    cfg['optimizer'] = {'type': 'muon_adam_readout', 'lr': 2e-4, 'muon_lr': 6e-4, 'weight_decay': 0.0}
    cfg['model']['trunk_lr'] = 5e-5
    cfg['model']['imprint3d_lr'] = 2e-4
    pipe = UnifiedFlowDiTPipeline(cfg)
    pipe.load_diffusion_model()
    pipe.transformer.attach_imprint3d(CoreImprint3DConfig(inner_dim=64, patch_size=2, encoder_layers=2))
    # Stamp original_name identically to pipeline_model registration
    for name, p in pipe.transformer.named_parameters():
        p.original_name = name

    groups = pipe.get_param_groups(list(pipe.transformer.parameters()))
    seen = {(round(g['lr'], 8), bool(g['muon']), float(g['weight_decay'])) for g in groups}
    # Expected 4 distinct buckets: trunk Adam (5e-5), trunk Muon (1.5e-4), imprint3d Adam (2e-4), imprint3d Muon (6e-4)
    assert (5e-5, False, 0.0) in seen, f'Missing trunk Adam 5e-5 in {seen}'
    assert (1.5e-4, True, 0.0) in seen, f'Missing trunk Muon 1.5e-4 in {seen}'
    assert (2e-4, False, 0.0) in seen, f'Missing imprint3d Adam 2e-4 in {seen}'
    assert (6e-4, True, 0.0) in seen, f'Missing imprint3d Muon 6e-4 in {seen}'
    # Confirm zero out_proj / head / time_looseness_mod tensors entered Muon groups!
    for g in groups:
        if g['muon']:
            for p in g['params']:
                nm = getattr(p, 'original_name', '').lower()
                assert not nm.endswith('.out_proj.weight'), f'Readout leaked into Muon: {nm}'
                assert not nm.endswith('.head.weight'), f'Head leaked into Muon: {nm}'
                assert 'time_looseness_mod' not in nm, f'Modulation leaked into Muon: {nm}'
    print('test_differential_muon_lrs_for_core_imprint3d OK')


def test_differential_muon_lrs_for_scene_blob_bridge():
    """Verify differential Muon LR scaling for ZeroBornSceneBlobBridge + Scene + CoreImprint3D."""
    from geofractal.model.unified_flow_dit import (
        CoreImprint3DConfig,
        LuciaSceneDocumentEncoderConfig,
        SceneBlobBridgeConfig,
    )

    cfg = _tiny_config(with_bridge=True, with_mask_expert=False)
    cfg['optimizer'] = {'type': 'muon_adam_readout', 'lr': 2e-4, 'muon_lr': 6e-4, 'weight_decay': 0.0}
    cfg['model']['trunk_lr'] = 5e-5
    cfg['model']['imprint3d_lr'] = 2e-4
    cfg['model']['scene_lr'] = 1.5e-4
    cfg['model']['coop_lr'] = 2.5e-4
    pipe = UnifiedFlowDiTPipeline(cfg)
    pipe.load_diffusion_model()
    pipe.transformer.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=32, scene_dim=64, num_layers=1, num_heads=4)
    )
    pipe.transformer.attach_imprint3d(CoreImprint3DConfig(inner_dim=64, patch_size=2, encoder_layers=1))
    pipe.transformer.attach_scene_blob_bridge(
        SceneBlobBridgeConfig(imprint3d_dim=64, scene_dim=64, num_heads=4, max_clusters=4)
    )
    for name, p in pipe.transformer.named_parameters():
        p.original_name = name

    groups = pipe.get_param_groups(list(pipe.transformer.parameters()))
    seen = {(round(g['lr'], 8), bool(g['muon']), float(g['weight_decay'])) for g in groups}
    assert (2.5e-4, False, 0.0) in seen, f'Missing coop Adam 2.5e-4 in {seen}'
    assert (7.5e-4, True, 0.0) in seen, f'Missing coop Muon 7.5e-4 in {seen}'
    assert (1.5e-4, False, 0.0) in seen, f'Missing scene Adam 1.5e-4 in {seen}'
    assert (4.5e-4, True, 0.0) in seen, f'Missing scene Muon 4.5e-4 in {seen}'
    for g in groups:
        if g['muon']:
            for p in g['params']:
                nm = getattr(p, 'original_name', '').lower()
                assert not nm.endswith('.s2b_out_proj.weight'), f's2b_out_proj leaked into Muon: {nm}'
                assert not nm.endswith('.b2s_out_proj.weight'), f'b2s_out_proj leaked into Muon: {nm}'
                assert not nm.endswith('.b2s_global_proj.weight'), f'b2s_global_proj leaked into Muon: {nm}'
                assert not nm.endswith('.s2b_film.weight'), f's2b_film leaked into Muon: {nm}'
                assert '.slot_geom_proj.' not in nm, f'slot_geom_proj leaked into Muon: {nm}'
    print('test_differential_muon_lrs_for_scene_blob_bridge OK')


def test_autoload_v2_imprint3d_and_scene_blob_bridge_checkpoint():
    """Verify load_diffusion_model auto-attaches CoreImprint3D + ZeroBornSceneBlobBridge from V2 bundles."""
    from geofractal.model.unified_flow_dit import (
        CoreImprint3DConfig,
        SceneBlobBridgeConfig,
        UnifiedFlowDiT,
        UnifiedFlowDiTConfig,
        export_hf_automodel,
    )

    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=16, hidden_dim=64, cond_dim=32, num_layers=4, num_heads=4,
        mlp_ratio=2.0, phase_pairs=8, layer_modes=('chordal', 'softmax', 'chordal', 'softmax'),
        find_layers=(1, 3), flow_shift=3.1,
    )
    src = UnifiedFlowDiT(dit_cfg)
    src.attach_cond_bridge(bridge_dim=64, num_layers=1, num_heads=4, mlp_ratio=2.0)
    src.attach_imprint3d(CoreImprint3DConfig(in_channels=16, inner_dim=32, patch_size=2, encoder_layers=1))
    src.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=32, attn_dim=32, num_heads=4, max_clusters=4))
    with torch.no_grad():
        src.scene_blob_bridge.s2b_out_proj.weight.fill_(0.05)

    with tempfile.TemporaryDirectory() as td:
        export_hf_automodel(src, Path(td), grid_size=4, patch_side=2, latent_channels=4, latent_patch_size=2)
        cfg = {
            'model': {
                'type': 'unified_flow_dit',
                'pretrained_path': td,
                'dtype': torch.float32,
                'autocast_dtype': torch.float32,
                'load_vae': False,
                'load_text_encoder': False,
                'strict_load': True,
            },
            'optimizer': {'type': 'muon_adam_readout', 'lr': 1e-4, 'muon_lr': 3e-4, 'weight_decay': 0.0},
        }
        pipe = UnifiedFlowDiTPipeline(cfg)
        pipe.load_diffusion_model()
        assert pipe.transformer.has_imprint3d, 'imprint3d was not auto-attached!'
        assert pipe.transformer.has_scene_blob_bridge, 'scene_blob_bridge was not auto-attached!'
        assert torch.allclose(
            pipe.transformer.scene_blob_bridge.s2b_out_proj.weight,
            src.scene_blob_bridge.s2b_out_proj.weight,
        )
    print('test_autoload_v2_imprint3d_and_scene_blob_bridge_checkpoint OK')


ALL = [
    test_to_layers_matches_unified_flow_dit_forward_square_and_rect,
    test_algebraic_x0_and_grad_loss_equivalence,
    test_param_groups_original_names_and_dual_muon_adam_step,
    test_step1_grad_parity_fp32_vs_bf16_comms_and_muon_scale,
    test_preview_sampling_and_dummy_offloader_safe,
    test_parity_rng_invariant_across_world_size_ga_and_mbs,
    test_mask_expert_1gpu_ga4_vs_4gpu_ddp_empty_mask_ranks_and_bundle_parity,
    test_bfloat16_trunk_with_fp32_readout_and_mask_experts,
    test_differential_muon_lrs_for_core_imprint3d,
    test_differential_muon_lrs_for_scene_blob_bridge,
    test_autoload_v2_imprint3d_and_scene_blob_bridge_checkpoint,
]

if __name__ == '__main__':
    for fn in ALL:
        fn()
    print(f'\nAll {len(ALL)} unified_flow_dit tests passed.')
