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
    for name in ('peft', 'accelerate', 'imageio', 'diffusers', 'torchvision'):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                m = types.ModuleType(name)
                if name == 'imageio':
                    m.config = types.SimpleNamespace(video_extensions=[])
                elif name == 'diffusers':
                    m.FlowMatchEulerDiscreteScheduler = lambda *a, **k: types.SimpleNamespace(
                        args=a, kwargs=k, set_timesteps=lambda *sa, **sk: None
                    )
                elif name == 'torchvision':
                    m.transforms = types.ModuleType('torchvision.transforms')
                    m.transforms.InterpolationMode = types.SimpleNamespace(BICUBIC=None, BILINEAR=None, LANCZOS=None)
                    m.transforms.functional = types.ModuleType('torchvision.transforms.functional')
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


ALL = [
    test_to_layers_matches_unified_flow_dit_forward_square_and_rect,
    test_algebraic_x0_and_grad_loss_equivalence,
    test_param_groups_original_names_and_dual_muon_adam_step,
    test_step1_grad_parity_fp32_vs_bf16_comms_and_muon_scale,
    test_preview_sampling_and_dummy_offloader_safe,
]

if __name__ == '__main__':
    for fn in ALL:
        fn()
    print(f'\nAll {len(ALL)} unified_flow_dit tests passed.')
