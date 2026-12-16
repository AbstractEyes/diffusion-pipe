"""Unit & parity tests for Lever 3 (IDF Token-Weighted Gradient Balancer) and Lever 4 (Flow-Form Masked Abstention)."""

from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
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

import pytest
import torch

from utils.bucket_manifest import load_bucket_manifest
from utils.token_weight_balancer import (
    build_idf_weighted_manifest,
    compute_idf_sample_weights,
    evaluate_rarity_quintile_gate,
    score_eval_rarity_quintiles,
    summarize_losses_by_rarity_band,
)


def _make_corpus():
    keys = [f"img_{i:03d}" for i in range(20)]
    captions = [
        # Common captions (repeated high-frequency words)
        "a brown dog standing on green grass in a sunny park",
        "a brown dog running on green grass in a sunny park",
        "a white dog sitting on green grass in a sunny park",
        "a black dog walking on green grass in a sunny park",
        "a brown dog playing on green grass in a sunny park",
        "a brown cat sitting on green grass in a sunny park",
        "a white cat resting on green grass in a sunny park",
        "a brown dog standing near green grass in a park",
        "a black cat sitting on green grass in a park",
        "a dog standing on green grass in a sunny park",
        # Mid captions
        "a red bicycle parked beside a stone brick wall",
        "a blue bicycle parked beside a wooden fence",
        "a silver train crossing an iron railway bridge",
        "a yellow tram moving along a cobblestone street",
        "a sailboat gliding across calm turquoise harbor water",
        # Rare captions (unique low-frequency domain vocabulary)
        "an iridescent pangolin curling beneath bioluminescent stalactites",
        "a brass astrolabe resting atop parchment cartography",
        "a glassblower shaping molten cobalt amphora inside crucible furnace",
        "a vintage harpsichord adorned with gilded baroque marquetry",
        "an origami cranes constellation suspended beneath origami chandelier",
    ]
    return keys, captions


def test_idf_token_weight_balancer_formulas_and_shuffled_control(tmp_path: Path):
    keys, captions = _make_corpus()

    res_b0 = compute_idf_sample_weights(keys, captions, beta=0.0, control_mode="true")
    assert all(w == pytest.approx(1.0) for w in res_b0.weights_by_key.values())

    res_b05 = compute_idf_sample_weights(keys, captions, beta=0.5, w_min=0.25, w_max=4.0, control_mode="true")
    res_b10 = compute_idf_sample_weights(keys, captions, beta=1.0, w_min=0.25, w_max=4.0, control_mode="true")
    res_shuf = compute_idf_sample_weights(
        keys, captions, beta=0.5, w_min=0.25, w_max=4.0, control_mode="shuffled", shuffle_seed=123
    )

    # Exact global corpus mean == 1.0 (required for batch-size & DDP invariance)
    assert sum(res_b05.weights_by_key.values()) / len(keys) == pytest.approx(1.0, abs=1e-6)
    assert sum(res_b10.weights_by_key.values()) / len(keys) == pytest.approx(1.0, abs=1e-6)
    assert sum(res_shuf.weights_by_key.values()) / len(keys) == pytest.approx(1.0, abs=1e-6)

    # Rare captions strictly heavier than common captions
    common_w = sum(res_b05.weights_by_key[k] for k in keys[:5]) / 5.0
    rare_w = sum(res_b05.weights_by_key[k] for k in keys[-5:]) / 5.0
    assert rare_w > common_w * 1.35
    # beta=1.0 spreads weights wider than beta=0.5
    assert res_b10.stats["weight_std"] > res_b05.stats["weight_std"]

    # Shuffled control: EXACT same weight multiset, mean & std, but different row assignment!
    assert sorted(res_shuf.weights_by_key.values()) == pytest.approx(sorted(res_b05.weights_by_key.values()), abs=1e-12)
    assert res_shuf.stats["weight_std"] == pytest.approx(res_b05.stats["weight_std"], abs=1e-6)
    assert list(res_shuf.weights_by_key.values()) != list(res_b05.weights_by_key.values())

    # JSON & Parquet manifest round-trip through BucketManifest
    jp, _ = build_idf_weighted_manifest(keys, captions, tmp_path / "m.json", beta=0.5, control_mode="true")
    jm = load_bucket_manifest(jp)
    assert jm.has_sample_weights
    assert jm.repeats_for(keys[-1]) == 1
    assert jm.weight_for(keys[-1]) == pytest.approx(res_b05.weights_by_key[keys[-1]], abs=1e-6)
    assert jm.weight_for("unknown_key") == pytest.approx(1.0)

    pp, _ = build_idf_weighted_manifest(
        keys, captions, tmp_path / "m.parquet", beta=0.5, control_mode="shuffled", shuffle_seed=123
    )
    pm = load_bucket_manifest(pp)
    assert pm.has_sample_weights
    assert pm.repeats_for(keys[0]) == 1
    assert pm.weight_for(keys[0]) == pytest.approx(res_shuf.weights_by_key[keys[0]], abs=1e-6)


def test_rarity_quintile_gate_pass_and_fail_cases():
    keys, captions = _make_corpus()
    res = compute_idf_sample_weights(keys, captions, beta=0.5)
    eval_rows = score_eval_rarity_quintiles(captions, res.idf_table, res.mean_rarity, res.quintile_thresholds)
    assert any(r["band"] == "rare_fifth" for r in eval_rows)
    assert any(r["band"] == "common_fifth" for r in eval_rows)

    base_losses = [0.50] * len(captions)
    # Candidate improves rare_fifth by -0.05 without hurting common_fifth
    cand_losses = [0.45 if r["band"] == "rare_fifth" else 0.501 for r in eval_rows]
    # Shuffled control fails to move rare_fifth
    shuf_losses = [0.495 if r["band"] == "rare_fifth" else 0.502 for r in eval_rows]

    base_b = summarize_losses_by_rarity_band(base_losses, eval_rows)
    cand_b = summarize_losses_by_rarity_band(cand_losses, eval_rows)
    shuf_b = summarize_losses_by_rarity_band(shuf_losses, eval_rows)

    gate_ok = evaluate_rarity_quintile_gate(cand_b, base_b, noise_bar=0.01, shuffled_bands=shuf_b)
    assert gate_ok["passed"] is True

    # Fail case 1: common_fifth rises beyond noise_bar
    bad_common = dict(cand_b)
    bad_common["common_fifth"] = base_b["common_fifth"] + 0.03
    gate_bad_c = evaluate_rarity_quintile_gate(bad_common, base_b, noise_bar=0.01, shuffled_bands=shuf_b)
    assert gate_bad_c["passed"] is False

    # Fail case 2: shuffled improves rare_fifth just as much -> emphasis not rarity!
    gate_bad_s = evaluate_rarity_quintile_gate(cand_b, base_b, noise_bar=0.01, shuffled_bands=cand_b)
    assert gate_bad_s["passed"] is False
    assert gate_bad_s["beats_shuffled_beyond_bar"] is False


def _build_tiny_pipeline(
    *,
    with_mask_experts: bool = True,
    abstention_weight: float = 0.0,
    abstention_mode: str = "union",
    use_sample_weights: bool = True,
    pipeline_stages: int = 1,
):
    from models.unified_flow_dit import UnifiedFlowDiTPipeline

    mask_experts = (
        [
            {"name": "face", "mask_domain": "face", "layer_indices": [1, 2], "num_heads": 4, "halo_min_tokens": 0},
            {"name": "body", "mask_domain": "body", "layer_indices": [1, 2], "num_heads": 4, "halo_min_tokens": 0},
        ]
        if with_mask_experts
        else []
    )
    cfg = {
        "pipeline_stages": pipeline_stages,
        "seed": 7,
        "deterministic_parity_rng": True,
        "optimizer": {"type": "adamw", "lr": 1e-3, "weight_decay": 0.0},
        "model": {
            "type": "unified_flow_dit",
            "dtype": torch.float32,
            "transformer_dtype": torch.float32,
            "mask_expert_dtype": "float32",
            "load_vae": False,
            "load_text_encoder": False,
            "latent_channels": 4,
            "patch_size": 2,
            "x0_weight": 0.25,
            "grad_weight": 0.15,
            "shift": 2.5,
            "use_sample_weights": use_sample_weights,
            "abstention_weight": abstention_weight,
            "abstention_mode": abstention_mode,
            "mask_loss_domain_weights": {"face": 2.0, "body": 1.0} if with_mask_experts else {},
            "mask_loss_min_domain_tokens": 2.0,
            "mask_loss_per_sample_norm": True,
            "mask_experts": mask_experts,
            "dit_config": {
                "patch_dim": 16,
                "hidden_dim": 64,
                "cond_dim": 32,
                "num_layers": 4,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "phase_pairs": 8,
                "layer_modes": ("chordal", "softmax", "chordal", "softmax"),
                "find_layers": (1, 3),
                "flow_shift": 2.5,
            },
        },
    }
    torch.manual_seed(17)
    pipe = UnifiedFlowDiTPipeline(cfg)
    pipe.load_diffusion_model()
    # Fresh UnifiedFlowDiT uses AdaLN-Zero + zero patch_out; give small non-zero trunk weights
    # to simulate a real pretrained trunk so expert writes propagate through later attention blocks.
    with torch.no_grad():
        if pipe.transformer.patch_out.weight.abs().max().item() == 0.0:
            pipe.transformer.patch_out.weight.normal_(std=0.05)
        for blk in pipe.transformer.blocks:
            if hasattr(blk, "ada") and blk.ada.weight.abs().max().item() == 0.0:
                blk.ada.weight.normal_(std=0.05)
                if blk.ada.bias is not None:
                    blk.ada.bias.normal_(std=0.05)
    return pipe


def test_unified_flow_dit_plain_sample_weights_exact_split_parity():
    pipe = _build_tiny_pipeline(with_mask_experts=False, use_sample_weights=True)
    layers = pipe.to_layers()
    loss_fn = pipe.get_loss_fn()

    torch.manual_seed(3)
    B, C, H, W = 4, 4, 8, 8
    raw_inputs = {
        "latents": torch.randn(B, C, H, W),
        "prompt_embeds": torch.randn(B, 6, 32),
        "prompt_mask": torch.ones(B, 6, dtype=torch.bool),
        "sample_weight": torch.tensor([0.5, 0.75, 1.25, 1.5], dtype=torch.float32),
        "_parity_slot": torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        "_parity_epoch": 1,
    }
    features, label = pipe.prepare_inputs(raw_inputs)
    assert len(label) == 3

    def _run_splits(n_splits: int):
        for p in pipe.transformer.parameters():
            p.grad = None
        tot = 0.0
        chunk = B // n_splits
        for s in range(n_splits):
            sl = slice(s * chunk, (s + 1) * chunk)
            cur = tuple(f[sl] if torch.is_tensor(f) else f for f in features)
            for lyr in layers:
                cur = lyr(cur)
            lbl = tuple(x[sl] if torch.is_tensor(x) else x for x in label)
            l = loss_fn(cur, lbl) / float(n_splits)
            l.backward()
            tot += float(l.item())
        grads = {n: p.grad.detach().clone() for n, p in pipe.transformer.named_parameters() if p.grad is not None}
        return tot, grads

    l_full, g_full = _run_splits(1)
    l_two, g_two = _run_splits(2)
    l_four, g_four = _run_splits(4)
    assert abs(l_full - l_two) < 1e-5
    assert abs(l_full - l_four) < 1e-5
    for k in g_full:
        assert (g_full[k] - g_four[k]).abs().max().item() < 1e-5, f"grad mismatch on {k}"


@pytest.mark.parametrize("abst_mode", ["union", "per_member"])
def test_unified_flow_dit_abstention_and_sample_weights_exact_parity(abst_mode: str):
    pipe = _build_tiny_pipeline(
        with_mask_experts=True,
        abstention_weight=2.0,
        abstention_mode=abst_mode,
        use_sample_weights=True,
    )
    # Freeze trunk, train only mask experts, and give non-zero out_proj so propagated outside drift is active!
    for name, p in pipe.transformer.named_parameters():
        p.requires_grad_(name.startswith("mask_experts."))
    with torch.no_grad():
        for mod_map in pipe.transformer.mask_experts.values():
            for blk in mod_map.values():
                blk.out_proj.weight.normal_(std=0.05)

    layers = pipe.to_layers()
    loss_fn = pipe.get_loss_fn()

    torch.manual_seed(29)
    B, C, H, W = 4, 4, 8, 8
    face_m = torch.zeros(B, H, W)
    face_m[0, 2:4, 2:4] = 1.0
    face_m[2, 4:6, 4:6] = 1.0
    body_m = torch.zeros(B, H, W)
    body_m[0, 1:7, 1:7] = 1.0
    body_m[1, 2:6, 2:6] = 1.0
    body_m[2, 1:7, 1:7] = 1.0
    # Sample 3 has empty masks -> pure off-domain abstention row!

    raw_inputs = {
        "latents": torch.randn(B, C, H, W),
        "prompt_embeds": torch.randn(B, 6, 32),
        "prompt_mask": torch.ones(B, 6, dtype=torch.bool),
        "mask_face": face_m,
        "mask_body": body_m,
        "sample_weight": torch.tensor([0.5, 0.8, 1.2, 1.5], dtype=torch.float32),
        "_parity_slot": torch.tensor([100, 101, 102, 103], dtype=torch.int64),
        "_parity_epoch": 1,
    }
    features, label = pipe.prepare_inputs(raw_inputs)
    assert len(label) == 5

    def _run_splits(n_splits: int):
        for p in pipe.transformer.parameters():
            p.grad = None
        tot = 0.0
        chunk = B // n_splits
        for s in range(n_splits):
            sl = slice(s * chunk, (s + 1) * chunk)
            cur = tuple(f[sl] if torch.is_tensor(f) else f for f in features)
            for lyr in layers:
                cur = lyr(cur)
            lbl = tuple(x[sl] if torch.is_tensor(x) else x for x in label)
            l = loss_fn(cur, lbl) / float(n_splits)
            l.backward()
            tot += float(l.item())
        grads = {n: p.grad.detach().clone() for n, p in pipe.transformer.named_parameters() if p.grad is not None}
        return tot, grads

    l4, g4 = _run_splits(1)
    assert pipe.last_loss_metrics["abstention_loss"] > 0.0
    assert pipe.last_loss_metrics["outside_drift_l2"] > 0.0
    l2, g2 = _run_splits(2)
    l1, g1 = _run_splits(4)

    assert abs(l4 - l2) < 1e-5, f"{abst_mode} l4 vs l2: {l4} vs {l2}"
    assert abs(l4 - l1) < 1e-5, f"{abst_mode} l4 vs l1: {l4} vs {l1}"
    assert len(g4) > 0
    for k in g4:
        assert (g4[k] - g2[k]).abs().max().item() < 1e-5, f"{abst_mode} grad b4 vs b2 on {k}"
        assert (g4[k] - g1[k]).abs().max().item() < 1e-5, f"{abst_mode} grad b4 vs b1 on {k}"


def test_abstention_training_reduces_propagated_outside_drift():
    """Verify training with abstention_weight=2.0 actively shrinks propagated outside drift vs lambda=0."""
    torch.manual_seed(55)
    B, C, H, W = 2, 4, 8, 8
    face_m = torch.zeros(B, H, W)
    face_m[0, 2:4, 2:4] = 1.0
    body_m = torch.zeros(B, H, W)
    body_m[0, 1:7, 1:7] = 1.0
    raw_inputs = {
        "latents": torch.randn(B, C, H, W),
        "prompt_embeds": torch.randn(B, 6, 32),
        "prompt_mask": torch.ones(B, 6, dtype=torch.bool),
        "mask_face": face_m,
        "mask_body": body_m,
        "_parity_slot": torch.tensor([1, 2], dtype=torch.int64),
        "_parity_epoch": 1,
    }

    def _train_drift(lam: float) -> float:
        pipe = _build_tiny_pipeline(with_mask_experts=True, abstention_weight=lam, abstention_mode="union")
        for name, p in pipe.transformer.named_parameters():
            p.requires_grad_(name.startswith("mask_experts."))
        # Start from identical perturbed expert weights so propagated drift starts non-zero
        g = torch.Generator().manual_seed(777)
        with torch.no_grad():
            for mod_map in pipe.transformer.mask_experts.values():
                for blk in mod_map.values():
                    blk.out_proj.weight.copy_(torch.randn(blk.out_proj.weight.shape, generator=g) * 0.08)
        layers = pipe.to_layers()
        loss_fn = pipe.get_loss_fn()
        opt = torch.optim.Adam([p for p in pipe.transformer.parameters() if p.requires_grad], lr=5e-3)
        features, label = pipe.prepare_inputs(raw_inputs)
        for _ in range(25):
            opt.zero_grad()
            cur = features
            for lyr in layers:
                cur = lyr(cur)
            loss_fn(cur, label).backward()
            opt.step()
        # Measure final outside drift cleanly against v_bare
        with torch.no_grad():
            cur = features
            for lyr in layers:
                cur = lyr(cur)
            v_bare = pipe._forward_abstention_ref(features[0], features[1], features[2], features[3], torch.zeros_like(features[4]))
            union_m = torch.maximum(face_m, body_m).unsqueeze(1)
            out_m = 1.0 - union_m
            return float((((cur - v_bare).pow(2) * out_m).sum() / (out_m.sum() * C)).sqrt().item())

    drift_off = _train_drift(0.0)
    drift_on = _train_drift(2.0)
    assert drift_on < drift_off * 0.50, f"Expected abstention to slash outside drift: on={drift_on:.5f} vs off={drift_off:.5f}"


def test_abstention_rejects_pipeline_stages_gt_1():
    pipe = _build_tiny_pipeline(with_mask_experts=True, abstention_weight=1.0, pipeline_stages=2)
    with pytest.raises(ValueError, match="pipeline_stages == 1"):
        pipe.to_layers()


def test_dataset_latent_fingerprint_ignores_sample_weight():
    """Editing IDF sample_weight in a manifest must NEVER invalidate cached VAE latents."""
    import datasets
    from utils.dataset import SizeBucketDataset

    base = datasets.Dataset.from_dict(
        {
            "image_spec": [["s0", "a"], ["s0", "b"]],
            "caption": [["dog on grass"], ["brass astrolabe"]],
            "num_repeats": [1, 1],
            "scene_bucket": ["common", "rare"],
            "sample_weight": [1.0, 1.0],
        }
    )
    weighted = datasets.Dataset.from_dict(
        {
            "image_spec": [["s0", "a"], ["s0", "b"]],
            "caption": [["dog on grass"], ["brass astrolabe"]],
            "num_repeats": [1, 1],
            "scene_bucket": ["common", "rare"],
            "sample_weight": [0.5, 1.5],
        }
    )
    ds1 = object.__new__(SizeBucketDataset)
    ds1.metadata_dataset = base
    ds2 = object.__new__(SizeBucketDataset)
    ds2.metadata_dataset = weighted
    assert ds1._latents_identity_fingerprint() == ds2._latents_identity_fingerprint()
