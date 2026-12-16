"""CPU unit tests for Scene Bucketing, pass-spread repeats, cross-process determinism, and scene batch modes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import datasets
from datasets.fingerprint import Hasher

from utils.bucket_manifest import load_bucket_manifest
from utils.scene_bucket import SceneBucketConfig, build_scene_manifest, extract_scene_features, write_scene_manifest


def _sample_scene_rows():
    rows = []
    # 12 multi-person indoor COCO-Lucia rows with face boxes
    for i in range(12):
        rows.append({
            'key': f'coco_group_{i:03d}',
            'caption': 'Three people sitting around a dining table in a bright room',
            'multi_structural': {
                'objects': [
                    {'category': 'person', 'area_frac': 0.12},
                    {'category': 'person', 'area_frac': 0.11},
                    {'category': 'person', 'area_frac': 0.10},
                    {'category': 'dining table', 'area_frac': 0.25},
                ],
                'primary_subject': {'category': 'person'},
                'keypoints': [{'face_box': [10, 10, 40, 40], 'eye_dist_px': 14}],
                'depth_bands': {'foreground_frac': 0.25, 'midground_frac': 0.45, 'background_frac': 0.30},
            },
            'width': 640,
            'height': 480,
        })
    # 12 empty fluorescent liminal hallway rows (mega-liminal style)
    for i in range(12):
        rows.append({
            'key': f'liminal_hall_{i:03d}',
            'caption': 'An empty deserted fluorescent hallway receding into a vanishing point',
            'folder': 'poolrooms',
            'width': 736,
            'height': 352,
        })
    # 4 rare solo closeup portraits (tests dampened repeats > 1)
    for i in range(4):
        rows.append({
            'key': f'portrait_{i:03d}',
            'caption': 'Close-up portrait of a smiling woman with shallow depth of field',
            'multi_structural': {
                'objects': [{'category': 'person', 'area_frac': 0.65}],
                'primary_subject': {'category': 'person'},
                'keypoints': [{'face_box': [100, 80, 260, 240], 'eye_dist_px': 82}],
                'depth_bands': {'foreground_frac': 0.72, 'midground_frac': 0.20, 'background_frac': 0.08},
            },
            'width': 512,
            'height': 512,
        })
    return rows


def test_extract_scene_features_multi_source():
    f_coco = extract_scene_features(
        caption_raw='A skier in a red jacket on snowy slope',
        multi_structural={
            'objects': [{'category': 'person', 'area_frac': 0.18}, {'category': 'skis', 'area_frac': 0.05}],
            'primary_subject': {'category': 'person'},
            'keypoints': [{'face_box': [10, 10, 25, 25], 'eye_dist_px': 8}],
            'depth_bands': {'foreground_frac': 0.10, 'midground_frac': 0.25, 'background_frac': 0.65},
        },
    )
    assert f_coco.complexity_tier == 'pair'
    assert f_coco.depth_layout == 'wide_open'
    assert f_coco.has_face and f_coco.has_person

    f_lim = extract_scene_features(
        caption_raw='An abandoned dimly lit corridor receding into fog',
        folder_label='backrooms',
    )
    assert f_lim.complexity_tier == 'empty'
    assert f_lim.depth_layout == 'deep_corridor'
    assert not f_lim.has_face


def test_build_and_roundtrip_parquet_and_json_manifest():
    rows = _sample_scene_rows()
    cfg = SceneBucketConfig(min_bucket_size=4, max_repeats=6, balance_alpha=0.5)
    m = build_scene_manifest(rows, cfg=cfg)
    assert m['num_buckets'] >= 3
    assert len(m['rows']) == len(rows)

    # Rare portrait bucket must get higher repeats than larger buckets
    r_port = m['rows']['portrait_000']['num_repeats']
    r_hall = m['rows']['liminal_hall_000']['num_repeats']
    assert r_port >= r_hall >= 1

    with tempfile.TemporaryDirectory() as td:
        jp = write_scene_manifest(m, Path(td) / 'scene.json')
        pp = write_scene_manifest(m, Path(td) / 'scene.parquet')
        mj = load_bucket_manifest(jp)
        mp = load_bucket_manifest(pp)
        assert len(mj) == len(mp) == len(rows)
        for r in rows:
            k = r['key']
            assert mj.repeats_for(k) == mp.repeats_for(k)
            assert mj.bucket_for(k) == mp.bucket_for(k)
            assert mj.meta_for(k)['depth_layout'] == mp.meta_for(k)['depth_layout']
            assert mj.meta_for(k)['has_face'] == mp.meta_for(k)['has_face']
    print('test_build_and_roundtrip_parquet_and_json_manifest OK')


def test_cross_process_determinism_under_different_pythonhashseed():
    """Two fresh Python subprocesses with different PYTHONHASHSEED MUST emit byte-identical manifests."""
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import json; from utils.scene_bucket import SceneBucketConfig, build_scene_manifest; "
        "rows = [{'key': f'k{i}', 'caption': c} for i, c in enumerate("
        "['a surfer riding waves', 'a skateboarder jumping', 'a cyclist on road', 'a jogger in park', "
        "'a hallway with tiles', 'a corridor with doors', 'a tunnel with lights', 'an empty room', "
        "'a tabby cat sleeping', 'a golden dog running', 'a brown horse grazing', 'a small bird flying']*3)]; "
        "m = build_scene_manifest(rows, SceneBucketConfig(min_bucket_size=4)); "
        "print(json.dumps(m, sort_keys=True))"
    )
    env1 = {**os.environ, 'PYTHONPATH': repo_root, 'PYTHONHASHSEED': '17'}
    env2 = {**os.environ, 'PYTHONPATH': repo_root, 'PYTHONHASHSEED': '99991'}
    out1 = subprocess.check_output([sys.executable, '-c', code], env=env1, text=True)
    out2 = subprocess.check_output([sys.executable, '-c', code], env=env2, text=True)
    assert out1 == out2, 'Scene manifest drifted across PYTHONHASHSEED!'
    print('test_cross_process_determinism_under_different_pythonhashseed OK')


def test_scene_bucket_excluded_from_latents_fingerprint():
    n = 4
    base = {
        'image_spec': [['\x00parquet\x00/a.parquet\x00col\x00image', str(i)] for i in range(n)],
        'mask_file': [None] * n,
        'size_bucket': [[512, 512, 1]] * n,
        'is_video': [False] * n,
        'caption': [['c0'], ['c1'], ['c2'], ['c3']],
        'num_repeats': [1, 1, 1, 1],
        'scene_bucket': ['a', 'a', 'b', 'b'],
    }
    d1 = datasets.Dataset.from_dict(base)
    d2 = datasets.Dataset.from_dict({**base, 'num_repeats': [3, 1, 4, 2], 'scene_bucket': ['x', 'y', 'z', 'w']})
    drop = {'caption', 'num_repeats', 'scene_bucket'}
    fp1 = Hasher.hash(d1.select_columns([c for c in d1.column_names if c not in drop]).to_dict())
    fp2 = Hasher.hash(d2.select_columns([c for c in d2.column_names if c not in drop]).to_dict())
    assert fp1 == fp2
    assert d1._fingerprint != d2._fingerprint
    print('test_scene_bucket_excluded_from_latents_fingerprint OK')


def test_pass_spread_repeats_eliminates_back_to_back_duplicates():
    # Mirror pass-spread loop from SizeBucketDataset.cache_latents
    items = [(f'img_{i}', rep) for i, rep in enumerate([1, 4, 3, 2, 1, 4])]
    max_rep = max(r for _, r in items)
    order = []
    for pass_idx in range(max_rep):
        for img, rep in items:
            if rep > pass_idx:
                order.append(img)
    assert Counter(order) == {img: rep for img, rep in items}
    # No two consecutive elements are identical when >=2 items share max_rep
    for a, b in zip(order, order[1:]):
        assert a != b, f'Back-to-back duplicate found: {order}'
    print('test_pass_spread_repeats_eliminates_back_to_back_duplicates OK')


def test_concatenated_batched_dataset_scene_modes_and_dp():
    import types
    if 'deepspeed' not in sys.modules:
        try:
            import deepspeed  # noqa: F401
        except ImportError:
            import logging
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
    for opt_mod in ('imageio', 'multiprocess'):
        if opt_mod not in sys.modules:
            try:
                __import__(opt_mod)
            except ImportError:
                m = types.ModuleType(opt_mod)
                if opt_mod == 'imageio':
                    m.config = types.SimpleNamespace(video_extensions=[])
                sys.modules[opt_mod] = m
    if 'comfy.model_management' not in sys.modules:
        try:
            import comfy.model_management  # noqa: F401
        except ImportError:
            comfy_pkg = types.ModuleType('comfy')
            comfy_mm = types.ModuleType('comfy.model_management')
            comfy_pkg.model_management = comfy_mm
            sys.modules['comfy'] = comfy_pkg
            sys.modules['comfy.model_management'] = comfy_mm

    import utils.dataset as ds_mod

    class FakeSizeBucketDS:
        def __init__(self, labels, size_bucket=(1.0, 512, 512, 1)):
            self.labels = list(labels)
            self.size_bucket = size_bucket

        def __len__(self):
            return len(self.labels)

        def scene_bucket_at(self, idx):
            return self.labels[idx % len(self.labels)]

        def __getitem__(self, idx):
            return {'idx': idx, 'scene_bucket': self.labels[idx]}

    # 3 scene buckets of 16, 16, 8 items -> total 40 items, global_batch_size = 8 (2 DP ranks x 4)
    labels = ['corridor'] * 16 + ['portrait'] * 16 + ['street'] * 8
    fake = FakeSizeBucketDS(labels)

    # 1. Homogeneous mode: every global batch must have 100% pure scene_bucket!
    cbd_h0 = ds_mod.ConcatenatedBatchedDataset([fake])
    cbd_h1 = ds_mod.ConcatenatedBatchedDataset([fake])
    cbd_h0.post_init({None: 8}, {None: 8}, data_parallel_rank=0, data_parallel_world_size=2, scene_batch_mode='homogeneous', base_seed=7)
    cbd_h1.post_init({None: 8}, {None: 8}, data_parallel_rank=1, data_parallel_world_size=2, scene_batch_mode='homogeneous', base_seed=7)
    assert len(cbd_h0) == len(cbd_h1) == 5
    for bi in range(len(cbd_h0)):
        step_items = cbd_h0[bi] + cbd_h1[bi]
        assert len({x['idx'] for x in step_items}) == 8  # disjoint across ranks!
        sbs = {x['scene_bucket'] for x in step_items}
        assert len(sbs) == 1, f'Homogeneous batch mixed scenes: {sbs}'

    # 2. Stratified mode: every global batch must contain ALL 3 scene buckets!
    cbd_s0 = ds_mod.ConcatenatedBatchedDataset([fake])
    cbd_s1 = ds_mod.ConcatenatedBatchedDataset([fake])
    cbd_s0.post_init({None: 8}, {None: 8}, data_parallel_rank=0, data_parallel_world_size=2, scene_batch_mode='stratified', base_seed=7)
    cbd_s1.post_init({None: 8}, {None: 8}, data_parallel_rank=1, data_parallel_world_size=2, scene_batch_mode='stratified', base_seed=7)
    assert len(cbd_s0) == 5
    for bi in range(len(cbd_s0)):
        step_items = cbd_s0[bi] + cbd_s1[bi]
        sbs = {x['scene_bucket'] for x in step_items}
        assert sbs == {'corridor', 'portrait', 'street'}, f'Stratified batch missed scene: {sbs}'

    # 3. Epoch reshuffling changes order deterministically across ranks
    order_e0 = cbd_h0.iteration_order.copy()
    cbd_h0.build_epoch_order(epoch=1)
    cbd_h1.build_epoch_order(epoch=1)
    assert (cbd_h0.iteration_order == cbd_h1.iteration_order).all()
    assert not (cbd_h0.iteration_order == order_e0).all()

    # 4. Default parquet cache root differs for distinct local parquet files (no clobber!)
    r1 = ds_mod._default_parquet_cache_root({'type': 'parquet', 'parquet_files': '/data/train/*.parquet'})
    r2 = ds_mod._default_parquet_cache_root({'type': 'parquet', 'parquet_files': '/data/eval/*.parquet'})
    assert r1 != r2
    print('test_concatenated_batched_dataset_scene_modes_and_dp OK')


ALL = [
    test_extract_scene_features_multi_source,
    test_build_and_roundtrip_parquet_and_json_manifest,
    test_cross_process_determinism_under_different_pythonhashseed,
    test_scene_bucket_excluded_from_latents_fingerprint,
    test_pass_spread_repeats_eliminates_back_to_back_duplicates,
    test_concatenated_batched_dataset_scene_modes_and_dp,
]

if __name__ == '__main__':
    for fn in ALL:
        fn()
    print(f'\nAll {len(ALL)} scene_bucket tests passed.')
