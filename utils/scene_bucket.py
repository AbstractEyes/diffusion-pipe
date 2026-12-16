"""Offline Scene Bucketing manifest generator for multi-structural diffusion datasets.

Evolves `utils/subject_bucket.py` (single primary-subject head-noun bucketing) into
**Scene Bucketing** tailored for Lucia v1.2 / COCO-2017 multi-structural Parquets and
liminal/architectural datasets (`mega-liminal`, `qwen-thinking-images`):

  1. Reads ONLY lightweight metadata columns (zero image decoding).
  2. Extracts a composite multi-structural **Scene Signature** per row:
       - `complexity_tier`: `empty` (0) | `solo` (1) | `pair` (2) | `group` (3-5) | `crowd` (6+)
       - `depth_layout`: `closeup_shallow` | `mid_multiplane` | `deep_corridor` | `wide_open` | `flat_graphic`
       - `subject_anchor`: deterministic blake2b char-trigram + average-linkage (0.58) clustering
         with explicit Scene Seed Anchors (human seed set + COCO's 12 supercategories + liminal
         architectural anchors) to prevent "a room with..." single-linkage chaining.
       - `has_face` / `has_person`: flags for mask-expert routing & balanced exposure.
  3. Applies hierarchical backoff (`< min_bucket_size` drops fine detail before merging into
     parent `(complexity, depth_layout)` node), data-dependent oversized-bucket splitting,
     and dampened repeats (`alpha=0.5, max_repeats=8, cap_mult=1.25`).
  4. Writes deterministic `.json` or `.parquet` manifests consumable directly by
     `utils/bucket_manifest.py` and `utils/dataset.py` (`scene_batch_mode`:
     `legacy` | `mixed` | `homogeneous` | `stratified`).

100% deterministic across processes and DDP ranks (uses blake2b, never Python `hash()`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from utils.subject_bucket import (
    _even_chunks,
    _max_bucket_size,
    caption_features,
    dampened_repeats,
    normalize_subject,
    slug,
)

# Explicit scene seed anchors prevent prose prefixes ("a room with...", "a street with...")
# from chaining unrelated scenes into mega-blobs during agglomerative clustering.
HUMAN_SEED_ANCHORS = (
    "person", "man", "woman", "child", "boy", "girl", "player",
    "worker", "performer", "crowd", "figure", "human", "portrait",
)

SCENE_SUPERCATEGORY_ANCHORS: dict[str, tuple[str, ...]] = {
    "person": ("person", "man", "woman", "people", "crowd", "player", "skier", "surfer", "rider", "portrait", "face"),
    "animal": ("dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal"),
    "vehicle": ("car", "truck", "bus", "train", "motorcycle", "bicycle", "airplane", "boat", "ship", "vehicle"),
    "indoor_room": ("room", "bedroom", "kitchen", "bathroom", "living", "office", "classroom", "lobby", "interior", "couch", "bed"),
    "corridor_liminal": ("hallway", "corridor", "staircase", "stairs", "tunnel", "aisle", "poolroom", "warehouse", "parking", "backroom", "arcade", "mall", "escalator", "elevator"),
    "street_urban": ("street", "road", "sidewalk", "crosswalk", "building", "city", "traffic", "bridge", "alley", "plaza", "station"),
    "nature_landscape": ("beach", "mountain", "forest", "field", "park", "river", "lake", "ocean", "sky", "snow", "grass", "tree", "landscape"),
    "food_table": ("pizza", "cake", "sandwich", "bowl", "plate", "cup", "dining", "table", "food", "restaurant", "fruit", "donut"),
    "sports": ("tennis", "baseball", "skateboard", "surfboard", "ski", "snowboard", "ball", "court", "stadium", "field"),
    "furniture_object": ("chair", "table", "desk", "bench", "lamp", "clock", "vase", "book", "mirror", "window", "door"),
    "electronics": ("laptop", "tv", "monitor", "keyboard", "phone", "screen", "camera", "computer"),
}

_CORRIDOR_CUES = re.compile(
    r"\b(hallway|corridor|tunnel|aisle|staircase|stairwell|vanishing point|receding|passageway|walkway|poolroom|backroom|fluorescent|empty room|deserted|abandoned)\b",
    re.I,
)
_WIDE_CUES = re.compile(
    r"\b(landscape|horizon|panoram|wide[- ]angle|wide shot|aerial|skyline|ocean|beach|mountain|field|desert|park|street view|cityscape|expanse|distant)\b",
    re.I,
)
_CLOSEUP_CUES = re.compile(
    r"\b(close[- ]?up|macro|headshot|portrait|tight shot|extreme close|shallow depth|bokeh|face fills|mugshot)\b",
    re.I,
)
_FLAT_CUES = re.compile(
    r"\b(flat lay|top[- ]down|overhead|blueprint|diagram|poster|signage|text only|logo|illustration|painting|engraving)\b",
    re.I,
)
_FACE_CUES = re.compile(r"\b(face|portrait|headshot|eyes|smiling|person|man|woman|boy|girl|people|crowd)\b", re.I)


@dataclass
class SceneBucketConfig:
    """Configuration for Scene Bucketing manifest construction."""

    # Scene granularity & backoff
    min_bucket_size: int = 8
    human_min_size: int = 4
    min_final_group_size: int = 8
    sim_threshold: float = 0.58
    max_bucket_size: Optional[int] = None
    split_separator: str = "."
    # Ensure effective samples per bucket >= min_effective_batch (avoids tail drops in homogeneous DDP)
    min_effective_batch: int = 0
    # Dampened repeat budgeting (same proven law as subject bucketing)
    balance_alpha: float = 0.5
    max_repeats: int = 8
    cap_mult: float = 1.25
    target_effective: Optional[int] = None
    default_repeats: int = 1
    # Axis switches (allows clean ablations)
    include_complexity: bool = True
    include_depth_layout: bool = True
    include_subject: bool = True
    keep_small: bool = True


@dataclass(frozen=True)
class SceneFeatures:
    complexity_tier: str
    depth_layout: str
    primary_subject: str
    supercategory: str
    has_face: bool
    has_person: bool
    secondary_tag: Optional[str] = None
    attributes: tuple[str, ...] = ()


def _stable_trigram_embed(phrases: list[str], dim: int = 1024):
    """100% deterministic char-trigram L2-normalized embedding (blake2b, zero process salt)."""
    import numpy as np

    mat = np.zeros((len(phrases), dim), dtype="float32")
    for r, p in enumerate(phrases):
        s = "^^" + re.sub(r"[^a-z0-9 ]+", "", str(p).lower()) + "$$"
        for i in range(len(s) - 2):
            tri = s[i : i + 3].encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(tri, digest_size=4).digest(), "little")
            mat[r, h % dim] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _complexity_from_count(n_objects: int) -> str:
    if n_objects <= 0:
        return "empty"
    if n_objects == 1:
        return "solo"
    if n_objects == 2:
        return "pair"
    if n_objects <= 5:
        return "group"
    return "crowd"


def _infer_supercategory(subject: str, text: str) -> str:
    s_low = (subject or "").lower()
    t_low = (text or "").lower()
    # Direct subject match first
    for sc, kws in SCENE_SUPERCATEGORY_ANCHORS.items():
        if s_low and any(s_low == k or k in s_low.split() for k in kws):
            return sc
    # Fall back to caption text scan (corridor/liminal checked early so empty halls don't get lost)
    for sc in ("corridor_liminal", "indoor_room", "street_urban", "nature_landscape",
               "person", "animal", "vehicle", "food_table", "sports", "furniture_object", "electronics"):
        kws = SCENE_SUPERCATEGORY_ANCHORS[sc]
        if any(re.search(rf"\b{re.escape(k)}s?\b", t_low) for k in kws):
            return sc
    return "other"


def _infer_depth_layout(ms: Optional[dict], text: str, aspect_ratio: Optional[float] = None) -> str:
    """Derive structural depth layout from multi_structural geometry or text cues."""
    if isinstance(ms, dict):
        # 1. Depth bands / depth summary from COCO-Lucia multi_structural
        bands = ms.get("depth_bands") or ms.get("depth_summary") or {}
        if isinstance(bands, dict):
            fg = float(bands.get("foreground_frac", bands.get("near_frac", 0.0)) or 0.0)
            mg = float(bands.get("midground_frac", bands.get("mid_frac", 0.0)) or 0.0)
            bg = float(bands.get("background_frac", bands.get("far_frac", 0.0)) or 0.0)
            spread = float(bands.get("depth_iqr", bands.get("depth_std", 0.0)) or 0.0)
            if fg >= 0.55 and bg <= 0.15:
                return "closeup_shallow"
            if fg >= 0.12 and mg >= 0.15 and bg >= 0.15:
                if _CORRIDOR_CUES.search(text or ""):
                    return "deep_corridor"
                return "mid_multiplane"
            if bg >= 0.55 and fg <= 0.12:
                return "wide_open"
            if spread > 0.0 and spread < 0.08:
                return "flat_graphic"
        # 2. Check objects' primary area ratio for closeup detection
        objs = ms.get("objects")
        if isinstance(objs, list) and objs:
            max_area = max(float(o.get("area_frac", o.get("area_ratio", 0.0)) or 0.0) for o in objs if isinstance(o, dict))
            if max_area >= 0.45:
                return "closeup_shallow"

    # 3. Deterministic caption/aspect cues (for mega-liminal / plain captions)
    t = text or ""
    if _CORRIDOR_CUES.search(t):
        return "deep_corridor"
    if _CLOSEUP_CUES.search(t):
        return "closeup_shallow"
    if _FLAT_CUES.search(t):
        return "flat_graphic"
    if _WIDE_CUES.search(t) or (aspect_ratio is not None and aspect_ratio >= 1.65):
        return "wide_open"
    return "mid_multiplane"


def _parse_maybe_json(val: Any) -> Any:
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                return json.loads(s)
            except Exception:
                return None
    return None


def extract_scene_features(
    caption_raw: Any = None,
    multi_structural: Any = None,
    folder_label: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> SceneFeatures:
    """Extract multi-structural SceneFeatures from COCO-Lucia, task_1 JSON, or plain captions."""
    ms = _parse_maybe_json(multi_structural)
    cap_obj = _parse_maybe_json(caption_raw)
    cap_text = ""
    if isinstance(caption_raw, str):
        cap_text = caption_raw
    elif isinstance(cap_obj, dict):
        cap_text = json.dumps(cap_obj, ensure_ascii=False)

    ar = (float(width) / float(height)) if (width and height and height > 0) else None

    primary_subject = ""
    secondary_tag: Optional[str] = None
    attrs: tuple[str, ...] = ()
    n_objects = -1
    has_face = False
    has_person = False

    # Path A: Full COCO-Lucia multi_structural geometry
    if isinstance(ms, dict):
        objs = ms.get("objects")
        if isinstance(objs, list):
            n_objects = len(objs)
            cats = [str(o.get("category") or o.get("name") or "") for o in objs if isinstance(o, dict)]
            if any(c.lower() == "person" for c in cats):
                has_person = True
            prim = ms.get("primary_subject")
            if isinstance(prim, dict):
                primary_subject = normalize_subject(prim.get("category") or prim.get("name") or "")
            elif isinstance(prim, str):
                primary_subject = normalize_subject(prim)
            elif cats:
                primary_subject = normalize_subject(cats[0])
            other_cats = [normalize_subject(c) for c in cats if normalize_subject(c) and normalize_subject(c) != primary_subject]
            if other_cats:
                secondary_tag = other_cats[0]
        # Face boxes / keypoints
        kps = ms.get("keypoints") or ms.get("persons") or ms.get("face_boxes")
        if isinstance(kps, list) and kps:
            has_person = True
            for item in kps:
                if isinstance(item, dict) and (item.get("face_box") or item.get("has_face") or item.get("eye_dist_px")):
                    has_face = True
                    break
        elif isinstance(ms.get("has_face"), bool):
            has_face = ms["has_face"]

    # Path B: Anima / VLM task_1 JSON caption
    if isinstance(cap_obj, dict) and "subjects" in cap_obj:
        s_subj, s_attrs, s_sec = caption_features(cap_text)
        if not primary_subject and s_subj:
            primary_subject = s_subj
        attrs = s_attrs
        if not secondary_tag and s_sec:
            secondary_tag = s_sec
        if n_objects < 0:
            subjs = cap_obj.get("subjects")
            n_objects = len(subjs) if isinstance(subjs, list) else (1 if s_subj else 0)

    # Path C: Plain text / Lucia document / folder label fallback (e.g. mega-liminal)
    if not primary_subject and folder_label:
        primary_subject = normalize_subject(str(folder_label).replace("_", " ").replace("-", " "))
    if n_objects < 0:
        if _CORRIDOR_CUES.search(cap_text) and not _FACE_CUES.search(cap_text):
            n_objects = 0
        elif re.search(r"\b(crowd|several people|group of|many people|multiple)\b", cap_text, re.I):
            n_objects = 6
        elif re.search(r"\b(two |pair of|couple )\b", cap_text, re.I):
            n_objects = 2
        elif primary_subject:
            n_objects = 1
        else:
            n_objects = 0

    if not has_person:
        has_person = (primary_subject in HUMAN_SEED_ANCHORS) or bool(
            re.search(r"\b(person|man|woman|people|boy|girl|child|crowd|player)\b", cap_text, re.I)
        )
    if not has_face:
        has_face = bool(re.search(r"\b(face|portrait|headshot|smiling|eyes)\b", cap_text, re.I)) and has_person

    supercat = _infer_supercategory(primary_subject, cap_text)
    if not primary_subject:
        primary_subject = supercat
    depth_layout = _infer_depth_layout(ms, cap_text, aspect_ratio=ar)
    complexity = _complexity_from_count(n_objects)

    return SceneFeatures(
        complexity_tier=complexity,
        depth_layout=depth_layout,
        primary_subject=primary_subject,
        supercategory=supercat,
        has_face=has_face,
        has_person=has_person,
        secondary_tag=secondary_tag,
        attributes=attrs,
    )


def _cluster_subjects_deterministic(subjects: list[str], counts: Counter, cfg: SceneBucketConfig) -> dict[str, str]:
    """Deterministic average-linkage subject clustering with human/scene anchor protection."""
    subs = sorted(set(s for s in subjects if s))
    if not subs:
        return {}
    big = {s for s in subs if counts[s] >= cfg.min_bucket_size}
    try:
        import numpy as np
        from sklearn.cluster import AgglomerativeClustering
    except Exception:
        # Pure-stdlib fallback
        mapping = {s: s for s in big}
        for s in subs:
            if s not in mapping:
                mapping[s] = _infer_supercategory(s, s)
        return mapping

    emb = _stable_trigram_embed(subs)
    idx = {s: i for i, s in enumerate(subs)}
    seed_emb = _stable_trigram_embed(list(HUMAN_SEED_ANCHORS))
    agentive = re.compile(r"(ist|er|man|woman|person|girl|boy)$")
    is_human = {}
    for s in subs:
        sim = float((emb[idx[s]] @ seed_emb.T).max())
        is_human[s] = (sim >= cfg.sim_threshold) or bool(agentive.search(s))

    protected = big | {s for s in subs if is_human[s] and counts[s] >= cfg.human_min_size}
    mapping = {s: s for s in protected}

    def _cluster(side: list[str]) -> list[list[str]]:
        if len(side) <= 1:
            return [list(side)] if side else []
        sidx = np.fromiter((idx[s] for s in side), dtype=np.intp, count=len(side))
        sim_m = emb[sidx] @ emb[sidx].T
        dist = np.clip(1.0 - sim_m, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        labels = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=1.0 - cfg.sim_threshold,
        ).fit(dist).labels_
        comps: dict[int, list[str]] = defaultdict(list)
        for s, lab in zip(side, labels):
            comps[int(lab)].append(s)
        return list(comps.values())

    small = [s for s in subs if s not in protected]
    for prefix, fallback_side, side in [
        ("grp_h_", "person", [s for s in small if is_human[s]]),
        ("grp_", None, [s for s in small if not is_human[s]]),
    ]:
        for members in _cluster(side):
            total = sum(counts[m] for m in members)
            if len(members) > 1 and total >= cfg.min_final_group_size:
                top = sorted(members, key=lambda m: (-counts[m], m))[0]
                cname = prefix + slug(top)
                for m in members:
                    mapping[m] = cname
            else:
                for m in members:
                    mapping[m] = fallback_side or _infer_supercategory(m, m)
    return mapping


def _scene_key(feat: SceneFeatures, subj_cluster: str, cfg: SceneBucketConfig, level: int = 0) -> str:
    """Hierarchical scene key:
      level 0 (full):       <complexity>__<depth>__<subj_cluster>
      level 1 (supercat):   <complexity>__<depth>__<supercategory>
      level 2 (structural): <complexity>__<depth>
      level 3 (coarse):     <depth>
    """
    parts: list[str] = []
    if cfg.include_complexity and level <= 2:
        parts.append(feat.complexity_tier)
    if cfg.include_depth_layout:
        parts.append(feat.depth_layout)
    if cfg.include_subject:
        if level == 0:
            parts.append(slug(subj_cluster or feat.supercategory))
        elif level == 1:
            parts.append(slug(feat.supercategory))
    return "__".join(parts) if parts else "scene_default"


def build_scene_manifest(
    rows: Iterable[dict[str, Any]],
    cfg: Optional[SceneBucketConfig] = None,
) -> dict[str, Any]:
    """Build a deterministic Scene Bucketing manifest from lightweight metadata rows.

    Each input row dict accepts:
      - `key` (required): stable row id (str or int)
      - `caption` (optional): raw text or JSON caption string
      - `multi_structural` (optional): COCO-Lucia geometry dict or JSON string
      - `folder` / `source` (optional): folder/class label (e.g. mega-liminal class)
      - `width`, `height` (optional): image dimensions

    Returns a dict directly loadable by `utils.bucket_manifest.load_bucket_manifest`:
      `{"default_repeats": N, "num_buckets": K, "mode": "scene_bucket", "rows": {...}, "bucket_summary": {...}}`
    """
    cfg = cfg or SceneBucketConfig()
    keys: list[str] = []
    feats: dict[str, SceneFeatures] = {}
    for r in rows:
        k = str(r["key"])
        keys.append(k)
        feats[k] = extract_scene_features(
            caption_raw=r.get("caption"),
            multi_structural=r.get("multi_structural"),
            folder_label=r.get("folder") or r.get("class") or r.get("source"),
            width=r.get("width"),
            height=r.get("height"),
        )

    if not keys:
        return {"default_repeats": cfg.default_repeats, "num_buckets": 0, "mode": "scene_bucket", "rows": {}, "bucket_summary": {}}

    subj_counts = Counter(feats[k].primary_subject for k in keys if feats[k].primary_subject)
    subj_map = _cluster_subjects_deterministic(list(subj_counts.keys()), subj_counts, cfg)

    # Hierarchical backoff: start at level 0 (finest), back off tiny buckets to level 1 -> 2 -> 3
    assigned: dict[str, str] = {
        k: _scene_key(feats[k], subj_map.get(feats[k].primary_subject, feats[k].supercategory), cfg, level=0)
        for k in keys
    }
    for next_level in (1, 2, 3):
        b_counts = Counter(assigned.values())
        changed = False
        for k in keys:
            if b_counts[assigned[k]] < cfg.min_bucket_size:
                new_b = _scene_key(feats[k], subj_map.get(feats[k].primary_subject, feats[k].supercategory), cfg, level=next_level)
                if new_b != assigned[k]:
                    assigned[k] = new_b
                    changed = True
        if not changed:
            break

    # Oversized bucket splitting (data-dependent cap matching house law: >10k->1000, >=1k->500, else 250)
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_bucket[assigned[k]].append(k)

    M = _max_bucket_size(len(keys), cfg.max_bucket_size)
    sep = cfg.split_separator
    final_buckets: dict[str, list[str]] = {}
    for bname in sorted(by_bucket.keys()):
        members = sorted(by_bucket[bname])
        if len(members) <= M:
            final_buckets[bname] = members
            continue
        # Tier A: split by face/person presence + secondary tag before even chunking
        sub_groups: dict[str, list[str]] = defaultdict(list)
        for k in members:
            f = feats[k]
            tag = "face" if f.has_face else (f"with_{slug(f.secondary_tag)}" if f.secondary_tag else "plain")
            sub_groups[f"{bname}{sep}{tag}"].append(k)
        # Fold tiny sub-splits back into <bname>.plain
        for sname in [sn for sn, ms in list(sub_groups.items()) if len(ms) < cfg.min_bucket_size]:
            sub_groups[f"{bname}{sep}plain"].extend(sub_groups.pop(sname))
        for sname in sorted(sub_groups.keys()):
            sm = sorted(sub_groups[sname])
            if len(sm) <= M:
                final_buckets[sname] = sm
            else:
                n_chunks = math.ceil(len(sm) / M)
                for ci, chunk in enumerate(_even_chunks(sm, n_chunks)):
                    final_buckets[f"{sname}_{ci:02d}"] = chunk

    # Dampened repeats per bucket
    sizes = {b: len(ms) for b, ms in final_buckets.items()}
    top = cfg.target_effective or max(sizes.values())
    reps: dict[str, int] = {}
    for b, n in sizes.items():
        r = dampened_repeats(n, top, alpha=cfg.balance_alpha, max_repeats=cfg.max_repeats, cap_mult=cfg.cap_mult)
        if cfg.min_effective_batch > 0 and n * r < cfg.min_effective_batch:
            r = min(cfg.max_repeats, max(r, math.ceil(cfg.min_effective_batch / max(1, n))))
        reps[b] = r

    out_rows: dict[str, dict[str, Any]] = {}
    for b in sorted(final_buckets.keys()):
        r = reps[b]
        for k in final_buckets[b]:
            f = feats[k]
            out_rows[k] = {
                "num_repeats": r,
                "bucket": b,
                "complexity": f.complexity_tier,
                "depth_layout": f.depth_layout,
                "supercategory": f.supercategory,
                "has_face": bool(f.has_face),
                "has_person": bool(f.has_person),
            }

    summary = {
        b: {"images": len(final_buckets[b]), "num_repeats": reps[b], "effective": len(final_buckets[b]) * reps[b]}
        for b in sorted(final_buckets.keys())
    }
    return {
        "default_repeats": cfg.default_repeats,
        "num_buckets": len(final_buckets),
        "mode": "scene_bucket",
        "rows": out_rows,
        "bucket_summary": summary,
    }


def write_scene_manifest(manifest: dict[str, Any], out_path: str | Path) -> Path:
    """Write a scene manifest to `.json` or `.parquet` (loadable by `utils.bucket_manifest`)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if str(p).endswith(".parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = manifest["rows"]
        keys = sorted(rows.keys())
        tbl = pa.table({
            "key": keys,
            "num_repeats": [int(rows[k]["num_repeats"]) for k in keys],
            "bucket": [str(rows[k]["bucket"]) for k in keys],
            "complexity": [str(rows[k]["complexity"]) for k in keys],
            "depth_layout": [str(rows[k]["depth_layout"]) for k in keys],
            "supercategory": [str(rows[k]["supercategory"]) for k in keys],
            "has_face": [bool(rows[k]["has_face"]) for k in keys],
            "has_person": [bool(rows[k]["has_person"]) for k in keys],
        })
        pq.write_table(tbl, str(p))
    else:
        p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def iter_parquet_scene_rows(
    parquet_paths: list[str],
    key_column: str = "id",
    caption_column: str = "caption",
    multi_structural_column: Optional[str] = "multi_structural",
    width_column: Optional[str] = "image_width",
    height_column: Optional[str] = "image_height",
    folder_column: Optional[str] = None,
):
    """Stream lightweight metadata columns from Parquet shards without touching image bytes."""
    import pyarrow.parquet as pq

    for sp in parquet_paths:
        pf = pq.ParquetFile(sp)
        avail = set(pf.schema_arrow.names)
        wanted = [c for c in (key_column, caption_column, multi_structural_column, width_column, height_column, folder_column) if c and c in avail]
        if key_column not in avail:
            raise KeyError(f"Key column {key_column!r} not in {sp} (available: {sorted(avail)})")
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=wanted)
            cols = {c: tbl.column(c).to_pylist() for c in wanted}
            n = len(cols[key_column])
            for i in range(n):
                yield {
                    "key": cols[key_column][i],
                    "caption": cols[caption_column][i] if caption_column in cols else None,
                    "multi_structural": cols[multi_structural_column][i] if multi_structural_column in cols else None,
                    "width": cols[width_column][i] if width_column in cols else None,
                    "height": cols[height_column][i] if height_column in cols else None,
                    "folder": cols[folder_column][i] if folder_column in cols else None,
                }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a deterministic Scene Bucketing manifest from Parquet shards.")
    ap.add_argument("--parquet", nargs="+", required=True, help="Input parquet file(s) or globs.")
    ap.add_argument("--out", required=True, help="Output manifest path (.parquet or .json).")
    ap.add_argument("--key-column", default="id")
    ap.add_argument("--caption-column", default="caption")
    ap.add_argument("--multi-structural-column", default="multi_structural")
    ap.add_argument("--width-column", default="image_width")
    ap.add_argument("--height-column", default="image_height")
    ap.add_argument("--folder-column", default=None)
    ap.add_argument("--min-bucket-size", type=int, default=8)
    ap.add_argument("--max-repeats", type=int, default=8)
    ap.add_argument("--balance-alpha", type=float, default=0.5)
    ap.add_argument("--min-effective-batch", type=int, default=0)
    args = ap.parse_args(argv)

    import glob

    paths: list[str] = []
    for pat in args.parquet:
        matched = sorted(glob.glob(pat))
        paths.extend(matched if matched else [pat])

    cfg = SceneBucketConfig(
        min_bucket_size=args.min_bucket_size,
        max_repeats=args.max_repeats,
        balance_alpha=args.balance_alpha,
        min_effective_batch=args.min_effective_batch,
    )
    rows = iter_parquet_scene_rows(
        paths,
        key_column=args.key_column,
        caption_column=args.caption_column,
        multi_structural_column=args.multi_structural_column,
        width_column=args.width_column,
        height_column=args.height_column,
        folder_column=args.folder_column,
    )
    manifest = build_scene_manifest(rows, cfg=cfg)
    out = write_scene_manifest(manifest, args.out)
    print(f"[scene_bucket] wrote {out}: {len(manifest['rows'])} rows across {manifest['num_buckets']} scene buckets")


if __name__ == "__main__":
    main()
