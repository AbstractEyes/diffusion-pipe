"""IDF Token-Weighted Gradient Balancer (Lever 3) & Rarity-Quintile Evaluator.

Implements deterministic, sample-keyed loss weighting keyed by caption rarity so every image
is seen once per epoch (`num_repeats = 1`) and rare concepts pull harder through their loss
weight rather than through duplicated copies:

  1. Token rarity over the N training captions (stop words excluded):
       idf(t) = log(N / df(t))
  2. Per-caption rarity:
       r_i = mean_{t in caption_i} idf(t)
  3. Bounded rarity weight (beta in {0, 0.5, 1}, [w_min, w_max] = [0.25, 4.0]):
       w_raw_i = clip((r_i / mean_j r_j) ** beta, w_min, w_max)
  4. Global dataset normalization (mean 1.0 over the whole corpus):
       w_i = w_raw_i / mean_j(w_raw_j)
     Because w_i is fixed per sample with corpus mean 1.0, `L = mean_b(w_b * l_b)` is strictly
     linear across micro-batches, gradient accumulation steps, and DDP ranks (exact multi-GPU parity).
  5. Falsification control (`control_mode="shuffled"`):
     Deterministic seeded permutation of the exact same `w_i` vector across keys (identical mean,
     identical variance/histogram, wrong assignment) to separate true rarity lift from plain emphasis.

Dependency-light (stdlib only, plus optional pyarrow for Parquet manifest output) so it stays
importable without torch/GPU dependencies.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.IGNORECASE)

DEFAULT_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "as", "at", "by", "for",
        "from", "in", "into", "of", "on", "onto", "over", "under", "to", "with", "without",
        "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does",
        "did", "it", "its", "this", "that", "these", "those", "there", "here", "where", "when",
        "which", "who", "whom", "whose", "their", "them", "they", "he", "him", "his", "she",
        "her", "hers", "we", "us", "our", "you", "your", "i", "me", "my", "very", "just",
        "some", "any", "all", "both", "each", "more", "most", "other", "such", "no", "not",
        "only", "own", "same", "so", "than", "too", "can", "will", "about", "above", "below",
        "between", "during", "through", "while", "up", "down", "out", "off", "near", "around",
        "image", "photo", "photograph", "picture", "shows", "showing", "depicting", "seen",
    }
)


def tokenize_caption_words(
    caption: str,
    stop_words: Optional[Iterable[str]] = DEFAULT_STOP_WORDS,
) -> List[str]:
    """Extract lowercase alphanumeric content tokens from a caption with stop words excluded."""
    if not caption:
        return []
    stops = DEFAULT_STOP_WORDS if stop_words is DEFAULT_STOP_WORDS else (set(stop_words) if stop_words is not None else set())
    toks = [m.group(0).lower() for m in _TOKEN_RE.finditer(str(caption))]
    if stops:
        toks = [t for t in toks if t not in stops and len(t) > 1]
    return toks


def _extract_caption_text(cap: Any) -> str:
    if isinstance(cap, (list, tuple)):
        return " ".join(str(c) for c in cap if c)
    return str(cap or "")


@dataclass
class TokenWeightResult:
    weights_by_key: Dict[str, float]
    rarity_by_key: Dict[str, float]
    quintile_by_key: Dict[str, str]
    idf_table: Dict[str, float]
    mean_rarity: float
    quintile_thresholds: Tuple[float, float, float, float]  # (q20, q40, q60, q80)
    beta: float
    w_min: float
    w_max: float
    control_mode: str
    shuffle_seed: int
    stats: Dict[str, float]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    pos = max(0.0, min(float(n - 1), float(q) * float(n - 1)))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    if lo == hi or sorted_vals[lo] == sorted_vals[hi]:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _quintile_label(r: float, thresholds: Tuple[float, float, float, float]) -> str:
    q20, q40, q60, q80 = thresholds
    eps = 1e-12
    if q80 <= q20 + eps:
        return "Q3_mid"
    if r <= q20 + eps:
        return "Q1_common"
    if r >= q80 - eps:
        return "Q5_rare"
    if r <= q40 + eps:
        return "Q2_mid"
    if r <= q60 + eps:
        return "Q3_mid"
    return "Q4_mid"


def compute_idf_sample_weights(
    keys: Sequence[str],
    captions: Sequence[Any],
    *,
    beta: float = 0.5,
    w_min: float = 0.25,
    w_max: float = 4.0,
    control_mode: str = "true",
    shuffle_seed: int = 42,
    tokenizer_fn: Optional[Callable[[str], Sequence[str]]] = None,
    stop_words: Optional[Iterable[str]] = DEFAULT_STOP_WORDS,
) -> TokenWeightResult:
    """Compute deterministic, globally mean-1 normalized IDF caption-rarity sample weights.

    Args:
        keys: Stable per-row identifiers (matching `BucketManifest` keys).
        captions: Caption strings (or lists of captions) aligned 1-to-1 with `keys`.
        beta: Rarity exponent (`0.0` = uniform control, `0.5` = recommended, `1.0` = strong).
        w_min: Minimum clip bound before global mean-1 normalization (default `0.25`).
        w_max: Maximum clip bound before global mean-1 normalization (default `4.0`).
        control_mode: `"true"` | `"shuffled"` (permuted identical weight vector) | `"uniform"`.
        shuffle_seed: Deterministic seed used when `control_mode == "shuffled"`.
        tokenizer_fn: Optional custom tokenizer (e.g. Lucia tokenizer) returning token strings/IDs.
        stop_words: Stop words excluded when using default word tokenizer.
    """
    if len(keys) != len(captions):
        raise ValueError(f"keys ({len(keys)}) and captions ({len(captions)}) must have equal length")
    if len(keys) == 0:
        raise ValueError("Cannot compute IDF sample weights on an empty corpus")
    mode = str(control_mode or "true").strip().lower()
    if mode not in ("true", "shuffled", "uniform"):
        raise ValueError(f"Unknown control_mode={control_mode!r}; expected 'true', 'shuffled', or 'uniform'")
    if w_min <= 0.0 or w_max < w_min:
        raise ValueError(f"Invalid clip range [w_min={w_min}, w_max={w_max}]")

    n_docs = len(keys)
    df: Counter[str] = Counter()
    doc_tokens: List[List[str]] = []
    for cap in captions:
        text = _extract_caption_text(cap)
        if tokenizer_fn is not None:
            toks = [str(t) for t in tokenizer_fn(text)]
        else:
            toks = tokenize_caption_words(text, stop_words=stop_words)
        doc_tokens.append(toks)
        for t in set(toks):
            df[t] += 1

    # idf(t) = log(N / df(t))
    idf_table: Dict[str, float] = {
        tok: math.log(float(n_docs) / float(cnt))
        for tok, cnt in df.items()
        if cnt > 0
    }

    # Per-caption mean IDF rarity score (empty content captions fall back to corpus mean)
    raw_rarities: List[Optional[float]] = []
    non_empty_r: List[float] = []
    for toks in doc_tokens:
        if toks:
            r_val = sum(idf_table.get(t, 0.0) for t in toks) / float(len(toks))
            raw_rarities.append(r_val)
            non_empty_r.append(r_val)
        else:
            raw_rarities.append(None)

    mean_rarity = (sum(non_empty_r) / float(len(non_empty_r))) if non_empty_r else 1.0
    rarities: List[float] = [
        (mean_rarity if r is None else float(r))
        for r in raw_rarities
    ]

    sorted_r = sorted(rarities)
    thresholds = (
        _percentile(sorted_r, 0.20),
        _percentile(sorted_r, 0.40),
        _percentile(sorted_r, 0.60),
        _percentile(sorted_r, 0.80),
    )

    beta_f = float(beta)
    if mode == "uniform" or beta_f == 0.0 or mean_rarity <= 1e-12:
        norm_weights = [1.0] * n_docs
    else:
        raw_w = []
        for r in rarities:
            ratio = max(1e-12, r / mean_rarity)
            w = ratio ** beta_f
            w = max(float(w_min), min(float(w_max), w))
            raw_w.append(w)
        mean_w = sum(raw_w) / float(n_docs)
        norm_weights = [w / mean_w for w in raw_w]

    if mode == "shuffled":
        # Exact same weight distribution, deterministically permuted across rows
        perm = list(norm_weights)
        rng = random.Random(int(shuffle_seed))
        rng.shuffle(perm)
        # Guard against trivial identity permutation on small non-constant inputs
        if n_docs > 1 and perm == norm_weights and len(set(norm_weights)) > 1:
            perm = perm[1:] + perm[:1]
        assigned_weights = perm
    else:
        assigned_weights = norm_weights

    weights_by_key: Dict[str, float] = {}
    rarity_by_key: Dict[str, float] = {}
    quintile_by_key: Dict[str, str] = {}
    for k, w, r in zip(keys, assigned_weights, rarities):
        sk = str(k)
        weights_by_key[sk] = float(w)
        rarity_by_key[sk] = float(r)
        quintile_by_key[sk] = _quintile_label(r, thresholds)

    w_mean = sum(assigned_weights) / float(n_docs)
    w_var = sum((w - w_mean) ** 2 for w in assigned_weights) / float(n_docs)
    stats = {
        "n_docs": float(n_docs),
        "vocab_size": float(len(idf_table)),
        "mean_rarity": round(mean_rarity, 6),
        "weight_mean": round(w_mean, 8),
        "weight_std": round(math.sqrt(max(0.0, w_var)), 6),
        "weight_min": round(min(assigned_weights), 6),
        "weight_max": round(max(assigned_weights), 6),
    }

    return TokenWeightResult(
        weights_by_key=weights_by_key,
        rarity_by_key=rarity_by_key,
        quintile_by_key=quintile_by_key,
        idf_table=idf_table,
        mean_rarity=mean_rarity,
        quintile_thresholds=thresholds,
        beta=beta_f,
        w_min=float(w_min),
        w_max=float(w_max),
        control_mode=mode,
        shuffle_seed=int(shuffle_seed),
        stats=stats,
    )


def build_idf_weighted_manifest(
    keys: Sequence[str],
    captions: Sequence[Any],
    output_path: str | Path,
    *,
    beta: float = 0.5,
    w_min: float = 0.25,
    w_max: float = 4.0,
    control_mode: str = "true",
    shuffle_seed: int = 42,
    bucket_by_key: Optional[Mapping[str, str]] = None,
    tokenizer_fn: Optional[Callable[[str], Sequence[str]]] = None,
    stop_words: Optional[Iterable[str]] = DEFAULT_STOP_WORDS,
) -> Tuple[Path, TokenWeightResult]:
    """Write a `BucketManifest`-compatible JSON or Parquet file with `num_repeats=1` and IDF `sample_weight`."""
    res = compute_idf_sample_weights(
        keys,
        captions,
        beta=beta,
        w_min=w_min,
        w_max=w_max,
        control_mode=control_mode,
        shuffle_seed=shuffle_seed,
        tokenizer_fn=tokenizer_fn,
        stop_words=stop_words,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    buckets = bucket_by_key or {}

    if str(out).endswith(".parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows_list = [
            {
                "key": str(k),
                "num_repeats": 1,
                "sample_weight": float(res.weights_by_key[str(k)]),
                "bucket": str(buckets.get(str(k), res.quintile_by_key[str(k)])),
                "rarity_score": float(res.rarity_by_key[str(k)]),
                "rarity_quintile": str(res.quintile_by_key[str(k)]),
            }
            for k in keys
        ]
        pq.write_table(pa.Table.from_pylist(rows_list), out)
    else:
        payload = {
            "default_repeats": 1,
            "default_weight": 1.0,
            "idf_balancer": {
                "beta": res.beta,
                "w_min": res.w_min,
                "w_max": res.w_max,
                "control_mode": res.control_mode,
                "shuffle_seed": res.shuffle_seed,
                "mean_rarity": res.mean_rarity,
                "quintile_thresholds": list(res.quintile_thresholds),
                "stats": res.stats,
            },
            "rows": {
                str(k): {
                    "num_repeats": 1,
                    "sample_weight": round(res.weights_by_key[str(k)], 8),
                    "bucket": str(buckets.get(str(k), res.quintile_by_key[str(k)])),
                    "rarity_score": round(res.rarity_by_key[str(k)], 6),
                    "rarity_quintile": res.quintile_by_key[str(k)],
                }
                for k in keys
            },
        }
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return out, res


def score_eval_rarity_quintiles(
    eval_captions: Sequence[Any],
    idf_table: Mapping[str, float],
    mean_rarity: float,
    quintile_thresholds: Tuple[float, float, float, float],
    *,
    tokenizer_fn: Optional[Callable[[str], Sequence[str]]] = None,
    stop_words: Optional[Iterable[str]] = DEFAULT_STOP_WORDS,
) -> List[Dict[str, Any]]:
    """Assign each held-out eval caption a rarity score & quintile bucket using the TRAINING IDF table.

    Unseen tokens receive `max_idf` (the highest rarity present in the training table).
    """
    max_idf = max(idf_table.values()) if idf_table else mean_rarity
    out: List[Dict[str, Any]] = []
    for cap in eval_captions:
        text = _extract_caption_text(cap)
        toks = [str(t) for t in tokenizer_fn(text)] if tokenizer_fn is not None else tokenize_caption_words(text, stop_words=stop_words)
        r_val = (sum(idf_table.get(t, max_idf) for t in toks) / float(len(toks))) if toks else float(mean_rarity)
        q_lbl = _quintile_label(r_val, quintile_thresholds)
        band = "rare_fifth" if q_lbl == "Q5_rare" else ("common_fifth" if q_lbl == "Q1_common" else "middle_three_fifths")
        out.append({"rarity_score": float(r_val), "quintile": q_lbl, "band": band})
    return out


def summarize_losses_by_rarity_band(
    per_sample_losses: Sequence[float],
    eval_rarity_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    """Aggregate held-out per-sample losses into `rare_fifth`, `middle_three_fifths`, `common_fifth`, and `overall`."""
    if len(per_sample_losses) != len(eval_rarity_rows):
        raise ValueError("per_sample_losses and eval_rarity_rows must have equal length")
    groups: Dict[str, List[float]] = {
        "rare_fifth": [],
        "middle_three_fifths": [],
        "common_fifth": [],
    }
    for loss_val, row in zip(per_sample_losses, eval_rarity_rows):
        groups[str(row["band"])].append(float(loss_val))

    def _mean(xs: Sequence[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    return {
        "overall": _mean(per_sample_losses),
        "rare_fifth": _mean(groups["rare_fifth"]),
        "middle_three_fifths": _mean(groups["middle_three_fifths"]),
        "common_fifth": _mean(groups["common_fifth"]),
        "rare_count": float(len(groups["rare_fifth"])),
        "mid_count": float(len(groups["middle_three_fifths"])),
        "common_count": float(len(groups["common_fifth"])),
    }


def evaluate_rarity_quintile_gate(
    candidate_bands: Mapping[str, float],
    baseline_beta0_bands: Mapping[str, float],
    noise_bar: float,
    shuffled_bands: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Evaluate Claude's exact Lever 3 pass gate:
    - rare_fifth drops beyond `noise_bar` vs beta=0 baseline,
    - common_fifth does NOT rise beyond `noise_bar` vs beta=0 baseline,
    - if `shuffled_bands` is provided, candidate beats shuffled on rare_fifth beyond `noise_bar`
      (separating true rarity lift from plain emphasis variance).
    """
    bar = max(0.0, float(noise_bar))
    rare_delta = float(candidate_bands["rare_fifth"]) - float(baseline_beta0_bands["rare_fifth"])
    common_delta = float(candidate_bands["common_fifth"]) - float(baseline_beta0_bands["common_fifth"])
    rare_improved = rare_delta < -bar
    common_protected = common_delta <= bar

    beats_shuffled: Optional[bool] = None
    shuffled_rare_gap: Optional[float] = None
    if shuffled_bands is not None:
        shuffled_rare_gap = float(candidate_bands["rare_fifth"]) - float(shuffled_bands["rare_fifth"])
        beats_shuffled = shuffled_rare_gap < -bar

    passed = bool(rare_improved and common_protected and (beats_shuffled is not False))
    return {
        "passed": passed,
        "noise_bar": bar,
        "rare_delta_vs_beta0": round(rare_delta, 6),
        "common_delta_vs_beta0": round(common_delta, 6),
        "rare_improved_beyond_bar": rare_improved,
        "common_within_bar": common_protected,
        "shuffled_rare_gap": round(shuffled_rare_gap, 6) if shuffled_rare_gap is not None else None,
        "beats_shuffled_beyond_bar": beats_shuffled,
    }
