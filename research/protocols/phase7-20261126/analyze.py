"""Estimate Phase 7 AUC contrasts with maps as the paired sampling unit."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 20261119
REPETITIONS = 10_000
CONTRASTS = {
    "normal_mixed_minus_off": ([(0, 1, 1), (0, 0, -1)], 0.95),
    "dropout_minus_normal_benefit": ([(1, 1, 1), (1, 0, -1), (0, 1, -1), (0, 0, 1)], 0.975),
    "burst_minus_normal_benefit": ([(2, 1, 1), (2, 0, -1), (0, 1, -1), (0, 0, 1)], 0.975),
}


def contrast(
    scores: np.ndarray, strata: list[str], terms: list[tuple[int, int, int]], confidence: float
) -> dict:
    """Keep both seeds together on each map and all maps within their stratum."""
    values = np.stack([scores[:, :, fault, method] for fault, method, _ in terms], axis=-1)
    weights = np.asarray([coefficient for _, _, coefficient in terms])
    observed = np.isfinite(values)
    complete = observed.all(axis=(1, 2))
    known = np.where(observed, values * weights, 0)
    low = np.where(observed, known, np.minimum(weights, 0)).sum(axis=2).mean(axis=1)
    high = np.where(observed, known, np.maximum(weights, 0)).sum(axis=2).mean(axis=1)
    map_delta = known.sum(axis=2).mean(axis=1)
    groups = [np.flatnonzero(np.asarray(strata) == name) for name in sorted(set(strata))]
    paired = [map_delta[idx[complete[idx]]] for idx in groups]
    by_stratum = [
        {"name": name, "planned_maps": len(idx), "paired_maps": len(v), "estimate": float(v.mean()) if len(v) else None}
        for name, idx, v in zip(sorted(set(strata)), groups, paired, strict=True)
    ]
    result = {
        "estimate": None, "interval": None, "confidence": confidence, "strata": by_stratum,
        "planned_maps": len(strata), "paired_maps": int(complete.sum()),
        "missing_auc_bounds": [float(np.mean([v[idx].mean() for idx in groups])) for v in (low, high)],
    }
    if all(len(v) for v in paired):
        result["estimate"] = float(np.mean([v.mean() for v in paired]))
        rng = np.random.Generator(np.random.PCG64(SEED))
        draws = [rng.choice(v, size=(REPETITIONS, len(v))).mean(axis=1) for v in paired]
        alpha = (1 - confidence) / 2
        result["interval"] = np.quantile(np.mean(draws, axis=0), [alpha, 1 - alpha]).tolist()
    return result


def analyze(lock_path: Path, manifest_dir: Path, results: Path) -> dict:
    from ir2_benchmark.evaluation.records import completed_result, file_hash
    from ir2_benchmark.evaluation.scenarios import read_task_manifest

    manifest = manifest_dir / "tasks.jsonl"
    frozen = json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))
    if file_hash(manifest) != frozen["tasks_sha256"] or file_hash(lock_path) != frozen["design_lock_sha256"]:
        raise ValueError("Manifest or design lock hash mismatch")
    design = json.loads(lock_path.read_text(encoding="utf-8"))
    maps = design["maps"]
    methods = design["design"]["method_ids"]
    planned_slots = itertools.product(range(len(maps)), range(2), range(3), range(2))
    scores = np.full((len(maps), 2, 3, 2), np.nan)
    outcome_counts = Counter()
    for task, (m, seed, fault, method) in zip(read_task_manifest(manifest), planned_slots, strict=True):
        scene = task.scenario
        if (
            scene.map_scenario_hash != maps[m]["scenario_hash"]
            or scene.fault_mode != fault
            or task.method.method_id != methods[method]
        ):
            raise ValueError("Frozen manifest ordering differs from protocol")
        result_file = results / "results" / (task.result_id + ".json")
        if not result_file.is_file():
            outcome = "pending"
        elif not completed_result(result_file, task):
            outcome = "invalid_record"
        else:
            row = json.loads(result_file.read_text(encoding="utf-8"))["result"]
            outcome = row["outcome"]
            if outcome in ("success", "timeout"):
                scores[m, seed, fault, method] = row["metrics"]["auc"]
        outcome_counts[f"{fault}:{methods[method]}:{outcome}"] += 1

    strata = [f"{r['source']}:{r['family']}" for r in maps]
    return {
        "tasks_sha256": frozen["tasks_sha256"],
        "map_sampling_seed": SEED,
        "bootstrap_repetitions": REPETITIONS,
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "eligible_for_formal_reporting": bool(np.isfinite(scores).all()),
        "auc_contrasts": {k: contrast(scores, strata, terms, ci) for k, (terms, ci) in CONTRASTS.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--design-lock", "--manifest-dir", "--results", "--output"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.design_lock, args.manifest_dir, args.results)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
