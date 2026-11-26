"""Materialize the frozen Phase 7 design for the existing runner."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from ir2_benchmark.agents.baselines import make_baseline_method
from ir2_benchmark.config import load_config
from ir2_benchmark.evaluation.records import file_hash
from ir2_benchmark.evaluation.scenarios import (
    EvaluationMap,
    read_task_manifest,
    scenario_matrix,
    tasks,
    write_task_manifest,
)

LOCK_SHA256 = "6c6271f2f6771d8feab6509afea6a94b52b06bd882a9264adf97ddbab75f80e0"


def freeze(project: Path, lock_path: Path, config_path: Path, output: Path) -> None:
    if file_hash(lock_path) != LOCK_SHA256:
        raise ValueError("The Phase 7 design lock changed")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    design = lock["design"]
    if file_hash(config_path) != lock["source_sha256"][design["cfg"]]:
        raise ValueError("The frozen C1024 configuration changed")
    config = load_config(config_path)
    maps = []
    for row in lock["maps"]:
        relative = Path(row["path"])
        path = (project / relative).resolve(strict=True)
        if not path.is_relative_to(project) or file_hash(path) != row["png_sha256"]:
            raise ValueError(f"Frozen PNG failed verification: {path}")
        maps.append(EvaluationMap(
            relative.as_posix(), row["occupancy_hash"], row["split"], row["source"],
            row["family"], row["bucket"], row["scenario_hash"],
        ))
    conditions = design["link_conditions"]
    methods = tuple(make_baseline_method("nearest_frontier", mode) for mode in ("off", "mixed"))
    matrix = itertools.product(
        (m.scenario_hash for m in maps), design["seeds"],
        (c["name"] for c in conditions), (m.method_id for m in methods),
    )
    key_hash = hashlib.sha256(json.dumps(list(matrix), separators=(",", ":")).encode()).hexdigest()
    if key_hash != design["planned_key_sha256"]:
        raise ValueError("The task order differs from the design lock")
    planned = tuple(tasks(scenario_matrix(
        maps, config,
        seeds=tuple(design["seeds"]), n_agents=(design["n_agents"],),
        budgets=(design["per_robot_budget_bytes"],),
        conditions=tuple((c["fault_mode"], c["dropout_probability"], c["burst_duration"]) for c in conditions),
    ), methods))
    if len(planned) != 576 or len({task.result_id for task in planned}) != 576:
        raise ValueError("The design must produce 576 distinct runner tasks")

    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "tasks.jsonl"
    write_task_manifest(manifest, planned)
    if tuple(read_task_manifest(manifest)) != planned:
        raise ValueError("Runner task manifest did not round-trip")

    by_group = {}
    for fault in range(3):
        for method in methods:
            group = [task for task in planned if task.scenario.fault_mode == fault and task.method == method]
            if len(group) != 96:
                raise ValueError("Each link and method combination must contain 96 tasks")
            for start in range(0, len(group), 24):
                name = f"fault-{fault}-{method.method_id}-{start // 24 + 1:02d}.jsonl"
                shard = output / "shards" / name
                write_task_manifest(shard, group[start : start + 24])
                by_group[name] = file_hash(shard)

    summary = {
        "protocol": lock["protocol_version"],
        "engineering_base_commit": lock["engineering_base_commit"],
        "design_lock_sha256": LOCK_SHA256,
        "tasks_sha256": file_hash(manifest),
        "planner_sha256": file_hash(Path(__file__)),
        "maps_verified": len(maps),
        "tasks": len(planned),
        "execution_started": False,
        "relative_map_paths": True,
        "shards": by_group,
    }
    (output / "manifest.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "shards": len(by_group)}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--project", "--design-lock", "--config", "--output"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args()
    freeze(args.project.resolve(strict=True), args.design_lock, args.config, args.output)
