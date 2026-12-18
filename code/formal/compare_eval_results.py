from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from calculate_mts import load_and_clean


KEY_COLUMNS = ["eval_seed_id", "split", "task_idx", "adapt_step"]
METRIC_COLUMNS = ["success_rate", "collision_rate"]


def _select_method(data: pd.DataFrame, requested: str | None, side: str) -> tuple[pd.DataFrame, str]:
    methods = sorted(data["method"].dropna().astype(str).unique())
    if requested is None:
        if len(methods) != 1:
            raise ValueError(f"{side} contains methods {methods}; specify --{side}-method.")
        requested = methods[0]
    selected = data.loc[data["method"].astype(str).eq(requested)].copy()
    if selected.empty:
        raise ValueError(f"{side} method {requested!r} was not found; available={methods}")
    return selected, requested


def _canonical_task_jsons(root: Path) -> Dict[str, str]:
    output: Dict[str, str] = {}
    for path in root.rglob("eval_tasks_*.json"):
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        output[path.name] = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return output


def compare(
    reference_dir: Path,
    candidate_dir: Path,
    reference_method: str | None,
    candidate_method: str | None,
    tolerance: float,
    allow_subset: bool,
) -> bool:
    reference, reference_files = load_and_clean(reference_dir)
    candidate, candidate_files = load_and_clean(candidate_dir)
    reference, reference_name = _select_method(reference, reference_method, "reference")
    candidate, candidate_name = _select_method(candidate, candidate_method, "candidate")

    reference = reference[KEY_COLUMNS + METRIC_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True)
    candidate = candidate[KEY_COLUMNS + METRIC_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True)
    merged = reference.merge(
        candidate,
        on=KEY_COLUMNS,
        how="outer",
        suffixes=("_reference", "_candidate"),
        indicator=True,
    )
    if allow_subset:
        missing = merged.loc[merged["_merge"].eq("right_only")]
        comparable = merged.loc[merged["_merge"].eq("both")].copy()
    else:
        missing = merged.loc[~merged["_merge"].eq("both")]
        comparable = merged.loc[merged["_merge"].eq("both")].copy()

    print(
        f"[compare] reference={reference_name} files={len(reference_files)} rows={len(reference)}; "
        f"candidate={candidate_name} files={len(candidate_files)} rows={len(candidate)}"
    )
    passed = missing.empty
    if not missing.empty:
        print(f"[compare] key mismatch rows={len(missing)}")
        print(missing[KEY_COLUMNS + ["_merge"]].head(20).to_string(index=False))

    for metric in METRIC_COLUMNS:
        left = comparable[f"{metric}_reference"].to_numpy(dtype=float)
        right = comparable[f"{metric}_candidate"].to_numpy(dtype=float)
        difference = np.abs(left - right)
        max_difference = float(np.nanmax(difference)) if difference.size else np.nan
        mismatch_count = int(np.sum(~np.isclose(left, right, atol=tolerance, rtol=0.0, equal_nan=True)))
        print(f"[compare] {metric}: max_abs_diff={max_difference:.12g} mismatches={mismatch_count}")
        passed = passed and mismatch_count == 0

    reference_tasks = _canonical_task_jsons(reference_dir)
    candidate_tasks = _canonical_task_jsons(candidate_dir)
    common_names = sorted(set(reference_tasks) & set(candidate_tasks))
    task_mismatches = [name for name in common_names if reference_tasks[name] != candidate_tasks[name]]
    print(
        f"[compare] task_json common={len(common_names)} mismatches={len(task_mismatches)} "
        f"reference_only={len(set(reference_tasks) - set(candidate_tasks))} "
        f"candidate_only={len(set(candidate_tasks) - set(reference_tasks))}"
    )
    if task_mismatches:
        print("[compare] mismatched task files:", ", ".join(task_mismatches))
        passed = False
    print("[compare] PASS" if passed else "[compare] FAIL")
    return passed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare old and new fixed-seed evaluation outputs.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference-method")
    parser.add_argument("--candidate-method")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--allow-subset", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    passed = compare(
        reference_dir=args.reference.resolve(),
        candidate_dir=args.candidate.resolve(),
        reference_method=args.reference_method,
        candidate_method=args.candidate_method,
        tolerance=args.tolerance,
        allow_subset=args.allow_subset,
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

