from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from calculate_mts import (
    ScoreConfig,
    aggregate_task_curves,
    calculate_per_seed,
    load_and_clean,
    summarize_across_seeds,
)
from experiment_config import ExperimentSpec, RunnerConfig


SCORE_COLUMNS = [
    "MTS",
    "M_interp",
    "M_extrap",
    *[
        f"{split}_{component}"
        for split in ("interp", "extrap")
        for component in ("A_s", "V_90", "F_s", "Q_s", "U_s", "M_s")
    ],
]


def _metadata_frame(experiments: Iterable[ExperimentSpec]) -> pd.DataFrame:
    return pd.DataFrame([item.metadata() for item in experiments])


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6f")


def _mean_std_text(mean: float, std: float) -> str:
    if pd.isna(mean):
        return "NA"
    if pd.isna(std):
        return f"{mean:.3f} ± NA"
    return f"{mean:.3f} ± {std:.3f}"


def aggregate_train_seeds(
    per_eval_seed: pd.DataFrame,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = per_eval_seed.loc[per_eval_seed["valid_seed"].astype(bool)].copy()
    numeric = [column for column in SCORE_COLUMNS if column in valid.columns]
    if valid.empty:
        return pd.DataFrame(), pd.DataFrame()

    run_rows: List[Dict[str, object]] = []
    for method, group in valid.groupby("method", sort=True):
        row: Dict[str, object] = {
            "method": method,
            "valid_eval_seed_count": int(group["eval_seed_id"].nunique()),
            "eval_seed_ids": ",".join(str(x) for x in sorted(group["eval_seed_id"].unique())),
        }
        for column in numeric:
            row[f"{column}_eval_mean"] = float(group[column].mean())
            row[f"{column}_eval_std"] = float(group[column].std(ddof=1)) if len(group) > 1 else np.nan
        run_rows.append(row)
    per_train_seed = pd.DataFrame(run_rows).merge(metadata, on="method", how="left", validate="one_to_one")

    group_columns = ["analysis_group", "entropy_scope", "entropy_coef"]
    entropy_rows: List[Dict[str, object]] = []
    for keys, group in per_train_seed.groupby(group_columns, dropna=False, sort=True):
        row = dict(zip(group_columns, keys))
        row["train_seed_count"] = int(group["train_seed"].nunique())
        row["train_seeds"] = ",".join(str(x) for x in sorted(group["train_seed"].dropna().astype(int).unique()))
        for column in numeric:
            source = f"{column}_eval_mean"
            values = pd.to_numeric(group[source], errors="coerce").dropna()
            mean = float(values.mean()) if not values.empty else np.nan
            std = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            row[f"{column}_mean"] = mean
            row[f"{column}_std"] = std
            row[f"{column}_mean_std"] = _mean_std_text(mean, std)
        entropy_rows.append(row)
    by_entropy = pd.DataFrame(entropy_rows)
    if not by_entropy.empty:
        by_entropy["rank"] = by_entropy["MTS_mean"].rank(method="min", ascending=False).astype("Int64")
        preferred = [
            "rank",
            "analysis_group",
            "entropy_scope",
            "entropy_coef",
            "train_seed_count",
            "train_seeds",
            "MTS_mean",
            "MTS_std",
            "MTS_mean_std",
        ]
        by_entropy = by_entropy[preferred + [c for c in by_entropy.columns if c not in preferred]]
        by_entropy = by_entropy.sort_values(["rank", "analysis_group", "entropy_coef"]).reset_index(drop=True)
    return per_train_seed, by_entropy


def aggregate_results(
    config: RunnerConfig,
    profile_name: str,
) -> Dict[str, Path]:
    eval_root = config.output_root / "evaluation" / profile_name
    summary_dir = config.output_root / "summary" / profile_name
    score_config = ScoreConfig()
    score_config.validate()

    data, files = load_and_clean(eval_root)
    curves = aggregate_task_curves(data)
    per_eval_seed = calculate_per_seed(curves, score_config)
    summary = summarize_across_seeds(per_eval_seed, config.min_valid_eval_seeds)

    metadata = _metadata_frame(config.experiments)
    per_eval_seed = per_eval_seed.merge(metadata, on="method", how="left", validate="many_to_one")
    summary = summary.merge(metadata, on="method", how="left", validate="one_to_one")
    per_train_seed, by_entropy = aggregate_train_seeds(per_eval_seed, metadata)

    paths = {
        "per_seed": summary_dir / "mts_per_seed.csv",
        "per_eval_seed": summary_dir / "mts_per_eval_seed.csv",
        "method_summary": summary_dir / "mts_summary.csv",
        "per_train_seed": summary_dir / "mts_per_train_seed.csv",
        "by_entropy": summary_dir / "mts_by_entropy.csv",
        "manifest": summary_dir / "experiment_manifest.csv",
    }
    _write_csv(per_eval_seed, paths["per_seed"])
    _write_csv(per_eval_seed, paths["per_eval_seed"])
    _write_csv(summary, paths["method_summary"])
    _write_csv(per_train_seed, paths["per_train_seed"])
    _write_csv(by_entropy, paths["by_entropy"])
    _write_csv(metadata, paths["manifest"])

    print(
        f"[aggregate] loaded {len(files)} detailed files, {len(data)} task-step rows, "
        f"{len(per_eval_seed)} run/eval-seed scores"
    )
    for name, path in paths.items():
        print(f"[aggregate] {name}: {path}")
    return paths
