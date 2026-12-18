"""Calculate per-seed and cross-seed Meta-Test Scores (MTS).

The script recursively reads ``fixed_eval_detailed_*.csv`` files and writes:

* ``mts_per_seed.csv``: one row per method and evaluation seed;
* ``mts_summary.csv``: cross-seed means, sample standard deviations, and ranks.

Default score definitions (all component scores are in [0, 1]):

    A_s  = trapezoid_auc(success_rate, adapt_step) / max_step
    V_90 = 1 - T_90 / max_step, or 0 if 90% success is never reached
    F_s  = success_rate at max_step
    Q_s  = 1 - max(collision_rate)
    U_s  = 1 - (max(success_rate) - F_s)
    M_s  = 100 * (0.35*A_s + 0.20*V_90 + 0.15*F_s
                  + 0.20*Q_s + 0.10*U_s)
    MTS  = 0.4*M_interp + 0.6*M_extrap

Example:

    python calculate_mts.py
    python calculate_mts.py --input-dir "A和C系列的测试结果" --output-dir mts_output
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DETAIL_PATTERN = "fixed_eval_detailed_*.csv"
REQUIRED_COLUMNS = {
    "task_idx",
    "adapt_step",
    "success_rate",
    "collision_rate",
    "method",
    "split",
    "eval_seed_id",
}
SPLIT_ALIASES = {
    "interp": "interp",
    "test_interp": "interp",
    "extrap": "extrap",
    "test_extrap": "extrap",
}


@dataclass(frozen=True)
class ScoreConfig:
    """Scoring constants used for every method and seed."""

    max_step: int = 28
    success_threshold: float = 0.90

    auc_weight: float = 0.35
    speed90_weight: float = 0.20
    final_weight: float = 0.15
    safety_weight: float = 0.20
    stability_weight: float = 0.10

    interp_weight: float = 0.40
    extrap_weight: float = 0.60

    def validate(self) -> None:
        component_sum = (
            self.auc_weight
            + self.speed90_weight
            + self.final_weight
            + self.safety_weight
            + self.stability_weight
        )
        split_sum = self.interp_weight + self.extrap_weight
        if not np.isclose(component_sum, 1.0):
            raise ValueError(f"M_s component weights must sum to 1, got {component_sum}.")
        if not np.isclose(split_sum, 1.0):
            raise ValueError(f"MTS split weights must sum to 1, got {split_sum}.")
        if self.max_step <= 0:
            raise ValueError("max_step must be positive.")
        if not 0.0 <= self.success_threshold <= 1.0:
            raise ValueError("success_threshold must be between 0 and 1.")


def _find_detail_files(input_dir: Path) -> list[Path]:
    files = sorted(input_dir.rglob(DETAIL_PATTERN))
    if not files:
        raise FileNotFoundError(
            f"No {DETAIL_PATTERN!r} files were found under {input_dir.resolve()}."
        )
    return files


def load_and_clean(input_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    """Load detailed CSVs and validate rows before task-level aggregation."""

    files = _find_detail_files(input_dir)
    frames: list[pd.DataFrame] = []
    for path in files:
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        frame = frame.copy()
        frame["_source_file"] = str(path)
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data["method"] = data["method"].astype("string").str.strip()
    data["split"] = data["split"].astype("string").str.strip().map(SPLIT_ALIASES)

    numeric_columns = [
        "task_idx",
        "adapt_step",
        "success_rate",
        "collision_rate",
        "eval_seed_id",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    required_for_row = [
        "method",
        "split",
        "task_idx",
        "adapt_step",
        "success_rate",
        "collision_rate",
        "eval_seed_id",
    ]
    invalid_rows = data[required_for_row].isna().any(axis=1) | data["method"].eq("")
    invalid_count = int(invalid_rows.sum())
    if invalid_count:
        warnings.warn(f"Dropping {invalid_count} rows with missing or invalid required values.")
        data = data.loc[~invalid_rows].copy()

    for column in ["task_idx", "adapt_step", "eval_seed_id"]:
        values = data[column].to_numpy(dtype=float)
        if not np.all(np.isclose(values, np.round(values))):
            raise ValueError(f"Column {column!r} contains non-integer values.")
        data[column] = np.round(values).astype(int)

    for column in ["success_rate", "collision_rate"]:
        outside = ~data[column].between(0.0, 1.0, inclusive="both")
        if outside.any():
            examples = data.loc[outside, ["method", "eval_seed_id", "split", column]].head()
            raise ValueError(
                f"Column {column!r} contains values outside [0, 1]. Examples:\n"
                f"{examples.to_string(index=False)}"
            )

    # Remove repeated copies of exactly the same task result. If a task key still
    # has conflicting values, fail instead of silently giving that task extra weight.
    key_columns = ["method", "eval_seed_id", "split", "task_idx", "adapt_step"]
    value_columns = ["success_rate", "collision_rate"]
    before = len(data)
    data = data.drop_duplicates(subset=key_columns + value_columns, keep="first")
    removed = before - len(data)
    if removed:
        warnings.warn(f"Removed {removed} exact duplicate task-step rows.")

    conflicting = data.duplicated(subset=key_columns, keep=False)
    if conflicting.any():
        examples = data.loc[conflicting, key_columns + value_columns].head(10)
        raise ValueError(
            "Conflicting duplicate rows were found for the same task-step key:\n"
            f"{examples.to_string(index=False)}"
        )

    return data, files


def aggregate_task_curves(data: pd.DataFrame) -> pd.DataFrame:
    """Average task metrics at method x seed x split x adaptation step."""

    group_columns = ["method", "eval_seed_id", "split", "adapt_step"]
    curves = (
        data.groupby(group_columns, as_index=False, sort=True)
        .agg(
            success_rate=("success_rate", "mean"),
            collision_rate=("collision_rate", "mean"),
            n_tasks=("task_idx", "nunique"),
        )
        .sort_values(group_columns)
        .reset_index(drop=True)
    )
    return curves


def _normalized_trapezoid_auc(steps: np.ndarray, success: np.ndarray, max_step: int) -> float:
    widths = np.diff(steps)
    trapezoids = widths * (success[:-1] + success[1:]) / 2.0
    return float(np.sum(trapezoids) / float(max_step))


def _invalid_split_result(reason: str) -> dict[str, object]:
    return {
        "valid_split": False,
        "invalid_reason": reason,
        "n_steps": 0,
        "min_tasks_per_step": np.nan,
        "max_tasks_per_step": np.nan,
        "A_s": np.nan,
        "T_90": np.nan,
        "step90_reached": False,
        "V_90": np.nan,
        "F_s": np.nan,
        "max_collision": np.nan,
        "Q_s": np.nan,
        "max_success": np.nan,
        "U_s": np.nan,
        "M_s": np.nan,
    }


def score_split(curve: pd.DataFrame, config: ScoreConfig) -> dict[str, object]:
    """Calculate A_s, V_90, F_s, Q_s, U_s, and M_s for one curve."""

    if curve.empty:
        return _invalid_split_result("split missing")

    curve = curve.loc[curve["adapt_step"].between(0, config.max_step)].copy()
    curve = curve.sort_values("adapt_step")
    steps = curve["adapt_step"].to_numpy(dtype=float)

    reasons: list[str] = []
    if len(curve) < 2:
        reasons.append("fewer than two curve points")
    if 0 not in steps:
        reasons.append("step 0 missing")
    if config.max_step not in steps:
        reasons.append(f"step {config.max_step} missing")
    if reasons:
        result = _invalid_split_result("; ".join(reasons))
        result["n_steps"] = int(len(curve))
        if not curve.empty:
            result["min_tasks_per_step"] = int(curve["n_tasks"].min())
            result["max_tasks_per_step"] = int(curve["n_tasks"].max())
        return result

    success = curve["success_rate"].to_numpy(dtype=float)
    collision = curve["collision_rate"].to_numpy(dtype=float)

    auc_score = np.clip(
        _normalized_trapezoid_auc(steps, success, config.max_step), 0.0, 1.0
    )

    reached_indices = np.flatnonzero(success >= config.success_threshold)
    reached = len(reached_indices) > 0
    if reached:
        t_90 = float(steps[reached_indices[0]])
        speed_score = float(np.clip(1.0 - t_90 / config.max_step, 0.0, 1.0))
    else:
        t_90 = np.nan
        speed_score = 0.0

    final_success = float(success[np.flatnonzero(steps == config.max_step)[0]])
    max_collision = float(np.max(collision))
    safety_score = float(np.clip(1.0 - max_collision, 0.0, 1.0))
    max_success = float(np.max(success))
    stability_score = float(np.clip(1.0 - (max_success - final_success), 0.0, 1.0))

    split_score = 100.0 * (
        config.auc_weight * auc_score
        + config.speed90_weight * speed_score
        + config.final_weight * final_success
        + config.safety_weight * safety_score
        + config.stability_weight * stability_score
    )

    return {
        "valid_split": True,
        "invalid_reason": "",
        "n_steps": int(len(curve)),
        "min_tasks_per_step": int(curve["n_tasks"].min()),
        "max_tasks_per_step": int(curve["n_tasks"].max()),
        "A_s": float(auc_score),
        "T_90": t_90,
        "step90_reached": bool(reached),
        "V_90": speed_score,
        "F_s": final_success,
        "max_collision": max_collision,
        "Q_s": safety_score,
        "max_success": max_success,
        "U_s": stability_score,
        "M_s": float(split_score),
    }


def calculate_per_seed(curves: pd.DataFrame, config: ScoreConfig) -> pd.DataFrame:
    """Build one wide output row for every method and evaluation seed."""

    rows: list[dict[str, object]] = []
    for (method, seed_id), seed_curves in curves.groupby(
        ["method", "eval_seed_id"], sort=True
    ):
        row: dict[str, object] = {
            "method": method,
            "eval_seed_id": int(seed_id),
        }

        for split in ["interp", "extrap"]:
            split_curve = seed_curves.loc[seed_curves["split"].eq(split)]
            scores = score_split(split_curve, config)
            for name, value in scores.items():
                row[f"{split}_{name}"] = value

        valid_seed = bool(row["interp_valid_split"] and row["extrap_valid_split"])
        row["valid_seed"] = valid_seed
        reasons = [
            f"interp: {row['interp_invalid_reason']}"
            if row["interp_invalid_reason"]
            else "",
            f"extrap: {row['extrap_invalid_reason']}"
            if row["extrap_invalid_reason"]
            else "",
        ]
        row["invalid_reason"] = "; ".join(reason for reason in reasons if reason)

        if valid_seed:
            row["M_interp"] = float(row["interp_M_s"])
            row["M_extrap"] = float(row["extrap_M_s"])
            row["MTS"] = (
                config.interp_weight * row["M_interp"]
                + config.extrap_weight * row["M_extrap"]
            )
        else:
            row["M_interp"] = np.nan
            row["M_extrap"] = np.nan
            row["MTS"] = np.nan

        rows.append(row)

    per_seed = pd.DataFrame(rows)
    preferred = [
        "method",
        "eval_seed_id",
        "valid_seed",
        "invalid_reason",
        "MTS",
        "M_interp",
        "M_extrap",
    ]
    remaining = [column for column in per_seed.columns if column not in preferred]
    return per_seed[preferred + remaining].sort_values(
        ["method", "eval_seed_id"]
    ).reset_index(drop=True)


def _mean_std_text(mean: float, std: float) -> str:
    if pd.isna(mean):
        return "NA"
    if pd.isna(std):
        return f"{mean:.3f} ± NA"
    return f"{mean:.3f} ± {std:.3f}"


def _numeric_score_columns() -> list[str]:
    components = ["A_s", "V_90", "F_s", "Q_s", "U_s", "M_s"]
    columns = ["MTS", "M_interp", "M_extrap"]
    columns.extend(f"{split}_{component}" for split in ["interp", "extrap"] for component in components)
    return columns


def summarize_across_seeds(per_seed: pd.DataFrame, min_valid_seeds: int) -> pd.DataFrame:
    """Calculate method-level means and sample standard deviations (ddof=1)."""

    rows: list[dict[str, object]] = []
    score_columns = _numeric_score_columns()

    for method, method_rows in per_seed.groupby("method", sort=True):
        valid = method_rows.loc[method_rows["valid_seed"]].copy()
        valid_count = int(len(valid))
        total_count = int(len(method_rows))
        insufficient = valid_count < min_valid_seeds

        row: dict[str, object] = {
            "method": method,
            "valid_seed_count": valid_count,
            "total_seed_count": total_count,
            "valid_seed_ids": ",".join(str(x) for x in sorted(valid["eval_seed_id"].tolist())),
            "insufficient_valid_seeds": insufficient,
            "seed_status": (
                f"有效 seed 少于 {min_valid_seeds} 个"
                if insufficient
                else "OK"
            ),
        }

        for column in score_columns:
            values = pd.to_numeric(valid[column], errors="coerce").dropna()
            mean = float(values.mean()) if len(values) else np.nan
            std = float(values.std(ddof=1)) if len(values) >= 2 else np.nan
            row[f"{column}_mean"] = mean
            row[f"{column}_std"] = std
            row[f"{column}_mean_std"] = _mean_std_text(mean, std)

        for split in ["interp", "extrap"]:
            reached = valid[f"{split}_step90_reached"].fillna(False).astype(bool)
            count = int(reached.sum())
            row[f"{split}_step90_reached_count"] = count
            row[f"{split}_step90_reached_rate"] = (
                count / valid_count if valid_count else np.nan
            )
            row[f"{split}_step90_reached"] = f"{count}/{valid_count}"

            reached_t90 = pd.to_numeric(
                valid.loc[reached, f"{split}_T_90"], errors="coerce"
            ).dropna()
            t90_mean = float(reached_t90.mean()) if len(reached_t90) else np.nan
            t90_std = float(reached_t90.std(ddof=1)) if len(reached_t90) >= 2 else np.nan
            row[f"{split}_T_90_mean_reached"] = t90_mean
            row[f"{split}_T_90_std_reached"] = t90_std
            row[f"{split}_T_90_mean_std_reached"] = _mean_std_text(t90_mean, t90_std)

        both_reached = (
            valid["interp_step90_reached"].fillna(False).astype(bool)
            & valid["extrap_step90_reached"].fillna(False).astype(bool)
        )
        row["both_splits_step90_reached_count"] = int(both_reached.sum())
        row["both_splits_step90_reached"] = f"{int(both_reached.sum())}/{valid_count}"
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary["rank"] = pd.Series(pd.NA, index=summary.index, dtype="Int64")
    rankable = summary["MTS_mean"].notna()
    summary.loc[rankable, "rank"] = (
        summary.loc[rankable, "MTS_mean"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    preferred = [
        "rank",
        "method",
        "valid_seed_count",
        "total_seed_count",
        "valid_seed_ids",
        "insufficient_valid_seeds",
        "seed_status",
        "MTS_mean",
        "MTS_std",
        "MTS_mean_std",
        "M_interp_mean_std",
        "M_extrap_mean_std",
        "interp_step90_reached",
        "extrap_step90_reached",
        "both_splits_step90_reached",
    ]
    remaining = [column for column in summary.columns if column not in preferred]
    return summary[preferred + remaining].sort_values(
        ["rank", "method"], na_position="last"
    ).reset_index(drop=True)


def write_outputs(
    per_seed: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_path = output_dir / "mts_per_seed.csv"
    summary_path = output_dir / "mts_summary.csv"

    # UTF-8 with BOM opens cleanly in common Chinese-language Excel installations.
    per_seed.to_csv(per_seed_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    return per_seed_path, summary_path


def build_parser() -> argparse.ArgumentParser:
    default_input = Path(__file__).resolve().parent / "A和C系列的测试结果"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to --input-dir.",
    )
    parser.add_argument("--max-step", type=int, default=28)
    parser.add_argument("--success-threshold", type=float, default=0.90)
    parser.add_argument("--min-valid-seeds", type=int, default=3)

    parser.add_argument("--auc-weight", type=float, default=0.35)
    parser.add_argument("--speed90-weight", type=float, default=0.20)
    parser.add_argument("--final-weight", type=float, default=0.15)
    parser.add_argument("--safety-weight", type=float, default=0.20)
    parser.add_argument("--stability-weight", type=float, default=0.10)
    parser.add_argument("--interp-weight", type=float, default=0.40)
    parser.add_argument("--extrap-weight", type=float, default=0.60)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = ScoreConfig(
        max_step=args.max_step,
        success_threshold=args.success_threshold,
        auc_weight=args.auc_weight,
        speed90_weight=args.speed90_weight,
        final_weight=args.final_weight,
        safety_weight=args.safety_weight,
        stability_weight=args.stability_weight,
        interp_weight=args.interp_weight,
        extrap_weight=args.extrap_weight,
    )
    config.validate()
    if args.min_valid_seeds <= 0:
        raise ValueError("min-valid-seeds must be positive.")

    input_dir = args.input_dir.resolve()
    output_dir = (args.output_dir or input_dir).resolve()

    data, files = load_and_clean(input_dir)
    curves = aggregate_task_curves(data)
    per_seed = calculate_per_seed(curves, config)
    summary = summarize_across_seeds(per_seed, args.min_valid_seeds)
    per_seed_path, summary_path = write_outputs(per_seed, summary, output_dir)

    print(f"Loaded {len(files)} detailed CSV files and {len(data)} cleaned task-step rows.")
    print(f"Built {len(curves)} method-seed-split-step curve points.")
    print(f"Wrote {per_seed_path}")
    print(f"Wrote {summary_path}")
    print("\nMTS ranking:")
    print(
        summary[["rank", "method", "MTS_mean_std", "valid_seed_count", "seed_status"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
