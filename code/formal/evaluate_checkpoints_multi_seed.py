from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import inspect
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_STEPS = [0, 1, 2, 4, 8, 11, 14, 16, 20, 21, 24, 28]
CURVE_METRICS = [
    "success_rate",
    "collision_rate",
    "completion_ratio",
    "avg_reward",
    "min_goal_dist",
    "final_goal_dist",
    "episode_len",
]


def load_eval_module(module_path: str):
    path = Path(module_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    path = path.resolve()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load evaluation module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_steps(values: Optional[List[str]]) -> List[int]:
    if not values:
        return DEFAULT_STEPS
    out: List[int] = []
    for raw in values:
        for item in raw.replace(",", " ").split():
            if item:
                out.append(int(item))
    return sorted(set(out))


def build_fixed_eval_tasks(module, split: str, n_tasks: int, task_seed: int):
    sampler = module.MetaTaskSampler(split=split, seed=task_seed)
    return [sampler.sample() for _ in range(n_tasks)]


def save_eval_tasks_json(tasks, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([task.to_env_dict() for task in tasks], f, indent=2, ensure_ascii=False)


def load_policy_from_checkpoint(module, policy, checkpoint_path: str, device):
    import torch

    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict):
        for key in ("policy_state_dict", "model_state_dict", "state_dict"):
            if key in ckpt:
                state_dict = ckpt[key]
                break
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported checkpoint format for {checkpoint_path}: {type(ckpt)}")
    policy.load_state_dict(state_dict)
    return policy


def mean_result(results: List[Dict[str, Any]], key: str, default: float = np.nan) -> float:
    vals = [float(item.get(key, default)) for item in results]
    return float(np.mean(vals)) if vals else float(default)


def set_global_rng(module, seed: int) -> None:
    """Make stochastic Support adaptation independent of process/job order."""
    random.seed(seed)
    np.random.seed(seed)
    module.torch.manual_seed(seed)
    if module.torch.cuda.is_available():
        module.torch.cuda.manual_seed_all(seed)


def evaluate_one_task_adaptation_curve(
    module,
    policy,
    task,
    ppo_cfg,
    device,
    task_idx: int,
    adaptation_steps: List[int],
    support_seed_base: int,
    eval_seed_base: int,
    n_eval_episodes: int,
    fast_test: bool = False,
) -> List[Dict[str, Any]]:
    steps = sorted(set(int(x) for x in adaptation_steps))
    if not steps:
        return []

    adapted = module.clone_policy(policy).to(device)
    max_step = max(steps)
    rows: List[Dict[str, Any]] = []

    def eval_at_step(step: int) -> Dict[str, Any]:
        results = []
        for ep_idx in range(n_eval_episodes):
            eval_seed = eval_seed_base + task_idx * 10000 + ep_idx
            env_eval = module.make_env_from_task(task, seed=eval_seed)
            result = module.run_eval_episode(
                adapted,
                env_eval,
                device=device,
                deterministic=True,
                save_traj=False,
            )
            env_eval.close()
            results.append(result)
        return {
            "task_idx": int(task_idx),
            "adapt_step": int(step),
            "success_rate": mean_result(results, "success", 0.0),
            "collision_rate": mean_result(results, "collision", 0.0),
            "truncation_rate": mean_result(results, "truncation", 0.0),
            "avg_reward": mean_result(results, "reward", 0.0),
            "completion_ratio": mean_result(results, "completion_ratio", 0.0),
            "min_goal_dist": mean_result(results, "min_goal_dist", np.nan),
            "final_goal_dist": mean_result(results, "final_goal_dist", np.nan),
            "episode_len": mean_result(results, "episode_len", 0.0),
            "final_sequence_idx": mean_result(results, "final_sequence_idx", 0.0),
            "n_eval_episodes": int(n_eval_episodes),
        }

    if 0 in steps:
        rows.append(eval_at_step(0))

    for step in range(1, max_step + 1):
        env_support = module.make_env_from_task(
            task,
            seed=support_seed_base + task_idx * 10000 + step,
        )
        support_batch = module.collect_rollout(
            adapted,
            env_support,
            device=device,
            n_episodes=ppo_cfg.support_episodes,
            deterministic=False,
        )
        adapt_kwargs = {}
        if fast_test and "collect_diagnostics" in inspect.signature(module.inner_adapt).parameters:
            adapt_kwargs["collect_diagnostics"] = False
        adapted, _ = module.inner_adapt(
            adapted,
            support_batch,
            ppo_cfg,
            device,
            **adapt_kwargs,
        )
        env_support.close()
        if step in steps:
            rows.append(eval_at_step(step))

    return rows


def first_step_at_threshold(curve: pd.DataFrame, threshold: float) -> float:
    hit = curve[curve["success_rate"] >= threshold]
    if hit.empty:
        return np.nan
    return float(hit.sort_values("adapt_step").iloc[0]["adapt_step"])


def per_seed_method_metrics(curve: pd.DataFrame, method: str, split: str) -> Dict[str, Any]:
    curve = curve.sort_values("adapt_step")
    final = curve.iloc[-1]
    best_success = float(curve["success_rate"].max())
    final_success = float(final["success_rate"])
    return {
        "method": method,
        "split": split,
        "success_auc": float(curve["success_rate"].mean()),
        "step_to_90_success": first_step_at_threshold(curve, 0.9),
        "step_to_100_success": first_step_at_threshold(curve, 1.0),
        "final_success_rate": final_success,
        "final_collision_rate": float(final["collision_rate"]),
        "max_collision_rate": float(curve["collision_rate"].max()),
        "final_completion_ratio": float(final["completion_ratio"]),
        "final_avg_reward": float(final["avg_reward"]),
        "best_success_rate": best_success,
        "stability_drop": float(best_success - final_success),
    }


def evaluate_fixed_seed_split(
    module,
    checkpoint_map: Dict[str, str],
    split: str,
    n_tasks: int,
    task_seed: int,
    support_seed_base: int,
    eval_seed_base: int,
    n_eval_episodes: int,
    adaptation_steps: List[int],
    device,
    save_dir: str,
    eval_seed_id: int,
    ppo_overrides: Optional[Dict[str, Any]] = None,
    rng_seed_base: Optional[int] = None,
    fast_test: bool = False,
    result_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    os.makedirs(save_dir, exist_ok=True)
    tasks = build_fixed_eval_tasks(module, split, n_tasks, task_seed)
    save_eval_tasks_json(tasks, os.path.join(save_dir, f"eval_tasks_{split}_seed{task_seed}.json"))

    ppo_cfg = module.PPOConfig(**dict(ppo_overrides or {}))
    detailed_rows: List[Dict[str, Any]] = []
    curve_parts: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, Any]] = []

    env = module.make_env_from_task(tasks[0], seed=eval_seed_base)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    env.close()

    for method, checkpoint_path in checkpoint_map.items():
        print(f"[eval] eval_seed_id={eval_seed_id} split={split} method={method}")
        print(f"[eval] checkpoint_path={checkpoint_path}")
        policy = module.MLPActorCritic(obs_dim, act_dim).to(device)
        policy = load_policy_from_checkpoint(module, policy, checkpoint_path, device)

        method_rows: List[Dict[str, Any]] = []
        for task_idx, task in enumerate(tasks):
            if rng_seed_base is not None:
                set_global_rng(module, int(rng_seed_base) + int(task_idx))
            method_rows.extend(
                evaluate_one_task_adaptation_curve(
                    module=module,
                    policy=policy,
                    task=task,
                    ppo_cfg=ppo_cfg,
                    device=device,
                    task_idx=task_idx,
                    adaptation_steps=adaptation_steps,
                    support_seed_base=support_seed_base,
                    eval_seed_base=eval_seed_base,
                    n_eval_episodes=n_eval_episodes,
                    fast_test=fast_test,
                )
            )

        for row in method_rows:
            row["method"] = method
            row["method_name"] = method
            row["checkpoint_path"] = checkpoint_path
            row["split"] = split
            row["eval_seed_id"] = int(eval_seed_id)
            for key, value in dict(result_metadata or {}).items():
                row.setdefault(key, value)
        detailed_rows.extend(method_rows)

        method_df = pd.DataFrame(method_rows)
        curve = (
            method_df.groupby(["adapt_step"], as_index=False)[
                ["success_rate", "collision_rate", "truncation_rate", "avg_reward",
                 "completion_ratio", "min_goal_dist", "final_goal_dist",
                 "episode_len", "final_sequence_idx"]
            ]
            .mean()
            .sort_values("adapt_step")
        )
        curve["method"] = method
        curve["split"] = split
        curve["eval_seed_id"] = int(eval_seed_id)
        for key, value in dict(result_metadata or {}).items():
            curve[key] = value
        curve_parts.append(curve)

        summary = per_seed_method_metrics(curve, method, split)
        summary.update({
            "checkpoint_path": checkpoint_path,
            "n_tasks": int(n_tasks),
            "n_eval_episodes": int(n_eval_episodes),
            "task_seed": int(task_seed),
            "support_seed_base": int(support_seed_base),
            "eval_seed_base": int(eval_seed_base),
            "eval_seed_id": int(eval_seed_id),
            "rng_seed_base": rng_seed_base,
            "fast_test": bool(fast_test),
        })
        for key, value in dict(result_metadata or {}).items():
            summary.setdefault(key, value)
        summary_rows.append(summary)

    detailed_df = pd.DataFrame(detailed_rows)
    curve_df = pd.concat(curve_parts, ignore_index=True) if curve_parts else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)
    detailed_df.to_csv(os.path.join(save_dir, f"fixed_eval_detailed_{split}.csv"), index=False)
    curve_df.to_csv(os.path.join(save_dir, f"fixed_eval_curve_{split}.csv"), index=False)
    summary_df.to_csv(os.path.join(save_dir, f"fixed_eval_summary_{split}.csv"), index=False)
    with open(os.path.join(save_dir, f"fixed_eval_summary_{split}.json"), "w", encoding="utf-8") as f:
        json.dump(summary_df.to_dict(orient="records"), f, indent=2, ensure_ascii=False)
    return detailed_df, curve_df, summary_df


def nan_list_string(values: List[float]) -> str:
    parts = []
    for value in values:
        if pd.isna(value):
            parts.append("nan")
        elif float(value).is_integer():
            parts.append(str(int(value)))
        else:
            parts.append(str(float(value)))
    return "[" + ", ".join(parts) + "]"


def aggregate_multi_seed_curves(seed_curves: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for (method, adapt_step), group in seed_curves.groupby(["method", "adapt_step"]):
        row = {
            "method": method,
            "split": split,
            "adapt_step": int(adapt_step),
            "n_eval_seeds": int(group["eval_seed_id"].nunique()),
        }
        for metric in CURVE_METRICS:
            vals = group[metric].astype(float).to_numpy()
            row[f"{metric}_mean"] = float(np.nanmean(vals))
            row[f"{metric}_std"] = float(np.nanstd(vals))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["method", "adapt_step"])


def aggregate_multi_seed_methods(seed_summaries: pd.DataFrame, split: str) -> pd.DataFrame:
    metrics = [
        "success_auc",
        "step_to_90_success",
        "step_to_100_success",
        "final_success_rate",
        "final_collision_rate",
        "max_collision_rate",
        "final_completion_ratio",
        "final_avg_reward",
        "best_success_rate",
        "stability_drop",
    ]
    rows = []
    for method, group in seed_summaries.groupby("method"):
        row = {
            "method": method,
            "split": split,
            "n_eval_seeds": int(group["eval_seed_id"].nunique()),
        }
        for metric in metrics:
            vals = group[metric].astype(float).to_numpy()
            row[f"{metric}_mean"] = float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else np.nan
            row[f"{metric}_std"] = float(np.nanstd(vals)) if np.any(~np.isnan(vals)) else np.nan
            if metric in ("step_to_90_success", "step_to_100_success"):
                row[f"{metric}_values"] = nan_list_string(list(vals))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("method")


def save_png_pdf(fig, base_path: str):
    fig.savefig(base_path + ".png", dpi=220, bbox_inches="tight")
    fig.savefig(base_path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def plot_success_curve(curve_df: pd.DataFrame, split: str, fig_dir: str):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=220)
    for method, group in curve_df.groupby("method"):
        group = group.sort_values("adapt_step")
        x = group["adapt_step"].to_numpy()
        y = group["success_rate_mean"].to_numpy()
        yerr = group["success_rate_std"].to_numpy()
        ax.plot(x, y, marker="o", label=method)
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.18)
    ax.set_xlabel("meta-test adaptation step")
    ax.set_ylabel("success_rate")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Success Rate Adaptation Curve ({split})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save_png_pdf(fig, os.path.join(fig_dir, f"success_curve_{split}"))


def plot_bar(summary_df: pd.DataFrame, split: str, fig_dir: str, metric: str, ylabel: str, filename: str):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=220)
    data = summary_df.sort_values("method")
    x = np.arange(len(data))
    means = data[f"{metric}_mean"].astype(float).to_numpy()
    stds = data[f"{metric}_std"].astype(float).to_numpy()
    plot_means = means.copy()
    plot_stds = stds.copy()
    if metric == "step_to_90_success":
        plot_means = np.where(np.isnan(plot_means), max(DEFAULT_STEPS) + 2, plot_means)
        plot_stds = np.where(np.isnan(plot_stds), 0.0, plot_stds)
    ax.bar(x, plot_means, yerr=plot_stds, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(data["method"].tolist(), rotation=30, ha="right")
    ax.set_xlabel("method")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} ({split})")
    ax.grid(True, axis="y", alpha=0.3)

    if metric == "step_to_90_success":
        for idx, (_, row) in enumerate(data.iterrows()):
            values = []
            for token in str(row.get("step_to_90_success_values", "[]")).strip("[]").split(","):
                token = token.strip()
                if token:
                    values.append(np.nan if token == "nan" else float(token))
            reached = sum(0 if np.isnan(v) else 1 for v in values)
            if np.isnan(row[f"{metric}_mean"]):
                ax.text(idx, plot_means[idx] + 0.5, "N.R.", ha="center", va="bottom")
            else:
                ax.text(
                    idx,
                    plot_means[idx] + plot_stds[idx] + 0.5,
                    f"{reached}/{len(values)} reached",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    plt.tight_layout()
    save_png_pdf(fig, os.path.join(fig_dir, filename))


def make_figures(curve_by_split: Dict[str, pd.DataFrame], method_by_split: Dict[str, pd.DataFrame], save_dir: str):
    fig_dir = os.path.join(save_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    for split in ("test_interp", "test_extrap"):
        curve_df = curve_by_split.get(split, pd.DataFrame())
        method_df = method_by_split.get(split, pd.DataFrame())
        if curve_df.empty or method_df.empty:
            continue
        plot_success_curve(curve_df, split, fig_dir)
        plot_bar(method_df, split, fig_dir, "success_auc", "success_auc", f"success_auc_bar_{split}")
        plot_bar(method_df, split, fig_dir, "max_collision_rate", "max_collision_rate", f"max_collision_bar_{split}")
        plot_bar(method_df, split, fig_dir, "step_to_90_success", "step_to_90_success", f"step_to_90_bar_{split}")


def evaluate_multi_seed(
    module_path: str,
    checkpoint_map: Dict[str, str],
    save_dir: str,
    n_tasks: int,
    n_eval_episodes: int,
    eval_seed_ids: List[int],
    adaptation_steps: List[int],
    device_str: str,
):
    import torch

    module = load_eval_module(module_path)
    device = torch.device(device_str)
    os.makedirs(save_dir, exist_ok=True)
    multi_dir = os.path.join(save_dir, "multi_seed_summary")
    os.makedirs(multi_dir, exist_ok=True)

    curve_by_split: Dict[str, List[pd.DataFrame]] = {"test_interp": [], "test_extrap": []}
    summary_by_split: Dict[str, List[pd.DataFrame]] = {"test_interp": [], "test_extrap": []}

    print("[config] module_path:", module_path)
    print("[config] save_dir:", save_dir)
    print("[config] methods:", ", ".join(checkpoint_map.keys()))
    print("[config] adaptation_steps:", adaptation_steps)

    for eval_seed_id in eval_seed_ids:
        seed_dir = os.path.join(save_dir, f"eval_seed_{eval_seed_id}")
        for split in ("test_interp", "test_extrap"):
            task_seed = (20260528 if split == "test_interp" else 20260529) + eval_seed_id * 1000
            support_seed_base = 200000 + eval_seed_id * 100000
            eval_seed_base = 300000 + eval_seed_id * 100000
            print(
                f"[seed] eval_seed_id={eval_seed_id} split={split} "
                f"task_seed={task_seed} support_seed_base={support_seed_base} eval_seed_base={eval_seed_base}"
            )
            print("[seed] save_path:", seed_dir)
            _, curve_df, summary_df = evaluate_fixed_seed_split(
                module=module,
                checkpoint_map=checkpoint_map,
                split=split,
                n_tasks=n_tasks,
                task_seed=task_seed,
                support_seed_base=support_seed_base,
                eval_seed_base=eval_seed_base,
                n_eval_episodes=n_eval_episodes,
                adaptation_steps=adaptation_steps,
                device=device,
                save_dir=seed_dir,
                eval_seed_id=eval_seed_id,
            )
            curve_by_split[split].append(curve_df)
            summary_by_split[split].append(summary_df)

    final_curve_by_split: Dict[str, pd.DataFrame] = {}
    final_method_by_split: Dict[str, pd.DataFrame] = {}
    for split in ("test_interp", "test_extrap"):
        seed_curves = pd.concat(curve_by_split[split], ignore_index=True)
        seed_summaries = pd.concat(summary_by_split[split], ignore_index=True)
        curve_summary = aggregate_multi_seed_curves(seed_curves, split)
        method_summary = aggregate_multi_seed_methods(seed_summaries, split)
        curve_summary.to_csv(os.path.join(multi_dir, f"multi_seed_curve_{split}.csv"), index=False)
        method_summary.to_csv(os.path.join(multi_dir, f"multi_seed_method_summary_{split}.csv"), index=False)
        final_curve_by_split[split] = curve_summary
        final_method_by_split[split] = method_summary

    make_figures(final_curve_by_split, final_method_by_split, save_dir)

    print("\n[done] final summary")
    rows = []
    for split, method_df in final_method_by_split.items():
        for _, row in method_df.iterrows():
            rows.append({
                "method": row["method"],
                "split": split,
                "success_auc": f"{row['success_auc_mean']:.3f} +/- {row['success_auc_std']:.3f}",
                "step90": f"{row['step_to_90_success_mean']:.2f} +/- {row['step_to_90_success_std']:.2f}",
                "final_success": f"{row['final_success_rate_mean']:.3f} +/- {row['final_success_rate_std']:.3f}",
                "max_collision": f"{row['max_collision_rate_mean']:.3f} +/- {row['max_collision_rate_std']:.3f}",
            })
    print(pd.DataFrame(rows).to_string(index=False))
    print("[done] saved to:", save_dir)


def build_checkpoint_map(args) -> Dict[str, str]:
    names = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "C0", "C1", "C2", "C3", "C4"]
    return {name: getattr(args, name) for name in names if getattr(args, name)}


def make_arg_parser(default_module_path: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-eval-seed checkpoint evaluation.")
    parser.add_argument("--module_path", default=default_module_path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--n_tasks", type=int, default=10)
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--eval_seed_ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--adaptation_steps", nargs="*", default=[str(x) for x in DEFAULT_STEPS])
    for name in ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "C0", "C1", "C2", "C3", "C4"]:
        parser.add_argument(f"--{name}", default=None)
    return parser


def main(default_module_path: str = "run_fomaml_ppo评估修复.py"):
    parser = make_arg_parser(default_module_path)
    args = parser.parse_args()
    checkpoint_map = build_checkpoint_map(args)
    if not checkpoint_map:
        raise ValueError("No checkpoints provided. Use --A0 /path/to/A0.pt or --C0 /path/to/C0.pt.")
    evaluate_multi_seed(
        module_path=args.module_path,
        checkpoint_map=checkpoint_map,
        save_dir=args.save_dir,
        n_tasks=args.n_tasks,
        n_eval_episodes=args.n_eval_episodes,
        eval_seed_ids=args.eval_seed_ids,
        adaptation_steps=parse_steps(args.adaptation_steps),
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
