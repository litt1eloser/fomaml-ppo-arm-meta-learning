import argparse
from typing import Dict, List, Optional

from run_fomaml_ppo评估修复 import evaluate_multiple_checkpoints_interp_extrap
from textbeta_sb3 import FIGURE_DIR

def _parse_steps(raw: Optional[str]) -> Optional[List[int]]:
    if raw is None or raw.strip() == "":
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="Fixed-seed checkpoint evaluation.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save_dir", default=FIGURE_DIR)
    parser.add_argument("--n_tasks", type=int, default=10)
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--task_seed_interp", type=int, default=20260528)
    parser.add_argument("--task_seed_extrap", type=int, default=20260529)
    parser.add_argument("--support_seed_base", type=int, default=200000)
    parser.add_argument("--eval_seed_base", type=int, default=300000)
    parser.add_argument(
        "--adaptation_steps",
        default="0,1,2,4,8,11,14,16,20,21,24,28",
        help="Comma-separated meta-test adaptation steps.",
    )
    # parser.add_argument("--A0", default=None)
    # parser.add_argument("--A2", default=None)
    # parser.add_argument("--A1", default=None)
    # parser.add_argument("--A3", default=None)
    # parser.add_argument("--A4", default=None)
    args = parser.parse_args()

    checkpoint_map: Dict[str, str] = {
        name: path
        for name, path in {
            #"A0": r"experiments/2026-05-28_16-23-22_baseline/figure/standard_fomaml_baseline/meta_policy_final.pt",
            #"A2": r"experiments/2026-05-28_23-36-50_内大熵训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
            # "A1": r"experiments/2026-05-28_16-25-03_内循环小熵/figure/standard_fomaml_baseline/meta_policy_final.pt",
            # "A3": r"experiments/2026-05-28_16-27-30_外循环熵/figure/standard_fomaml_baseline/meta_policy_final.pt",
            # "A4": r"experiments/2026-05-28_16-28-23_内外循环熵/figure/standard_fomaml_baseline/meta_policy_final.pt",
        }.items()
        if path
    }
    if not checkpoint_map:
        raise ValueError("At least one checkpoint path must be provided, e.g. --A0 /path/to/A0.pt")

    evaluate_multiple_checkpoints_interp_extrap(
        checkpoint_map=checkpoint_map,
        n_tasks=args.n_tasks,
        task_seed_interp=args.task_seed_interp,
        task_seed_extrap=args.task_seed_extrap,
        support_seed_base=args.support_seed_base,
        eval_seed_base=args.eval_seed_base,
        n_eval_episodes=args.n_eval_episodes,
        adaptation_steps_to_eval=_parse_steps(args.adaptation_steps),
        device_str=args.device,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
