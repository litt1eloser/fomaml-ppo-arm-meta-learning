import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional

from textbeta_sb3 import FIGURE_DIR
from run_fomaml_ppo有效动作版本评估修复 import evaluate_multiple_checkpoints_interp_extrap

def _parse_steps(raw: Optional[str]) -> Optional[List[int]]:
    """
    解析步骤字符串为整数列表

    Args:
        raw: 待解析的字符串，格式为逗号分隔的数字

    Returns:
        解析后的整数列表，如果输入为空则返回None
    """
    if raw is None or raw.strip() == "":
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="Fixed-seed checkpoint evaluation for masked-action version.")
    parser.add_argument("--device", default="cuda:0")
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
    # parser.add_argument("--A1", default=None)
    # parser.add_argument("--A3", default=None)
    # parser.add_argument("--A4", default=None)
    # parser.add_argument("--C0", default=None)
    # parser.add_argument("--C1", default=None)
    parser.add_argument("--C2", default=None)
    parser.add_argument("--C3", default=None)
    parser.add_argument("--C4", default=None)
    args = parser.parse_args()

    checkpoint_map: Dict[str, str] = {
        name: path
        for name, path in {
            #"C0": r"experiments/2026-05-28_22-01-05_有效动作baseline/figure/standard_fomaml_baseline/meta_policy_final.pt",
            #"A0": r"experiments/2026-05-28_16-23-22_baseline/figure/standard_fomaml_baseline/meta_policy_final.pt",
            #"C1": r"experiments/2026-05-28_23-35-21_有效动作版本内小训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
             "C2": r"experiments/2026-05-29_13-23-20_mask内大训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
             "C4": r"experiments/2026-05-29_15-46-17_mask内大衰减训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
             "C3": r"experiments/2026-05-29_13-24-12_mask内小衰减训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
        }.items()
        if path
    }
    if not checkpoint_map:
        raise ValueError("At least one checkpoint path must be provided, e.g. --A0 /path/to/A0.pt")

    module_path = Path(__file__).with_name("run_fomaml_ppo\u6709\u6548\u52a8\u4f5c\u7248\u672c.py")
    spec = importlib.util.spec_from_file_location("run_fomaml_ppo有效动作版本评估修复", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load masked evaluation module from {module_path}")
    eval_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_module)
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
