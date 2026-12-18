from evaluate_checkpoints_multi_seed import evaluate_multi_seed, DEFAULT_STEPS

if __name__ == "__main__":
    checkpoint_map = {
        "A5": r"experiments/2026-06-19_17-17-41/figure/standard_fomaml_baseline/meta_policy_final.pt",
        "A6": r"experiments/2026-06-19_17-18-30/figure/standard_fomaml_baseline/meta_policy_final.pt",
        "A7": r"experiments/2026-06-19_17-18-57/figure/standard_fomaml_baseline/meta_policy_final.pt",
        # "A4": r"D:\path\A4.pt",
    }

    evaluate_multi_seed(
        module_path="run_fomaml_ppo评估修复.py",
        checkpoint_map=checkpoint_map,
        save_dir=r"/data/wfx/Arm/data/multi_seed_eval_A_series",
        n_tasks=10,
        n_eval_episodes=10,
        eval_seed_ids=[0, 1, 2],
        adaptation_steps=DEFAULT_STEPS,
        device_str="cuda:0",
    )