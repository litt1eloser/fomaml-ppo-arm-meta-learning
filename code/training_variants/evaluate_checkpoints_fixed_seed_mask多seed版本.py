from evaluate_checkpoints_multi_seed import evaluate_multi_seed, DEFAULT_STEPS

if __name__ == "__main__":
    checkpoint_map = {
        "C0": r"experiments/2026-05-28_22-01-05_有效动作baseline训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
        "C1": r"experiments/2026-05-28_23-35-21_有效动作版本内小训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
        "C2": r"experiments/2026-05-29_13-24-12_mask内小衰减训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
        "C3": r"experiments/2026-05-29_13-23-20_mask内大训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
        "C4": r"experiments/2026-05-29_15-46-17_mask内大衰减训练结果/figure/standard_fomaml_baseline/meta_policy_final.pt",
    }

    evaluate_multi_seed(
        module_path="run_fomaml_ppo有效动作版本评估修复.py",
        checkpoint_map=checkpoint_map,
        save_dir=r"/data/wfx/Arm/data/multi_seed_eval_C_series",
        n_tasks=10,
        n_eval_episodes=10,
        eval_seed_ids=[0, 1, 2],
        adaptation_steps=DEFAULT_STEPS,
        device_str="cuda:0",
    )