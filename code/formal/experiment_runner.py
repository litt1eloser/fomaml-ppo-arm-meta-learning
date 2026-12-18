from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

from experiment_config import RunnerConfig, config_summary, load_config
from parallel_evaluator import ProcessJob, load_job, mark_complete, run_jobs
from result_aggregator import aggregate_results


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _load_module(path: str | Path):
    source = Path(path).resolve()
    module_name = f"dynamic_experiment_{source.stem}_{abs(hash(str(source)))}"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _device_summary() -> Dict[str, Any]:
    import torch

    summary: Dict[str, Any] = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
    }
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        summary["local_device"] = "cuda:0"
        summary["device_name"] = torch.cuda.get_device_name(0)
    else:
        summary["local_device"] = "cpu"
        summary["device_name"] = "cpu"
    return summary


def _run_train_worker(job: ProcessJob) -> Dict[str, Any]:
    payload = job.payload
    device_info = _device_summary()
    if not device_info["cuda_available"]:
        raise RuntimeError("Training worker cannot see its assigned CUDA device.")
    module = _load_module(payload["module_path"])
    save_dir = Path(payload["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] run_id={payload['run_id']} seed={payload['train_seed']}")
    print(f"[train] device={device_info}")
    print(f"[train] ppo_overrides={payload['ppo_overrides']}")
    module.run_fomaml_ppo_experiment(
        save_dir=str(save_dir),
        seed=int(payload["train_seed"]),
        device="cuda:0",
        ppo_overrides=dict(payload["ppo_overrides"]),
    )
    checkpoint = Path(payload["checkpoint_path"])
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(f"Training finished but checkpoint was not created: {checkpoint}")
    metadata_path = save_dir / "run_metadata.json"
    metadata = {
        **dict(payload["metadata"]),
        "checkpoint_path": str(checkpoint),
        "ppo_overrides": payload["ppo_overrides"],
        "device": device_info,
        "completed_at_unix": time.time(),
    }
    _write_json_atomic(metadata_path, metadata)
    return {"checkpoint_path": str(checkpoint), "metadata_path": str(metadata_path), "device": device_info}


def _run_eval_worker(job: ProcessJob) -> Dict[str, Any]:
    payload = job.payload
    device_info = _device_summary()
    if not device_info["cuda_available"]:
        raise RuntimeError("Evaluation worker cannot see its assigned CUDA device.")

    from evaluate_checkpoints_multi_seed import evaluate_fixed_seed_split, load_eval_module

    checkpoint = Path(payload["checkpoint_path"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    module = load_eval_module(payload["module_path"])
    print(
        f"[eval] run_id={payload['run_id']} profile={payload['profile']} "
        f"seed={payload['eval_seed_id']} split={payload['split']}"
    )
    print(f"[eval] device={device_info}")
    print(f"[eval] test_ppo_overrides={payload['test_ppo_overrides']}")
    result_metadata = dict(payload["metadata"])
    result_metadata.update(
        {
            "rng_mode": payload["rng_mode"],
            "fast_test": bool(payload.get("fast_test", False)),
            "test_support_entropy_coef": float(payload["test_ppo_overrides"].get("support_entropy_coef", 0.0)),
            "test_query_entropy_coef": float(payload["test_ppo_overrides"].get("query_entropy_coef", 0.0)),
        }
    )
    evaluate_fixed_seed_split(
        module=module,
        checkpoint_map={payload["run_id"]: str(checkpoint)},
        split=payload["split"],
        n_tasks=int(payload["n_tasks"]),
        task_seed=int(payload["task_seed"]),
        support_seed_base=int(payload["support_seed_base"]),
        eval_seed_base=int(payload["eval_seed_base"]),
        n_eval_episodes=int(payload["n_eval_episodes"]),
        adaptation_steps=[int(value) for value in payload["adaptation_steps"]],
        device=module.torch.device("cuda:0"),
        save_dir=payload["save_dir"],
        eval_seed_id=int(payload["eval_seed_id"]),
        ppo_overrides=dict(payload["test_ppo_overrides"]),
        rng_seed_base=payload.get("rng_seed_base"),
        fast_test=bool(payload.get("fast_test", False)),
        result_metadata=result_metadata,
    )
    return {
        "checkpoint_path": str(checkpoint),
        "device": device_info,
        "rng_mode": payload["rng_mode"],
        "rng_seed_base": payload.get("rng_seed_base"),
        "fast_test": bool(payload.get("fast_test", False)),
    }


def run_worker(job_path: str | Path) -> None:
    job = load_job(job_path)
    print(f"[worker] id={job.job_id} kind={job.kind}")
    if job.kind == "train":
        extra = _run_train_worker(job)
    elif job.kind == "eval":
        extra = _run_eval_worker(job)
    else:
        raise ValueError(f"Unknown worker job kind: {job.kind}")
    missing = [str(path) for path in job.expected_outputs if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Job completed without expected outputs: {missing}")
    mark_complete(job, extra)


def build_train_jobs(config: RunnerConfig) -> List[ProcessJob]:
    jobs: List[ProcessJob] = []
    for experiment in config.experiments:
        if experiment.checkpoint_path is not None or not experiment.train_enabled:
            continue
        save_dir = config.output_root / "training" / experiment.run_id
        checkpoint = experiment.checkpoint_for(config.output_root)
        metadata_path = save_dir / "run_metadata.json"
        jobs.append(
            ProcessJob(
                job_id=f"train__{experiment.run_id}",
                kind="train",
                payload={
                    "run_id": experiment.run_id,
                    "module_path": str(experiment.module_path),
                    "train_seed": experiment.train_seed,
                    "ppo_overrides": experiment.ppo_overrides,
                    "save_dir": str(save_dir),
                    "checkpoint_path": str(checkpoint),
                    "metadata": experiment.metadata(),
                },
                marker_path=save_dir / ".complete_train.json",
                expected_outputs=[checkpoint, metadata_path],
                log_path=config.output_root / "logs" / f"train__{experiment.run_id}.log",
            )
        )
    return jobs


def build_eval_jobs(config: RunnerConfig, profile_name: str, *, allow_missing: bool) -> List[ProcessJob]:
    profile = config.profile(profile_name)
    jobs: List[ProcessJob] = []
    for experiment in config.experiments:
        checkpoint = experiment.checkpoint_for(config.output_root)
        if not allow_missing and not checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint for {experiment.run_id} does not exist: {checkpoint}. "
                "Run --stage train first or set checkpoint_path in the configuration."
            )
        for eval_seed_id in profile.eval_seed_ids:
            for split in profile.splits:
                save_dir = (
                    config.output_root
                    / "evaluation"
                    / profile_name
                    / experiment.run_id
                    / f"eval_seed_{eval_seed_id}"
                )
                detailed = save_dir / f"fixed_eval_detailed_{split}.csv"
                curve = save_dir / f"fixed_eval_curve_{split}.csv"
                summary = save_dir / f"fixed_eval_summary_{split}.csv"
                job_id = f"eval__{profile_name}__{experiment.run_id}__s{eval_seed_id}__{split}"
                jobs.append(
                    ProcessJob(
                        job_id=job_id,
                        kind="eval",
                        payload={
                            "run_id": experiment.run_id,
                            "module_path": str(experiment.module_path),
                            "checkpoint_path": str(checkpoint),
                            "profile": profile_name,
                            "split": split,
                            "eval_seed_id": eval_seed_id,
                            "n_tasks": profile.n_tasks,
                            "n_eval_episodes": profile.n_eval_episodes,
                            "adaptation_steps": profile.adaptation_steps,
                            "task_seed": profile.task_seed(eval_seed_id, split),
                            "support_seed_base": profile.support_seed(eval_seed_id),
                            "eval_seed_base": profile.eval_seed(eval_seed_id),
                            "rng_seed_base": profile.rng_seed(eval_seed_id, split),
                            "rng_mode": profile.rng_mode,
                            "fast_test": profile.fast_test,
                            "test_ppo_overrides": config.test_ppo_overrides,
                            "save_dir": str(save_dir),
                            "metadata": experiment.metadata(),
                        },
                        marker_path=save_dir / f".complete_{split}.json",
                        expected_outputs=[detailed, curve, summary],
                        log_path=config.output_root / "logs" / f"{job_id}.log",
                    )
                )
    return jobs


def _run_scheduled(
    config: RunnerConfig,
    jobs: Iterable[ProcessJob],
    *,
    resume: bool,
    dry_run: bool,
) -> None:
    run_jobs(
        jobs,
        physical_gpu_ids=config.physical_gpu_ids,
        runner_path=Path(__file__),
        jobs_dir=config.output_root / ".jobs",
        resume=resume,
        dry_run=dry_run,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Configuration-driven FOMAML training and evaluation runner.")
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--stage",
        choices=["validate", "train", "test", "quick", "aggregate", "all"],
        default="validate",
    )
    parser.add_argument("--profile", default="full")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", dest="resume", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=None)
    parser.add_argument("--worker-job", type=Path, help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.worker_job is not None:
        run_worker(args.worker_job)
        return
    if args.config is None:
        raise ValueError("--config is required unless --worker-job is used.")

    config = load_config(args.config)
    resume = config.resume if args.resume is None else bool(args.resume)
    print(json.dumps(config_summary(config), indent=2, ensure_ascii=False))
    if args.stage == "validate":
        return

    profile_name = "quick" if args.stage == "quick" else args.profile
    if args.stage in {"train", "all"}:
        train_jobs = build_train_jobs(config)
        _run_scheduled(config, train_jobs, resume=resume, dry_run=args.dry_run)

    if args.stage in {"test", "quick", "all"}:
        eval_jobs = build_eval_jobs(config, profile_name, allow_missing=args.dry_run)
        _run_scheduled(config, eval_jobs, resume=resume, dry_run=args.dry_run)

    if args.stage == "aggregate" or (args.stage == "all" and not args.dry_run):
        aggregate_results(config, profile_name)


if __name__ == "__main__":
    main()
