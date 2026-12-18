from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


DEFAULT_ADAPTATION_STEPS = [0, 1, 2, 4, 8, 11, 14, 16, 20, 21, 24, 28]
DEFAULT_SPLITS = ["test_interp", "test_extrap"]
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _resolve_path(base_dir: Path, raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def entropy_tag(value: float) -> str:
    """Return a stable path-safe label such as 0p003 for 0.003."""
    text = f"{float(value):.8f}".rstrip("0").rstrip(".")
    if "." not in text:
        text += ".0"
    return text.replace("-", "m").replace(".", "p")


@dataclass(frozen=True)
class ExperimentSpec:
    run_id: str
    module_path: Path
    train_seed: int
    entropy_coef: float
    entropy_scope: str
    analysis_group: str
    ppo_overrides: Dict[str, Any] = field(default_factory=dict)
    checkpoint_path: Optional[Path] = None
    train_enabled: bool = True
    enabled: bool = True
    label: str = ""

    def checkpoint_for(self, output_root: Path) -> Path:
        if self.checkpoint_path is not None:
            return self.checkpoint_path
        return output_root / "training" / self.run_id / "meta_policy_final.pt"

    def metadata(self) -> Dict[str, Any]:
        return {
            "method": self.run_id,
            "run_id": self.run_id,
            "label": self.label or self.run_id,
            "analysis_group": self.analysis_group,
            "entropy_coef": float(self.entropy_coef),
            "entropy_scope": self.entropy_scope,
            "train_seed": int(self.train_seed),
            "module_path": str(self.module_path),
        }


@dataclass(frozen=True)
class EvaluationProfile:
    name: str
    n_tasks: int
    n_eval_episodes: int
    eval_seed_ids: List[int]
    adaptation_steps: List[int]
    splits: List[str]
    task_seed_interp: int = 20260528
    task_seed_extrap: int = 20260529
    support_seed_base: int = 200000
    eval_seed_base: int = 300000
    rng_seed_base: int = 400000
    seed_stride: int = 100000
    rng_mode: str = "per_task"
    fast_test: bool = True

    def task_seed(self, eval_seed_id: int, split: str) -> int:
        base = self.task_seed_interp if split == "test_interp" else self.task_seed_extrap
        return int(base + eval_seed_id * 1000)

    def support_seed(self, eval_seed_id: int) -> int:
        return int(self.support_seed_base + eval_seed_id * self.seed_stride)

    def eval_seed(self, eval_seed_id: int) -> int:
        return int(self.eval_seed_base + eval_seed_id * self.seed_stride)

    def rng_seed(self, eval_seed_id: int, split: str) -> Optional[int]:
        if self.rng_mode == "legacy":
            return None
        split_offset = 0 if split == "test_interp" else self.seed_stride // 2
        return int(self.rng_seed_base + eval_seed_id * self.seed_stride + split_offset)


@dataclass(frozen=True)
class RunnerConfig:
    source_path: Path
    output_root: Path
    physical_gpu_ids: List[int]
    experiments: List[ExperimentSpec]
    evaluation_profiles: Dict[str, EvaluationProfile]
    test_ppo_overrides: Dict[str, Any]
    resume: bool = True
    min_valid_eval_seeds: int = 3

    def profile(self, name: str) -> EvaluationProfile:
        try:
            return self.evaluation_profiles[name]
        except KeyError as exc:
            choices = ", ".join(sorted(self.evaluation_profiles))
            raise ValueError(f"Unknown evaluation profile {name!r}; choose one of: {choices}") from exc


def _validate_run_id(run_id: str) -> None:
    if not run_id or not _SAFE_ID.fullmatch(run_id):
        raise ValueError(
            f"Invalid experiment id {run_id!r}. Use only letters, numbers, '.', '_' and '-'."
        )


def _format_template(template: str, *, group: str, coef: float, train_seed: int) -> str:
    return template.format(
        analysis_group=group,
        entropy_coef=coef,
        entropy_tag=entropy_tag(coef),
        train_seed=train_seed,
    )


def _explicit_experiment(raw: Mapping[str, Any], base_dir: Path) -> ExperimentSpec:
    run_id = str(raw["id"])
    _validate_run_id(run_id)
    checkpoint_raw = raw.get("checkpoint_path")
    return ExperimentSpec(
        run_id=run_id,
        module_path=_resolve_path(base_dir, raw["module_path"]),
        train_seed=int(raw.get("train_seed", 42)),
        entropy_coef=float(raw.get("entropy_coef", 0.0)),
        entropy_scope=str(raw.get("entropy_scope", "all_9d")),
        analysis_group=str(raw.get("analysis_group", raw.get("label", "default"))),
        ppo_overrides=dict(raw.get("ppo_overrides", {})),
        checkpoint_path=_resolve_path(base_dir, checkpoint_raw) if checkpoint_raw else None,
        train_enabled=bool(raw.get("train_enabled", checkpoint_raw is None)),
        enabled=bool(raw.get("enabled", True)),
        label=str(raw.get("label", run_id)),
    )


def _expand_grid(raw: Mapping[str, Any], base_dir: Path) -> Iterable[ExperimentSpec]:
    module_path = _resolve_path(base_dir, raw["module_path"])
    group = str(raw.get("analysis_group", raw.get("name", "entropy_sweep")))
    entropy_scope = str(raw.get("entropy_scope", "all_9d"))
    id_template = str(raw.get("id_template", "{analysis_group}_lam{entropy_tag}_ts{train_seed}"))
    checkpoint_template = raw.get("checkpoint_template")
    entropy_field = str(raw.get("entropy_field", "support_entropy_coef"))
    base_overrides = dict(raw.get("ppo_overrides", {}))
    train_enabled = bool(raw.get("train_enabled", checkpoint_template is None))
    enabled = bool(raw.get("enabled", True))

    coefficients = [float(value) for value in raw.get("entropy_coefs", [])]
    train_seeds = [int(value) for value in raw.get("train_seeds", [])]
    if not coefficients:
        raise ValueError(f"Grid {group!r} has no entropy_coefs.")
    if not train_seeds:
        raise ValueError(f"Grid {group!r} has no train_seeds.")

    for coef in coefficients:
        if coef < 0:
            raise ValueError(f"Entropy coefficient must be non-negative, got {coef}.")
        for train_seed in train_seeds:
            run_id = _format_template(
                id_template,
                group=group,
                coef=coef,
                train_seed=train_seed,
            )
            _validate_run_id(run_id)
            overrides = dict(base_overrides)
            overrides[entropy_field] = coef
            checkpoint_path = None
            if checkpoint_template:
                rendered = _format_template(
                    str(checkpoint_template),
                    group=group,
                    coef=coef,
                    train_seed=train_seed,
                )
                checkpoint_path = _resolve_path(base_dir, rendered)
            yield ExperimentSpec(
                run_id=run_id,
                module_path=module_path,
                train_seed=train_seed,
                entropy_coef=coef,
                entropy_scope=entropy_scope,
                analysis_group=group,
                ppo_overrides=overrides,
                checkpoint_path=checkpoint_path,
                train_enabled=train_enabled,
                enabled=enabled,
                label=str(raw.get("label", group)),
            )


def _profile(name: str, raw: Mapping[str, Any]) -> EvaluationProfile:
    steps = sorted(set(int(value) for value in raw.get("adaptation_steps", DEFAULT_ADAPTATION_STEPS)))
    splits = [str(value) for value in raw.get("splits", DEFAULT_SPLITS)]
    seeds = [int(value) for value in raw.get("eval_seed_ids", [0, 1, 2])]
    profile = EvaluationProfile(
        name=name,
        n_tasks=int(raw.get("n_tasks", 10)),
        n_eval_episodes=int(raw.get("n_eval_episodes", 10)),
        eval_seed_ids=seeds,
        adaptation_steps=steps,
        splits=splits,
        task_seed_interp=int(raw.get("task_seed_interp", 20260528)),
        task_seed_extrap=int(raw.get("task_seed_extrap", 20260529)),
        support_seed_base=int(raw.get("support_seed_base", 200000)),
        eval_seed_base=int(raw.get("eval_seed_base", 300000)),
        rng_seed_base=int(raw.get("rng_seed_base", 400000)),
        seed_stride=int(raw.get("seed_stride", 100000)),
        rng_mode=str(raw.get("rng_mode", "per_task")),
        fast_test=bool(raw.get("fast_test", True)),
    )
    if profile.n_tasks <= 0 or profile.n_eval_episodes <= 0:
        raise ValueError(f"Profile {name!r}: task and episode counts must be positive.")
    if not profile.eval_seed_ids:
        raise ValueError(f"Profile {name!r}: eval_seed_ids cannot be empty.")
    if not profile.adaptation_steps or profile.adaptation_steps[0] != 0:
        raise ValueError(f"Profile {name!r}: adaptation_steps must include 0.")
    if any(split not in DEFAULT_SPLITS for split in profile.splits):
        raise ValueError(f"Profile {name!r}: splits must be test_interp/test_extrap.")
    if profile.rng_mode not in {"per_task", "legacy"}:
        raise ValueError(f"Profile {name!r}: rng_mode must be 'per_task' or 'legacy'.")
    return profile


def load_config(path: str | Path) -> RunnerConfig:
    source_path = Path(path).expanduser().resolve()
    with source_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if int(raw.get("version", 1)) != 1:
        raise ValueError("Only configuration version 1 is supported.")

    base_dir = source_path.parent
    output_root = _resolve_path(base_dir, raw.get("output_root", "experiment_runs"))
    gpu_ids = [int(value) for value in raw.get("physical_gpu_ids", [0, 1])]
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or any(value < 0 for value in gpu_ids):
        raise ValueError("physical_gpu_ids must be a non-empty list of unique non-negative IDs.")

    experiments: List[ExperimentSpec] = []
    for item in raw.get("experiments", []):
        experiments.append(_explicit_experiment(item, base_dir))
    for grid in raw.get("experiment_grids", []):
        experiments.extend(_expand_grid(grid, base_dir))
    experiments = [item for item in experiments if item.enabled]
    if not experiments:
        raise ValueError("No enabled experiments were defined.")
    ids = [item.run_id for item in experiments]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise ValueError(f"Duplicate experiment ids: {duplicates}")
    missing_modules = [str(item.module_path) for item in experiments if not item.module_path.is_file()]
    if missing_modules:
        raise FileNotFoundError("Training/evaluation module not found: " + ", ".join(missing_modules))

    eval_raw = dict(raw.get("evaluation", {}))
    profile_raw = dict(eval_raw.get("profiles", {}))
    if not profile_raw:
        profile_raw = {
            "full": {},
            "quick": {
                "n_tasks": 3,
                "n_eval_episodes": 3,
                "eval_seed_ids": [0],
                "adaptation_steps": [0, 4, 8, 16, 28],
            },
        }
    profiles = {name: _profile(name, values) for name, values in profile_raw.items()}

    return RunnerConfig(
        source_path=source_path,
        output_root=output_root,
        physical_gpu_ids=gpu_ids,
        experiments=experiments,
        evaluation_profiles=profiles,
        test_ppo_overrides=dict(
            eval_raw.get(
                "test_ppo_overrides",
                {"support_entropy_coef": 0.0, "query_entropy_coef": 0.0},
            )
        ),
        resume=bool(raw.get("resume", True)),
        min_valid_eval_seeds=int(raw.get("min_valid_eval_seeds", 3)),
    )


def config_summary(config: RunnerConfig) -> Dict[str, Any]:
    return {
        "source_path": str(config.source_path),
        "output_root": str(config.output_root),
        "physical_gpu_ids": config.physical_gpu_ids,
        "experiment_count": len(config.experiments),
        "experiment_ids": [item.run_id for item in config.experiments],
        "evaluation_profiles": sorted(config.evaluation_profiles),
        "test_ppo_overrides": config.test_ppo_overrides,
        "resume": config.resume,
    }

