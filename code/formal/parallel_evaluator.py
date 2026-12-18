from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, TextIO


@dataclass(frozen=True)
class ProcessJob:
    job_id: str
    kind: str
    payload: Dict[str, Any]
    marker_path: Path
    expected_outputs: List[Path]
    log_path: Path

    def is_complete(self) -> bool:
        if not self.marker_path.is_file():
            return False
        if any(not path.is_file() or path.stat().st_size == 0 for path in self.expected_outputs):
            return False
        try:
            marker = json.loads(self.marker_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return marker.get("status") == "complete" and marker.get("job_id") == self.job_id


@dataclass
class _RunningJob:
    job: ProcessJob
    gpu_id: int
    process: subprocess.Popen
    log_handle: TextIO
    payload_path: Path


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def mark_complete(job: ProcessJob, extra: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {
        "job_id": job.job_id,
        "kind": job.kind,
        "status": "complete",
        "expected_outputs": [str(path) for path in job.expected_outputs],
        "completed_at_unix": time.time(),
    }
    if extra:
        payload.update(extra)
    _write_json_atomic(job.marker_path, payload)


def job_to_payload(job: ProcessJob) -> Dict[str, Any]:
    return {
        "job_id": job.job_id,
        "kind": job.kind,
        "payload": job.payload,
        "marker_path": str(job.marker_path),
        "expected_outputs": [str(path) for path in job.expected_outputs],
        "log_path": str(job.log_path),
    }


def job_from_payload(raw: Dict[str, Any]) -> ProcessJob:
    return ProcessJob(
        job_id=str(raw["job_id"]),
        kind=str(raw["kind"]),
        payload=dict(raw["payload"]),
        marker_path=Path(raw["marker_path"]),
        expected_outputs=[Path(value) for value in raw.get("expected_outputs", [])],
        log_path=Path(raw["log_path"]),
    )


def load_job(path: str | Path) -> ProcessJob:
    with Path(path).open("r", encoding="utf-8") as handle:
        return job_from_payload(json.load(handle))


def _start_job(
    job: ProcessJob,
    gpu_id: int,
    runner_path: Path,
    jobs_dir: Path,
) -> _RunningJob:
    jobs_dir.mkdir(parents=True, exist_ok=True)
    payload_path = jobs_dir / f"{job.job_id}.json"
    _write_json_atomic(payload_path, job_to_payload(job))

    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = job.log_path.open("a", encoding="utf-8", buffering=1)
    env = os.environ.copy()
    # Each child sees exactly one physical GPU. It is always addressed as cuda:0 inside.
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    env["MPLBACKEND"] = "Agg"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    command = [sys.executable, str(runner_path), "--worker-job", str(payload_path)]
    process = subprocess.Popen(
        command,
        cwd=str(runner_path.parent),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    return _RunningJob(
        job=job,
        gpu_id=gpu_id,
        process=process,
        log_handle=log_handle,
        payload_path=payload_path,
    )


def run_jobs(
    jobs: Iterable[ProcessJob],
    physical_gpu_ids: List[int],
    runner_path: str | Path,
    jobs_dir: str | Path,
    *,
    resume: bool,
    dry_run: bool = False,
    poll_seconds: float = 1.0,
) -> None:
    runner_path = Path(runner_path).resolve()
    jobs_dir = Path(jobs_dir).resolve()
    pending = list(jobs)
    if resume:
        complete = [job for job in pending if job.is_complete()]
        pending = [job for job in pending if not job.is_complete()]
        if complete:
            print(f"[resume] skipped {len(complete)} completed jobs")

    print(f"[scheduler] pending={len(pending)} GPUs={physical_gpu_ids}")
    if dry_run:
        for index, job in enumerate(pending):
            gpu_id = physical_gpu_ids[index % len(physical_gpu_ids)]
            print(f"[dry-run] gpu={gpu_id} kind={job.kind} id={job.job_id}")
        return

    active: Dict[int, _RunningJob] = {}
    failures: List[str] = []

    try:
        while pending or active:
            free_gpus = [gpu_id for gpu_id in physical_gpu_ids if gpu_id not in active]
            while pending and free_gpus:
                gpu_id = free_gpus.pop(0)
                job = pending.pop(0)
                running = _start_job(job, gpu_id, runner_path, jobs_dir)
                active[gpu_id] = running
                print(f"[start] gpu={gpu_id} kind={job.kind} id={job.job_id} log={job.log_path}")

            finished_gpus: List[int] = []
            for gpu_id, running in active.items():
                return_code = running.process.poll()
                if return_code is None:
                    continue
                running.log_handle.close()
                finished_gpus.append(gpu_id)
                if return_code == 0 and running.job.is_complete():
                    print(f"[done] gpu={gpu_id} id={running.job.job_id}")
                else:
                    failures.append(running.job.job_id)
                    print(
                        f"[failed] gpu={gpu_id} id={running.job.job_id} "
                        f"exit={return_code} log={running.job.log_path}"
                    )
            for gpu_id in finished_gpus:
                active.pop(gpu_id, None)

            if (pending or active) and not finished_gpus:
                time.sleep(max(float(poll_seconds), 0.1))
    except KeyboardInterrupt:
        print("[scheduler] interrupted; terminating active workers")
        for running in active.values():
            running.process.terminate()
        for running in active.values():
            try:
                running.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                running.process.kill()
            running.log_handle.close()
        raise

    if failures:
        raise RuntimeError(f"{len(failures)} jobs failed: {', '.join(failures)}")
