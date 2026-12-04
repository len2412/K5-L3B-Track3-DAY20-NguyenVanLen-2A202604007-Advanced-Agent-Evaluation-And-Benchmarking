"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin, verify_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                                text=True, check=True).stdout.splitlines()
        dirty = any(line[0] != " " for line in status)
        if status and not dirty:
            # A read-only index can retain stale stat data after a byte-for-byte restore.
            diff = subprocess.run(["git", "diff", "--quiet", "--", "."], cwd=path)
            if diff.returncode not in (0, 1):
                diff.check_returncode()
            dirty = diff.returncode == 1
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    runs = sum(sprint["full_runs"] for sprint in sprint_plan["sprints"].values()) + sprint_plan["regression_runs"]
    projected_cost = full_run_cost_usd * runs * (1 + sprint_plan["safety_margin"])
    return math.ceil(round(projected_cost * 100, 4)) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    config = load_yaml(CONFIG / "eval_config.yaml")
    guard = config["guardrails"]
    pin = verify_pin(BENCH_DIR)
    if not pin["ok"]:
        raise ValueError("benchmark tree does not match PIN.json")
    original_slice = SLICES / "retail_dev_task_ids.json"
    if not verify_checksums(SLICES / "SHA256SUMS").get(original_slice.name):
        raise ValueError(f"{original_slice.name} does not match SHA256SUMS")
    lock_path = ROOT / "requirements.lock"
    lock = check_lockfile(lock_path)
    if not lock["ok"]:
        raise ValueError("installed packages do not match requirements.lock: " + "; ".join(lock["mismatches"]))

    slice_data = json.loads(original_slice.read_text(encoding="utf-8"))
    task_ids = slice_data["task_ids"] if isinstance(slice_data, dict) else slice_data
    excluded_ids = {row["id"] for row in exclusions}
    commit = harness_commit_sha()
    release = verify_harness_pin(HARNESS_DIR)
    prompt_path = registry["harnesses"][harness]["system_prompt"]
    target, sim = registry["targets"][model], registry["simulators"][simulator]
    rel = baseline["reliability"]
    econ = baseline["economics"]
    sprint_plan = load_yaml(CONFIG / "sprint_plan.yaml")
    return {
        "team_name": team_name,
        "frozen_at": frozen_at if frozen_at is not None else datetime.now(ICT).isoformat(timespec="seconds"),
        "benchmark": {
            "name": "tau2-bench-retail",
            "repo_commit_sha": pin["commit_sha"],
            "task_ids_file": original_slice.relative_to(ROOT).as_posix(),
            "task_ids_sha256": sha256_file(original_slice),
            "total_tasks": len(task_ids),
            "evaluated_tasks": sum(task_id not in excluded_ids for task_id in task_ids),
            "audit_exclusions": exclusions,
        },
        "harness": {
            "git_commit_sha": commit["sha"],
            "sha_source": commit["source"],
            "dirty": commit["dirty"],
            "release_sha": release["release_sha"],
            "release_tree_match": release["ok"],
            "system_prompt_file": prompt_path,
            "system_prompt_sha256": sha256_file(ROOT / prompt_path),
        },
        "models": {
            "target_model": target["snapshot"],
            "target_params": target["params"],
            "user_simulator": sim["snapshot"],
            "simulator_params": sim["params"],
        },
        "protocol": {
            "k": k,
            "n_trials": n_trials,
            "seed": config["seed"],
            "max_turns": guard["max_turns"],
            "request_timeout_sec": guard["request_timeout_sec"],
            "max_retries": guard["max_retries"],
            "hard_budget_cap_usd_n21_n23": compute_budget_cap(econ["full_run_cost_usd"], sprint_plan),
        },
        "baseline_metrics": {
            "pass_1": round(rel["pass_1"], 4),
            "pass_k": round(rel["pass_k"], 4),
            "ci_95_pass_k": [round(bound, 4) for bound in rel["pass_k_bootstrap_ci"]],
            "cost_per_solved_task_usd": round(econ["cost_per_solved_task_usd"], 4),
            "latency_per_solved_task_sec": round(econ["latency_per_solved_task_sec"], 2),
            "p95_latency_sec": round(econ["p95_latency_sec"], 2),
            "eval_overhead_usd": round(econ["eval_overhead_usd"], 4),
        },
        "environment": {
            "python": lock["python"],
            "requirements_lock_sha256": sha256_file(lock_path),
            "packages": lock["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    if not isinstance(m, dict):
        return ["manifest must be a mapping"]

    def number(value):
        return type(value) is int or (isinstance(value, float) and not math.isnan(value))

    problems = []
    name = m.get("team_name")
    if not isinstance(name, str) or not name.strip() or "<" in name or ">" in name:
        problems.append("team_name must be set to a personal identifier")
    try:
        frozen = datetime.fromisoformat(m.get("frozen_at"))
        if frozen.utcoffset() is None:
            problems.append("frozen_at must include a timezone offset")
    except (TypeError, ValueError):
        problems.append("frozen_at must be an ISO-8601 timestamp with a timezone offset")

    sections = {}
    for field in ("benchmark", "harness", "models", "protocol", "baseline_metrics"):
        value = m.get(field)
        if not isinstance(value, dict):
            problems.append(f"{field} must be a mapping")
            value = {}
        sections[field] = value
    for group, field, pattern in (("benchmark", "repo_commit_sha", SHA1_RE),
                                  ("benchmark", "task_ids_sha256", SHA256_RE),
                                  ("harness", "git_commit_sha", SHA1_RE),
                                  ("harness", "system_prompt_sha256", SHA256_RE)):
        value = sections[group].get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            problems.append(f"invalid {group}.{field}")
    if sections["harness"].get("dirty") is True:
        problems.append("harness.dirty must be false at freeze time")

    for field in ("target_model", "user_simulator"):
        value = sections["models"].get(field)
        if (not isinstance(value, str) or not value.strip()
                or any(alias in value.lower() for alias in ("latest", "preview"))):
            problems.append(f"models.{field} must identify a pinned snapshot")

    protocol = sections["protocol"]
    k, n = protocol.get("k"), protocol.get("n_trials")
    if type(k) is not int or type(n) is not int or not 1 <= k <= n:
        problems.append("protocol must have integer values with 1 <= k <= n_trials")
    budget = protocol.get("hard_budget_cap_usd_n21_n23")
    if not number(budget) or not 0 < budget < math.inf:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be positive and finite")

    metrics = sections["baseline_metrics"]
    for field in ("pass_1", "pass_k"):
        value = metrics.get(field)
        if not number(value) or not 0 <= value <= 1:
            problems.append(f"baseline_metrics.{field} must be between 0 and 1")
    interval, pass_k = metrics.get("ci_95_pass_k"), metrics.get("pass_k")
    if (not isinstance(interval, list) or len(interval) != 2 or not all(map(number, interval))
            or not number(pass_k) or not 0 <= interval[0] <= pass_k <= interval[1] <= 1):
        problems.append("baseline_metrics.ci_95_pass_k must be a two-value interval containing pass_k")
    for field in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec", "eval_overhead_usd"):
        value = metrics.get(field)
        if not number(value) or value < 0:
            problems.append(f"baseline_metrics.{field} must be nonnegative")

    exclusions = sections["benchmark"].get("audit_exclusions")
    if not isinstance(exclusions, list):
        problems.append("benchmark.audit_exclusions must be a list")
    else:
        for row in exclusions:
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip()
                    or row.get("reason") not in ("Ambiguous-Instruction", "Checker-Bug")):
                problems.append(f"invalid benchmark.audit_exclusions entry: {row!r}")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
