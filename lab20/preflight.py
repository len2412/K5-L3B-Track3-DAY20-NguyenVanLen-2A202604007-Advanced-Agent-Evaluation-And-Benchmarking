"""Section 2 — Pre-flight Quick-Check (Steps 1-4).

Step 1  version pinning (PROVIDED): benchmark tree hash == benchmarks/.../PIN.json, harness tree hash ==
        agent_harness/PIN.json (the instructor's release), slice checksums == SHA256SUMS, installed packages ==
        requirements.lock
Step 2  guardrails present and sane in config/eval_config.yaml
Step 3  pilot of 3 tasks: log schema + DB reset verified
Step 4  fallback rule (BFCL multi-turn) evaluated on the simulator health log
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime
from importlib import metadata
from pathlib import Path

from benchmarks.tau2_bench_lite import fresh_db_hash

from .common import read_jsonl

TREE_IGNORE_NAMES = {"PIN.json", ".DS_Store"}
TREE_IGNORE_DIRS = {"__pycache__"}
TREE_IGNORE_SUFFIXES = {".pyc"}


def sha256_file(path: str | Path) -> str:
    """Hex sha256 of the raw bytes of a file (identical to `sha256sum <file>`)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(root: str | Path) -> str:
    """Content hash of a directory tree (used to pin vendored repos without .git).

    Algorithm (must match the instructor's PIN.json exactly):
      1. collect every *file* below ``root`` recursively, skipping files named in TREE_IGNORE_NAMES,
         files with a suffix in TREE_IGNORE_SUFFIXES and anything inside a dir named in TREE_IGNORE_DIRS;
      2. for each file take its path relative to ``root`` in POSIX form (``a/b.json``);
      3. sort by that relative path;
      4. feed ``f"{relpath}\\0{sha256_file(file)}\\n".encode()`` for each file, in order, to ONE sha256;
      5. return the hex digest.
    """
    root = Path(root)
    files = []
    for p in root.rglob("*"):
        if not p.is_file() or p.name in TREE_IGNORE_NAMES or p.suffix in TREE_IGNORE_SUFFIXES:
            continue
        if any(part in TREE_IGNORE_DIRS for part in p.relative_to(root).parts):
            continue
        files.append((p.relative_to(root).as_posix(), p))
    h = hashlib.sha256()
    for rel, p in sorted(files):
        h.update(f"{rel}\0{sha256_file(p)}\n".encode())
    return h.hexdigest()


def verify_pin(bench_dir: str | Path) -> dict:
    pin = json.loads((Path(bench_dir) / "PIN.json").read_text())
    computed = tree_sha256(bench_dir)
    return {"commit_sha": pin["commit_sha"], "expected_tree_sha256": pin["tree_sha256"],
            "computed_tree_sha256": computed, "ok": computed == pin["tree_sha256"]}


def verify_harness_pin(harness_dir: str | Path) -> dict:
    """Does the harness folder still match the release published by the instructor (agent_harness/PIN.json)?
    At C-M1 it must: the baseline is measured on the released harness. From N21 on, the team changes the harness
    and the manifest records the team's own git commit plus the release it started from."""
    pin = json.loads((Path(harness_dir) / "PIN.json").read_text())
    computed = tree_sha256(harness_dir)
    return {"release_sha": pin["release_sha"], "expected_tree_sha256": pin["tree_sha256"],
            "computed_tree_sha256": computed, "ok": computed == pin["tree_sha256"]}


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


def check_lockfile(lock_path: str | Path) -> dict:
    """Offline equivalent of `uv sync --frozen`: every ``package==version`` line of the lockfile must match the
    installed distribution. Returns {"ok", "python", "packages": {name: installed}, "mismatches": [...]}."""
    packages, mismatches = {}, []
    for line in Path(lock_path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "==" not in line:
            mismatches.append(f"{line}: not pinned with '=='")
            continue
        name, want = (x.strip() for x in line.split("==", 1))
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = None
        packages[_norm(name)] = have
        if have != want:
            mismatches.append(f"{name}: lockfile {want}, installed {have or 'MISSING'}")
    return {"ok": not mismatches, "python": platform.python_version(), "packages": packages,
            "mismatches": mismatches}


def verify_checksums(sums_file: str | Path) -> dict[str, bool]:
    """Parse a `sha256sum`-style file (``<hex>  <relative path>`` per line; blank lines and lines starting
    with '#' ignored; paths are relative to the SUMS file's folder) and return {relative_path: ok}.
    A file listed but missing on disk is reported as False (never raise)."""
    base = Path(sums_file).parent
    out = {}
    for line in Path(sums_file).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(maxsplit=1)
        rel = rel.lstrip("*")
        p = base / rel
        out[rel] = p.is_file() and sha256_file(p) == digest.lower()
    return out


def validate_guardrails(cfg: dict) -> list[str]:
    """Return a list of human-readable problems (empty list == OK).

    Required under ``cfg["guardrails"]``:
      max_turns           int, 1 <= x <= 50
      max_budget_usd      number (int/float, NOT bool), 0 < x <= 50
      request_timeout_sec number, 0 < x <= 120
      max_retries         int, 0 <= x <= 5
    A missing ``guardrails`` section is itself a problem.
    """
    problems = []
    g = cfg.get("guardrails") if isinstance(cfg, dict) else None
    if not isinstance(g, dict):
        return ["missing 'guardrails' section"]

    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def isint(x):
        return isinstance(x, int) and not isinstance(x, bool)

    specs = {"max_turns": (isint, 1, 50, True), "max_budget_usd": (num, 0, 50, False),
             "request_timeout_sec": (num, 0, 120, False), "max_retries": (isint, 0, 5, True)}
    for key, (typ, lo, hi, lo_inclusive) in specs.items():
        if key not in g:
            problems.append(f"missing guardrails.{key}")
        elif not typ(g[key]):
            problems.append(f"guardrails.{key} has wrong type: {g[key]!r}")
        elif not ((g[key] >= lo if lo_inclusive else g[key] > lo) and g[key] <= hi):
            problems.append(f"guardrails.{key} out of range: {g[key]!r}")
    return problems


PILOT_REQUIRED = {"task_id": str, "trial": int, "attempt": int, "status": str, "agent_tokens": dict,
                  "sim_tokens": dict, "wall_clock_sec": (int, float), "initial_db_hash": str, "messages": list}


def verify_pilot(out_dir: str | Path, expected_tasks: int = 3) -> list[str]:
    """Sanity-check a pilot run directory. Returns a list of problems (empty == OK).

    Checks:
      * results.jsonl exists and contains exactly ``expected_tasks`` distinct task ids;
      * every record has every field of PILOT_REQUIRED with the right type, ``status`` in {pass, fail, error},
        and ``agent_tokens`` has int keys input / cached_input / output, ``sim_tokens`` has input / output;
      * every record started from a CLEAN database: ``initial_db_hash == fresh_db_hash()``
        (report the offending task_id/trial/attempt);
      * no record ended with an environment problem: status 'error' or termination_reason 'infra_error'.
    """
    results_path = Path(out_dir) / "results.jsonl"
    if not results_path.is_file():
        return [f"missing pilot results: {results_path}"]
    try:
        records = read_jsonl(results_path)
    except ValueError as exc:
        return [f"invalid pilot results: {exc}"]

    problems = []
    clean_hash = fresh_db_hash()
    task_ids = set()
    for row, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            problems.append(f"pilot record {row}: expected an object")
            continue
        tid = rec.get("task_id")
        where = f"pilot record {row} (task_id={tid!r}, trial={rec.get('trial')}, attempt={rec.get('attempt')})"
        if isinstance(tid, str):
            task_ids.add(tid)
        for field, expected_type in PILOT_REQUIRED.items():
            value = rec.get(field)
            if not isinstance(value, expected_type) or isinstance(value, bool):
                problems.append(f"{where}: missing or invalid {field}")
        for field, keys in (("agent_tokens", ("input", "cached_input", "output")),
                            ("sim_tokens", ("input", "output"))):
            tokens = rec.get(field)
            if isinstance(tokens, dict):
                for key in keys:
                    if type(tokens.get(key)) is not int:
                        problems.append(f"{where}: missing or non-integer {field}.{key}")
        status = rec.get("status")
        if isinstance(status, str) and status not in {"pass", "fail", "error"}:
            problems.append(f"{where}: invalid status {status!r}")
        db_hash = rec.get("initial_db_hash")
        if isinstance(db_hash, str) and db_hash != clean_hash:
            problems.append(f"{where}: dirty initial DB hash {db_hash}, expected {clean_hash}")
        if status == "error" or rec.get("termination_reason") == "infra_error":
            problems.append(f"{where}: environment problem ({status}, {rec.get('termination_reason')})")
    if len(task_ids) != expected_tasks:
        problems.append(f"expected {expected_tasks} distinct pilot tasks, found {len(task_ids)}")
    return problems


def should_fallback(health_events: list[dict], spent_usd: float, budget_usd: float,
                    window_min: float = 15.0) -> tuple[bool, str]:
    """Step 4 rule: switch to BFCL multi-turn IFF
       (a) the user-simulator API has been failing *continuously* for MORE than ``window_min`` minutes, or
       (b) the spend has exceeded the budget (``spent_usd > budget_usd``).

    ``health_events``: dicts ``{"ts": ISO-8601 str, "ok": bool, "error": str|None}`` in ANY order.
    A failure streak is a maximal run of consecutive (by time) events with ok == False; its duration is
    ts(last failure of the streak) - ts(first failure of the streak). One ok event breaks the streak.
    Return (decision, reason) where reason is a short English sentence that mentions the longest streak in
    minutes (1 decimal) or the budget figures.
    """
    if spent_usd > budget_usd:
        return True, f"Spend ${spent_usd:.2f} exceeded the ${budget_usd:.2f} budget."

    events = [(datetime.fromisoformat(event["ts"]), event["ok"]) for event in health_events]
    events.sort(key=lambda event: event[0])
    start = None
    longest = 0.0
    for timestamp, ok in events:
        if ok:
            start = None
        else:
            if start is None:
                start = timestamp
            longest = max(longest, (timestamp - start).total_seconds() / 60)
    return longest > window_min, f"Longest simulator failure streak was {longest:.1f} min (limit {window_min:.1f} min)."
