"""Evaluation runner for Lab 20.

    python -m eval_runner --benchmark tau2-bench-retail --task-ids slices/retail_dev_task_ids.json \
        --limit 3 --n-trials 1 --max-budget-usd 2.00 --output-dir runs/pilot_3tasks

Writes ``<output-dir>/results.jsonl`` (one line per ATTEMPT, retries included) and
``<output-dir>/summary.json``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from agent_harness.agent import run_episode
from agent_harness.profiles import HARNESSES, MODELS, SIMULATORS
from benchmarks.tau2_bench_lite import RetailEnv, end_state_hash, evaluate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "eval_config.yaml"


class BudgetExceeded(Exception):
    pass


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_task_ids(path: Path) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["task_ids"] if isinstance(data, dict) else data)


def task_set_sha256(task_ids: list[str]) -> str:
    """Order-insensitive fingerprint of a set of task ids (used to prove OFAT runs share Task IDs)."""
    return hashlib.sha256("\n".join(sorted(task_ids)).encode()).hexdigest()


class CostMeter:
    """Prices one attempt (agent + simulator) from token counts. Used for the hard budget cap."""

    def __init__(self, registry: dict, pricing: dict):
        self.alias_to_snapshot = {}
        for section in ("targets", "simulators"):
            for entry in registry[section].values():
                self.alias_to_snapshot[entry["alias"]] = entry["snapshot"]
        self.prices = pricing["snapshots"]

    def _price(self, alias: str) -> dict:
        return self.prices[self.alias_to_snapshot[alias]]

    def attempt_total_usd(self, rec: dict) -> float:
        a, s = rec["agent_tokens"], rec["sim_tokens"]
        pa, ps = self._price(rec["config"]["target_model"]), self._price(rec["config"]["user_simulator"])
        agent = ((a["input"] - a["cached_input"]) * pa["input"] + a["cached_input"] * pa["cached_input"]
                 + a["output"] * pa["output"]) / 1e6
        sim = (s["input"] * ps["input"] + s["output"] * ps["output"]) / 1e6
        return agent + sim


def _portable_path(path: str | Path) -> str:
    """POSIX path relative to the lab root when possible, so summaries carry no machine-specific home directory."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def run(benchmark: str, task_ids_file: str | Path, n_trials: int, max_budget_usd: float, output_dir: str | Path,
        harness: str = "team", simulator: str = "local", model: str = "team", limit: int | None = None,
        config_path: str | Path = DEFAULT_CONFIG, run_id: str | None = None) -> dict:
    cfg = load_yaml(config_path)
    guard = cfg["guardrails"]
    registry = load_yaml(ROOT / "config" / "models.yaml")
    meter = CostMeter(registry, load_yaml(ROOT / "config" / "pricing.yaml"))
    bench_cfg = cfg["benchmarks"][benchmark]
    simulator = bench_cfg.get("simulator_override") or simulator

    tasks = {t["task_id"]: t for t in json.loads((ROOT / bench_cfg["tasks_file"]).read_text(encoding="utf-8"))}
    task_ids = load_task_ids(task_ids_file)
    if limit is not None:
        task_ids = task_ids[:limit]
    missing = [t for t in task_ids if t not in tasks]
    if missing:
        raise KeyError(f"task ids not in benchmark {benchmark}: {missing[:5]}")
    if max_budget_usd is None or max_budget_usd <= 0:
        raise ValueError("refusing to run without a positive hard budget cap (--max-budget-usd)")
    max_budget_usd = min(float(max_budget_usd), float(guard["max_budget_usd"]))

    h, m, s = HARNESSES[harness], MODELS[model], SIMULATORS[simulator]
    run_config = {"harness": harness, "simulator": simulator, "model": model,
                  "target_model": registry["targets"][model]["alias"],
                  "user_simulator": registry["simulators"][simulator]["alias"]}
    run_id = run_id or f"{benchmark}__h-{harness}__s-{simulator}__m-{model}__n{n_trials}"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spent, n_attempts, stopped_early, done_trials = 0.0, 0, False, 0
    max_attempt_usd = 0.0  # most expensive attempt seen so far; estimate for the next one
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        try:
            for task_id in task_ids:
                task = tasks[task_id]
                for trial in range(n_trials):
                    for attempt in range(guard["max_retries"] + 1):
                        if spent >= max_budget_usd or spent + max_attempt_usd > max_budget_usd:
                            raise BudgetExceeded

                        env = RetailEnv()
                        initial_hash = end_state_hash(env.db)
                        seed = f"{cfg['seed']}|{task_id}|{trial}|{attempt}"
                        ep = run_episode(task, env, h, m, s, seed=seed, max_turns=guard["max_turns"])
                        rate_limited = ep.termination_reason == "rate_limited"
                        reward = None if rate_limited else evaluate(task, env.db)
                        rec = {
                            "run_id": run_id, "benchmark": benchmark, "task_id": task_id, "trial": trial,
                            "attempt": attempt,
                            "status": "error" if rate_limited else ("pass" if reward == 1 else "fail"),
                            "reward": reward, "termination_reason": ep.termination_reason,
                            "error": "429 Too Many Requests (target model API)" if rate_limited else None,
                            "config": run_config,
                            "agent_tokens": {"input": ep.agent_input, "cached_input": ep.agent_cached,
                                             "output": ep.agent_output},
                            "sim_tokens": {"input": ep.sim_input, "output": ep.sim_output},
                            "wall_clock_sec": round(ep.wall_clock_sec + (2.0 ** attempt if attempt else 0.0), 3),
                            "turns": ep.turns,
                            "initial_db_hash": initial_hash, "final_db_hash": end_state_hash(env.db),
                            "messages": ep.messages,
                        }
                        fh.write(json.dumps(rec) + "\n")
                        n_attempts += 1
                        cost = meter.attempt_total_usd(rec)
                        spent += cost
                        max_attempt_usd = max(max_attempt_usd, cost)
                        if not rate_limited:
                            break
                    done_trials += 1
        except BudgetExceeded:
            stopped_early = True

    summary = {"run_id": run_id, "benchmark": benchmark, "config": run_config,
               "task_ids_file": _portable_path(task_ids_file), "task_set_sha256": task_set_sha256(task_ids),
               "n_tasks": len(task_ids), "n_trials": n_trials, "completed_trials": done_trials,
               "attempts": n_attempts, "spent_usd": round(spent, 6), "max_budget_usd": max_budget_usd,
               "stopped_early": stopped_early}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
