"""Block 3.1 / 3.2 — reliability (pass^k + CI) and unit economics.

Definitions used for the frozen baseline (do not change them after C-M1):
  * trial  = (task_id, trial). Its outcome is the status of its FINAL attempt; 'error' counts as fail.
  * attempt = one line of results.jsonl. Retries are separate attempts and they COST money and time.
  * pass^k per task = C(c, k) / C(n, k)  (c = passed trials, n = trials of the task), averaged over tasks.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .ofat import final_attempts

Z95 = 1.959963984540054


def pass_hat_k(c: int, n: int, k: int) -> float:
    """Unbiased estimator of P(all k i.i.d. trials pass). Raise ValueError unless 0 <= c <= n and 1 <= k <= n."""
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("expected 0 <= c <= n and 1 <= k <= n")
    return math.comb(c, k) / math.comb(n, k)


def per_task_counts(records: list[dict]) -> dict[str, tuple[int, int]]:
    """{task_id: (c, n)} computed on FINAL attempts."""
    counts = {}
    for (task_id, _), record in final_attempts(records).items():
        passes, trials = counts.get(task_id, (0, 0))
        counts[task_id] = (passes + (record["status"] == "pass"), trials + 1)
    return counts


def pass_k_values(counts: dict[str, tuple[int, int]], k: int) -> list[float]:
    """Per-task pass^k values, in sorted task_id order."""
    return [pass_hat_k(c, n, k) for _, (c, n) in sorted(counts.items())]


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 20261203, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the MEAN, resampling TASKS with replacement. Must be exactly:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, N, size=(n_boot, N))
        means = np.asarray(values)[idx].mean(axis=1)
        lo, hi = np.percentile(means, [100*alpha/2, 100*(1-alpha/2)])
    """
    n = len(values)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_boot, n))
    means = np.asarray(values)[indices].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def wilson_ci(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if not 0 <= successes <= total or total == 0:
        raise ValueError("expected 0 <= successes <= total and a positive total")
    proportion = successes / total
    z_squared = z ** 2
    denominator = 1 + z_squared / total
    center = proportion + z_squared / (2 * total)
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z_squared / (4 * total ** 2))
    return max(0.0, (center - margin) / denominator), min(1.0, (center + margin) / denominator)


# --------------------------------------------------------------------------------------------- money
def alias_to_snapshot(registry: dict) -> dict[str, str]:
    """{alias: snapshot} for every target model and simulator in config/models.yaml."""
    return {e["alias"]: e["snapshot"] for sec in ("targets", "simulators") for e in registry[sec].values()}


def agent_cost_usd(rec: dict, registry: dict, pricing: dict) -> float:
    """Target-agent cost of ONE attempt. Logs carry the ALIAS -> resolve to the snapshot to find the price.
    ``agent_tokens.input`` INCLUDES ``cached_input`` (billed at the cached price)."""
    snapshot = alias_to_snapshot(registry)[rec["config"]["target_model"]]
    rates = pricing["snapshots"][snapshot]
    tokens = rec["agent_tokens"]
    cached = tokens["cached_input"]
    return ((tokens["input"] - cached) * rates["input"] + cached * rates["cached_input"]
            + tokens["output"] * rates["output"]) / 1_000_000


def sim_cost_usd(rec: dict, registry: dict, pricing: dict) -> float:
    """User-simulator cost of ONE attempt (eval overhead, never cached)."""
    snapshot = alias_to_snapshot(registry)[rec["config"]["user_simulator"]]
    rates = pricing["snapshots"][snapshot]
    tokens = rec["sim_tokens"]
    return (tokens["input"] * rates["input"] + tokens["output"] * rates["output"]) / 1_000_000


def unit_economics(records: list[dict], registry: dict, pricing: dict) -> dict:
    """Return a dict with (USD / seconds, NOT rounded):
      n_attempts, n_trials, n_solved                 (n_solved = trials whose final attempt passed)
      agent_cost_total_usd                           all attempts: pass + fail + error retries
      eval_overhead_usd                              simulator cost of all attempts (+ judge: none here)
      cost_per_solved_task_usd = agent_cost_total_usd / n_solved
      wall_clock_total_sec                           all attempts
      latency_per_solved_task_sec = wall_clock_total_sec / n_solved
      p50_latency_sec, p95_latency_sec               over SOLVED trials, where a trial's latency is the SUM of the
                                                     wall_clock_sec of all its attempts; np.percentile (linear)
      full_run_cost_usd = agent_cost_total_usd + eval_overhead_usd
    If n_solved == 0 the per-solved values are float('inf').
    """
    final = final_attempts(records)
    trial_times = defaultdict(float)
    for record in records:
        trial_times[record["task_id"], record["trial"]] += record["wall_clock_sec"]

    agent_total = sum(agent_cost_usd(record, registry, pricing) for record in records)
    overhead = sum(sim_cost_usd(record, registry, pricing) for record in records)
    total_time = sum(trial_times.values())
    solved_times = [trial_times[pair] for pair, record in final.items() if record["status"] == "pass"]
    n_solved = len(solved_times)
    if n_solved:
        p50, p95 = map(float, np.percentile(solved_times, [50, 95]))
        cost_per_solved = agent_total / n_solved
        latency_per_solved = total_time / n_solved
    else:
        p50 = p95 = cost_per_solved = latency_per_solved = float("inf")
    return {
        "n_attempts": len(records), "n_trials": len(final), "n_solved": n_solved,
        "agent_cost_total_usd": agent_total, "eval_overhead_usd": overhead,
        "cost_per_solved_task_usd": cost_per_solved, "wall_clock_total_sec": total_time,
        "latency_per_solved_task_sec": latency_per_solved, "p50_latency_sec": p50, "p95_latency_sec": p95,
        "full_run_cost_usd": agent_total + overhead,
    }


def reliability(records: list[dict], k: int) -> dict:
    """pass^1 (+ Wilson CI over all trials, + bootstrap CI), pass^k (+ bootstrap CI) and the pass^j curve
    for j = 1..min n. Requires every task to have n >= k trials (raise ValueError otherwise)."""
    counts = per_task_counts(records)
    if any(n < k for _, n in counts.values()):
        raise ValueError("some task has fewer than k trials — rerun before reporting pass^k")
    v1, vk = pass_k_values(counts, 1), pass_k_values(counts, k)
    succ, tot = sum(c for c, _ in counts.values()), sum(n for _, n in counts.values())
    n_min = min(n for _, n in counts.values())
    return {
        "N_tasks": len(counts), "n_trials": n_min, "k": k,
        "pass_1": float(np.mean(v1)), "pass_1_wilson_ci": list(wilson_ci(succ, tot)),
        "pass_1_bootstrap_ci": list(bootstrap_ci(v1)),
        "pass_k": float(np.mean(vk)), "pass_k_bootstrap_ci": list(bootstrap_ci(vk)),
        "pass_curve": {j: float(np.mean(pass_k_values(counts, j))) for j in range(1, n_min + 1)},
    }
