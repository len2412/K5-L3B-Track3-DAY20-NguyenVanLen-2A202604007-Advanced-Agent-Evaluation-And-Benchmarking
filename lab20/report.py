"""Render report_individual.md from the artefacts in reports/ (provided).

The generated report is the engineering skeleton. Sections marked "TEAM NOTE" must be edited by the team
before the gate (the TA reads them): a report that only repeats numbers is "Leaderboard Theatre".
"""
from __future__ import annotations

import json

import yaml

from .common import REPORTS, ROOT, read_csv


def _table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def render_report() -> str:
    pre = json.loads((REPORTS / "preflight.json").read_text(encoding="utf-8"))
    stats = read_csv(REPORTS / "audit_label_stats.csv")
    excl = json.loads((REPORTS / "audit_exclusions.json").read_text(encoding="utf-8"))
    adj = read_csv(REPORTS / "audit_adjudication.csv")
    ofat_rows = read_csv(REPORTS / "ofat_attribution.csv")
    comment = (REPORTS / "ofat_commentary.md").read_text(encoding="utf-8").strip()
    base = json.loads((REPORTS / "baseline_metrics.json").read_text(encoding="utf-8"))
    prio = read_csv(REPORTS / "failure_priority.csv")
    man = yaml.safe_load((ROOT / "baseline_manifest.yaml").read_text(encoding="utf-8"))
    rel, econ, meta = base["reliability"], base["economics"], base["metadata"]
    fb = pre["fallback"]

    lines = [
        f"# Report C-M1 — {man['team_name']}",
        "",
        f"Frozen at `{man['frozen_at']}` · benchmark `{man['benchmark']['name']}` @ `{man['benchmark']['repo_commit_sha'][:12]}`"
        f" · harness `{man['harness']['git_commit_sha'][:12]}` ({man['harness']['sha_source']}, dirty={man['harness']['dirty']})",
        "",
        "## 0. Pre-flight",
        f"- Benchmark pin verified: **{pre['pin']['ok']}** (tree `{pre['pin']['computed_tree_sha256'][:16]}…`)",
        f"- Harness matches instructor release `{pre['harness_pin']['release_sha'][:12]}`: **{pre['harness_pin']['ok']}**",
        f"- Dependencies match requirements.lock: **{pre['lockfile']['ok']}** (Python {pre['lockfile']['python']}"
        f"{'; ' + '; '.join(pre['lockfile']['mismatches']) if pre['lockfile']['mismatches'] else ''})",
        f"- Slice checksums: {', '.join(f'{k}={v}' for k, v in pre['checksums'].items())}",
        f"- Pilot (3 tasks, n=1, cap $2): problems = {pre['pilot_problems'] or 'none'}",
        f"- Fallback to BFCL multi-turn: **{fb['use_bfcl_fallback']}** — {fb['reason']}",
        "",
        "## 1. Audit of the 60-trajectory calibration slice (Gate 1)",
        _table(stats, ["audit_label", "count", "share"]),
        "",
        f"Double audit (6 trajectories = 10 %): Cohen's κ = **{excl['cohen_kappa_double_audit']}**",
        "",
        _table(adj, ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"]),
        "",
        "Exclusion log (task level):",
        "",
        _table([{**e, "trajectories": " ".join(e["trajectories"])} for e in excl["exclusions"]],
               ["id", "reason", "trajectories"]),
        "",
        "> TEAM NOTE: explain one Checker-Bug and one Simulator-Drift case in your own words (quote the trajectory).",
        "",
        "## 2. OFAT gap attribution (Gate 2)",
        _table(ofat_rows, ["run", "harness", "simulator", "model", "trials", "passes", "pass_1", "delta_passes",
                           "delta_pass_1", "attribution"]),
        "",
        "![waterfall](reports/waterfall_gap.png)",
        "",
        comment,
        "",
        "## 3. Dev baseline (Gate 3)",
        f"Metadata: domain/SHA = `{meta['domain']}`/`{meta['benchmark_commit_sha'][:12]}`, N = {meta['N']}, "
        f"k = {meta['k']}, n = {meta['n']}, simulator = `{meta['simulator']}`, config = {meta['config']}",
        "",
        "| metric | value | 95% CI |",
        "|---|---|---|",
        f"| pass^1 | {rel['pass_1']:.4f} | Wilson {[round(x, 4) for x in rel['pass_1_wilson_ci']]} |",
        f"| pass^{rel['k']} | {rel['pass_k']:.4f} | bootstrap {[round(x, 4) for x in rel['pass_k_bootstrap_ci']]} |",
        "",
        "pass^j curve: " + ", ".join(f"j={j}: {v:.3f}" for j, v in rel["pass_curve"].items()),
        "",
        "| unit economics | value |",
        "|---|---|",
        f"| attempts (incl. retries) / trials / solved | {econ['n_attempts']} / {econ['n_trials']} / {econ['n_solved']} |",
        f"| target-agent cost, all attempts (USD) | {econ['agent_cost_total_usd']:.4f} |",
        f"| **cost per solved task (USD)** | {econ['cost_per_solved_task_usd']:.4f} |",
        f"| **latency per solved task (s)** | {econ['latency_per_solved_task_sec']:.2f} |",
        f"| P50 / P95 latency of solved trials (s) | {econ['p50_latency_sec']:.2f} / {econ['p95_latency_sec']:.2f} |",
        f"| eval overhead — user simulator (USD) | {econ['eval_overhead_usd']:.4f} |",
        "",
        "### 5-bucket failure breakdown",
        _table(prio, ["rank", "bucket", "count", "share", "leverage", "priority_score"]),
        "",
        f"'Other' share = {base['other_share']:.1%} (gate: ≤ 15 %). Top-2 for sprint N21: **{base['top2'][0]}**, "
        f"**{base['top2'][1]}**.",
        "",
        "> TEAM NOTE: for each of the top-2 buckets, describe the concrete fix you will ship in N21 and the metric "
        "you expect to move.",
        "",
        "## 4. Frozen manifest (Gate 4)",
        f"- target model `{man['models']['target_model']}`, simulator `{man['models']['user_simulator']}`",
        f"- system prompt sha256 `{man['harness']['system_prompt_sha256'][:16]}…`",
        f"- protocol k={man['protocol']['k']}, n={man['protocol']['n_trials']}, "
        f"hard budget cap N21–N23 = **${man['protocol']['hard_budget_cap_usd_n21_n23']:.2f}**",
        "",
    ]
    return "\n".join(lines)
