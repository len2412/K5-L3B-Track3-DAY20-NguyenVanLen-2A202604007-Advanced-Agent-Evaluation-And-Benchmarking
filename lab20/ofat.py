"""Block 2 — Replicate & OFAT gap attribution.

Run 0 (Local) team harness / local sim / team model
Run 1         REF harness  / local sim / team model     Δ_Harness   = Run1 - Run0
Run 2         ref harness  / REF sim   / team model     Δ_Simulator = Run2 - Run1
Run 3 (Ref)   ref harness  / ref sim   / REF model      Δ_Model     = Run3 - Run2

All four runs MUST use the same task-id file, the same n_trials and finish without hitting the budget cap,
otherwise the attribution is not causal. Scores are computed on integer PASS COUNTS (final attempt of every
(task, trial)), so that Δs add up EXACTLY to the gap — never on rounded floats.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval_runner import run as run_eval  # noqa: E402

from .common import REPORTS, RUNS, SLICES, read_jsonl, write_csv  # noqa: E402

FACTORS = ("harness", "simulator", "model")
DELTA_NAMES = {"harness": "Δ_Harness", "simulator": "Δ_Simulator", "model": "Δ_Model"}
OFAT_COLUMNS = ["run", "harness", "simulator", "model", "changed_factor", "task_set_sha256", "trials", "passes",
                "pass_1", "delta_passes", "delta_pass_1", "attribution"]


def build_ofat_plan(local: dict | None = None, ref: dict | None = None) -> list[dict]:
    """Return the 4 run configs. Each item: {"run": str, "harness", "simulator", "model", "changed_factor"}.
    Run names: "Run 0 (Local)", "Run 1", "Run 2", "Run 3 (Ref)". ``changed_factor`` is None for Run 0, then the
    factor switched from local to ref, in FACTORS order."""
    local = local or {"harness": "team", "simulator": "local", "model": "team"}
    ref = ref or {"harness": "ref", "simulator": "ref", "model": "ref"}
    current = {factor: local[factor] for factor in FACTORS}
    plan = [{"run": "Run 0 (Local)", **current, "changed_factor": None}]
    for index, factor in enumerate(FACTORS, start=1):
        current[factor] = ref[factor]
        name = "Run 3 (Ref)" if index == len(FACTORS) else f"Run {index}"
        plan.append({"run": name, **current, "changed_factor": factor})
    return plan


def validate_ofat_plan(plan: list[dict]) -> list[str]:
    """Return problems (empty == valid OFAT). A valid plan:
      * has len(FACTORS) + 1 runs and Run 0 has changed_factor None;
      * between run i-1 and run i EXACTLY one of FACTORS differs, and it equals plan[i]["changed_factor"];
      * every factor is changed exactly once (so the last run differs from Run 0 in every factor)."""
    if len(plan) != len(FACTORS) + 1:
        return [f"expected {len(FACTORS) + 1} OFAT runs, found {len(plan)}"]
    problems = []
    for index, run in enumerate(plan):
        missing = set((*FACTORS, "changed_factor")) - run.keys()
        if missing:
            problems.append(f"Run {index} is missing {', '.join(sorted(missing))}")
    if problems:
        return problems
    if plan[0]["changed_factor"] is not None:
        problems.append("Run 0 must have changed_factor=None")

    changes = []
    for index, (previous, current) in enumerate(zip(plan, plan[1:]), start=1):
        changed = [factor for factor in FACTORS if previous[factor] != current[factor]]
        if changed != [current["changed_factor"]]:
            problems.append(f"Run {index} declares {current['changed_factor']!r} but changed {changed}")
        changes.extend(changed)
    if sorted(changes) != sorted(FACTORS):
        problems.append("each factor must change exactly once")
    return problems


def final_attempts(records: list[dict]) -> dict[tuple[str, int], dict]:
    """{(task_id, trial): record of the LAST attempt (highest attempt index)} — earlier attempts are retries."""
    final = {}
    for record in records:
        pair = record["task_id"], record["trial"]
        if pair not in final or record["attempt"] > final[pair]["attempt"]:
            final[pair] = record
    return final


def score(records: list[dict]) -> tuple[int, int]:
    """(passes, trials) over final attempts; a trial whose final attempt is 'error' counts as a failure."""
    fin = final_attempts(records)
    return sum(r["status"] == "pass" for r in fin.values()), len(fin)


def run_ofat(task_ids_file: Path, n_trials: int, budget_per_run: float, out_root: Path,
             plan: list[dict] | None = None) -> list[dict]:
    """Execute the plan with eval_runner.run (benchmark tau2-bench-retail) — one sub-directory per run named
    ``run{i}_h-<harness>_s-<sim>_m-<model>`` — and return
    [{**plan_item, "summary": summary_dict, "records": records}, ...].

    Raise ValueError if the plan is invalid, if any run stopped early (budget), or if the runs do not cover the
    IDENTICAL set of (task_id, trial) pairs (compare the sets from the logs, not only the summaries)."""
    if plan is None:
        plan = build_ofat_plan()
    if problems := validate_ofat_plan(plan):
        raise ValueError("invalid OFAT plan: " + "; ".join(problems))

    results = []
    first_pairs = None
    for index, run in enumerate(plan):
        harness, simulator, model = (run[factor] for factor in FACTORS)
        out_dir = out_root / f"run{index}_h-{harness}_s-{simulator}_m-{model}"
        summary = run_eval("tau2-bench-retail", task_ids_file, n_trials, budget_per_run, out_dir,
                           harness=harness, simulator=simulator, model=model)
        if summary["stopped_early"]:
            raise ValueError(f"{run['run']} stopped at the budget cap")
        records = read_jsonl(out_dir / "results.jsonl")
        pairs = set(final_attempts(records))
        if first_pairs is None:
            first_pairs = pairs
        elif pairs != first_pairs:
            raise ValueError(f"{run['run']} does not cover the same (task_id, trial) pairs as Run 0")
        results.append({**run, "summary": summary, "records": records})
    return results


def attribution_table(results: list[dict], reference: dict) -> list[dict]:
    """Rows (keys = OFAT_COLUMNS) for the 4 runs, then 3 summary rows whose ``run`` is
    "Gap (Run 3 - Run 0)", "Reference (GV)" and "Replication residual (Ref - Run 3)".

    Per run: trials, passes, pass_1 = passes / trials (round 4); for Run i>0 delta_passes = passes_i - passes_{i-1},
    delta_pass_1 = delta_passes / trials (round 4) and attribution = DELTA_NAMES[changed_factor]; Run 0 leaves the
    delta columns empty. The Gap row carries delta_passes = passes_3 - passes_0 (+ delta_pass_1).
    The Reference row carries reference["passes"], reference["trials"], reference["pass_1"].
    The residual row carries delta_passes = reference passes - passes_3 (+ delta_pass_1).
    Raise AssertionError if sum(run deltas) != gap (integers!) or if the trials/task_set differ from the reference.
    """
    rows = []
    task_hash = reference["task_set_sha256"]
    reference_trials = reference["trials"]
    for run in results:
        passes, trials = score(run["records"])
        if trials != reference_trials or run["summary"]["task_set_sha256"] != task_hash:
            raise AssertionError(f"{run['run']} and the reference must use the same task set and trial count")
        row = {column: run.get(column, "") for column in OFAT_COLUMNS}
        row.update(task_set_sha256=task_hash, trials=trials, passes=passes, pass_1=round(passes / trials, 4))
        if rows:
            delta = passes - rows[-1]["passes"]
            row.update(delta_passes=delta, delta_pass_1=round(delta / trials, 4),
                       attribution=DELTA_NAMES[run["changed_factor"]])
        rows.append(row)

    gap = rows[-1]["passes"] - rows[0]["passes"]
    if sum(row["delta_passes"] for row in rows[1:]) != gap:
        raise AssertionError("OFAT changes do not sum to the total gap")
    residual = reference["passes"] - rows[-1]["passes"]
    summary_rows = [
        {"run": "Gap (Run 3 - Run 0)", "delta_passes": gap, "delta_pass_1": round(gap / reference_trials, 4)},
        {"run": "Reference (GV)", "task_set_sha256": task_hash, "trials": reference_trials,
         "passes": reference["passes"], "pass_1": reference["pass_1"]},
        {"run": "Replication residual (Ref - Run 3)", "delta_passes": residual,
         "delta_pass_1": round(residual / reference_trials, 4)},
    ]
    rows.extend({column: row.get(column, "") for column in OFAT_COLUMNS} for row in summary_rows)
    return rows


def plot_waterfall(rows: list[dict], path: Path) -> None:
    """Waterfall: Run 0 total bar, one floating bar per Δ (blue = gain, red = loss), Run 3 total bar,
    dashed line at the reference score. Values are pass^1 in [0, 1]."""
    runs = [r for r in rows if r["run"].startswith("Run")]
    ref = next(r for r in rows if r["run"] == "Reference (GV)")
    ink, ink2, grid, gain, loss, total = "#191919", "#666666", "#e6e6e6", "#257de0", "#ec4647", "#8a8a8a"
    labels, bottoms, heights, colors, texts = [], [], [], [], []
    labels.append("Run 0\n(Local)")
    bottoms.append(0)
    heights.append(runs[0]["pass_1"])
    colors.append(total)
    texts.append(f"{runs[0]['pass_1']:.2f}")
    level = runs[0]["passes"]
    trials = runs[0]["trials"]
    for r in runs[1:]:
        d = r["delta_passes"]
        start = level / trials
        level += d
        labels.append(r["attribution"].replace("Δ_", "Δ "))
        bottoms.append(min(start, level / trials))
        heights.append(abs(d) / trials)
        colors.append(gain if d >= 0 else loss)
        texts.append(f"{d / trials:+.2f}")
    labels.append("Run 3\n(Ref)")
    bottoms.append(0)
    heights.append(runs[-1]["pass_1"])
    colors.append(total)
    texts.append(f"{runs[-1]['pass_1']:.2f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    x = range(len(labels))
    ax.bar(x, heights, bottom=bottoms, color=colors, width=0.55, edgecolor="white", linewidth=2)
    for i, (b, h, t) in enumerate(zip(bottoms, heights, texts)):
        ax.text(i, b + h + 0.015, t, ha="center", va="bottom", fontsize=9, color=ink)
    lv = runs[0]["pass_1"]
    for i, r in enumerate(runs[1:], start=1):
        ax.plot([i - 1 + 0.275, i - 0.275], [lv, lv], color=ink2, linewidth=0.8)
        lv = r["pass_1"]
    ax.plot([len(runs) - 1 + 0.275, len(runs) - 0.275], [lv, lv], color=ink2, linewidth=0.8)
    ax.axhline(ref["pass_1"], color=ink2, linestyle="--", linewidth=1)
    ax.text(-0.4, ref["pass_1"] + 0.012, f"GV reference {ref['pass_1']:.2f}", ha="left", va="bottom",
            fontsize=8, color=ink2)
    ax.set_xticks(list(x), labels, fontsize=9, color=ink)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("pass^1 (same task ids, final attempts)", fontsize=9, color=ink2)
    ax.set_title("OFAT gap attribution — tau2-bench-lite retail", fontsize=11, color=ink, loc="left")
    ax.yaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    from matplotlib.patches import Patch
    handles = [Patch(color=total, label="absolute score"), Patch(color=gain, label="gain (Δ > 0)")]
    if any(r["delta_passes"] < 0 for r in runs[1:]):
        handles.append(Patch(color=loss, label="loss (Δ < 0)"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=len(handles))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def commentary(rows: list[dict]) -> str:
    """One technical paragraph (English or Vietnamese) that MUST state:
      * Run 0 and Run 3 pass^1 and the total gap in percentage points;
      * every Δ with its sign and its share of the gap (in %);
      * the LARGEST layer (by |Δ|) and that fixing it is priority #1;
      * the replication residual vs the GV reference.
    The grader checks that the largest layer's name (Harness / Simulator / Model) appears in the sentence that
    contains "priority #1"."""
    local, *changes, gap, reference, residual = rows
    replicated = changes[-1]
    trial_count = local["trials"]
    gap_passes = gap["delta_passes"]
    largest = max(changes, key=lambda row: abs(row["delta_passes"]))
    contributions = []
    for row in changes:
        delta = row["delta_passes"]
        share = f"{delta / gap_passes:+.1%} of the gap" if gap_passes else "share undefined for a zero gap"
        contributions.append(f"{row['changed_factor'].title()} {delta / trial_count * 100:+.2f} pp ({share})")
    return (
        f"Run 0 pass^1 was {local['pass_1']:.2%} and Run 3 pass^1 was {replicated['pass_1']:.2%}, "
        f"a gap of {gap_passes / trial_count * 100:+.2f} percentage points. "
        f"The changes were {', '.join(contributions)}. "
        f"{largest['changed_factor'].title()} had the largest absolute change and is priority #1. "
        f"The replication residual against the {reference['pass_1']:.2%} published reference was "
        f"{residual['delta_passes'] / trial_count * 100:+.2f} percentage points (reference minus Run 3)."
    )


def run_block2(n_trials: int = 2, budget_per_run: float = 15.0) -> dict:
    task_file = SLICES / "retail_dev_task_ids.json"
    reference = json.loads((SLICES / "reference_score.json").read_text())
    results = run_ofat(task_file, n_trials, budget_per_run, RUNS / "ofat")
    rows = attribution_table(results, reference)
    write_csv(REPORTS / "ofat_attribution.csv", rows, OFAT_COLUMNS)
    plot_waterfall(rows, REPORTS / "waterfall_gap.png")
    text = commentary(rows)
    (REPORTS / "ofat_commentary.md").write_text(text + "\n", encoding="utf-8")
    return {"rows": rows, "commentary": text}
