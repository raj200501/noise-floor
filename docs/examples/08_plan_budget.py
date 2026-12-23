"""Split a fixed budget between tasks and runs per task, with exact paired-t power.

Estimates the variance inputs from the synthetic demo fixture (planted effects, not model
results), plans a budget of 6000 run units for two models at three per-task costs, and shows
the power the paired t test has at the normal approximation's MDE. Ends with a simulation of
binary runs from a logit model (also synthetic) beside the noncentral-t value.
Usage: python docs/examples/08_plan_budget.py
"""

from pathlib import Path

from evalstats import design_from_logit, design_from_results, mde, power_at, read_csv, tasks_needed
from evalstats.plan import allocate, power_t, simulate_power, tasks_needed_t

DATA = Path(__file__).resolve().parents[2] / "fixtures" / "demo" / "synthetic_results.csv"

results = read_csv(DATA)
a, b = results.models[0], results.models[1]
design = design_from_results(results, a, b)
print(
    f"Synthetic data, {a} vs {b}: between-task variance {design.between_task_var:.4f}, "
    f"within-task variance {design.within_task_var:.4f}"
)

print("Budget of 6000 run units for two models (one run of one model costs 1):")
for cost_per_task in (0.0, 5.0, 50.0):
    plan = allocate(design, 6000.0, cost_per_task=cost_per_task)
    runs = f"{plan.runs} run{'s' if plan.runs > 1 else ''}"
    k_star = "none" if plan.k_star is None else f"{plan.k_star:.2f}"
    print(
        f"  per-task cost {cost_per_task:>2g}: {plan.tasks} tasks x {runs} per model "
        f"(cost {plan.cost:g}); MDE {plan.mde_t:.4f} paired t, "
        f"{plan.mde_normal:.4f} normal approximation; continuous k* {k_star}"
    )

print("Power at the normal approximation's MDE (target 0.8), one run per task:")
for n_tasks in (10, 20, 40, 89):
    effect = mde(design, n_tasks)
    normal = power_at(effect, design, n_tasks)
    exact = power_t(effect, design, n_tasks)
    print(f"  {n_tasks:>2} tasks: normal approximation {normal:.3f}, paired t {exact:.3f}")
print(
    "Tasks needed for a 0.15 gap at 3 runs per task: "
    f"{tasks_needed(0.15, design, 3)} (normal approximation), "
    f"{tasks_needed_t(0.15, design, 3)} (paired t)"
)

logit = (0.8, 0.0, 1.0, 0.3)  # eta_a, eta_b, task_var, model_task_var
sim = simulate_power(*logit, n_tasks=30, runs_per_task=3, reps=2000, seed=1)
exact = power_t(sim.effect, design_from_logit(*logit), 30, 3)
print(
    f"Simulated binary runs (logit model), 30 tasks x 3 runs, true gap {sim.effect:.3f}: "
    f"power {sim.power:.3f} (Monte Carlo SE {sim.mcse:.3f}); paired t {exact:.3f}"
)
