"""Here-and-now storage dispatch with a CVaR penalty on scenario bills."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from figure import OUT, TEAL, RUST, INK, GRAY, plt, save

T = 24
ETA = 0.94
PRICE = np.repeat([0.11, 0.23, 0.38, 0.15], [7, 9, 5, 3])
PEAK_FEE = 2.0
ALPHA = 0.90


def scenarios(n, seed, shock=0.12):
    """Morning overloads compete with a repeatable evening peak."""
    rng = np.random.default_rng(seed)
    h = np.arange(T)
    morning = rng.normal(8, 0.55, (n, 1))
    evening = rng.normal(18, 0.5, (n, 1))
    events = rng.random((n, 1)) < shock
    return (
        4.0
        + rng.uniform(0, 0.45, (n, T))
        + (1.8 + 5.0 * events) * np.exp(-0.5 * ((h - morning) / 1.1) ** 2)
        + rng.uniform(3, 4.2, (n, 1)) * np.exp(-0.5 * ((h - evening) / 1.6) ** 2)
    )


def tail_mean(x, alpha=ALPHA):
    """Average the worst (1-alpha) mass, including fractional boundary observations."""
    if not 0 <= alpha < 1:
        raise ValueError("Invalid confidence")
    y = np.sort(np.asarray(x))[::-1]
    mass = len(y) * (1 - alpha)
    return float(np.clip(mass - np.arange(len(y)), 0, 1) @ y / mass)


def bills(load, flow):
    grid = load + flow
    if grid.min() < -1e-7:
        raise ValueError("Export outside model")
    return grid @ PRICE + PEAK_FEE * grid.max(axis=1)


def optimise(load, weight, alpha=ALPHA):
    if not (0 <= alpha < 1 and weight >= 0 and load.min() >= 3):
        raise ValueError("Invalid risk setting or load below discharge power")
    n = len(load)
    # Decision order: charge, discharge, state, scenario peaks, VaR threshold, excesses.
    k = 3 * T
    v = k + n
    m = v + 1 + n
    aeq = np.zeros((T, m))
    aeq[:, 0:T] = -ETA * np.eye(T)
    aeq[:, T : 2 * T] = np.eye(T) / ETA
    aeq[:, 2 * T : k] = np.eye(T) - np.eye(T, k=-1)
    energy = np.r_[PRICE, -PRICE, np.zeros(m - 2 * T)]
    obj = energy.copy()
    obj[k:v] = PEAK_FEE / n
    obj[v] = weight
    obj[v + 1 :] = weight / (n * (1 - alpha))
    aub = np.zeros((n * T + n, m))
    for j in range(n):
        rows = slice(j * T, (j + 1) * T)
        aub[rows, :T] = np.eye(T)
        aub[rows, T : 2 * T] = -np.eye(T)
        aub[rows, k + j] = -1
        aub[n * T + j] = energy
        aub[n * T + j, k + j] = PEAK_FEE
        aub[n * T + j, v] = -1
        aub[n * T + j, v + 1 + j] = -1
    bounds = (
        [(0, 3)] * (2 * T) + [(0, 8)] * (T - 1) + [(0, 0)] + [(0, None)] * (2 * n + 1)
    )
    result = linprog(
        obj,
        A_ub=aub,
        b_ub=np.r_[-load.ravel(), -load @ PRICE],
        A_eq=aeq,
        b_eq=np.zeros(T),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    ch, dis, soc = np.split(result.x[:k], 3)
    np.testing.assert_allclose(np.cumsum(ETA * ch - dis / ETA), soc, atol=1e-7)
    if np.minimum(ch, dis).max() > 1e-7:
        raise ValueError("Cycling inside an interval")
    cost = bills(load, ch - dis)
    np.testing.assert_allclose(
        result.fun + np.mean(load @ PRICE),
        cost.mean() + weight * tail_mean(cost, alpha),
        atol=1e-6,
    )
    return ch - dis, soc


def main():
    train = scenarios(100, 42)
    tests = {
        "reference": scenarios(3000, 94),
        "more_morning_peaks": scenarios(3000, 94, 0.30),
    }
    rows = []
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(8.9, 3.35), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    fig.subplots_adjust(wspace=0.35)
    policies = [
        ("idle", None),
        ("mean", 0),
        ("mild", 0.25),
        ("equal", 1),
        ("strong", 4),
    ]
    draws = {}
    for label, weight in policies:
        flow, soc = (
            optimise(train, weight)
            if weight is not None
            else (np.zeros(T), np.zeros(T))
        )
        pd.DataFrame(dict(hour=np.arange(24), net_charge_kW=flow, end_kWh=soc)).to_csv(
            OUT / f"{label}.csv", index=False
        )
        for case, test in tests.items():
            costs = bills(test, flow)
            rows.append(
                (
                    case,
                    label,
                    costs.mean(),
                    tail_mean(costs),
                    np.percentile(costs, 95),
                    costs.std(),
                )
            )
            if case == "reference":
                draws[label] = costs
        if label in ("mean", "equal"):
            ax.plot(
                np.arange(25),
                np.r_[0, soc],
                color=TEAL if label == "equal" else RUST,
                label=label,
                lw=2,
            )
    metrics = pd.DataFrame(
        rows, columns=["test", "policy", "mean_EUR", "CVaR90_EUR", "p95_EUR", "sd_EUR"]
    )
    metrics.to_csv(OUT / "policies.csv", index=False)
    print(metrics.round(3).to_string(index=False))
    # Paired resampling preserves the pairing of policy bills on each simulated day.
    rng = np.random.default_rng(87)
    boot = []
    for _ in range(500):
        idx = rng.integers(0, 3000, 3000)
        a, b = draws["equal"][idx], draws["mean"][idx]
        boot.append([(a - b).mean(), tail_mean(a) - tail_mean(b)])
    pd.DataFrame(boot, columns=["change_mean", "change_tail"]).quantile(
        [0.025, 0.975]
    ).to_csv(OUT / "paired_intervals.csv")
    for case, color in zip(tests, [TEAL, RUST]):
        group = metrics[metrics.test == case].iloc[1:]
        bx.plot(
            group.mean_EUR,
            group.CVaR90_EUR,
            "o-",
            color=color,
            label="12%" if case == "reference" else "30%",
        )
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    bx.legend(
        title="Morning shock rate", ncol=2, loc="lower left", bbox_to_anchor=(0, 1)
    )
    ax.set(
        xlabel="Hour",
        ylabel="Battery energy (kWh)",
        xticks=range(0, 25, 4),
        xlim=(0, 24),
    )
    bx.set(xlabel="Average daily cost (€)", ylabel="Worst-decile mean (€)")
    save(fig)


if __name__ == "__main__":
    main()
