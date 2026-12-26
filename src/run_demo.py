"""Entry point: lottery weight sweep for a toy two-option menu.

This is a toy illustration on synthetic data only. Inspired by Dai et al.,
The Power of Two Choices in Dynamic Pricing: As Good As Full Feedback,
Instance-Wise (arXiv:2611.10345). It does not implement any algorithm from
that paper. It looks at one mechanism: a menu with a small lottery option
lets each customer's choice reveal an interval of values, at a revenue cost
that scales with the lottery weight q.

For each q in a grid, the script estimates F(a) from T customers in two ways:
  * two-option menu: F(a) estimate = share of customers choosing nothing
  * randomized posted price: post a with probability q, else b, and estimate
    F(a) from the rounds where a was posted
Both have the same expected revenue cost q (R(b) - R(a)) under exact choice.
Each is run with exact choice and with logit choice noise (temperature TAU).

Customers are independent given the offer, so per run the script draws the
counts of each choice (multinomial / binomial) with the exact choice
probabilities. That has the same distribution as simulating the T customers
one by one, and it is fast in pure Python.

Requirements: Python 3 standard library only (no numpy or matplotlib).
Run:  python3 src/run_demo.py
Outputs (in the repo root): results/results.json and results/figure.png
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "results")

sys.path.insert(0, HERE)
import toy_menu as tm  # noqa: E402
import tinyplot as tp  # noqa: E402

# Toy design choices (all of them are this demo's own).
T = 20000                 # customers per run
REPS = 40                 # independent runs per setting
A = 0.25                  # exploration point a (below the exploit price)
TAU = 0.01                # logit noise temperature for the noisy variants
Q_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
Q_REF = 0.05              # q at which headline numbers are reported
SEED = 20261226
VARIANTS = ["menu_exact", "menu_noisy", "post_exact", "post_noisy"]


def run_menu(rng, a, b, q, probs):
    """Offer the two-option menu to T customers, REPS times.

    Returns per-run F(a) estimates and per-run mean revenue per customer.
    """
    _, pay = tm.menu_options(a, b, q)
    f_hats, revs = [], []
    for _ in range(REPS):
        counts = tm.multinomial(rng, T, probs)
        f_hats.append(counts[0] / T)
        revs.append(sum(pay[k] * counts[k] for k in range(3)) / T)
    return f_hats, revs


def run_posted(rng, a, b, q, p_buy_a, p_buy_b):
    """Post price a with probability q and price b otherwise, REPS times.

    Returns per-run F(a) estimates (from rounds where a was posted) and
    per-run mean revenue per customer.
    """
    f_hats, revs = [], []
    for _ in range(REPS):
        n_explore = tm.binomial(rng, T, q)
        buy_a = tm.binomial(rng, n_explore, p_buy_a)
        buy_b = tm.binomial(rng, T - n_explore, p_buy_b)
        f_hats.append((n_explore - buy_a) / max(n_explore, 1))
        revs.append((a * buy_a + b * buy_b) / T)
    return f_hats, revs


def rmse(est, truth):
    """Root mean squared error across runs."""
    return math.sqrt(sum((e - truth) ** 2 for e in est) / len(est))


def main():
    b = tm.monopoly_price()
    f_a = tm.cdf(A)
    r_b = tm.revenue(b)
    gap = r_b - tm.revenue(A)

    err = {v: [] for v in VARIANTS}
    bias = {v: [] for v in VARIANTS}
    cost = {"menu_exact": [], "post_exact": []}
    post_probs = {tau: (tm.buy_prob(A, tau), tm.buy_prob(b, tau))
                  for tau in (0.0, TAU)}

    for qi, q in enumerate(Q_GRID):
        for k, name in enumerate(VARIANTS):
            rng = random.Random(SEED + 1000 * (k + 1) + qi)
            tau = TAU if name.endswith("noisy") else 0.0
            if name.startswith("menu"):
                probs = tm.menu_choice_probs(A, b, q, tau)
                f_hat, rev = run_menu(rng, A, b, q, probs)
            else:
                f_hat, rev = run_posted(rng, A, b, q, *post_probs[tau])
            err[name].append(rmse(f_hat, f_a))
            bias[name].append(sum(f_hat) / len(f_hat) - f_a)
            if name in cost:
                cost[name].append(r_b - sum(rev) / len(rev))

    cost_analytic = [q * gap for q in Q_GRID]
    ref = Q_GRID.index(Q_REF)

    # Smallest q where the noisy menu is at least as accurate as noisy posting.
    q_cross = "none in grid"
    for i, q in enumerate(Q_GRID):
        if err["menu_noisy"][i] <= err["post_noisy"][i]:
            q_cross = q
            break

    results = {
        "a": A,
        "b_monopoly": round(b, 4),
        "rev_gap": round(gap, 5),
        "tau": TAU,
        "cost_analytic_q05": round(cost_analytic[ref], 6),
        "cost_sim_menu_q05": round(cost["menu_exact"][ref], 6),
        "rmse_menu_exact_q05": round(err["menu_exact"][ref], 5),
        "rmse_post_exact_q05": round(err["post_exact"][ref], 5),
        "rmse_menu_noisy_q05": round(err["menu_noisy"][ref], 5),
        "rmse_post_noisy_q05": round(err["post_noisy"][ref], 5),
        "bias_menu_noisy_q05": round(bias["menu_noisy"][ref], 5),
        "q_cross_noisy": q_cross,
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    make_figure(err, cost, gap, f_a)

    print("Toy two-option menu on synthetic Beta(2,2) values")
    print("  a = %.3f, b (toy monopoly price) = %.4f, F(a) = %.4f" % (A, b, f_a))
    print("  R(b) - R(a) = %.5f, logit temperature = %.3f" % (gap, TAU))
    print("  q      rmse:menu  menu+noise  post  post+noise  cost:menu  analytic")
    for i, q in enumerate(Q_GRID):
        print("  %-6.3f %9.5f %11.5f %7.5f %10.5f %10.6f %9.6f" % (
            q, err["menu_exact"][i], err["menu_noisy"][i],
            err["post_exact"][i], err["post_noisy"][i],
            cost["menu_exact"][i], cost_analytic[i]))
    print("  noisy-menu bias of F(a) estimate at q=%.2f: %+.5f"
          % (Q_REF, bias["menu_noisy"][ref]))
    print("  smallest q where noisy menu <= noisy posting in RMSE: %s" % q_cross)
    print("Wrote results/results.json and results/figure.png")


def make_figure(err, cost, gap, f_a):
    """Two panels: estimation error vs q, and revenue cost vs q."""
    canvas = tp.Canvas(1400, 740)
    canvas.text(700, 16, "Toy two-option menu, synthetic data "
                "(Beta(2,2) values, T=%d)" % T, tp.BLACK, 2, "center")

    xlim = (0.0035, 0.55)
    xlabels = ["%g" % q for q in Q_GRID]
    xlabel = "lottery weight / explore probability q"

    # Left panel: RMSE of F(a), log-log.
    one_sample = math.sqrt(f_a * (1.0 - f_a) / T)
    vals = [v for name in VARIANTS for v in err[name]] + [one_sample]
    lo, hi = min(vals) / 1.5, max(vals) * 1.5
    ax1 = tp.Axes(canvas, (120, 56, 660, 500), xlim, (lo, hi), True, True)
    yt, yl = tp.log_ticks(lo, hi)
    ax1.grid_and_ticks(Q_GRID, xlabels, yt, yl)
    ax1.plot(xlim, [one_sample, one_sample], tp.BLACK, ":", width=2)
    ax1.plot(Q_GRID, err["post_exact"], tp.GRAY, "-", "^")
    ax1.plot(Q_GRID, err["post_noisy"], tp.GRAY, "--", "v", tp.WHITE)
    ax1.plot(Q_GRID, err["menu_exact"], tp.BLACK, "-", "o")
    ax1.plot(Q_GRID, err["menu_noisy"], tp.BLACK, "--", "s", tp.WHITE)
    ax1.frame()
    ax1.labels(xlabel, "RMSE of estimated F(a)")
    tp.legend(canvas, 40, 600, [
        ("menu, exact choice", tp.BLACK, "-", "o", None),
        ("menu, logit noise", tp.BLACK, "--", "s", tp.WHITE),
        ("random posted price, exact", tp.GRAY, "-", "^", None),
        ("random posted price, logit noise", tp.GRAY, "--", "v", tp.WHITE),
        ("one sample per customer", tp.BLACK, ":", None, None),
    ])

    # Right panel: revenue cost, log x, linear y.
    n_fine = 100
    l0, l1 = math.log10(Q_GRID[0]), math.log10(Q_GRID[-1])
    q_fine = [10.0 ** (l0 + (l1 - l0) * i / (n_fine - 1)) for i in range(n_fine)]
    c_fine = [q * gap for q in q_fine]
    vals = c_fine + cost["menu_exact"] + cost["post_exact"]
    lo, hi = min(min(vals), 0.0), max(vals)
    pad = 0.06 * (hi - lo)
    ax2 = tp.Axes(canvas, (830, 56, 1370, 500), xlim, (lo - pad, hi + pad),
                  True, False)
    yt, yl = tp.nice_ticks(lo - pad, hi + pad)
    ax2.grid_and_ticks(Q_GRID, xlabels, yt, yl)
    ax2.plot(q_fine, c_fine, tp.BLACK, "-")
    ax2.plot(Q_GRID, cost["post_exact"], tp.GRAY, "", "^", msize=5)
    ax2.plot(Q_GRID, cost["menu_exact"], tp.BLACK, "", "o", tp.WHITE, msize=6)
    ax2.frame()
    ax2.labels(xlabel, "revenue cost per customer vs R(b)")
    tp.legend(canvas, 760, 600, [
        ("q (R(b) - R(a)), analytic", tp.BLACK, "-", None, None),
        ("menu, simulated", tp.BLACK, "", "o", tp.WHITE),
        ("random posted price, simulated", tp.GRAY, "", "^", None),
    ])

    canvas.save_png(os.path.join(OUT_DIR, "figure.png"))


if __name__ == "__main__":
    main()
