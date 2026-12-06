"""
MH6832 Assignment 1 -- Task 2: Policy iteration (Figure 2 and Table 1)

Start from a feasible deterministic policy (the cheapest, defensive menu
entry P1 at every state), alternate exact policy evaluation under the known
market law with greedy improvement until the policy is unchanged.
Tie rule: keep the current portfolio when it is within TIE_TOL of the best.

Run:  python3 task2_policy_iteration.py
Output: figures/policy_iteration.pdf, results/task2_summary.json.
        The comparison with Task 1 is computed in-script from the known law
        (mc.optimal_value), so this file runs standalone in a fresh clone.
"""

import json
import os

import numpy as np

import mh6832_common as mc

TIE_TOL = 1e-12       # improvement tie tolerance: keep current portfolio
VI_ETA = 1e-10        # tolerance for the in-script Task-1 benchmark
EVAL_NOTE = "exact linear solve of v = c + gamma*T v (residual < 1e-12)"

HERE = os.path.dirname(os.path.abspath(__file__))


def policy_iteration():
    policy = np.array([mc.FEASIBLE[x][0] for x in range(mc.M)])  # P1 everywhere
    V = mc.evaluate_deterministic(policy)
    x0_idx = int(np.flatnonzero(mc.G == mc.X0)[0])
    v_trace = [float(V[x0_idx])]
    rounds = [(policy.copy(), V.copy())]
    for j in range(1, 1000):
        new_policy = mc.greedy_from_V(V, tie_tol=TIE_TOL, keep=policy)
        if np.array_equal(new_policy, policy):
            return policy, V, v_trace, rounds, j - 1
        policy = new_policy
        V = mc.evaluate_deterministic(policy)
        v_trace.append(float(V[x0_idx]))
        rounds.append((policy.copy(), V.copy()))
    raise RuntimeError("policy iteration did not converge")


def main():
    x0_idx = int(np.flatnonzero(mc.G == mc.X0)[0])
    policy, V, v_trace, rounds, n_improve = policy_iteration()

    print(f"Task 2 (policy iteration): converged after {n_improve} improvement "
          f"rounds ({len(v_trace)} evaluations)")
    print(f"v_pi_final(x0) = {v_trace[-1]:.6f}")

    # ---- Figure 2 ------------------------------------------------------
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(np.arange(1, len(v_trace) + 1), v_trace, marker="o", ms=4,
            lw=1.8, color="#174778")
    ax.set_xlabel(r"policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.set_title("Policy iteration: evaluated value at $x_0$ per round")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "policy_iteration.pdf"))
    plt.close(fig)

    # ---- Table 1 -------------------------------------------------------
    levels = [20.0, 26.0, 31.0]
    lvl_idx = [int(np.flatnonzero(mc.G == lv)[0]) for lv in levels]
    table = []
    for lv, xi in zip(levels, lvl_idx):
        table.append({
            "wealth": lv,
            "initial": mc.portfolio_label(int(rounds[0][0][xi])),
            "after_first_improvement": mc.portfolio_label(int(rounds[1][0][xi]))
            if len(rounds) > 1 else mc.portfolio_label(int(rounds[0][0][xi])),
            "final": mc.portfolio_label(int(policy[xi])),
        })
    print("\nTable 1 (portfolio choices at selected wealth levels):")
    for row in table:
        print(f"  x={row['wealth']:.0f}: initial={row['initial']}, "
              f"after first improvement={row['after_first_improvement']}, "
              f"final={row['final']}")

    # ---- cross-check with Task 1 --------------------------------------
    # Recompute the value-iteration benchmark here from the known law instead
    # of reading results/task1_summary.json.  Same operator and tolerance as
    # Task 1, so the numbers match that file exactly, but this script no longer
    # depends on any other task having been run first.
    v_vi = mc.optimal_value(eta=VI_ETA)
    max_gap = float(np.abs(V - v_vi).max())
    # differing choices due to ties: states where policies differ but the
    # Q-values of both actions are within 1e-9 of the state maximum
    tie_diffs = []
    Q = mc.bellman_q(V)
    for x in range(mc.M):
        p1, p2 = int(policy[x]), int(np.argmax(
            np.where(np.isin(np.arange(mc.NA), mc.FEASIBLE[x]), Q[x], -np.inf)))
        if p1 != p2 and Q[x, p2] - Q[x, p1] <= 1e-9:
            tie_diffs.append({"wealth": float(mc.G[x]),
                              "pi_choice": mc.portfolio_label(p1),
                              "vi_choice": mc.portfolio_label(p2)})
    print(f"\nmax |v_PI - v_VI| over grid = {max_gap:.2e} "
          f"(tolerances: eta={VI_ETA:g}, tie tol={TIE_TOL:g})")
    print("tie-driven choice differences:", tie_diffs if tie_diffs else "none")

    summary = {
        "n_improvement_rounds": n_improve,
        "v_trace_x0": v_trace,
        "v_pi_final_x0": v_trace[-1],
        "initial_policy": "P1 (defensive, cheapest) at every state",
        "evaluation_method": EVAL_NOTE,
        "tie_rule": f"keep current portfolio within {TIE_TOL:g} of the best",
        "table1": table,
        "max_abs_diff_vs_task1": max_gap,
        "tie_differences": tie_diffs,
        "final_policy_grid": policy.tolist(),
        "v_final_grid": V.tolist(),
    }
    with open(os.path.join(HERE, "results", "task2_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("saved figures/policy_iteration.pdf and results/task2_summary.json")


if __name__ == "__main__":
    main()
