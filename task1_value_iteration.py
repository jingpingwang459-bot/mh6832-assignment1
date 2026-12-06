"""
MH6832 Assignment 1 -- Task 1: Value iteration (Figure 1)

Start from v0 = 0 and sweep the optimality operator
    v_{k+1}(x) = max_{a in A(x)} E_Z[ U_alpha(y) + gamma * v_k(Phi_G(y)) ],
    y = x + a.Z,
keeping terminal values at zero, until max_x |v_{k+1}(x) - v_k(x)| <= eta.

Run:  python3 task1_value_iteration.py
Output: figures/value_iteration.pdf (Figure 1) and results/task1_summary.json
"""

import json
import os

import numpy as np

import mh6832_common as mc

ETA = 1e-10          # stopping tolerance
TIE_RULE = "lowest menu index wins ties"

HERE = os.path.dirname(os.path.abspath(__file__))


def value_iteration(eta=ETA):
    V = np.zeros(mc.M)                     # v0 = 0
    trace = [float(V[mc.G.tolist().index(mc.X0)] if mc.X0 in mc.G else V[0])]
    x0_idx = int(np.flatnonzero(mc.G == mc.X0)[0])
    trace = [float(V[x0_idx])]
    for k in range(1, 100000):
        V_new = mc.bellman_optimum(V)      # max over a in A(x) only
        diff = np.abs(V_new - V).max()
        V = V_new
        trace.append(float(V[x0_idx]))
        if diff <= eta:
            return V, trace, k, diff
    raise RuntimeError("value iteration did not converge")


def main():
    x0_idx = int(np.flatnonzero(mc.G == mc.X0)[0])
    V, trace, sweeps, diff = value_iteration()

    greedy = mc.greedy_from_V(V)           # lowest menu index wins ties
    v_star_x0 = float(V[x0_idx])
    greedy_x0 = mc.portfolio_label(int(greedy[x0_idx]))

    # Report-side justification check: High reachable from x0 with positive
    # probability under some admissible policy (graph reachability fixpoint).
    reach = np.zeros(mc.M, dtype=bool)     # states from which High is reachable
    for _ in range(mc.M + 1):
        for x in range(mc.M):
            if reach[x]:
                continue
            for a in mc.FEASIBLE[x]:
                nx = mc.NEXT[x][a]
                if (nx == mc.M + 1).any() or reach[nx[nx < mc.M]].any():
                    reach[x] = True
                    break
    high_reachable = bool(reach[x0_idx])

    print(f"Task 1 (value iteration): eta={ETA:g}, sweeps={sweeps}, "
          f"final max diff={diff:.2e}")
    print(f"v*({mc.X0:.0f}) ~= {v_star_x0:.6f}; greedy portfolio at x0: {greedy_x0}")
    print(f"High reachable from x0: {high_reachable}")

    # ---- Figure 1 ----------------------------------------------------
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(np.arange(1, sweeps + 1), trace[1:], lw=1.8, color="#174778")
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel(r"$v_k(x_0)$")
    ax.set_title(rf"Value iteration: $v_k(x_0)$, $\eta={ETA:g}$")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "value_iteration.pdf"))
    plt.close(fig)

    # ---- summary ------------------------------------------------------
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    summary = {
        "eta": ETA,
        "sweeps": sweeps,
        "final_max_diff": float(diff),
        "v_star_x0": v_star_x0,
        "greedy_portfolio_x0": greedy_x0,
        "v_final_grid": V.tolist(),
        "high_reachable_from_x0": high_reachable,
        "tie_rule": TIE_RULE,
    }
    with open(os.path.join(HERE, "results", "task1_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("saved figures/value_iteration.pdf and results/task1_summary.json")


if __name__ == "__main__":
    main()
