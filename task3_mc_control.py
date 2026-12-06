"""
MH6832 Assignment 1 -- Task 3: First-visit Monte Carlo control
(Figure 3 and Table 2)

Three runs are trained from q_hat_0 = 0 with the fixed tie rule "lowest
menu index wins ties":
  1. exploring starts  -- (X0, A0) drawn uniform over all feasible pairs,
     then the current deterministic greedy policy;
  2. on-policy eps-greedy, eps = 0.10 -- starts at x0, follows the current
     eps-greedy policy from the first action;
  3. on-policy eps-greedy, eps = 0.30 -- same, distinct exploration rate.
Seeds: numpy default_rng([20261206, run_index]) per run; a separate stream
seeds the evaluation/Table-2 simulations.

Each episode is simulated to exit (Low/High); ten consecutive all-down weeks
force Y < L in this market, and a 100-week cap is kept as a safety net.
After every episode, first-visit sample-mean action values are updated with
discounted returns and the policy is improved at visited states; unvisited
states keep their previous action.

Frozen policies are evaluated exactly under the known market law at
checkpoints (greedy evaluation for exploring starts; exploration retained
for the eps-greedy runs), giving optimality gaps v*(x0) - v_pi_n(x0).

Run:  python3 task3_mc_control.py
Output: figures/exploration_sensitivity.pdf, results/task3_summary.json
        (Figure 3 data + Table 2).  The benchmark v*(x0) is solved in-script
        from the known law, so this file runs standalone in a fresh clone.
"""

import json
import os

import numpy as np

import mh6832_common as mc

N_EPISODES = 20_000                       # training budget per run
CHECKPOINTS = [50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000]
EPSILONS = (0.10, 0.30)                   # two distinct fixed exploration rates
TIE_RULE = "lowest menu index wins ties"
N_TABLE2 = 50_000                         # fresh episodes per final policy
TABLE2_CAP = 300                          # safety cap for Table 2 simulations
MASTER_SEED = 20261206

HERE = os.path.dirname(os.path.abspath(__file__))


def sample_action(rng, x, greedy, eps):
    """One draw from pi(a|x) = (1-eps) 1{a=g(x)} + eps/|A(x)|."""
    if eps is None:
        return int(greedy[x])
    if rng.random() < 1.0 - eps:
        return int(greedy[x])
    f = mc.FEASIBLE[x]
    return int(f[rng.integers(len(f))])


def simulate_episode(rng, x_start, a_start, greedy, eps, max_weeks=mc.MAX_WEEKS):
    """
    Simulate one episode to exit (or the safety cap).  Returns the list of
    (state, action) pairs and weekly rewards R_1..R_tau (the last trade
    included).  With eps=None the policy is the deterministic greedy one
    (exploring starts); with eps>0 actions are drawn from the eps-greedy
    mixture, including the first one.
    """
    xs, acts, rews = [], [], []
    x, a = x_start, a_start
    for t in range(max_weeks):
        if t > 0:
            a = sample_action(rng, x, greedy, eps)
        xs.append(x)
        acts.append(a)
        z = np.where(rng.random(mc.D) < mc.P_UP, mc.R_PLUS, mc.R_MINUS)
        y = mc.G[x] + mc.A_MATRIX[a] @ z
        rews.append(float(mc.utility(y)))
        nxt = mc.phi_index(y)
        if nxt >= mc.M:                    # Low or High -> exit (last trade paid)
            return xs, acts, rews, y
        x = nxt
    return xs, acts, rews, y               # safety cap (never triggers in practice)


def train(run_name, eps, seed_offset):
    """
    First-visit MC control.  eps=None -> exploring starts (deterministic
    greedy policy, uniform feasible (state, action) start distribution).
    Returns per-checkpoint gaps and the final policy.
    """
    rng = np.random.default_rng([mc.SEED, seed_offset])
    q = np.zeros((mc.M, mc.NA))            # q_hat_0 = 0
    counts = np.zeros((mc.M, mc.NA), dtype=np.int64)
    greedy = np.array([mc.FEASIBLE[x][0] for x in range(mc.M)])  # tie rule
    x0_idx = int(np.flatnonzero(mc.G == mc.X0)[0])
    gaps, greedy_x0_at_ckpt = [], []
    ep_lengths = []
    for n in range(1, N_EPISODES + 1):
        if eps is None:                    # exploring starts
            xs = int(rng.integers(mc.M))
            f = mc.FEASIBLE[xs]
            a0 = int(f[rng.integers(len(f))])
            xs_l, acts_l, rews_l, _ = simulate_episode(rng, xs, a0, greedy, None)
        else:                              # on-policy eps-greedy from x0
            a0 = sample_action(rng, x0_idx, greedy, eps)
            xs_l, acts_l, rews_l, _ = simulate_episode(rng, x0_idx, a0, greedy, eps)
        ep_lengths.append(len(rews_l))
        # discounted return from each first visit
        G_t = np.zeros(len(rews_l))
        acc = 0.0
        for t in range(len(rews_l) - 1, -1, -1):
            acc = rews_l[t] + mc.GAMMA * acc
            G_t[t] = acc
        first = {}
        for t, (x, a) in enumerate(zip(xs_l, acts_l)):
            if (x, a) not in first:
                first[(x, a)] = G_t[t]
        for (x, a), g in first.items():
            counts[x, a] += 1
            q[x, a] += (g - q[x, a]) / counts[x, a]
        # greedy improvement at visited states (tie: lowest menu index)
        for (x, _a) in first:
            f = mc.FEASIBLE[x]
            greedy[x] = f[np.argmax(q[x, f])]
        if n in CHECKPOINTS:
            if eps is None:
                V = mc.evaluate_deterministic(greedy)
            else:
                V = mc.evaluate_mixed(greedy, eps)
            gaps.append(float(mc.v_star_x0 - V[x0_idx]))
            greedy_x0_at_ckpt.append(mc.portfolio_label(int(greedy[x0_idx])))
            print(f"  [{run_name}] episode {n:>6}: gap = {gaps[-1]:.4f}, "
                  f"g(x0) = {greedy_x0_at_ckpt[-1]}")
    return {
        "gaps": gaps,
        "greedy_x0_at_checkpoints": greedy_x0_at_ckpt,
        "final_greedy": greedy.tolist(),
        "mean_ep_len": float(np.mean(ep_lengths)),
        "p90_ep_len": float(np.percentile(ep_lengths, 90)),
        "max_ep_len": int(np.max(ep_lengths)),
    }


def exit_stats(policy_label, greedy, eps, rng):
    """Table 2: fresh episodes from x0 under the final policy."""
    x0_idx = int(np.flatnonzero(mc.G == mc.X0)[0])
    lows = highs = capped = 0
    taus = np.empty(N_TABLE2)
    for i in range(N_TABLE2):
        a0 = sample_action(rng, x0_idx, greedy, eps)
        xs_l, _acts, _rews, y = simulate_episode(rng, x0_idx, a0, greedy, eps,
                                                 max_weeks=TABLE2_CAP)
        taus[i] = len(xs_l)
        if y < mc.L:
            lows += 1
        elif y >= mc.H:
            highs += 1
        else:
            capped += 1                    # safety cap hit (should be ~0)
    return {
        "policy": policy_label,
        "N": N_TABLE2,
        "fraction_low": lows / N_TABLE2,
        "fraction_high": highs / N_TABLE2,
        "capped": capped,
        "mean_tau_weeks": float(taus.mean()),
        "sd_tau_weeks": float(taus.std()),
    }


def main():
    # Solve v* exactly under the known law here, rather than reading another
    # task's output file: a fresh clone can run Task 3 alone.  This value equals
    # the converged policy-iteration value of Task 2 to within 1e-9 (both solve
    # the same Bellman equation), so it is the same numerical benchmark.
    x0_idx = int(np.flatnonzero(mc.G == mc.X0)[0])
    mc.v_star_x0 = float(mc.optimal_value(eta=1e-10)[x0_idx])
    x0_lbl = f"v*({mc.X0:.0f}) = {mc.v_star_x0:.4f} (exact, known law)"

    print(f"Task 3 (first-visit MC control), budget {N_EPISODES} episodes/run, "
          f"{x0_lbl}")
    runs = {
        "exploring_starts": train("ES", None, 1),
        "eps_greedy_0.10": train("eps=0.10", EPSILONS[0], 2),
        "eps_greedy_0.30": train("eps=0.30", EPSILONS[1], 3),
    }

    # ---- Figure 3 ------------------------------------------------------
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    styles = {"exploring_starts": ("#174778", "o"),
              "eps_greedy_0.10": ("#c0392b", "s"),
              "eps_greedy_0.30": ("#e67e22", "^")}
    for name, res in runs.items():
        col, mk = styles[name]
        ax.plot(CHECKPOINTS, res["gaps"], marker=mk, ms=4, lw=1.6,
                color=col, label=name.replace("_", " "))
    ax.set_xscale("log")
    ax.set_xlabel("training episodes $n$ (log scale)")
    ax.set_ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.set_title("Optimality gap at $x_0$ vs training episodes")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "exploration_sensitivity.pdf"))
    plt.close(fig)

    # ---- Table 2 (fresh episodes, separate seed stream) -----------------
    rng2 = np.random.default_rng([mc.SEED, 99])
    es_greedy = np.array(runs["exploring_starts"]["final_greedy"])
    e1_greedy = np.array(runs["eps_greedy_0.10"]["final_greedy"])
    table2 = [
        exit_stats("greedy after exploring starts", es_greedy, None, rng2),
        exit_stats(f"eps-greedy (eps={EPSILONS[0]})", e1_greedy,
                   EPSILONS[0], rng2),
    ]
    print("\nTable 2 (exit outcomes from x0, fresh episodes):")
    for row in table2:
        print(f"  {row['policy']:<32} N={row['N']}: P(Y<L)={row['fraction_low']:.3f}, "
              f"P(Y>=H)={row['fraction_high']:.3f}, mean tau={row['mean_tau_weeks']:.2f} "
              f"weeks, capped={row['capped']}")

    summary = {
        "v_star_x0_benchmark": mc.v_star_x0,
        "n_episodes": N_EPISODES,
        "checkpoints": CHECKPOINTS,
        "epsilons": EPSILONS,
        "tie_rule": TIE_RULE,
        "seeds": f"default_rng([{MASTER_SEED}, run]) training; "
                 f"default_rng([{MASTER_SEED}, 99]) evaluation",
        "exploring_start_distribution": "X0 uniform on G, A0 uniform on A(X0)",
        "runs": {k: {kk: vv for kk, vv in v.items() if kk != "final_greedy"}
                 for k, v in runs.items()},
        "final_greedy": {k: v["final_greedy"] for k, v in runs.items()},
        "table2": table2,
    }
    with open(os.path.join(HERE, "results", "task3_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("saved figures/exploration_sensitivity.pdf and results/task3_summary.json")


if __name__ == "__main__":
    main()
