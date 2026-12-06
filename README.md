# MH6832 Assignment — Portfolio optimization in a binomial market

Reinforcement Learning for Finance.

The market is a binomial market with `d = 10` stocks. The weekly returns are
independently and identically distributed. A finite menu of 8 portfolios is
designed, and the wealth grid is `G = {20, ..., 31}` in whole dollars with
exits `L = 20`, `H = 32`, and start `x0 = 26`. The three tasks solve the same
problem: maximise expected discounted CARA utility
`U(y) = 1 - exp(-0.05 y)` with weekly discount `gamma = 0.95` and reward
`R_{t+1} = U(Y_{t+1})` for `t < tau` (the last trade is included).

1. **Task 1: value iteration** (`task1_value_iteration.py`, Figure 1)
2. **Task 2: policy iteration** (`task2_policy_iteration.py`, Figure 2 + Table 1)
3. **Task 3: first-visit Monte Carlo control** (`task3_mc_control.py`, Figure 3 + Table 2)

## Repository contents

| File | Role |
|---|---|
| `README.md` | this file (required) |
| `task1_value_iteration.py` | Task 1 code file (required) |
| `task2_policy_iteration.py` | Task 2 code file (required) |
| `task3_mc_control.py` | Task 3 code file (required) |
| `mh6832_common.py` | shared market / MDP module, **required by all three task scripts** |
| `figures/` | generated PDF figures (`value_iteration.pdf`, `policy_iteration.pdf`, `exploration_sensitivity.pdf`) |
| `results/` | summary files (`task1_summary.json`, `task2_summary.json`, `task3_summary.json`) |
| `report/report.tex`, `report/report.pdf` | the assignment report (max 2 pages) |

## Dependencies

* Python >= 3.10
* numpy >= 1.24
* matplotlib >= 3.7

No other packages are required. All randomness comes from fixed seeds, so every
run below reproduces the reported numbers exactly.

## Setup

1. Clone or download the **whole repository** and keep every file in one
   directory. The three task scripts import `mh6832_common.py`, so that shared
   module must sit next to them. It is shipped here alongside the four
   required files and must not be omitted.
2. Install the dependencies (Python >= 3.10):

   ```bash
   python3 -m pip install "numpy>=1.24" "matplotlib>=3.7"
   ```

No build step, external data files, credentials or environment variables are
needed. **Each task script is fully self-contained**: any benchmark it needs
(`v*`) is solved in-script from the known market law, so the three commands
work independently, in any order, and in a freshly cloned repository with
empty `figures/` and `results/` directories.

## How to run

From the repository root:

```bash
python3 task1_value_iteration.py     # ~2 s   -> figures/value_iteration.pdf, results/task1_summary.json
python3 task2_policy_iteration.py    # ~2 s   -> figures/policy_iteration.pdf, results/task2_summary.json
python3 task3_mc_control.py          # ~4 min -> figures/exploration_sensitivity.pdf, results/task3_summary.json
```

(If your `python3` is not Python >= 3.10, use your interpreter of choice, e.g.
`/path/to/python3.13 task1_value_iteration.py`.)

### What each run does and what to check

**Task 1 (value iteration).** Value iteration starts from `v0 = 0`. Each sweep
uses the exact 2^10 = 1024-outcome enumeration of the market law, and the run
stops at tolerance `eta = 1e-10` (279 sweeps). The console reports the final
value and greedy portfolio at `x0`. Expected output:

```
v*(26) ~= 9.839814 ; greedy portfolio at x0: P5
```

`figures/value_iteration.pdf` is Figure 1 of the report (`v_k(x0)` per sweep).

**Task 2 (policy iteration).** The initial policy is the cheapest defensive
menu entry `P1` at every state. Policy evaluation is exact (dense linear
solve) and alternates with greedy improvement, keeping the current portfolio
on ties (tolerance `1e-12`). The run stops when the policy is unchanged
(3 improvement rounds). The console prints Table 1 (wealth 20 / 26 / 31) and
the cross-check with Task 1:

```
v_pi_final(x0) = 9.839814
max |v_PI - v_VI| over grid = 1.06e-09
tie-driven choice differences: none
```

`figures/policy_iteration.pdf` is Figure 2 (`v_{pi_j}(x0)` per round).

**Task 3 (first-visit MC control).** Three runs are trained with `q0 = 0` and
the fixed tie rule "lowest menu index wins ties", 20,000 training episodes
each:

* exploring starts: the start pair `(X0, A0)` is uniform over all feasible
  pairs, then the current deterministic greedy policy is followed;
* on-policy eps-greedy with `eps = 0.10`;
* on-policy eps-greedy with `eps = 0.30`. Both eps-greedy runs start at `x0`
  and keep exploring.

Seeds: training uses `numpy.random.default_rng([20261206, run_index])` with
run indices 1, 2, 3. Table 2 simulations use `default_rng([20261206, 99])`.
Episodes are simulated to exit. In this market six consecutive all-down weeks
already force `Y < L`, so the 100-week training cap and the 300-week Table-2
cap are safety nets that essentially never bind. The frozen policies are
evaluated exactly under the known law at checkpoints n in {50, 100, 200, 500,
1000, 2000, 5000, 10000, 20000}: greedy evaluation for exploring starts, and
exploration retained for the eps-greedy runs. The console prints the
checkpoint gaps and Table 2. Expected headline output:

```
[ES] episode     50: gap = 5.1860, g(x0) = P6
[ES] episode  20000: gap = 1.0995, g(x0) = P7
[eps=0.10] episode     50: gap = 3.8420, g(x0) = P5
[eps=0.10] episode  20000: gap = 1.1513, g(x0) = P2
[eps=0.30] episode     50: gap = 3.6440, g(x0) = P2
[eps=0.30] episode  20000: gap = 1.8846, g(x0) = P2

Table 2 (fresh episodes from x0 = 26):
  greedy after exploring starts    N=50000: P(Y<L)=1.000, P(Y>=H)=0.000, mean tau=23.87 weeks, capped=0
  eps-greedy (eps=0.1)             N=50000: P(Y<L)=0.999, P(Y>=H)=0.001, mean tau=23.64 weeks, capped=0
```

`figures/exploration_sensitivity.pdf` is Figure 3 (optimality gap vs episodes,
one curve per run).

## Market design summary (details and justification in the report)

* Stocks `i = 1..10`: `r+_i = 0.02 + 0.02(i-1)` (+2% to +20%),
  `r-_i = -(0.15 + 0.006(i-1))` (−15% to −20.4%),
  `p_i = 0.45 + 0.02(i-1)` (0.45 to 0.63, pairwise distinct).
  The expected weekly drift rises monotonically from −7.35% to +5.05%.
* Wealth grid `G = {20, ..., 31}`, `L = 20 < x0 = 26 < H = 32`. The projection
  onto the whole-dollar grid is `Phi_G(y) = floor(y)` on `[L, H)`.
* Menu `D`: portfolios `P1..P8` with budgets 12, 12, 15, 18, 18, 22, 25, 28
  spread across defensive / balanced / aggressive mixes (see
  `mh6832_common.py`). `min_a b(a) = 12 <= L`. At `x0` the pair `P1` vs `P2`
  gives the required mean-variance trade-off (`E[P2.Z] = +0.12 > E[P1.Z] =
  -0.80` per week, `Var 0.77 > 0.45`). High is reachable from `x0`, which is
  verified by the reachability check printed by Task 1.
* Preferences: `alpha = 0.05` (CARA) and `gamma = 0.95`, identical across
  tasks.

## Reproducibility

The runs are deterministic: fixed seeds, no wall-clock dependence, no user
input. Running the three commands above regenerates every figure and every
number quoted in the report, and the `results/*.json` files hold the exact
values used by the report tables. In summary, a fresh clone with the three
commands reproduces the whole assignment.
