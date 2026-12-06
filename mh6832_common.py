"""
MH6832 Assignment 1 -- shared market / MDP module
=================================================

Design of the binomial market (fixed across all three tasks):

Stocks (d = 10), weekly simple returns
    Z_i = r+_i  with probability p_i
    Z_i = r-_i  with probability 1 - p_i
with, for stock i = 1..10 (1-indexed):
    r+_i =  0.02 + 0.02*(i-1)      ->  +2% ... +20%
    r-_i = -(0.15 + 0.006*(i-1))   ->  -15% ... -20.4%
    p_i  =  0.45 + 0.02*(i-1)      ->  0.45 ... 0.63  (pairwise distinct)
Returns are independent across stocks and weeks, parameters constant.
Expected weekly drift rises monotonically from -7.4% (stock 1) to
+5.3% (stock 10) while volatility also rises: a clean risk-return menu.
The deep down returns guarantee that wealth always decays towards the low
exit under any policy: no combination of menu portfolios can sustain a
never-exiting hovering cycle, so simulated episodes end in practice within
a few dozen weeks.

Wealth grid: whole-dollar grid G = {20, 21, ..., 31}, so
    L = 20 < x0 = 26 < H = 32,  m = 12 states, two absorbing exits.
On a whole-dollar grid the projection is Phi_G(y) = floor(y) for L <= y < H.

Portfolio menu D (8 portfolios; a_i = b * w_i dollars in stock i):
    P1  b=12  defensive (stocks 1-3, negative drift, low vol)
    P2  b=12  aggressive cheap (stocks 5-10, high drift, high vol)
    P3  b=15  equal-weight all 10
    P4  b=18  mid tilt
    P5  b=18  aggressive
    P6  b=22  diversified large
    P7  b=25  aggressive large
    P8  b=28  diversified max (feasible only from x >= 28)
min_a b(a) = 12 <= L.  At x0 = 26 both P1 and P2 are feasible and
E[P2.Z] > E[P1.Z] with Var(P2.Z) > Var(P1.Z): the required
mean-variance trade-off.  High is reachable from x0 by compounding an
aggressive portfolio through a streak of mostly-up weeks.
Ten consecutive all-down weeks force Y < L from any x < H (the cheapest
portfolio loses >= 12*0.0984 = 1.18 per all-down week, and 31 - 10*1.18 < 20),
so tau < infinity almost surely; simulated episodes are additionally capped
at MAX_WEEKS = 100 as a numerical safety net (natural exit comes far earlier).

Objective (fixed across tasks): CARA utility U(y) = 1 - exp(-alpha*y)
with alpha = 0.05, weekly discount gamma = 0.95, reward R_{t+1} = U(Y_{t+1})
for t < tau including the last trade, v*(x) = max_pi E[sum gamma^t R_{t+1}].
"""

import numpy as np

# ----------------------------------------------------------------------
# Market parameters
# ----------------------------------------------------------------------
D = 10
I = np.arange(1, D + 1)                # 1..10
R_PLUS = 0.02 + 0.02 * (I - 1)         # up returns   (+0.02 .. +0.20)
R_MINUS = -(0.15 + 0.006 * (I - 1))    # down returns (-0.15 .. -0.204)
P_UP = 0.45 + 0.02 * (I - 1)           # up probabilities, pairwise distinct

# ----------------------------------------------------------------------
# Grid, exits, preferences
# ----------------------------------------------------------------------
L = 20.0
H = 32.0
X0 = 26.0
G = np.arange(L, H, 1.0)               # {20, ..., 31}
M = len(G)                             # 12 states
ALPHA = 0.05
GAMMA = 0.95
SEED = 20261206

# Force-exit safety cap: the cheapest portfolio loses at least
# 12 * 0.1542 = 1.85 per all-down week, so from any x < H = 32, six
# consecutive all-down weeks force Y < L (31 - 6*1.85 = 19.9 < 20) and
# tau is finite almost surely.  Episodes are additionally capped at
# MAX_WEEKS = 100, far above anything observed in pilots, as a safety net.
MAX_WEEKS = 100

# ----------------------------------------------------------------------
# Portfolio menu D
# ----------------------------------------------------------------------
_PORTFOLIO_SPEC = [
    ("P1", 12.0, [0.50, 0.30, 0.20, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]),
    ("P2", 12.0, [0.00, 0.00, 0.00, 0.00, 0.10, 0.15, 0.20, 0.25, 0.20, 0.10]),
    ("P3", 15.0, [0.10] * 10),
    ("P4", 18.0, [0.00, 0.10, 0.10, 0.15, 0.20, 0.20, 0.15, 0.10, 0.00, 0.00]),
    ("P5", 18.0, [0.00, 0.00, 0.00, 0.00, 0.00, 0.15, 0.20, 0.25, 0.25, 0.15]),
    ("P6", 22.0, [0.05, 0.05, 0.10, 0.10, 0.10, 0.15, 0.15, 0.15, 0.10, 0.05]),
    ("P7", 25.0, [0.00, 0.00, 0.00, 0.05, 0.10, 0.15, 0.20, 0.20, 0.20, 0.10]),
    ("P8", 28.0, [0.05, 0.05, 0.10, 0.10, 0.10, 0.15, 0.15, 0.15, 0.10, 0.05]),
]
NAMES = [s[0] for s in _PORTFOLIO_SPEC]
NA = len(NAMES)                                        # 8 portfolios
A_MATRIX = np.array([s[1] * np.array(s[2]) for s in _PORTFOLIO_SPEC])  # (NA, D) dollars
BUDGETS = np.array([s[1] for s in _PORTFOLIO_SPEC])    # b(a)

# Feasible action indices per grid state: A(x) = {a : b(a) <= x}
FEASIBLE = [np.flatnonzero(BUDGETS <= x) for x in G]

# ----------------------------------------------------------------------
# Exact outcome enumeration (2^d outcomes) and transition tables
# ----------------------------------------------------------------------
# Up/down indicator matrix, shape (1024, 10); row j = binary code of j.
_CODES = ((np.arange(1 << D)[:, None] >> np.arange(D)) & 1).astype(np.float64)
Z_ALL = np.where(_CODES == 1.0, R_PLUS, R_MINUS)          # (1024, 10)
PROB_ALL = np.prod(np.where(_CODES == 1.0, P_UP, 1.0 - P_UP), axis=1)  # (1024,)

# Dollar gain s = a . Z for each portfolio over all outcomes
S_ALL = Z_ALL @ A_MATRIX.T                                # (1024, NA)

# Utility of pre-projection wealth y = x + s and next-state index table.
# Index convention: 0..M-1 grid states, M = Low, M+1 = High (terminal, value 0).
def utility(y):
    return 1.0 - np.exp(-ALPHA * y)

_Y = G[:, None, None] + S_ALL.T[None, :, :]               # (M, NA, 1024)
REW = utility(_Y)                                         # (M, NA, 1024)
NEXT = np.full((M, NA, 1 << D), M, dtype=np.intp)         # default Low (y < L)
_MID = (_Y >= L) & (_Y < H)
_FL = np.floor(_Y).astype(np.intp) - int(L)               # floor projection
NEXT[_MID] = _FL[_MID]
NEXT[_Y >= H] = M + 1


def pad(V):
    """Append the two terminal values (Low, High) = 0 to a grid value function."""
    return np.concatenate([V, [0.0, 0.0]])


def bellman_q(V):
    """Q[x, a] = E_Z[ U(x + a.Z) + gamma * V(Phi_G(x + a.Z)) ] for all (x, a)."""
    Vp = pad(V)
    return np.einsum("k,xak->xa", PROB_ALL, REW + GAMMA * Vp[NEXT])


def bellman_optimum(V):
    """(B* V)(x) = max over FEASIBLE a in A(x) of Q[x, a] -- used by Task 1."""
    Q = bellman_q(V)
    return np.array([Q[x, FEASIBLE[x]].max() for x in range(M)])


def optimal_value(eta=1e-10, max_sweeps=100000):
    """
    Exact v* on G, by value iteration on the known market law (same operator
    and tolerance as Task 1).  Tasks 2 and 3 call this to build their own
    benchmark instead of reading another task's output file, so every task
    script runs standalone in a fresh clone, in any order.
    """
    V = np.zeros(M)                        # v0 = 0
    for _ in range(max_sweeps):
        V_new = bellman_optimum(V)
        if np.abs(V_new - V).max() <= eta:
            return V_new
        V = V_new
    raise RuntimeError("value iteration did not converge")


def phi_index(y):
    """Projection of a scalar pre-projection wealth y onto the state index."""
    if y < L:
        return M
    if y >= H:
        return M + 1
    return int(np.floor(y)) - int(L)


# ----------------------------------------------------------------------
# Exact policy evaluation (known market law) for any policy
# ----------------------------------------------------------------------
def evaluate_policy(pi_mix):
    """
    Exact expected discounted value of a (possibly randomised) policy.
    pi_mix : list over grid states of (feasible_action_indices, probabilities).
    Solves v = c + gamma * T v with a dense linear solve (residual < 1e-12).
    Returns V of shape (M,).
    """
    T = np.zeros((M, M))
    c = np.zeros(M)
    for x, (f, p) in enumerate(pi_mix):
        w = p[:, None] * PROB_ALL[None, :]               # (len(f), 1024)
        c[x] = (REW[x][f] * w).sum()
        nx = NEXT[x][f].ravel()
        keep = nx < M                                     # terminal targets carry no value
        np.add.at(T[x], nx[keep], w.ravel()[keep])
    return np.linalg.solve(np.eye(M) - GAMMA * T, c)


def evaluate_deterministic(policy):
    """policy: (M,) int array of action indices. Exact evaluation."""
    return evaluate_policy([(np.array([policy[x]]), np.array([1.0])) for x in range(M)])


def evaluate_mixed(greedy_actions, eps):
    """Exact evaluation of the on-policy eps-greedy policy (exploration kept)."""
    pi = []
    for x in range(M):
        f = FEASIBLE[x]
        p = np.full(len(f), eps / len(f))
        p[np.flatnonzero(f == greedy_actions[x])[0]] += 1.0 - eps
        pi.append((f, p))
    return evaluate_policy(pi)


def greedy_from_V(V, tie_tol=0.0, keep=None):
    """
    Greedy actions w.r.t. V.  With tie_tol > 0 and `keep` (current action per
    state), the current action is retained when it is within tie_tol of the
    best (policy-iteration tie rule).  Otherwise the lowest menu index wins.
    """
    Q = bellman_q(V)
    g = np.empty(M, dtype=np.intp)
    for x in range(M):
        f = FEASIBLE[x]
        best = Q[x, f].max()
        if keep is not None and Q[x, keep[x]] >= best - tie_tol:
            g[x] = keep[x]
        else:
            g[x] = f[np.argmax(Q[x, f])]          # first (lowest-index) max
    return g


# ----------------------------------------------------------------------
# Market summary helpers (used by README / report)
# ----------------------------------------------------------------------
def market_summary():
    """Expected weekly drift and variance of each stock, and of each portfolio."""
    ez = P_UP * R_PLUS + (1.0 - P_UP) * R_MINUS
    vz = P_UP * (R_PLUS - ez) ** 2 + (1.0 - P_UP) * (R_MINUS - ez) ** 2
    ep = A_MATRIX @ ez
    vp = (A_MATRIX ** 2) @ vz                    # independence across stocks
    return ez, vz, ep, vp


def portfolio_label(a_idx):
    """Human-readable label of a portfolio index."""
    return NAMES[a_idx]
