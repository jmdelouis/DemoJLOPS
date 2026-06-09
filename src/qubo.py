"""
qubo.py
-------
QUBO formulation and simulated annealing solver for the complex latent
attractor model.

Binary variable encoding
  x[t, i, ki] = 1  iff  (i_t = i, k_t = K_levels[ki])
  Flat index:  n = t * M * K + i * K + ki
  Total variables: N = T * M * K = 160 * 2 * 4 = 1280

Objective (symmetric Q matrix, x^T Q x):
  L_QUBO = L_obs + lam_trans * L_trans
         + lam_energy * L_energy + lam_onehot * L_onehot

Energy constraint:
  For each window W = [t_a, t_b] of length W_size:
    L_energy += (E_dyn(t_b) - E_dyn(t_a))^2
  With one-hot, E_dyn(t) = sum_{i,ki} E[i,ki] * x[t,i,ki], so the sum
  telescopes: sum_{t in W} ΔE_dyn(t) = E_dyn(t_b) - E_dyn(t_a).
  Setting this to zero enforces a zero-sum energy budget per window.

Solver:
  Constrained simulated annealing: at each step, pick a random time t
  and swap to a different (i, ki) state.  This maintains the one-hot
  constraint exactly, making the lam_onehot penalty unnecessary during SA
  (it is still included in Q for completeness / Viterbi comparison).
"""

import numpy as np
from .model import K_LEVELS, dynamic_energy, predict_all


# ---------------------------------------------------------------------------
# Flat index helper
# ---------------------------------------------------------------------------

def _flat(t: int, i: int, ki: int, M: int, K: int) -> int:
    return t * M * K + i * K + ki


# ---------------------------------------------------------------------------
# Build Q matrix
# ---------------------------------------------------------------------------

def build_Q(
    y: np.ndarray,
    A_list: list,
    C_list: list,
    dT_list: list,
    sigma2: np.ndarray,
    P_trans: np.ndarray,
    t_array: np.ndarray,
    K_levels: np.ndarray = K_LEVELS,
    lam_trans: float = 1.0,
    lam_energy: float = 2.0,
    lam_onehot: float = 10.0,
    alpha: float = 1.0,
    beta: float = 0.0,
    W_size: int = 4,
) -> tuple:
    """
    Build the symmetric QUBO matrix Q of size (N, N).

    Parameters
    ----------
    y            : (T,) observed series
    A_list, C_list, dT_list : model parameters (lists of length M)
    sigma2       : (M,) per-attractor noise variances
    P_trans      : (M, M) attractor transition matrix
    t_array      : (T,) integer time indices
    K_levels     : (K,) k alphabet
    lam_trans    : weight for the transition term
    lam_energy   : weight for the energy balance term
    lam_onehot   : weight for the one-hot constraint
    alpha, beta  : energy coefficients
    W_size       : window length for the energy constraint

    Returns
    -------
    Q      : (N, N) symmetric float64 array
    E_dyn  : (M, K) dynamic energy values
    y_hat  : (T, M, K) predicted observations
    """
    T = len(y)
    M = len(A_list)
    K = len(K_levels)
    N = T * M * K

    Q = np.zeros((N, N), dtype=np.float64)

    # ---- Pre-compute y_hat and E_dyn ----
    y_hat = predict_all(t_array, A_list, C_list, dT_list, K_levels)  # (T, M, K)
    E_mat = dynamic_energy(A_list, dT_list, K_levels, alpha, beta)    # (M, K)

    # ---- 1. Reconstruction term (diagonal) ----
    # L_obs = sum_{t,i,ki} (y_t - yhat_{t,i,ki})^2 * x_{t,i,ki}
    for t in range(T):
        for i in range(M):
            for ki in range(K):
                j = _flat(t, i, ki, M, K)
                Q[j, j] += (y[t] - y_hat[t, i, ki]) ** 2

    # ---- 2. Transition term (off-diagonal, consecutive time steps) ----
    # L_trans = sum_{t} sum_{s,s'} c_trans(s->s') * x[t-1,s] * x[t,s']
    # c_trans = -log P[i, i'] - log(1/K)  (uniform k given attractor)
    log_P = np.log(P_trans + 1e-12)
    log_K_unif = np.log(1.0 / K)

    for t in range(1, T):
        for i in range(M):
            for ki in range(K):
                s = _flat(t - 1, i, ki, M, K)
                for i2 in range(M):
                    for ki2 in range(K):
                        s2 = _flat(t, i2, ki2, M, K)
                        c_trans = -(log_P[i, i2] + log_K_unif)
                        # Symmetric contribution
                        Q[s, s2] += lam_trans * c_trans * 0.5
                        Q[s2, s] += lam_trans * c_trans * 0.5

    # ---- 3. Energy balance term (zero-sum per window) ----
    # For window W=[t_a, t_b]:
    # (E_dyn(t_b) - E_dyn(t_a))^2
    # = (sum_{i,ki} E[i,ki]*x[t_b,i,ki] - sum_{i,ki} E[i,ki]*x[t_a,i,ki])^2
    # Expanding: E_vecs at t_b with sign +1 and t_a with sign -1
    n_windows = T // W_size
    signs = [(W_size - 1, +1.0), (0, -1.0)]   # (local offset, sign)

    for w in range(n_windows):
        t_a = w * W_size
        t_b = min(t_a + W_size - 1, T - 1)

        # Coefficient vector: e[t, i, ki] = sign * E[i, ki]
        # where sign=+1 for t_b, sign=-1 for t_a
        # (e_b - e_a)^2 = sum_{endpoints} sum_{(i,ki),(i2,ki2)}
        #                 sign * sign2 * E[i,ki]*E[i2,ki2] * x[t_end1,i,ki]*x[t_end2,i2,ki2]
        for (t_end1, sg1), (t_end2, sg2) in [
            ((t_b, +1.0), (t_b, +1.0)),
            ((t_b, +1.0), (t_a, -1.0)),
            ((t_a, -1.0), (t_b, +1.0)),
            ((t_a, -1.0), (t_a, -1.0)),
        ]:
            for i in range(M):
                for ki in range(K):
                    for i2 in range(M):
                        for ki2 in range(K):
                            j1 = _flat(t_end1, i, ki, M, K)
                            j2 = _flat(t_end2, i2, ki2, M, K)
                            contrib = lam_energy * sg1 * sg2 * E_mat[i, ki] * E_mat[i2, ki2]
                            if j1 == j2:
                                Q[j1, j1] += contrib
                            else:
                                Q[j1, j2] += contrib * 0.5
                                Q[j2, j1] += contrib * 0.5

    # ---- 4. One-hot constraint ----
    # (sum_{i,ki} x[t,i,ki] - 1)^2 = -sum x + 2*sum_{s<s'} x_s*x_s' + const
    # => Q[s,s] += -lam_onehot  (diagonal / linear term)
    #    Q[s,s'] += lam_onehot  (off-diagonal, symmetric)
    for t in range(T):
        states_t = [_flat(t, i, ki, M, K)
                    for i in range(M) for ki in range(K)]
        for j in states_t:
            Q[j, j] += -lam_onehot
        for a in range(len(states_t)):
            for b in range(a + 1, len(states_t)):
                s1, s2 = states_t[a], states_t[b]
                Q[s1, s2] += lam_onehot
                Q[s2, s1] += lam_onehot

    return Q, E_mat, y_hat


# ---------------------------------------------------------------------------
# Warm-start encoding from discrete sequence
# ---------------------------------------------------------------------------

def encode(i_seq: np.ndarray, k_seq: np.ndarray,
           M: int, K: int, K_levels: np.ndarray = K_LEVELS) -> np.ndarray:
    """
    Encode an (i_seq, k_seq) solution as a binary vector x of size (T*M*K,).
    """
    T = len(i_seq)
    N = T * M * K
    x = np.zeros(N, dtype=np.float64)
    for t in range(T):
        ki = int(np.argmin(np.abs(K_levels - k_seq[t])))
        j = _flat(t, int(i_seq[t]), ki, M, K)
        x[j] = 1.0
    return x


def decode(x: np.ndarray, M: int, K: int,
           K_levels: np.ndarray = K_LEVELS) -> tuple:
    """
    Decode binary vector x to (i_seq, k_seq).
    """
    T = len(x) // (M * K)
    i_seq = np.zeros(T, dtype=int)
    k_seq = np.zeros(T)
    for t in range(T):
        block = x[t * M * K: (t + 1) * M * K]
        s = int(np.argmax(block))
        i_seq[t] = s // K
        k_seq[t] = K_levels[s % K]
    return i_seq, k_seq


# ---------------------------------------------------------------------------
# Simulated annealing solver (constrained, one-hot preserving)
# ---------------------------------------------------------------------------

def simulated_annealing(
    Q: np.ndarray,
    M: int,
    K: int,
    T: int,
    x_init: np.ndarray = None,
    T_start: float = 5.0,
    T_end: float = 0.005,
    n_sweeps: int = 500,
    seed: int = 42,
    verbose: bool = True,
) -> tuple:
    """
    Constrained simulated annealing for QUBO with one-hot structure.

    At each proposal: pick a random time t, swap from the current active
    state to a random different state at that time.  This maintains the
    one-hot constraint exactly throughout the search.

    Energy increments are computed in O(1) by maintaining v = Q_sym @ x.
    The update of v upon acceptance costs O(N).

    Parameters
    ----------
    Q        : (N, N) symmetric QUBO matrix
    M, K, T  : problem dimensions  (N = T*M*K)
    x_init   : (N,) warm-start binary vector (Viterbi solution recommended)
    T_start  : initial SA temperature
    T_end    : final SA temperature
    n_sweeps : number of full sweeps (each sweep = T proposals)
    seed     : random seed

    Returns
    -------
    x_best    : (N,) best binary solution found
    E_best    : corresponding energy x^T Q x
    E_history : list of current energies at the end of each sweep
    """
    rng = np.random.default_rng(seed)
    N = T * M * K

    # Ensure Q is symmetric
    Q_sym = (Q + Q.T) * 0.5

    # Initialise one-hot solution
    x = np.zeros(N, dtype=np.float64)
    if x_init is not None and x_init.shape == (N,):
        x = x_init.copy().astype(np.float64)
    else:
        for t in range(T):
            s = rng.integers(0, M * K)
            i, ki = divmod(int(s), K)
            x[_flat(t, i, ki, M, K)] = 1.0

    # Decode current state per time step for fast swap
    active = np.zeros(T, dtype=int)   # flat state index within time block
    for t in range(T):
        block = x[t * M * K: (t + 1) * M * K]
        active[t] = int(np.argmax(block))

    # Maintain v = Q_sym @ x  (incremental update avoids O(N^2) per proposal)
    v = Q_sym @ x
    E_cur = float(x @ v)

    x_best = x.copy()
    E_best = E_cur
    E_history = [E_cur]

    # Cooling schedule: geometric
    cool = (T_end / T_start) ** (1.0 / max(n_sweeps - 1, 1))
    temp = T_start

    for sweep in range(n_sweeps):
        n_accept = 0

        for _ in range(T):
            # Pick a random time step
            t = int(rng.integers(0, T))
            s_cur_local = active[t]                  # current local state (0..M*K-1)
            s_cur = t * M * K + s_cur_local          # global flat index

            # Propose a different local state
            s_new_local = int(rng.integers(0, M * K - 1))
            if s_new_local >= s_cur_local:
                s_new_local += 1                     # skip current state
            s_new = t * M * K + s_new_local          # global flat index

            # Energy change: ΔE = (x + d)^T Q (x + d) - x^T Q x
            # where d = e_{s_new} - e_{s_cur}
            # ΔE = 2*(v[s_new] - v[s_cur]) + Q[s_new,s_new] + Q[s_cur,s_cur]
            #      - 2*Q_sym[s_new, s_cur]
            dE = (2.0 * (v[s_new] - v[s_cur])
                  + Q_sym[s_new, s_new] + Q_sym[s_cur, s_cur]
                  - 2.0 * Q_sym[s_new, s_cur])

            # Metropolis criterion
            if dE < 0.0 or rng.random() < np.exp(-dE / temp):
                # Accept: update x, v, active, E_cur
                x[s_cur] = 0.0
                x[s_new] = 1.0
                v += Q_sym[:, s_new] - Q_sym[:, s_cur]
                active[t] = s_new_local
                E_cur += dE
                n_accept += 1

                if E_cur < E_best:
                    x_best = x.copy()
                    E_best = E_cur

        E_history.append(E_cur)
        temp *= cool

        if verbose and (sweep % max(n_sweeps // 10, 1) == 0):
            acc_rate = n_accept / T
            print(
                f"  [SA] sweep {sweep:4d}/{n_sweeps} | "
                f"T={temp:.4f} | E={E_cur:.4f} | E_best={E_best:.4f} | "
                f"acc={acc_rate:.2f}"
            )

    return x_best, E_best, E_history


# ---------------------------------------------------------------------------
# Energy balance diagnostics
# ---------------------------------------------------------------------------

def energy_balance_per_window(
    i_seq: np.ndarray,
    k_seq: np.ndarray,
    E_mat: np.ndarray,
    K_levels: np.ndarray = K_LEVELS,
    W_size: int = 4,
) -> np.ndarray:
    """
    Compute ΔE_dyn = E_dyn(t_b) - E_dyn(t_a) for each window.

    Returns
    -------
    delta_E_windows : (n_windows,) array of energy differences per window
    """
    T = len(i_seq)
    n_windows = T // W_size
    delta_E = np.zeros(n_windows)

    for w in range(n_windows):
        t_a = w * W_size
        t_b = min(t_a + W_size - 1, T - 1)
        ki_a = int(np.argmin(np.abs(K_levels - k_seq[t_a])))
        ki_b = int(np.argmin(np.abs(K_levels - k_seq[t_b])))
        delta_E[w] = E_mat[i_seq[t_b], ki_b] - E_mat[i_seq[t_a], ki_a]

    return delta_E
