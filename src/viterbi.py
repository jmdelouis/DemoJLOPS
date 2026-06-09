"""
viterbi.py
----------
Viterbi algorithm on the augmented state space S = {(i, ki) : i in 0..M-1, ki in 0..K-1}.

For M=2 attractors and K=4 internal states: |S| = 8 states.
Complexity: O(T * |S|^2) = O(160 * 64) ~ 10^4 operations  (negligible).

Transition model:
  log p(s_t | s_{t-1}) = log P[i_{t-1}, i_t]  +  log(1/K)
  (k transitions are assumed uniform given the attractor transition)
"""

import numpy as np
from .model import K_LEVELS, log_emission, predict_all


def viterbi(
    y: np.ndarray,
    A_list: list,
    C_list: list,
    dT_list: list,
    sigma2: np.ndarray,
    P_trans: np.ndarray,
    t_array: np.ndarray,
    K_levels: np.ndarray = K_LEVELS,
) -> tuple:
    """
    Find the most probable state sequence via the Viterbi algorithm.

    Parameters
    ----------
    y        : (T,) observed series
    A_list   : list of M complex amplitudes
    C_list   : list of M real offsets
    dT_list  : list of M reduced frequencies
    sigma2   : (M,) per-attractor noise variances
    P_trans  : (M, M) attractor transition matrix
    t_array  : (T,) integer time indices
    K_levels : (K,) array of k values

    Returns
    -------
    i_seq    : (T,) int array of attractor indices
    k_seq    : (T,) float array of k values
    log_prob : float, log-probability of the optimal path
    """
    T = len(y)
    M = len(A_list)
    K = len(K_levels)
    S = M * K   # total number of states

    # ---- Pre-compute log-emission for all (t, state) pairs ----
    y_hat = predict_all(t_array, A_list, C_list, dT_list, K_levels)  # (T, M, K)
    log_em = log_emission(y, y_hat, sigma2)                           # (T, M, K)
    log_em_flat = log_em.reshape(T, S)                                # (T, S)

    # ---- Log-transition matrix on S x S states ----
    log_P_trans = np.log(P_trans + 1e-12)   # (M, M)
    log_k_unif = -np.log(K)                 # uniform k transition

    log_trans = np.full((S, S), -np.inf)
    for s in range(S):
        i_src = s // K
        for s2 in range(S):
            i_dst = s2 // K
            log_trans[s, s2] = log_P_trans[i_src, i_dst] + log_k_unif

    # ---- Viterbi recursion ----
    log_init = np.full(S, -np.log(S))   # uniform prior

    delta = np.full((T, S), -np.inf)
    psi = np.zeros((T, S), dtype=int)

    delta[0] = log_init + log_em_flat[0]

    for t in range(1, T):
        # scores[s_prev, s_next] = delta[t-1, s_prev] + log_trans[s_prev, s_next]
        scores = delta[t - 1, :, None] + log_trans   # (S, S)
        psi[t] = np.argmax(scores, axis=0)            # (S,)
        delta[t] = scores[psi[t], np.arange(S)] + log_em_flat[t]

    # ---- Back-tracking ----
    states = np.zeros(T, dtype=int)
    states[T - 1] = int(np.argmax(delta[T - 1]))
    for t in range(T - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    i_seq = states // K
    ki_seq = states % K
    k_seq = K_levels[ki_seq]
    log_prob = float(delta[T - 1, states[T - 1]])

    return i_seq, k_seq, log_prob
