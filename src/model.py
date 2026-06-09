"""
model.py
--------
Core model definitions for the complex latent attractor framework.

Model:  y_t = Re[ A_{i_t} * k_t * exp(j*2pi*dT_{i_t}*t) + C_{i_t} ] + eps_t

Configuration: M=2 attractors, K=4 internal states, T=160 quarterly steps.

Hyperparameters (fixed in first version)
  alpha : energy coefficient on amplitude  (default 1.0)
  beta  : energy coefficient on frequency  (default 0.0)
  k alphabet: {-1, -0.5, +0.5, +1}
"""

import numpy as np

# Fixed alphabet for internal states k
K_LEVELS = np.array([-1.0, -0.5, 0.5, 1.0])


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_one(t_array: np.ndarray, A: complex, C_R: float,
                delta_T: float, k: float) -> np.ndarray:
    """
    Predicted observation for a single (attractor, k) pair.

    y_hat_t = Re[ A * k * exp(j*2pi*dT*t) ] + C_R

    Parameters
    ----------
    t_array : (T,) integer time indices
    A       : complex amplitude of the attractor
    C_R     : real part of the complex offset C
    delta_T : reduced frequency (1/pseudo-period in time-step units)
    k       : internal state scalar

    Returns
    -------
    y_hat : (T,) real array
    """
    z = A * k * np.exp(1j * 2.0 * np.pi * delta_T * t_array)
    return np.real(z) + C_R


def predict_all(t_array: np.ndarray,
                A_list: list, C_list: list, dT_list: list,
                K_levels: np.ndarray = K_LEVELS) -> np.ndarray:
    """
    Predicted observations for every (attractor i, level ki) pair.

    Returns
    -------
    y_hat : (T, M, K) array
    """
    T = len(t_array)
    M = len(A_list)
    K = len(K_levels)
    y_hat = np.zeros((T, M, K))
    for i in range(M):
        for ki, k in enumerate(K_levels):
            y_hat[:, i, ki] = predict_one(t_array, A_list[i], C_list[i],
                                          dT_list[i], k)
    return y_hat


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

def dynamic_energy(A_list: list, dT_list: list,
                   K_levels: np.ndarray = K_LEVELS,
                   alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """
    E_dyn(i, k) = alpha * |A_i * k|^2 + beta * |dT_i|^2

    With defaults (alpha=1, beta=0):
        E_dyn(i, k) = |A_i|^2 * k^2

    Returns
    -------
    E : (M, K) array of non-negative energy values
    """
    M = len(A_list)
    K = len(K_levels)
    E = np.zeros((M, K))
    for i in range(M):
        amp2 = np.abs(A_list[i]) ** 2
        freq2 = dT_list[i] ** 2
        for ki, k in enumerate(K_levels):
            E[i, ki] = alpha * amp2 * (k ** 2) + beta * freq2
    return E


def delta_E_seq(i_seq: np.ndarray, k_seq: np.ndarray,
                A_list: list, dT_list: list,
                K_levels: np.ndarray = K_LEVELS,
                alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """
    Compute ΔE_dyn(t) = E_dyn(i_t, k_t) - E_dyn(i_{t-1}, k_{t-1})
    for t = 1, ..., T-1.

    Returns
    -------
    dE : (T-1,) array
    """
    E_mat = dynamic_energy(A_list, dT_list, K_levels, alpha, beta)
    ki_seq = np.array([np.argmin(np.abs(K_levels - k)) for k in k_seq])
    E_seq = E_mat[i_seq, ki_seq]
    return np.diff(E_seq)


# ---------------------------------------------------------------------------
# Emission log-likelihood
# ---------------------------------------------------------------------------

def log_emission(y: np.ndarray, y_hat: np.ndarray,
                 sigma2: np.ndarray) -> np.ndarray:
    """
    Gaussian emission log-likelihood for all (t, i, ki) pairs.

    Parameters
    ----------
    y     : (T,) observed series
    y_hat : (T, M, K) predicted series
    sigma2: (M,) per-attractor noise variance

    Returns
    -------
    log_p : (T, M, K) array
    """
    T, M, K = y_hat.shape
    log_p = np.zeros((T, M, K))
    for i in range(M):
        log_p[:, i, :] = (
            -0.5 * (y[:, None] - y_hat[:, i, :]) ** 2 / sigma2[i]
            - 0.5 * np.log(2.0 * np.pi * sigma2[i])
        )
    return log_p


# ---------------------------------------------------------------------------
# Reconstruction quality
# ---------------------------------------------------------------------------

def reconstruction_mse(y: np.ndarray,
                       i_seq: np.ndarray, k_seq: np.ndarray,
                       A_list: list, C_list: list, dT_list: list,
                       t_array: np.ndarray,
                       K_levels: np.ndarray = K_LEVELS) -> float:
    """Root-mean-square error of the fitted series."""
    T = len(y)
    y_hat = np.zeros(T)
    for t in range(T):
        i = i_seq[t]
        k = k_seq[t]
        y_hat[t] = predict_one(t_array[t:t+1], A_list[i], C_list[i],
                                dT_list[i], k)[0]
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))
