"""
regression.py
-------------
Parameter estimation for the complex latent attractor model.

Alternating (EM-type) strategy:
  1. Given (i_t, k_t): estimate A_i, C_i by ridge regression, dT_i by grid search.
  2. Given parameters: re-estimate (i_t, k_t) via Viterbi or QUBO.

All functions operate in-place on the relevant attractor index i.
"""

import numpy as np
from .model import K_LEVELS, predict_one


# ---------------------------------------------------------------------------
# Frequency grid
# ---------------------------------------------------------------------------

def make_freq_grid(T_min_yr: float = 2.0, T_max_yr: float = 7.0,
                   steps_per_year: float = 4.0,
                   n_grid: int = 40) -> np.ndarray:
    """
    Build a grid of reduced frequencies delta_T corresponding to pseudo-periods
    between T_min_yr and T_max_yr years.

    delta_T = 1 / (period_in_steps) = 1 / (T_yr * steps_per_year)
    """
    T_min_steps = T_min_yr * steps_per_year
    T_max_steps = T_max_yr * steps_per_year
    # Uniformly spaced in period, converted to frequency
    periods = np.linspace(T_min_steps, T_max_steps, n_grid)
    return 1.0 / periods   # increasing frequencies


# ---------------------------------------------------------------------------
# Ridge regression for A_i and C_i
# ---------------------------------------------------------------------------

def estimate_A_C(y: np.ndarray, t_idx: np.ndarray, k_vals: np.ndarray,
                 delta_T: float, lam: float = 1e-3) -> tuple:
    """
    Ridge regression for the complex amplitude A = a_R + j*a_I and
    the real offset C_R.

    Model:  y_t ≈ a_R * Re(u_t) - a_I * Im(u_t) + C_R
    where   u_t = k_t * exp(j * 2pi * delta_T * t)

    The imaginary part of C is not identifiable from real observations;
    it is set to zero.

    Parameters
    ----------
    y       : (n,) observed values at attractor-i times
    t_idx   : (n,) integer time indices
    k_vals  : (n,) k values at attractor-i times
    delta_T : float, reduced frequency
    lam     : float, L2 regularisation weight

    Returns
    -------
    A   : complex
    C_R : float
    """
    u = k_vals * np.exp(1j * 2.0 * np.pi * delta_T * t_idx)
    Re_u = np.real(u)
    Im_u = np.imag(u)

    # Design matrix: [Re(u), -Im(u), 1]
    X = np.column_stack([Re_u, -Im_u, np.ones(len(t_idx))])

    # Ridge normal equations
    XtX = X.T @ X + lam * np.eye(3)
    Xty = X.T @ y
    b = np.linalg.solve(XtX, Xty)

    a_R, a_I, C_R = b
    return complex(a_R, a_I), float(C_R)


# ---------------------------------------------------------------------------
# Frequency grid search
# ---------------------------------------------------------------------------

def grid_search_freq(y: np.ndarray, t_idx: np.ndarray, k_vals: np.ndarray,
                     freq_grid: np.ndarray,
                     lam: float = 1e-3) -> tuple:
    """
    Grid search for the reduced frequency delta_T_i minimising MSE.

    Returns
    -------
    best_dT : float
    best_A  : complex
    best_C  : float
    mse_grid: (n_grid,) MSE values for diagnostics
    """
    mse_grid = np.full(len(freq_grid), np.inf)

    for gi, dT in enumerate(freq_grid):
        A, C_R = estimate_A_C(y, t_idx, k_vals, dT, lam=lam)
        y_hat = predict_one(t_idx, A, C_R, dT, 1.0)   # k absorbed in A/u
        # Recompute properly
        u = k_vals * np.exp(1j * 2.0 * np.pi * dT * t_idx)
        y_hat2 = np.real(A * u) + C_R
        mse_grid[gi] = float(np.mean((y - y_hat2) ** 2))

    best_gi = int(np.argmin(mse_grid))
    best_dT = freq_grid[best_gi]
    best_A, best_C = estimate_A_C(y, t_idx, k_vals, best_dT, lam=lam)
    return best_dT, best_A, best_C, mse_grid


# ---------------------------------------------------------------------------
# Regression loop over all attractors
# ---------------------------------------------------------------------------

def fit_attractors(y: np.ndarray, t_array: np.ndarray,
                   i_seq: np.ndarray, k_seq: np.ndarray,
                   freq_grid: np.ndarray, M: int = 2,
                   lam: float = 1e-3) -> tuple:
    """
    For each attractor i, estimate (A_i, C_i, dT_i, sigma2_i) given
    the current discrete state sequence (i_seq, k_seq).

    Returns
    -------
    A_list, C_list, dT_list : lists of length M
    sigma2_list             : (M,) noise variances
    mse_grids               : list of mse_grid arrays (one per attractor)
    """
    A_list, C_list, dT_list = [], [], []
    sigma2_list = np.ones(M)
    mse_grids = []

    for i in range(M):
        mask = (i_seq == i)
        n_i = mask.sum()

        if n_i < 4:
            # Insufficient data: use defaults
            print(f"[regression] Attractor {i}: only {n_i} points; using defaults.")
            A_list.append(complex(0.5, 0.0))
            C_list.append(0.0)
            dT_list.append(freq_grid[len(freq_grid) // 2])
            mse_grids.append(np.ones(len(freq_grid)))
            continue

        t_i = t_array[mask]
        k_i = k_seq[mask]
        y_i = y[mask]

        best_dT, best_A, best_C, mse_g = grid_search_freq(
            y_i, t_i, k_i, freq_grid, lam=lam
        )
        A_list.append(best_A)
        C_list.append(best_C)
        dT_list.append(best_dT)
        mse_grids.append(mse_g)

        # Noise variance from residuals
        u_i = k_i * np.exp(1j * 2.0 * np.pi * best_dT * t_i)
        y_hat_i = np.real(best_A * u_i) + best_C
        resid = y_i - y_hat_i
        sigma2_list[i] = max(float(np.var(resid, ddof=1)), 1e-6)

        period_yr = 1.0 / (best_dT * 4.0)   # steps -> years
        print(
            f"[regression] Attractor {i}: n={n_i:3d} | "
            f"period={period_yr:.1f} yr | |A|={abs(best_A):.3f} | "
            f"sigma2={sigma2_list[i]:.4f}"
        )

    return A_list, C_list, dT_list, sigma2_list, mse_grids


# ---------------------------------------------------------------------------
# Transition matrix
# ---------------------------------------------------------------------------

def estimate_transition(i_seq: np.ndarray, M: int = 2,
                        pseudo: float = 0.5) -> np.ndarray:
    """
    Count-based transition matrix with Laplace smoothing.

    Returns
    -------
    P : (M, M) row-stochastic matrix
    """
    P = np.full((M, M), pseudo)
    for t in range(1, len(i_seq)):
        P[i_seq[t - 1], i_seq[t]] += 1.0
    P /= P.sum(axis=1, keepdims=True)
    return P


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def init_from_amplitude(y: np.ndarray, M: int = 2,
                        K_levels: np.ndarray = K_LEVELS) -> tuple:
    """
    Simple initialisation:
    - Assign attractors by sign of a slow trend (half-series split).
    - Assign k levels by local amplitude quantisation.

    Returns
    -------
    i_seq : (T,) int array in {0, ..., M-1}
    k_seq : (T,) float array with values in K_levels
    """
    T = len(y)
    i_seq = np.zeros(T, dtype=int)

    # Attractor 0 = first half, attractor 1 = second half (very rough init)
    # Better: use sign of y to split positive/negative anomalies
    # i=0 for La Nina (y < 0), i=1 for El Nino (y > 0)
    i_seq[y >= 0.0] = 1

    # k level: map y quantile to K_levels
    k_seq = np.zeros(T)
    quantiles = np.percentile(y, [25, 50, 75])
    k_seq[y <= quantiles[0]] = K_levels[0]     # -1.0
    k_seq[(y > quantiles[0]) & (y <= quantiles[1])] = K_levels[1]  # -0.5
    k_seq[(y > quantiles[1]) & (y <= quantiles[2])] = K_levels[2]  # +0.5
    k_seq[y > quantiles[2]] = K_levels[3]      # +1.0

    return i_seq, k_seq
