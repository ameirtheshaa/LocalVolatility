r"""Independent ground truth for the known local-vol model, via Dupire's forward PDE.

This module is deliberately independent of dupire_pipeline.py and derivs.py: it exists to
give an outside check on the NN/MC pipeline, not to reuse its machinery. The only thing it
must agree with, by construction, is the FUNCTIONAL FORM of the local-vol model (eq. 4.1),
which is copied here as `sigma_eq41` and cross-checked numerically against
`DataGenerator.exact_sigma` (see tests/test_density_validation.py::test_sigma_eq41_matches_pipeline).

Dupire's forward PDE for the (discounted, forward) call price surface, in raw strike K:

    dC/dT = 1/2 sigma_loc(T,K)^2 K^2 d2C/dK2 - r K dC/dK,     C(0,K) = (S0 - K)^+

Boundary conditions on a finite grid [0, K_max_grid]:
    C(T, 0)        = S0            (deep ITM call is worth the full forward-discounted spot
                                     minus a K=0 strike, and r K dC/dK -> 0 there so a plain
                                     Dirichlet value is consistent with the PDE at K=0)
    C(T, K_max_grid) = 0           (deep OTM call is worthless)

sigma CONVENTION.  The MC model's sigma is a function of (t, x) with x = S/S0 (see
DataGenerator.exact_sigma). By Dupire's theorem the SAME function, evaluated at the STRIKE
in place of the spot, is the local-vol surface that reproduces the model's call prices:

    sigma_loc(T, K) = sigma(T, K/S0)

This is not an approximation -- it is Dupire's theorem applied to a model whose local vol is
already given as a function of (t, S_t/S0): the spot-indexed and strike-indexed local-vol
surfaces coincide because the model has no other source of randomness.

Numerics: Crank-Nicolson with a short Rannacher start (implicit-Euler half-steps) on a
uniform K grid, tridiagonal solves via scipy.linalg.solve_banded.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def sigma_eq41(t, x, sigma_base=0.3, t_shift=0.1, x_shift=0.1):
    r"""eq. 4.1: sigma(t,x) = sigma_base + y*exp(-y), y = (t+t_shift)*sqrt(x+x_shift).

    Matches DataGenerator.exact_sigma with model_type='dupire_exact' exactly (same formula,
    plain numpy instead of tf). x is normalised spot/strike S/S0 (dimensionless).
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = (t + t_shift) * np.sqrt(x + x_shift)
    return sigma_base + y * np.exp(-y)


def _tridiag_matvec(sub, diag, sup, x):
    """y = A x for a tridiagonal A given as (sub, diag, sup), each length n (sub[0], sup[-1] unused)."""
    n = len(diag)
    y = diag * x
    y[1:] += sub[1:] * x[:-1]
    y[:-1] += sup[:-1] * x[1:]
    return y


def dupire_pde_calls(sigma_fn, S0, r, T_out, K_max_grid, dK, n_T_steps,
                      T_start=0.0, rannacher_steps=2):
    r"""Solve Dupire's forward PDE for calls, returning C at each requested maturity.

    Parameters
    ----------
    sigma_fn : callable(T, K) -> local vol (arrays broadcastable), i.e. sigma_loc(T,K).
        Pass e.g. ``lambda T, K: sigma_eq41(T, K/S0)`` for the eq. 4.1 model, or
        ``lambda T, K: np.full_like(K, sigma_const)`` for the constant-sigma check.
    S0 : float -- spot (used only for the boundary condition C(T,0) = S0).
    r : float -- risk-free rate.
    T_out : sequence of float -- maturities at which to return C(T, K grid). Need not be
        sorted; internally we march to max(T_out) and record the grid whenever we cross one.
    K_max_grid : float -- right edge of the strike grid (should be well above any strike of
        interest, e.g. 6*S0, since C(T, K_max_grid)=0 is only asymptotically correct).
    dK : float -- uniform strike spacing.
    n_T_steps : int -- number of time steps to reach max(T_out) (Crank-Nicolson steps).
    T_start : float -- start time of the march (0.0 unless resuming; kept for completeness).
    rannacher_steps : int -- number of implicit-Euler half-steps at the start (damps the CN
        start-up oscillation from the non-smooth (S0-K)^+ initial condition).

    Returns
    -------
    K_grid : ndarray, shape (n_K,) -- the uniform strike grid, K_grid[0]=0, K_grid[-1]=K_max_grid.
    C_out : dict[float, ndarray] -- C_out[T] is the call-price array on K_grid at maturity T,
        for each T in T_out (keyed by the exact requested float).
    """
    T_out = sorted(set(float(t) for t in T_out))
    if not T_out:
        raise ValueError("T_out must be non-empty")
    T_final = T_out[-1]
    if T_final <= T_start:
        raise ValueError("max(T_out) must exceed T_start")

    n_K = int(round(K_max_grid / dK)) + 1
    K_grid = np.linspace(0.0, K_max_grid, n_K)

    dT = (T_final - T_start) / n_T_steps
    # Map each requested T to a time-step index (round to nearest step on the uniform grid).
    T_to_step = {T: int(round((T - T_start) / dT)) for T in T_out}
    # Make the mapping self-consistent: sort steps so we record outputs at the right point.
    step_to_T = {}
    for T, step in T_to_step.items():
        step_to_T.setdefault(step, []).append(T)

    C = np.maximum(S0 - K_grid, 0.0)  # initial condition at T_start
    C_out = {}
    if 0 in step_to_T:
        for T in step_to_T[0]:
            C_out[T] = C.copy()

    interior = slice(1, n_K - 1)
    Ki = K_grid[interior]

    for step in range(1, n_T_steps + 1):
        theta = 1.0 if step <= rannacher_steps else 0.5  # Rannacher: implicit Euler start
        # Crank-Nicolson is second order in time only if the (time-dependent) coefficients are
        # taken at the step midpoint; implicit-Euler start-up steps use the new time level.
        T_coef = T_start + (step - 0.5) * dT if theta == 0.5 else T_start + step * dT
        sigma = np.asarray(sigma_fn(T_coef, Ki), dtype=float)
        a = 0.5 * sigma**2 * Ki**2 / dK**2   # coefficient of (C_{i+1} - 2C_i + C_{i-1})
        b = r * Ki / (2.0 * dK)              # coefficient of (C_{i+1} - C_{i-1})  [drift term -rK dC/dK]

        # Spatial operator L (tridiagonal on interior points):
        #   dC/dT = a_i (C_{i+1}-2C_i+C_{i-1}) - r K_i (C_{i+1}-C_{i-1})/(2 dK)
        #         = (a_i - b_i) C_{i+1} - 2 a_i C_i + (a_i + b_i) C_{i-1}
        sub_L = a + b     # multiplies C_{i-1}
        diag_L = -2.0 * a
        sup_L = a - b     # multiplies C_{i+1}

        # (I - theta*dT*L) C^{new} = (I + (1-theta)*dT*L) C^{old}, restricted to interior;
        # boundary values are held fixed (Dirichlet).
        rhs = C[interior].copy()
        if theta < 1.0:
            LC_old = np.zeros(n_K - 2)
            LC_old += diag_L * C[interior]
            LC_old[1:] += sub_L[1:] * C[interior][:-1]
            LC_old[:-1] += sup_L[:-1] * C[interior][1:]
            # Dirichlet neighbours of the first/last interior node enter the explicit half too
            # (omitting C[0]=S0 here left an O(S0*T) price deficit at the first node that did
            # not shrink with dK).
            LC_old[0] += sub_L[0] * C[0]
            LC_old[-1] += sup_L[-1] * C[-1]
            rhs = rhs + (1.0 - theta) * dT * LC_old

        # Boundary contributions to the RHS from the implicit side at the new time (Dirichlet
        # C(T,0)=S0, C(T,K_max)=0 held constant across the step -> only the old value used
        # already above for explicit part; for the implicit part boundary terms enter via
        # the off-diagonal at i=1 and i=n_K-2).
        C_new = np.empty(n_K)
        C_new[0] = S0
        C_new[-1] = 0.0

        # Banded matrix (I - theta*dT*L) in ab-format for solve_banded (1 sub, 1 sup).
        n_i = n_K - 2
        ab = np.zeros((3, n_i))
        ab[0, 1:] = -theta * dT * sup_L[:-1]     # superdiag
        ab[1, :] = 1.0 - theta * dT * diag_L     # diag
        ab[2, :-1] = -theta * dT * sub_L[1:]     # subdiag

        rhs_bc = rhs.copy()
        rhs_bc[0] += theta * dT * sub_L[0] * C_new[0]
        rhs_bc[-1] += theta * dT * sup_L[-1] * C_new[-1]

        C_interior_new = solve_banded((1, 1), ab, rhs_bc)
        C_new[interior] = C_interior_new
        C = C_new

        if step in step_to_T:
            for T in step_to_T[step]:
                C_out[T] = C.copy()

    return K_grid, C_out


def density_truth(sigma_fn, S0, r, T_out, K_max_grid=None, dK=1.0, n_T_steps=None,
                   fine_dK=None):
    r"""f_true(K) = e^{rT} d2C/dK2 on a fine grid, from an independent Dupire-PDE solve.

    Uses a finer strike spacing (`fine_dK`, default dK/4) purely for the central second
    difference so that FD truncation error in the density read-off is negligible relative to
    the PDE's own discretisation error (tested in test_density_validation.py).

    Returns (K_fine_interior, f_true, K_grid, C_dict) where f_true[T] lives on
    K_fine_interior (the fine grid minus its two endpoints, per second_diff_nonuniform).
    """
    if K_max_grid is None:
        K_max_grid = 6.0 * S0
    if n_T_steps is None:
        n_T_steps = max(200, int(200 * max(T_out)))
    if fine_dK is None:
        fine_dK = dK / 4.0

    K_grid, C_dict = dupire_pde_calls(sigma_fn, S0, r, T_out, K_max_grid, fine_dK, n_T_steps)

    from derivs import second_diff_nonuniform, density_from_d2  # local import: keeps truth.py TF-free

    f_true = {}
    K_interior = None
    for T, C in C_dict.items():
        Ki, d2 = second_diff_nonuniform(K_grid, C)
        K_interior = Ki
        f_true[T] = density_from_d2(d2, r, T)

    return K_interior, f_true, K_grid, C_dict
