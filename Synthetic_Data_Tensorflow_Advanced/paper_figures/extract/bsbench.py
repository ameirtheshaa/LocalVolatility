"""Stage 1 for Main Figure 4 (bsbench): the recovered density against a constant-volatility
Black-Scholes lognormal at the matched ATM-forward implied vol, and the downside probability
Q(S_tau < 0.8 F_tau) across maturity.

This is an interpretation of the smile in probability terms, not a validation.

(a) tau = 0.373: g(x) = f(K) K (raw unclipped density) against the lognormal, x = log(K / F).
(b) Q(S_tau < 0.8 F_tau) for the recovered density and for Black-Scholes at all five maturities.

PRIMARY value of the recovered probability: the digital price read off the NN call surface,
    F_digital(K*) = 1 + e^{r tau} dC_NN/dK (K*),   K* = 0.8 F,
by a central difference on the cached C_nn grid -- no integration of f, no clipping and no
normalisation of any kind.  Cross-checks: F_raw (edge term + integral of the raw f) and F_norm
(W2's legacy value: integral of the raw f from K = 100, divided by the total raw mass; it omits
the mass below K = 100 and so sits about 4e-4 below the primary value).

A maturity enters the headline only if it passes two predefined acceptance tests (see
`acceptance` in the meta); tau = 0.123 is expected to fail the fit test and nothing else.

Writes data/bsbench.npz + data/bsbench.json (``python -m paper_figures.extract.bsbench``).
"""
import os
import re
import sys

import numpy as np
from scipy.stats import norm

if not __package__:                       # run as a script: make `paper_figures` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from paper_figures import data_io as D          # noqa: E402
from paper_figures import manifest as M         # noqa: E402
from paper_figures.extract import ivsmile as X   # noqa: E402  (shared W2-cache helpers)
from paper_figures.vendor import ivbs_core as C  # noqa: E402

KEY = "bsbench"
PANEL_A_TAU = 0.373
ALPHA = 0.8                              # downside threshold K* = ALPHA * F
FD_STEPS = (5.0, 10.0, 20.0)             # central-difference half-widths h (strike units)
FD_PRIMARY = 10.0                        # the headline value uses the middle step
FD_TOL_BRIEF = 5e-5                      # agreement asked for in the brief
FD_TOL_HARD = 1e-4                       # enforced: one unit of the 4th decimal (see FD notes below)
EDGE_STRIDE = 25.0                       # strike stride of the one-sided edge difference at K = 100
GAP_TOL = 6e-4                           # expected |F_digital - F_raw|, |F_digital - F_norm|
Q_BS_TOL = 1e-6                          # analytic Q_BS vs the W2 grid value
QSKEW_TOL = 1e-6                         # recomputed quantile skewness vs the W2 cache
EXPECTED_EXCLUDED = (0.123,)             # the only maturity expected to fail an acceptance test
N_CROSSINGS_MAX = 6
TAU_CHAR = chr(0x03C4)                      # Greek tau, kept out of the (ASCII) source text

FT = X.FT
FT_DATA = X.FT_DATA
MOMENTS_CSV = os.path.join(FT_DATA, "moments_quantiles_tails.csv")
BS_PARAMS_CSV = os.path.join(FT_DATA, "bs_benchmark_params.csv")
DENSITY_CSV = os.path.join(FT_DATA, "density_diagnostics.csv")
W2_ANALYSIS = X.W2_SCRIPTS["pub_ivbs_analysis"]
W2_BSBENCH = os.path.join(FT, "pub_bsbench.py")
_trapz = getattr(np, "trapezoid", None) or np.trapz


class AcceptanceStop(RuntimeError):
    """Raised when a maturity other than the expected one fails an acceptance test."""


# ----------------------------------------------------------------------- helpers ----
def w2_rule_refs():
    """Locate and verify the three W2 rules the acceptance tests mirror (file + line numbers)."""
    tol, tol_line = X.w2_constant("FIT_ERR_TOL_VOLPTS")
    margin, margin_line = X.w2_constant("SUPPORT_MARGIN")
    with open(W2_ANALYSIS) as fh:
        lines = fh.read().splitlines()

    def span(first_pat, last_pat, start=0):
        a = next(i for i in range(start, len(lines)) if re.search(first_pat, lines[i]))
        b = next(i for i in range(a, len(lines)) if re.search(last_pat, lines[i]))
        return a + 1, b + 1

    rel_a, rel_b = span(r"^def reliable_support", r"return lo, hi")
    res_a, res_b = span(r"for alpha in \(0\.8, 1\.2\):", r'\["resolved"\] = bool')
    if margin != M.SUPPORT_MARGIN:
        raise AssertionError("W2 SUPPORT_MARGIN differs from manifest.SUPPORT_MARGIN")
    return dict(
        file=X.rel(W2_ANALYSIS),
        fit_tolerance=dict(name="FIT_ERR_TOL_VOLPTS", value=tol, line=tol_line),
        support_margin=dict(name="SUPPORT_MARGIN", value=margin, line=margin_line),
        reliable_rule=dict(lines=[rel_a, rel_b],
                           rule="K* in [max(3600, Kmin - margin), min(10000, Kmax + margin)]"),
        resolved_rule=dict(lines=[res_a, res_b],
                           rule="reliable AND |IV error at the nearest quote to alpha*F| <= tolerance"))


def qskew_from_pdf(S, f):
    """5/50/95% quantile skewness (q95 + q05 - 2 q50) / (q95 - q05) of a density on the grid `S`.

    Independent of ivbs_core.moments: mass-normalised trapezoid CDF, linear inverse.
    """
    S = np.asarray(S, float)
    f = np.asarray(f, float)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(S))])
    cdf = cdf / cdf[-1]
    q05, q50, q95 = (float(np.interp(p, cdf, S)) for p in (0.05, 0.50, 0.95))
    return (q95 + q05 - 2.0 * q50) / (q95 - q05), (q05, q50, q95)


def lognormal_qskew(F, sigma, T):
    """Quantile skewness of the lognormal, from its analytic quantiles."""
    q05, q50, q95 = (float(C.lognormal_quantile(p, F, sigma, T)) for p in (0.05, 0.50, 0.95))
    return (q95 + q05 - 2.0 * q50) / (q95 - q05)


def digital(K, Ccall, r, T, k, h):
    """1 + e^{rT} dC/dK at `k` by a central difference, linear interpolation at k +- h."""
    return 1.0 + np.exp(r * T) * (np.interp(k + h, K, Ccall) - np.interp(k - h, K, Ccall)) / (2.0 * h)


def digital_edge(Ccall, dK, r, T, stride):
    """1 + e^{rT} dC/dK at the first grid node K = 100: one-sided second-order difference over
    the nodes 0, n, 2n with n = stride / dK (K = 100, 100 + stride, 100 + 2 stride)."""
    n = int(round(stride / dK))
    slope = (-3.0 * Ccall[0] + 4.0 * Ccall[n] - Ccall[2 * n]) / (2.0 * n * dK)
    return 1.0 + np.exp(r * T) * slope


def cnn_noise_sigma(K, Ccall, k, half_cells=200):
    """Evaluation noise of the cached C_nn near `k`: the std of its second differences over
    +-half_cells cells divided by sqrt(6).  The smooth part (f dK^2 e^{-rT}) is 3-10 times smaller."""
    j = int(np.searchsorted(K, k))
    return float(np.std(np.diff(Ccall[max(j - half_cells, 0): j + half_cells], 2)) / np.sqrt(6.0))


def integral_to(K, f, k):
    """Trapezoid integral of the raw f from K[0] to `k`, with f linearly interpolated at `k`."""
    j = int(np.searchsorted(K, k))                         # K[j-1] < k <= K[j]
    return float(_trapz(np.append(f[:j], np.interp(k, K, f)), np.append(K[:j], k)))


# ----------------------------------------------------------------------- compute ----
def compute():
    """(arrays, meta) for figure 4.  Pure function of the snapshot; writes nothing."""
    arr = X.load_cache()
    taus, S0, r = M.TAUS, M.S0, M.R
    K, f_all, Cnn_all = arr["K"], arr["f"], arr["C_nn"]
    dK = float(arr["dK_primary"])
    mq = {(round(X.fnum(row["tau"]), 3), row["side"]): row for row in X.read_csv(MOMENTS_CSV)}
    bsp = {round(X.fnum(row["tau"]), 3): row for row in X.read_csv(BS_PARAMS_CSV)}
    dens_cached = {round(X.fnum(rw["tau"]), 3): rw for rw in X.read_csv(DENSITY_CSV)}
    refs = w2_rule_refs()
    tol_fit = refs["fit_tolerance"]["value"]
    diff_atm = diff_legacy = diff_mass = 0.0                    # recomputation vs the W2 caches

    rows, b_arrays = [], {k: [] for k in ("tau", "K_star", "Q_rec", "Q_bs", "accepted", "ratio")}
    for i, T in enumerate(taus):
        F = float(S0 * np.exp(r * T))
        Ks = ALPHA * F
        f, Cn = f_all[i], Cnn_all[i]
        Kq, Pq, Cq = X.quotes_of(arr, i)

        # ---- market / NN / density implied vols at the quotes, ATM-forward vol ----
        iv_mkt = X.implied_vols(Pq, Kq, T, S0, r)
        iv_nn = X.implied_vols(Cq, Kq, T, S0, r)
        C_f = C.reconstruct_calls(K, f, T, r, Kq)
        iv_dens = X.implied_vols(C_f, Kq, T, S0, r)
        ok = np.isfinite(iv_mkt)
        sigma_atm, atm_info = C.atm_forward_vol(Kq[ok], iv_mkt[ok], F)
        sigma_cached = X.fnum(bsp[round(T, 3)]["sigma_atm"])
        if abs(sigma_atm - sigma_cached) > 1e-12 or atm_info["extrapolated"]:
            raise AssertionError(f"tau={T}: recomputed ATM-forward vol {sigma_atm!r} != cache "
                                 f"{sigma_cached!r}")
        diff_atm = max(diff_atm, abs(sigma_atm - sigma_cached))

        # ---- PRIMARY: digital price from the NN call surface ----
        dig = {h: float(digital(K, Cn, r, T, Ks, h)) for h in FD_STEPS}
        F_dig = dig[FD_PRIMARY]
        fd_spread = max(dig.values()) - min(dig.values())
        if fd_spread >= FD_TOL_HARD:
            raise AssertionError(f"tau={T}: central differences h={FD_STEPS} disagree by "
                                 f"{fd_spread:.2e} (>= {FD_TOL_HARD:g})")

        # ---- cross-checks: edge term + integral of raw f; the W2 legacy normalised value ----
        sigma_c = cnn_noise_sigma(K, Cn, Ks)
        edge = float(digital_edge(Cn, dK, r, T, EDGE_STRIDE))
        edge_cell = float(digital_edge(Cn, dK, r, T, dK))        # one-cell stride: noise-dominated
        I_f = integral_to(K, f, Ks)
        mass = C.mass_diagnostics(K, f)["mass"]
        F_raw, F_raw_cell = edge + I_f, edge_cell + I_f
        F_norm = float(C.tail_probs(K, f, F, alphas=(ALPHA,))[ALPHA]["Q_below"])
        F_norm_cached = X.fnum(mq[(round(T, 3), "market")]["Q_below_0p8F"])
        if abs(F_norm - F_norm_cached) > 1e-12:
            raise AssertionError(f"tau={T}: W2 legacy Q recomputed {F_norm!r} != cache {F_norm_cached!r}")
        diff_legacy = max(diff_legacy, abs(F_norm - F_norm_cached))
        gap_raw, gap_norm = abs(F_dig - F_raw), abs(F_dig - F_norm)
        if gap_raw > GAP_TOL or gap_norm > GAP_TOL:
            raise AssertionError(f"tau={T}: |F_digital - F_raw|={gap_raw:.2e} or "
                                 f"|F_digital - F_norm|={gap_norm:.2e} exceeds {GAP_TOL:g}")
        if not 0.9995 <= round(mass, 4) <= 0.9996:                  # the brief: 0.9995-0.9996
            raise AssertionError(f"tau={T}: total raw mass {mass!r} does not round to 0.9995..0.9996")
        diff_mass = max(diff_mass, abs(mass - X.fnum(dens_cached[round(T, 3)]["mass"])))
        if diff_mass > 1e-12:
            raise AssertionError(f"tau={T}: total mass differs from density_diagnostics.csv")

        # ---- Black-Scholes: N(-d2) analytic, against the W2 grid value ----
        d2 = (np.log(F / Ks) - 0.5 * sigma_atm ** 2 * T) / (sigma_atm * np.sqrt(T))
        Q_bs = float(norm.cdf(-d2))
        Q_bs_cached = X.fnum(mq[(round(T, 3), "bs")]["Q_below_0p8F"])
        if abs(Q_bs - Q_bs_cached) > Q_BS_TOL:
            raise AssertionError(f"tau={T}: analytic Q_BS {Q_bs!r} != cache {Q_bs_cached!r}")

        # ---- quantile skewness of S_T (price level): recomputed vs the W2 cache ----
        f_bs = C.lognormal_pdf(K, F, sigma_atm, T)
        qs_rec_re, q_rec = qskew_from_pdf(K, f)
        qs_bs_re, q_bs = qskew_from_pdf(K, f_bs)
        qs_rec_c = X.fnum(mq[(round(T, 3), "market")]["bowley_skew"])   # W2's column name
        qs_bs_c = X.fnum(mq[(round(T, 3), "bs")]["bowley_skew"])
        for name, a, b in (("recovered", qs_rec_re, qs_rec_c), ("Black-Scholes", qs_bs_re, qs_bs_c)):
            if abs(a - b) > QSKEW_TOL:
                raise AssertionError(f"tau={T}: {name} quantile skewness {a!r} != cache {b!r}")
        qs_bs_analytic = float(lognormal_qskew(F, sigma_atm, T))
        if not (qs_rec_c < 0.0 < qs_bs_c):
            raise AssertionError(f"tau={T}: expected negative recovered and positive BS skewness")

        # ---- acceptance: (i) support margin, (ii) fit at the nearest quote ----
        lo = max(M.TRAINED_RANGE[0], float(Kq.min()) - M.SUPPORT_MARGIN)
        hi = min(M.TRAINED_RANGE[1], float(Kq.max()) + M.SUPPORT_MARGIN)
        pass_support = bool(lo <= Ks <= hi)
        j = int(np.argmin(np.abs(Kq - Ks)))
        err_dens = 100.0 * (iv_dens[j] - iv_mkt[j])                 # W2's definition of the IV error
        err_nn = 100.0 * (iv_nn[j] - iv_mkt[j])
        pass_fit = bool(np.isfinite(err_dens) and abs(err_dens) <= tol_fit)
        pass_fit_nn = bool(np.isfinite(err_nn) and abs(err_nn) <= tol_fit)
        if pass_fit != pass_fit_nn:
            raise AssertionError(f"tau={T}: density and NN IV errors give different fit verdicts")
        acc = dict(
            support_lo=lo, support_hi=hi, pass_support=pass_support,
            lowest_quote=float(Kq.min()), highest_quote=float(Kq.max()),
            dist_to_lowest_quote=float(Ks - Kq.min()),          # negative: K* is below every quote
            below_lowest_by=float(max(Kq.min() - Ks, 0.0)),
            nearest_K=float(Kq[j]), dist_to_nearest=float(abs(Kq[j] - Ks)),
            iv_err_vp=float(err_dens), iv_err_nn_vp=float(err_nn), abs_iv_err_vp=float(abs(err_dens)),
            price_err_nn=float(Cq[j] - Pq[j]), price_err_dens=float(C_f[j] - Pq[j]),
            price_err_rel_pct=float(100.0 * (Cq[j] - Pq[j]) / Pq[j]),
            vega=float(C.bs_vega(S0, Kq[j], T, iv_mkt[j], r)),
            iv_mkt_pct=float(100.0 * iv_mkt[j]), pass_fit=pass_fit, accepted=bool(pass_support and pass_fit))
        acc["vega_per_volpt"] = acc["vega"] / 100.0
        w2m = mq[(round(T, 3), "market")]                          # W2's own verdict at 0.8 F
        acc["w2_resolved"] = w2m["resolved_0p8"] == "True"
        acc["w2_nearest_iv_err_vp"] = X.fnum(w2m["nearest_quote_iv_err_0p8"])
        if (acc["w2_resolved"] != acc["accepted"] or X.fnum(w2m["nearest_quote_K_0p8"]) != acc["nearest_K"]
                or abs(acc["w2_nearest_iv_err_vp"] - acc["iv_err_vp"]) > 1e-8):
            raise AssertionError(f"tau={T}: acceptance verdict / nearest-quote error differ from W2's "
                                 f"resolved_0p8 / nearest_quote_iv_err_0p8")

        rows.append(dict(
            tau=T, F=F, K_star=Ks, sigma_atm=float(sigma_atm), sigma_atm_pct=100.0 * float(sigma_atm),
            F_digital_h5=dig[5.0], F_digital_h10=dig[10.0], F_digital_h20=dig[20.0],
            F_digital=F_dig, fd_spread=float(fd_spread), fd_within_brief_tol=bool(fd_spread < FD_TOL_BRIEF),
            fd_same_4dp=bool(len({round(v, 4) for v in dig.values()}) == 1), cnn_noise_sigma=sigma_c,
            fd_noise_h5=float(np.exp(r * T) * sigma_c * np.sqrt(2.0) / (2.0 * min(FD_STEPS))),
            F_edge=edge, F_edge_cell=edge_cell, I_f=I_f, mass=float(mass), F_raw=float(F_raw),
            F_raw_cell=float(F_raw_cell), F_norm=F_norm, F_norm_cached=F_norm_cached,
            gap_digital_raw=float(gap_raw), gap_digital_raw_cell=float(abs(F_dig - F_raw_cell)),
            gap_digital_norm=float(gap_norm),
            Q_bs=Q_bs, Q_bs_cached=Q_bs_cached, Q_bs_gap=float(abs(Q_bs - Q_bs_cached)),
            Q_rec_pct=100.0 * F_dig, Q_bs_pct=100.0 * Q_bs, diff_pp=100.0 * (F_dig - Q_bs),
            ratio=float(F_dig / Q_bs), ratio_norm_w2=float(F_norm_cached / Q_bs_cached),
            qskew_rec=float(qs_rec_c), qskew_rec_recomputed=float(qs_rec_re),
            qskew_bs=float(qs_bs_c), qskew_bs_recomputed=float(qs_bs_re),
            qskew_bs_analytic=qs_bs_analytic,
            qskew_quantiles_rec=[float(v) for v in q_rec], qskew_quantiles_bs=[float(v) for v in q_bs],
            skew_full_rec=X.fnum(mq[(round(T, 3), "market")]["skew"]),
            skew_band_rec=X.fnum(mq[(round(T, 3), "market_cond")]["skew"]),
            skew_full_bs=X.fnum(mq[(round(T, 3), "bs")]["skew"]),
            skew_band_bs=X.fnum(mq[(round(T, 3), "bs_cond")]["skew"]),
            acc=acc))
        for k_, v in (("tau", T), ("K_star", Ks), ("Q_rec", F_dig), ("Q_bs", Q_bs),
                      ("accepted", acc["accepted"]), ("ratio", F_dig / Q_bs)):
            b_arrays[k_].append(v)

    # ---- acceptance summary and the STOP rule ----
    failed = [row["tau"] for row in rows if not row["acc"]["accepted"]]
    fail_tests = [[n for n, ok in (("support", row["acc"]["pass_support"]),
                                   ("fit", row["acc"]["pass_fit"])) if not ok] for row in rows]
    deviations = [f"tau = {t:g} fails {fail_tests[taus.index(t)]}" for t in failed
                  if t not in EXPECTED_EXCLUDED]
    for t in EXPECTED_EXCLUDED:                                   # the expected maturity must fail
        if fail_tests[taus.index(t)] != ["fit"]:                  # exactly the fit test, nothing else
            deviations.append(f"tau = {t:g} fails {fail_tests[taus.index(t)]} instead of ['fit']")
    i02 = taus.index(0.200)
    a02 = rows[i02]["acc"]
    footnote = (f"At {TAU_CHAR} = 0.2, 0.8F_T = {rows[i02]['K_star']:.0f}, which is "
                f"{a02['lowest_quote'] - rows[i02]['K_star']:.0f} points below the lowest quoted strike "
                f"K = {a02['lowest_quote']:.0f}, within the predefined {M.SUPPORT_MARGIN:.0f}-point "
                f"support margin.")

    # ---- panel (a): densities of x = log(S_T / F_T) over the quoted range of tau = 0.373 ----
    ia = taus.index(PANEL_A_TAU)
    Ta, Fa = PANEL_A_TAU, rows[ia]["F"]
    klo, khi = M.QUOTED_RANGE[PANEL_A_TAU]
    win = (K >= klo - 1e-9) & (K <= khi + 1e-9)
    Kw = K[win]
    xw = np.log(Kw / Fa)
    g_rec = f_all[ia][win] * Kw                      # density of x:  f(K) K  (raw, unclipped)
    g_bs = C.lognormal_pdf(Kw, Fa, rows[ia]["sigma_atm"], Ta) * Kw
    d = g_rec - g_bs
    cross = xw[:-1][np.sign(d[:-1]) * np.sign(d[1:]) < 0]
    panel_a = dict(
        tau=Ta, F=Fa, sigma_atm=rows[ia]["sigma_atm"], K_lo=klo, K_hi=khi, x_lo=float(xw[0]),
        x_hi=float(xw[-1]), n_points=int(Kw.size), x_alpha=float(np.log(ALPHA)),
        peak_rec=dict(x=float(xw[np.argmax(g_rec)]), g=float(g_rec.max())),
        peak_bs=dict(x=float(xw[np.argmax(g_bs)]), g=float(g_bs.max())),
        mass_rec_window=float(_trapz(g_rec, xw)), mass_bs_window=float(_trapz(g_bs, xw)),
        crossings_x=[float(v) for v in cross[:N_CROSSINGS_MAX]], n_crossings=int(cross.size),
        min_g_rec=float(g_rec.min()))
    if (klo, khi) != M.TRAINED_RANGE:
        raise AssertionError("panel (a) range is expected to equal the trained range at tau = 0.373")

    acc_rows = [rw for rw in rows if rw["acc"]["accepted"]]
    acc_ratio = [rw["ratio"] for rw in acc_rows]
    headline = dict(
        tau=PANEL_A_TAU, Q_rec_pct=rows[ia]["Q_rec_pct"], Q_bs_pct=rows[ia]["Q_bs_pct"],
        recovered_above_bs_at_every_accepted_tau=bool(all(rw["F_digital"] > rw["Q_bs"] for rw in acc_rows)),
        ratio_falls_with_maturity_over_accepted=bool(all(a > b for a, b in zip(acc_ratio, acc_ratio[1:]))),
        ratio_first_accepted=float(acc_ratio[0]), ratio_last_accepted=float(acc_ratio[-1]),
        excluded_tau_ratio=float(rows[taus.index(0.123)]["ratio"]),
        excluded_reason=(f"nearest-quote |IV error| = {rows[taus.index(0.123)]['acc']['abs_iv_err_vp']:.2f} vol "
                         f"points exceeds the predefined {tol_fit:g}"),
        qskew_recovered_negative_bs_positive_at_every_tau=bool(
            all(rw["qskew_rec"] < 0.0 < rw["qskew_bs"] for rw in rows)))
    pooled = dict(
        qskew_rec_min=float(min(rw["qskew_rec"] for rw in rows)),
        qskew_rec_max=float(max(rw["qskew_rec"] for rw in rows)),
        qskew_bs_min=float(min(rw["qskew_bs"] for rw in rows)),
        qskew_bs_max=float(max(rw["qskew_bs"] for rw in rows)),
        mass_min=float(min(rw["mass"] for rw in rows)), mass_max=float(max(rw["mass"] for rw in rows)),
        gap_norm_max=float(max(rw["gap_digital_norm"] for rw in rows)),
        gap_raw_max=float(max(rw["gap_digital_raw"] for rw in rows)),
        gap_raw_cell_max=float(max(rw["gap_digital_raw_cell"] for rw in rows)),
        fd_spread_max=float(max(rw["fd_spread"] for rw in rows)),
        fd_spread_max_tau=float(taus[int(np.argmax([rw["fd_spread"] for rw in rows]))]),
        fd_failures_brief_tol=[rw["tau"] for rw in rows if not rw["fd_within_brief_tol"]],
        fd_same_4dp_all=bool(all(rw["fd_same_4dp"] for rw in rows)),
        q_bs_gap_max=float(max(rw["Q_bs_gap"] for rw in rows)),
        cnn_noise_sigma_min=float(min(rw["cnn_noise_sigma"] for rw in rows)),
        cnn_noise_sigma_max=float(max(rw["cnn_noise_sigma"] for rw in rows)),
        fd_noise_h5_max=float(max(rw["fd_noise_h5"] for rw in rows)),
        norm_below_digital_min=float(min(rw["F_digital"] - rw["F_norm"] for rw in rows)),
        norm_below_digital_max=float(max(rw["F_digital"] - rw["F_norm"] for rw in rows)))

    meta = dict(
        key=KEY, figure=M.figure(KEY), panel_a_tau=PANEL_A_TAU,
        sources={
            "ivbs_arrays": X.source_record(X.ARRAYS_NPZ, "data"),
            "moments_quantiles_tails": X.source_record(MOMENTS_CSV, "data"),
            "bs_benchmark_params": X.source_record(BS_PARAMS_CSV, "check"),
            "density_diagnostics": X.source_record(DENSITY_CSV, "check"),
            "ivbs_core_vendored": X.source_record(X.VENDOR_CORE, "vendored"),
            "pub_ivbs_analysis": X.source_record(W2_ANALYSIS, "definition"),
            "pub_bsbench": X.source_record(W2_BSBENCH, "reference"),
        },
        constants=dict(S0=S0, r=r, taus=list(taus), alpha=ALPHA, dK=dK, support_margin=M.SUPPORT_MARGIN,
                       trained_range=list(M.TRAINED_RANGE), fd_steps=list(FD_STEPS),
                       fd_primary=FD_PRIMARY, edge_stride=EDGE_STRIDE),
        panel_a=panel_a, per_tau=rows, pooled=pooled, headline=headline,
        acceptance=dict(
            rule=dict(
                support=(f"K* in [max({M.TRAINED_RANGE[0]:g}, lowest quote - {M.SUPPORT_MARGIN:g}), "
                         f"min({M.TRAINED_RANGE[1]:g}, highest quote + {M.SUPPORT_MARGIN:g})]"),
                fit=f"|IV error (density - market) at the quote nearest K*| <= {tol_fit:g} vol points",
                w2=refs),
            failed_taus=failed, failed_tests=fail_tests,
            expected_failed_taus=list(EXPECTED_EXCLUDED), deviations=deviations,
            stop=bool(deviations),
            accepted_taus=[rw["tau"] for rw in rows if rw["acc"]["accepted"]]),
        footnote=dict(text=footnote, tau=0.2, K_star=rows[i02]["K_star"],
                      gap_below_lowest=a02["lowest_quote"] - rows[i02]["K_star"],
                      lowest_quote=a02["lowest_quote"], margin=M.SUPPORT_MARGIN),
        normalisation=dict(
            primary="none: F_digital is the first strike derivative of the NN call surface, "
                    "1 + e^{r tau} dC_NN/dK; the density f is not integrated, clipped or renormalised",
            F_raw="none: edge term plus trapezoid integral of the raw f",
            F_norm=(f"W2 legacy value: integral of the raw f from K = 100 divided by the total raw "
                    f"mass; it omits the mass below K = 100, so it sits "
                    f"{pooled['norm_below_digital_min']:.1e} to {pooled['norm_below_digital_max']:.1e} "
                    f"below the primary value"),
            quantile_skewness="mass-normalised CDF of the raw f, as in W2 (a statistic, not a "
                              "renormalisation of f)"),
        derived=dict(
            definitions=dict(
                F="S0 * exp(r * tau)", K_star="0.8 * F",
                g_rec="f(K) * K, raw unclipped density of x = log(S_T / F)",
                g_bs="lognormal_pdf(K; F, sigma_atm, tau) * K, sigma_atm = W2 ATM-forward vol "
                     "(two-point linear interpolation of the market IV in log-moneyness)",
                F_digital="1 + e^{r tau} * (C_nn(K* + h) - C_nn(K* - h)) / (2 h), C_nn linearly "
                          "interpolated on the cached 0.625-spaced grid; headline = h = 10",
                F_raw="F_digital(100) + trapezoid integral of f from 100 to K*; F_digital(100) is a "
                      "one-sided second-order difference of C_nn with stride 25",
                Q_bs="N(-d2), d2 = (log(F / K*) - sigma^2 tau / 2) / (sigma sqrt(tau))",
                diff_pp="100 * (F_digital - Q_bs), percentage points", ratio="F_digital / Q_bs",
                qskew="(q95 + q05 - 2 q50) / (q95 - q05) of S_T, mass-normalised CDF of the raw f"),
            read_from_cache=[
                "arrays K, f (raw unclipped density), C_nn, quotes of ivbs_arrays.npz",
                "moments_quantiles_tails.csv: moment skewness (table only), and the cached Q / quantile "
                "skewness / resolved flags, which are re-derived and compared, not used"],
            computed_here=[
                "F_digital (h = 5, 10, 20), edge term, F_raw, F_norm, total mass, Q_bs, ratio, diff_pp",
                "quantile skewness of S_T for the recovered and the lognormal density",
                "acceptance tests (support margin, fit at the nearest quote) and the verdict",
                "panel (a) curves g_rec, g_bs, panel (b) arrays"],
            checks=dict(
                fd_tol_brief=FD_TOL_BRIEF, fd_tol_enforced=FD_TOL_HARD,
                acceptance_vs_w2_resolved_flag="verdicts and nearest-quote IV errors equal W2's "
                                               "resolved_0p8 / nearest_quote_iv_err_0p8 at all maturities",
                fd_note=(f"the cached C_nn is a float32 network output with evaluation noise of sigma = "
                         f"{pooled['cnn_noise_sigma_min']:.1e} to {pooled['cnn_noise_sigma_max']:.1e} "
                         f"index points, so the h = 5 difference alone has noise up to "
                         f"{pooled['fd_noise_h5_max']:.1e}; the three steps differ by at most "
                         f"{pooled['fd_spread_max']:.1e} (maturity {pooled['fd_spread_max_tau']:g}), "
                         f"slightly more than the {FD_TOL_BRIEF:g} asked for at "
                         f"{pooled['fd_failures_brief_tol']}; "
                         + ("all steps round to the same four-decimal value" if pooled["fd_same_4dp_all"]
                            else "the steps do NOT all round to the same four-decimal value")),
                edge_note=(f"a one-cell edge stride ({dK:g}) puts the same noise into F_raw "
                           f"(|F_digital - F_raw| up to {pooled['gap_raw_cell_max']:.1e}); the "
                           f"{EDGE_STRIDE:g}-unit stride gives {pooled['gap_raw_max']:.1e}"),
                gap_tol=GAP_TOL, q_bs_tol=Q_BS_TOL, qskew_tol=QSKEW_TOL,
                atm_vol_vs_cache_max_abs=float(diff_atm), legacy_Q_vs_cache_max_abs=float(diff_legacy),
                mass_vs_cache_max_abs=float(diff_mass)),
            notes=dict(
                interpretation="an interpretation of the smile in probability terms, not a validation",
                right_tail="no claim about a thinner right tail: the upside is affected by the "
                           "upside-wing market misfit of figure 3",
                qskew_scope="quantile skewness of S_T (price level), not of log-returns",
                moment_skew="full-support moment skewness is extrapolation-sensitive (table only)")))

    arrays = dict(
        a_x=xw, a_K=Kw, a_g_rec=g_rec, a_g_bs=g_bs,
        b_tau=np.array(b_arrays["tau"]), b_K_star=np.array(b_arrays["K_star"]),
        b_Q_rec=np.array(b_arrays["Q_rec"]), b_Q_bs=np.array(b_arrays["Q_bs"]),
        b_accepted=np.array(b_arrays["accepted"], dtype=bool), b_ratio=np.array(b_arrays["ratio"]))
    return arrays, meta


def extract(data_dir=None):
    """compute() and write data/bsbench.{npz,json}; STOP (no files) if the acceptance pattern broke."""
    arrays, meta = compute()
    if meta["acceptance"]["stop"]:
        raise AcceptanceStop(f"acceptance pattern differs from the expected one "
                             f"({meta['acceptance']['deviations']}); nothing written, nothing may "
                             f"be rendered")
    paths = D.save_data(KEY, arrays, meta, data_dir=data_dir)
    return arrays, meta, paths


def main():
    arrays, meta, paths = extract()
    print(f"{KEY}: accepted taus {meta['acceptance']['accepted_taus']}, excluded "
          f"{meta['acceptance']['failed_taus']}")
    for rw in meta["per_tau"]:
        print(f"  tau={rw['tau']:.3f}  Q_rec={rw['Q_rec_pct']:.2f}%  Q_bs={rw['Q_bs_pct']:.2f}%  "
              f"ratio={rw['ratio']:.2f}  accepted={rw['acc']['accepted']}")
    print("wrote", *paths)


if __name__ == "__main__":
    main()
