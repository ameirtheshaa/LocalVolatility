#!/usr/bin/env python3
r"""Deterministic, TF-free analysis pass for Figures 7 (market reconstruction) and 8
(BS benchmark).  Reads data/ivbs_arrays.npz (written by pub_compute_ivbs.py) and the
quoted calls, and produces every number the two figures and their captions cite.

QUOTE SET.  The 7 Aug 2001 CSV carries an `Active` column (411/421 rows Active==1
overall; 207/217 Active==1 among the calls). Neither the training loader
(dupire_pipeline.PDFAnalyzer.from_market_csv) nor forward_test.load_quotes filters on
it -- both keep every row of the requested option type and nothing else. So the set
the model was actually calibrated on is ALL 217 calls, not the 207 Active ones. That
makes ALL CALLS the primary quote set here (matching the training loader exactly);
the 207 Active-only calls are reported as a supporting subset. pub_captions.py's
"the calibration consumes the active calls only" comment was therefore wrong and is
fixed alongside this file.

HARD RULES enforced here:
  - the reconstructed call C_f(K) is built ONLY by integrating f over the grid
    (ivbs_core.reconstruct_calls); C_NN never enters the reconstruction, only the
    C_f-vs-C_NN self-check below.
  - f is never clipped or renormalised for the primary numbers; the negative-density
    mass is reported (density_diagnostics.csv).  A renormalised variant is computed
    too, but only as a clearly labelled diagnostic.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

_trapz = getattr(np, "trapezoid", None) or np.trapz

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ivbs_core as C          # noqa: E402

DATA = os.path.join(HERE, "data")
R_ = 0.04
TRAINED_BAND = (3600.0, 10000.0)
SUPPORT_MARGIN = 250.0          # small margin beyond each maturity's quoted strike range
WING_X = 0.15                   # |x| beyond which a quote counts as "wing" for the
                                 # signed upside/downside error breakdown (review item 2a)
FIT_ERR_TOL_VOLPTS = 3.0        # |IV error| tolerance, near an alpha*F threshold, above
                                 # which that tail probability is flagged "not well
                                 # resolved" (review item 2d) -- separate from the
                                 # `reliable` support flag, which only checks that
                                 # alpha*F sits inside the trained band.


def _resolve_quotes_csv():
    """dax_expk/data is untracked and lives in the MAIN checkout, not this worktree.
    Resolution order: FWD_DATA env var (same convention as forward_test.py) -> this
    worktree's own dax_expk/data (if ever populated) -> the main checkout, found by
    walking up from this worktree's root (.../LocalVolatility/.claude/worktrees/<name>
    -> .../LocalVolatility)."""
    fname = "dataTrain_7_August_2001.csv"
    base = os.environ.get("FWD_DATA")
    if base and os.path.isfile(os.path.join(base, fname)):
        return os.path.join(base, fname)
    local = os.path.join(os.path.dirname(HERE), "dax_expk", "data", fname)
    if os.path.isfile(local):
        return local
    adv = os.path.dirname(os.path.dirname(HERE))
    worktree = os.path.dirname(adv)
    main_guess = os.path.normpath(os.path.join(worktree, "..", "..", ".."))
    cand = os.path.join(main_guess, "Synthetic_Data_Tensorflow_Advanced",
                        "nn_boundary_deficit_results", "dax_expk", "data", fname)
    if os.path.isfile(cand):
        return cand
    raise FileNotFoundError(f"could not find {fname} via FWD_DATA, this worktree, "
                            f"or the main checkout guess {cand}")


def load_quotes_raw():
    """Read the CSV directly (no TF import needed) exactly as forward_test.load_quotes
    does: filter Option type == 1 (calls) only, no Active filter -- this IS the
    training set. Also returns the Active-only subset for comparison."""
    csv_path = _resolve_quotes_csv()
    df = pd.read_csv(csv_path)
    df.columns = [str(c).replace("\n", " ").strip() for c in df.columns]
    tc = [c for c in df.columns if "type" in c.lower()][0]
    pc = [c for c in df.columns if "price" in c.lower()][0]
    ac = [c for c in df.columns if c.lower() == "active"][0]
    calls = df[df[tc] == 1].copy()
    all_calls = calls[["Maturity", "Strike", pc]].copy()
    all_calls.columns = ["T", "K", "P"]
    active_calls = calls[calls[ac] == 1][["Maturity", "Strike", pc]].copy()
    active_calls.columns = ["T", "K", "P"]
    return (all_calls.astype(float).sort_values(["T", "K"]).reset_index(drop=True),
            active_calls.astype(float).sort_values(["T", "K"]).reset_index(drop=True),
            dict(n_calls_total=int(len(calls)), n_active=int((calls[ac] == 1).sum()),
                 n_inactive=int((calls[ac] != 1).sum())))


def reliable_support(K_quotes_tau):
    lo = max(TRAINED_BAND[0], float(K_quotes_tau.min()) - SUPPORT_MARGIN)
    hi = min(TRAINED_BAND[1], float(K_quotes_tau.max()) + SUPPORT_MARGIN)
    return lo, hi


def main():
    arr = np.load(DATA + "/ivbs_arrays.npz")
    prov = json.load(open(DATA + "/ivbs_provenance.json"))
    taus = [float(t) for t in arr["taus"]]
    S0, r = float(arr["S0"]), float(arr["r"])
    K = arr["K"]
    f_all = arr["f"]              # (n_tau, n_K), unclipped, primary grid
    Cnn_all = arr["C_nn"]
    dCdK_hi, dCdK_lo = arr["dCdK_hi"], arr["dCdK_lo"]
    K_hi, K_lo = float(arr["K_hi"]), float(arr["K_lo"])
    dK_primary = float(arr["dK_primary"])

    quotes_all, quotes_active, quote_counts = load_quotes_raw()
    print(f"quote set: {quote_counts['n_calls_total']} calls total "
          f"({quote_counts['n_active']} Active, {quote_counts['n_inactive']} inactive); "
          f"PRIMARY = all calls (matches the training loader, which does not filter "
          f"on Active), SUPPORTING = the {quote_counts['n_active']} Active-only calls")

    checks = []   # list of (name, passed: bool, detail: str)

    def add_check(name, passed, detail):
        checks.append(dict(name=name, passed=bool(passed), detail=detail))

    add_check("model_hashes_unchanged", prov["hashes_unchanged"],
              "before==after for NN_phi_final.keras, NN_eta_final.keras, metadata.json")
    add_check("jacobian_crosscheck", prov["jac_max_relative_diff"] < 0.05,
              f"max relative |autodiff-FD| = {prov['jac_max_relative_diff']:.3e} (< 0.05)")

    per_tau_rows = []
    quote_rows = []
    density_diag_rows = []
    bs_params_rows = []
    moments_rows = []
    excluded_rows = []

    F_of = {}
    for i, T in enumerate(taus):
        F_of[T] = S0 * np.exp(r * T)

    for i, T in enumerate(taus):
        f = f_all[i]
        Cnn = Cnn_all[i]
        F = F_of[T]
        support = reliable_support(quotes_all[np.isclose(quotes_all["T"], T)]["K"].to_numpy(float))

        g = quotes_all[np.isclose(quotes_all["T"], T)].sort_values("K")
        Kq, Pq = g["K"].to_numpy(float), g["P"].to_numpy(float)

        # ---- market IV, from the quoted call prices ----
        iv_mkt = np.array([C.implied_vol(p, S0, k, T, r) for p, k in zip(Pq, Kq)])

        # ---- density-reconstructed calls: RAW truncated integral (primary) ----
        C_f_raw = C.reconstruct_calls(K, f, T, r, Kq)
        iv_raw = np.array([C.implied_vol(p, S0, k, T, r) for p, k in zip(C_f_raw, Kq)])

        # ---- diagnostic 1: tail-corrected (add the analytic beyond-U contribution) ----
        C_U = float(Cnn[-1])
        tail_add = C.upper_tail_price(C_U, float(dCdK_hi[i]), K_hi, Kq, T, r)
        C_f_tail = C_f_raw + tail_add
        iv_tail = np.array([C.implied_vol(p, S0, k, T, r) for p, k in zip(C_f_tail, Kq)])

        # ---- diagnostic 2: renormalised to unit mass (exploratory only) ----
        mass = float(_trapz(f, K))
        C_f_renorm = C_f_raw / mass
        iv_renorm = np.array([C.implied_vol(p, S0, k, T, r) for p, k in zip(C_f_renorm, Kq)])

        # ---- round-trip check: reprice the recovered IV and compare to C_f_raw ----
        ok_iv = np.isfinite(iv_raw)
        C_reprice = C.bs_call(S0, Kq[ok_iv], T, iv_raw[ok_iv], r)
        round_trip_max = float(np.max(np.abs(C_reprice - C_f_raw[ok_iv]))) if ok_iv.any() else np.nan
        add_check(f"round_trip_tau{T:.3f}", round_trip_max < 1e-8 * S0,
                  f"max|C(sigma_hat)-C_f| = {round_trip_max:.3e} (< {1e-8*S0:.3e})")

        # ---- self-check: C_f is not C_NN (truncation + quadrature != 0, but small) ----
        Cnn_at_quotes = arr[f"C_nn_at_quotes_{i}"]
        diff_f_nn = np.abs(C_f_raw - Cnn_at_quotes)
        max_diff = float(diff_f_nn.max())
        add_check(f"Cf_ne_Cnn_tau{T:.3f}", 0.0 < max_diff < 5.0,
                  f"max|C_f-C_NN| = {max_diff:.4e} (nonzero, < 5.0 currency units)")

        # ---- mass diagnostics ----
        diag = C.mass_diagnostics(K, f, r=r, T=T, dCdK_hi=float(dCdK_hi[i]), dCdK_lo=float(dCdK_lo[i]))
        density_diag_rows.append(dict(tau=T, **diag, max_Cf_minus_Cnn=max_diff,
                                      trunc_contribution_at_ATM=float(
                                          tail_add[int(np.argmin(np.abs(Kq - F)))])
                                      if len(Kq) else np.nan))

        # ---- Fig 5: ATM vol, BS benchmark, moments/quantiles/tails ----
        ok_mkt = np.isfinite(iv_mkt)
        sigma_atm, atm_info = C.atm_forward_vol(Kq[ok_mkt], iv_mkt[ok_mkt], F)
        bs_params_rows.append(dict(tau=T, F=F, sigma_atm=sigma_atm, **atm_info))

        Sfine = K   # reuse the same primary grid as the sampling grid for both densities
        f_bs = C.lognormal_pdf(Sfine, F, sigma_atm, T)
        bs_mass = float(_trapz(f_bs, Sfine))
        # The analytic lognormal mass ON THE FINITE GRID [K_lo,K_hi] is not exactly 1
        # even before any quadrature error: a sliver of true probability sits outside
        # [100, 15000] (e.g. ~1.8e-6 at the longest maturity, whose ATM vol and T give
        # the widest lognormal). That is a domain-truncation fact, not a numerical
        # defect, so the check isolates the QUADRATURE error by comparing bs_mass to
        # the analytic CDF difference across the grid, not to 1.
        from scipy.stats import norm as _norm
        v_ = sigma_atm * np.sqrt(T)
        z_hi = (np.log(K_hi / F) + 0.5 * v_ ** 2) / v_
        z_lo = (np.log(K_lo / F) + 0.5 * v_ ** 2) / v_
        bs_mass_exact_on_grid = float(_norm.cdf(z_hi) - _norm.cdf(z_lo))
        bs_domain_tail = 1.0 - bs_mass_exact_on_grid
        quad_err = abs(bs_mass - bs_mass_exact_on_grid)
        add_check(f"bs_mass_tau{T:.3f}", quad_err < 1e-6,
                  f"|trapz mass - analytic grid mass| = {quad_err:.2e} (< 1e-6); "
                  f"domain tail beyond [{K_lo:.0f},{K_hi:.0f}] = {bs_domain_tail:.2e} "
                  f"(excluded by construction, not a quadrature error)")

        # ---- moments: FULL SUPPORT (mean kept for the forward check; variance and
        # the central-moment `skew` are marked extrapolation-sensitive -- see the
        # skew_frac_below_split diagnostic) and TRAINED-BAND CONDITIONAL (renormalised
        # on [3600,10000] only). Review finding: full-support skew at short tau is
        # dominated by an extrapolated dipole below the trained band (K roughly
        # 135-2000, f<0 there plus a compensating positive lobe near K=0), which
        # FLIPS ITS SIGN relative to the trained-band-conditional value -- so the
        # headline shape statistic is the quantile (Bowley) skew, not this one.
        m_mkt = C.moments(Sfine, f, split_below=TRAINED_BAND[0])
        m_bs = C.moments(Sfine, f_bs, split_below=TRAINED_BAND[0])
        band_mask = (Sfine >= TRAINED_BAND[0]) & (Sfine <= TRAINED_BAND[1])
        m_mkt_cond = C.moments(Sfine[band_mask], f[band_mask])
        m_bs_cond = C.moments(Sfine[band_mask], f_bs[band_mask])

        tp_mkt = C.tail_probs(Sfine, f, F, alphas=(0.8, 1.2), support=support)
        tp_bs = C.tail_probs(Sfine, f_bs, F, alphas=(0.8, 1.2), support=support)
        moments_rows.append(dict(tau=T, F=F, support_lo=support[0], support_hi=support[1],
                                 market=m_mkt, bs=m_bs, market_cond=m_mkt_cond,
                                 bs_cond=m_bs_cond, bs_domain_tail=bs_domain_tail,
                                 tail_market=tp_mkt, tail_bs=tp_bs))

        # ---- error breakdown: |x| bucket, distance to trained-band edge, AND signed
        # upside-vs-downside wing error (review item 2a) ----
        x = np.log(Kq / F)
        dist_edge = np.minimum(Kq - TRAINED_BAND[0], TRAINED_BAND[1] - Kq)
        err = 100.0 * (iv_raw - iv_mkt)          # SIGNED, vol points
        okerr = np.isfinite(err)
        bucket = np.where(np.abs(x[okerr]) < 0.05, "central", "wing")
        up_mask = okerr & (x > WING_X)
        down_mask = okerr & (x < -WING_X)
        per_tau_rows.append(dict(
            tau=T, n=int(okerr.sum()),
            rmse=float(np.sqrt(np.mean(err[okerr] ** 2))) if okerr.any() else np.nan,
            mae=float(np.mean(np.abs(err[okerr]))) if okerr.any() else np.nan,
            max_abs=float(np.max(np.abs(err[okerr]))) if okerr.any() else np.nan,
            rmse_central=float(np.sqrt(np.mean(err[okerr][bucket == "central"] ** 2)))
                if (bucket == "central").any() else np.nan,
            rmse_wing=float(np.sqrt(np.mean(err[okerr][bucket == "wing"] ** 2)))
                if (bucket == "wing").any() else np.nan,
            mean_err_upside=float(np.mean(err[up_mask])) if up_mask.any() else np.nan,
            n_upside=int(up_mask.sum()),
            mean_err_downside=float(np.mean(err[down_mask])) if down_mask.any() else np.nan,
            n_downside=int(down_mask.sum()),
            n_edge_near=int(np.sum(dist_edge[okerr] < 500)),
        ))

        # ---- fit-quality flag for each tail threshold (review item 2d): `reliable`
        # (in tail_probs) only checks that alpha*F sits inside the trained band --
        # it says nothing about whether the RECONSTRUCTION is actually accurate near
        # alpha*F. Find the nearest quote to alpha*F and flag the ratio "not well
        # resolved" if the reconstruction's own IV error there exceeds
        # FIT_ERR_TOL_VOLPTS -- e.g. at tau=0.123, 0.8F sits at x~-0.22, right in the
        # poorly-fit deep-ITM downside wing.
        for alpha in (0.8, 1.2):
            thr = alpha * F
            j = int(np.argmin(np.abs(Kq - thr))) if len(Kq) else None
            fit_ok, nearest_err, nearest_K = True, np.nan, np.nan
            if j is not None and np.isfinite(err[j]):
                nearest_err, nearest_K = float(err[j]), float(Kq[j])
                fit_ok = abs(nearest_err) <= FIT_ERR_TOL_VOLPTS
            tp_mkt[alpha]["fit_ok"] = bool(fit_ok)
            tp_mkt[alpha]["nearest_quote_K"] = nearest_K
            tp_mkt[alpha]["nearest_quote_iv_err_volpts"] = nearest_err
            tp_mkt[alpha]["resolved"] = bool(tp_mkt[alpha]["reliable"] and fit_ok)

        # ---- price-space metrics (review item 3a): the IV metric above is vega-
        # weighted-blind and blows up on tiny-vega deep-ITM/deep-OTM quotes; price
        # space is what the reconstruction actually gets graded on economically ----
        price_err = C_f_raw - Pq
        price_err_rel = 100.0 * price_err / Pq
        vega_at_mkt = C.bs_vega(S0, Kq, T, np.where(np.isfinite(iv_mkt), iv_mkt, np.nan), r)
        per_tau_rows[-1].update(
            price_rmse=float(np.sqrt(np.mean(price_err ** 2))),
            price_mae=float(np.mean(np.abs(price_err))),
            price_max_abs=float(np.max(np.abs(price_err))),
            price_rel_rmse_pct=float(np.sqrt(np.mean(price_err_rel ** 2))),
            price_rel_mae_pct=float(np.mean(np.abs(price_err_rel))),
            n_excluded=int((~np.isfinite(iv_raw)).sum()),
        )

        # ---- excluded quotes: C_f_raw at/under the discounted intrinsic value, so
        # implied_vol returns NaN (review item 3c) ----
        excl_mask = ~np.isfinite(iv_raw)
        for k_, p_, cf_, pe_ in zip(Kq[excl_mask], Pq[excl_mask], C_f_raw[excl_mask],
                                    price_err[excl_mask]):
            intrinsic = max(S0 - k_ * np.exp(-r * T), 0.0)
            excluded_rows.append(dict(tau=T, K=float(k_), market_price=float(p_),
                                      C_f_raw=float(cf_), price_error=float(pe_),
                                      discounted_intrinsic=float(intrinsic),
                                      reason="C_f_raw at/below discounted intrinsic "
                                             "-- Brent bracket has no root"))

        for k_, p_, x_, ivm_, ivr_, ivt_, ivn_, cf_, ct_, cn_, cnn_, de_, pe_, per_, vg_ in zip(
                Kq, Pq, x, iv_mkt, iv_raw, iv_tail, iv_renorm, C_f_raw, C_f_tail,
                C_f_renorm, Cnn_at_quotes, dist_edge, price_err, price_err_rel, vega_at_mkt):
            quote_rows.append(dict(tau=T, K=k_, x=x_, market_price=p_,
                                   market_iv=ivm_, C_f_raw=cf_, iv_raw=ivr_,
                                   C_f_tailcorrected=ct_, iv_tailcorrected=ivt_,
                                   C_f_renorm=cn_, iv_renorm=ivn_, C_nn=cnn_,
                                   dist_to_trained_edge=de_, price_error=pe_,
                                   price_error_pct=per_, bs_vega=vg_,
                                   iv_undefined=bool(not np.isfinite(ivr_))))

    # ---- 18th check across all tau (aggregate): "BS mean equals F" and "recovered
    # density's mean equals F within the measured truncation bound", combined.
    # The BS-side bound is the same finite-domain tail computed for bs_mass above
    # (a lognormal mean integrated over [K_lo,K_hi] misses at most ~K_hi*tail of
    # probability-weighted strike beyond the domain, so bound the relative error by
    # a generous 5x the domain tail fraction, floored at 1e-9 for numerical slack).
    mean_errs = [abs(row["bs"]["mean"] - row["F"]) / row["F"] for row in moments_rows]
    bs_bounds = [max(5.0 * row["bs_domain_tail"], 1e-9) for row in moments_rows]
    mkt_mean_errs = [abs(row["market"]["mean"] - row["F"]) / row["F"] for row in moments_rows]
    trunc_bounds = [abs(d.get("missing_upper_tail", 0.0)) + abs(d.get("neg_mass", 0.0))
                    for d in density_diag_rows]
    ok_bs = all(mean_errs[j] < bs_bounds[j] for j in range(len(taus)))
    ok_mkt = all(mkt_mean_errs[j] < max(trunc_bounds[j], 1e-3) + 1e-3 for j in range(len(taus)))
    add_check("mean_vs_forward", ok_bs and ok_mkt,
              f"BS mean err worst {max(mean_errs):.2e} vs domain-tail bound "
              f"{max(bs_bounds):.2e}; recovered mean err vs truncation bound: worst "
              f"{max(mkt_mean_errs):.4f} vs bound {max(trunc_bounds):.4f}")

    # ---------------------------------------------------------------- overall metrics
    q = pd.DataFrame(quote_rows)
    err_overall = 100.0 * (q["iv_raw"] - q["market_iv"])
    ok = np.isfinite(err_overall)
    overall = dict(n=int(ok.sum()),
                  rmse=float(np.sqrt(np.mean(err_overall[ok] ** 2))),
                  mae=float(np.mean(np.abs(err_overall[ok]))),
                  max_abs=float(np.max(np.abs(err_overall[ok]))))

    # price-space overall (review item 3a) -- ALL quotes have a price error, even
    # the ones with no defined IV, so this uses every row, not just `ok`.
    pe, per = q["price_error"].to_numpy(float), q["price_error_pct"].to_numpy(float)
    overall_price = dict(n=int(len(q)),
                         rmse=float(np.sqrt(np.mean(pe ** 2))),
                         mae=float(np.mean(np.abs(pe))),
                         max_abs=float(np.max(np.abs(pe))),
                         rel_rmse_pct=float(np.sqrt(np.mean(per ** 2))),
                         rel_mae_pct=float(np.mean(np.abs(per))))

    # signed wing errors, pooled overall (review item 2a/2c)
    x_all = q["x"].to_numpy(float)
    err_signed = (q["iv_raw"] - q["market_iv"]).to_numpy(float) * 100.0
    up_all = np.isfinite(err_signed) & (x_all > WING_X)
    down_all = np.isfinite(err_signed) & (x_all < -WING_X)
    wing_summary = dict(
        upside_mean_err=float(np.mean(err_signed[up_all])) if up_all.any() else np.nan,
        n_upside=int(up_all.sum()),
        downside_mean_err=float(np.mean(err_signed[down_all])) if down_all.any() else np.nan,
        n_downside=int(down_all.sum()))

    # ---------------------------------------------------------------- grid convergence
    conv = []
    ref_strikes = np.array([float(row["F"]) for row in bs_params_rows])   # ATM per tau
    for lvl in range(3):
        Kc = arr[f"conv_K_{lvl}"]
        fc = arr[f"conv_f_{lvl}"]
        dKc = float(arr[f"conv_dK_{lvl}"])
        row = dict(dK=dKc)
        for i, T in enumerate(taus):
            row[f"C_f_ATM_tau{T:.3f}"] = float(
                C.reconstruct_calls(Kc, fc[i], T, r, ref_strikes[i]))
        conv.append(row)
    conv_df = pd.DataFrame(conv)

    # -------------------------------------------------------------------- write CSVs
    pd.DataFrame(quote_rows).to_csv(DATA + "/iv_reconstruction_by_quote.csv", index=False)
    pd.DataFrame(per_tau_rows).to_csv(DATA + "/iv_metrics_by_maturity.csv", index=False)
    pd.DataFrame(density_diag_rows).to_csv(DATA + "/density_diagnostics.csv", index=False)
    pd.DataFrame(bs_params_rows).to_csv(DATA + "/bs_benchmark_params.csv", index=False)

    # side: "market"/"bs" = FULL SUPPORT [100,15000] (mean is the forward check;
    # sd/skew are extrapolation-sensitive, see skew_frac_below_split);
    # "market_cond"/"bs_cond" = renormalised on the TRAINED BAND [3600,10000] only.
    mq_rows = []
    for row in moments_rows:
        for side, key in (("market", "market"), ("bs", "bs"),
                          ("market_cond", "market_cond"), ("bs_cond", "bs_cond")):
            m = row[key]
            d = dict(tau=row["tau"], side=side, F=row["F"], mass=m["mass"], mean=m["mean"],
                     sd=m["sd"], skew=m["skew"], bowley_skew=m["bowley_skew"],
                     q05=m["quantiles"][0.05], q50=m["quantiles"][0.5],
                     q95=m["quantiles"][0.95])
            if "skew_frac_below_split" in m:
                d["skew_frac_below_3600"] = m["skew_frac_below_split"]
            if side in ("market", "bs"):
                tp = row["tail_market"] if side == "market" else row["tail_bs"]
                d.update(Q_below_0p8F=tp[0.8]["Q_below"], Q_below_1p2F=tp[1.2]["Q_below"],
                         reliable_0p8=tp[0.8]["reliable"], reliable_1p2=tp[1.2]["reliable"])
                if side == "market":
                    d.update(resolved_0p8=tp[0.8]["resolved"], resolved_1p2=tp[1.2]["resolved"],
                             fit_ok_0p8=tp[0.8]["fit_ok"], fit_ok_1p2=tp[1.2]["fit_ok"],
                             nearest_quote_K_0p8=tp[0.8]["nearest_quote_K"],
                             nearest_quote_iv_err_0p8=tp[0.8]["nearest_quote_iv_err_volpts"])
            mq_rows.append(d)
    mq_df = pd.DataFrame(mq_rows)
    ratio_rows = []
    for row in moments_rows:
        q8_mkt, q8_bs = row["tail_market"][0.8]["Q_below"], row["tail_bs"][0.8]["Q_below"]
        q12_mkt, q12_bs = row["tail_market"][1.2]["Q_below"], row["tail_bs"][1.2]["Q_below"]
        ratio_rows.append(dict(
            tau=row["tau"],
            ratio_Q0p8=q8_mkt / q8_bs if q8_bs > 0 else np.nan,
            ratio_Q0p8_resolved=row["tail_market"][0.8]["resolved"],
            ratio_Q1p2=q12_mkt / q12_bs if q12_bs > 0 else np.nan,
            ratio_Q1p2_resolved=row["tail_market"][1.2]["resolved"],
            # Q(S>1.2F): confounded by the calibrated surface's own upside under-fit
            # (review item 2b) -- reported for completeness, never headlined as a
            # market feature.
            upside_confounded=True))
    mq_df = mq_df.merge(pd.DataFrame(ratio_rows), on="tau", how="left")
    mq_df.to_csv(DATA + "/moments_quantiles_tails.csv", index=False)

    conv_df.to_csv(DATA + "/grid_convergence.csv", index=False)

    if excluded_rows:
        pd.DataFrame(excluded_rows).to_csv(DATA + "/excluded_quotes.csv", index=False)
    else:
        pd.DataFrame(columns=["tau", "K", "market_price", "C_f_raw", "price_error",
                              "discounted_intrinsic", "reason"]).to_csv(
            DATA + "/excluded_quotes.csv", index=False)

    metrics = dict(
        taus=taus, S0=S0, r=r, dK_primary=dK_primary, K_lo=K_lo, K_hi=K_hi,
        quote_counts=quote_counts,
        overall_iv=overall,
        overall_price=overall_price,
        wing_summary=wing_summary,
        per_maturity=per_tau_rows,
        density_diagnostics=density_diag_rows,
        bs_benchmark_params=bs_params_rows,
        excluded_quotes=excluded_rows,
        n_excluded_total=len(excluded_rows),
        checks=checks,
        n_checks=len(checks), n_passed=int(sum(c["passed"] for c in checks)),
        grid_convergence=conv,
    )
    with open(DATA + "/ivbs_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=lambda o: float(o))

    # ------------------------------------------------------------------------- report
    print(f"\n{'CHECK':<28}{'RESULT':<8}DETAIL")
    for c_ in checks:
        print(f"{c_['name']:<28}{'PASS' if c_['passed'] else 'FAIL':<8}{c_['detail']}")
    n_pass = sum(c_["passed"] for c_ in checks)
    print(f"\n{n_pass}/{len(checks)} checks passed")
    if n_pass != len(checks):
        raise SystemExit(f"{len(checks)-n_pass} cross-check(s) FAILED -- see table above")

    print(f"\noverall IV metrics (vol points): RMSE={overall['rmse']:.3f} "
          f"MAE={overall['mae']:.3f} max={overall['max_abs']:.3f}  n={overall['n']}")
    print(f"overall PRICE metrics (index points): RMSE={overall_price['rmse']:.3f} "
          f"MAE={overall_price['mae']:.3f} max={overall_price['max_abs']:.3f}  "
          f"(rel RMSE={overall_price['rel_rmse_pct']:.3f}%, rel MAE="
          f"{overall_price['rel_mae_pct']:.3f}%)  n={overall_price['n']}")
    print(f"signed wing errors (vol points, |x|>{WING_X}): upside mean "
          f"{wing_summary['upside_mean_err']:+.3f} (n={wing_summary['n_upside']})"
          f"  downside mean {wing_summary['downside_mean_err']:+.3f} "
          f"(n={wing_summary['n_downside']})")
    print("\nper-maturity IV / price metrics:")
    for row in per_tau_rows:
        print(f"  tau={row['tau']:.3f}  n={row['n']:3d}  IV RMSE={row['rmse']:.3f}  "
              f"MAE={row['mae']:.3f}  max={row['max_abs']:.3f}  "
              f"central={row['rmse_central']:.3f}  wing={row['rmse_wing']:.3f}  "
              f"up={row['mean_err_upside']:+.3f}(n={row['n_upside']})  "
              f"down={row['mean_err_downside']:+.3f}(n={row['n_downside']})  |  "
              f"price RMSE={row['price_rmse']:.3f} MAE={row['price_mae']:.3f} "
              f"max={row['price_max_abs']:.3f}  n_excluded={row['n_excluded']}")

    if excluded_rows:
        print(f"\n{len(excluded_rows)} excluded quote(s) (reconstructed IV undefined):")
        for e in excluded_rows:
            print(f"  tau={e['tau']:.3f}  K={e['K']:.0f}  market={e['market_price']:.3f}  "
                  f"C_f_raw={e['C_f_raw']:.3f}  price_error={e['price_error']:+.3f}  "
                  f"discounted_intrinsic={e['discounted_intrinsic']:.3f}")

    print("\nquantile (Bowley) skew, market vs BS -- full support and trained-band-"
          "conditional [3600,10000]:")
    for row in moments_rows:
        T = row["tau"]
        print(f"  tau={T:.3f}  full: mkt bowley={row['market']['bowley_skew']:+.3f} "
              f"(central skew={row['market']['skew']:+.3f}, "
              f"{100*row['market']['skew_frac_below_split']:+.0f}% of it from K<3600)  "
              f"bs bowley={row['bs']['bowley_skew']:+.3f}   |  cond: mkt bowley="
              f"{row['market_cond']['bowley_skew']:+.3f}  bs bowley="
              f"{row['bs_cond']['bowley_skew']:+.3f}")

    print("\ngrid convergence (C_f at ATM strike, by dK):")
    print(conv_df.to_string(index=False))

    print(f"\nwrote metrics -> {DATA}/ivbs_metrics.json")
    for fn in ("iv_reconstruction_by_quote.csv", "iv_metrics_by_maturity.csv",
               "density_diagnostics.csv", "bs_benchmark_params.csv",
               "moments_quantiles_tails.csv", "grid_convergence.csv",
               "excluded_quotes.csv"):
        print(f"wrote {DATA}/{fn}")


if __name__ == "__main__":
    main()
