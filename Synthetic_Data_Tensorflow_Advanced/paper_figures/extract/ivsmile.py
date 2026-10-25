"""Stage 1 for Main Figure 3 (ivsmile): reconstruct calls and implied vols from the recovered
density and compare them with (i) the NN call surface and (ii) the market smile.

Two agreements are kept apart on purpose:
    density vs NN surface   essentially exact (the density is d^2 C_NN / dK^2, integrated back);
    NN surface vs market    the calibration's own misfit.
The 217 quotes calibrated the surface, so this is an in-sample comparison, not a test.

Inputs (immutable W2 snapshot, read only): ``ivbs_arrays.npz`` (raw unclipped density f on the
dK = 0.625 grid, the NN call grid C_nn and C_nn at every quote) plus the W2 CSV caches, which
are used ONLY to cross-check what is recomputed here.  Everything is recomputed with the
vendored ``ivbs_core`` (byte-identical to W2's); nothing is clipped, renormalised or tail-corrected.

Writes data/ivsmile.npz + data/ivsmile.json (``python -m paper_figures.extract.ivsmile``).
No TensorFlow: forward evaluation of a frozen cache only.
"""
import csv
import json
import os
import re
import sys

import numpy as np

if not __package__:                       # run as a script: make `paper_figures` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from paper_figures import data_io as D          # noqa: E402
from paper_figures import manifest as M         # noqa: E402
from paper_figures.vendor import ivbs_core as C  # noqa: E402

KEY = "ivsmile"
PANEL_TAUS = (0.123, 0.373, 0.871)       # short, middle, long maturity (columns a, b, c)
N_DENSE = 121                            # points of the dense curve over the quoted range
WING_X = 0.15                            # |x| beyond which a quote is a "wing" quote (W2 WING_X)
I123, I373, I871 = (M.TAUS.index(t) for t in (0.123, 0.373, 0.871))
ITM_K_RANGE = (4100.0, 4600.0)           # the deep in-the-money quotes singled out at tau = 0.123
FAR_UPSIDE_K_FROM = 8200.0               # the far upside quotes singled out at tau = 0.373
TOL_IV = 1e-8                            # recomputed implied vols vs the W2 caches
TOL_C = 1e-9                             # recomputed call prices vs the W2 caches (index points)
CF_CNN_BOUND = 6.3e-4                    # the density reprices the NN surface to this (index points)

FT = os.path.join(M.SNAP_W2, "Synthetic_Data_Tensorflow_Advanced", "nn_boundary_deficit_results",
                  "forward_test")
FT_DATA = os.path.join(FT, "data")
ARRAYS_NPZ = os.path.join(FT_DATA, "ivbs_arrays.npz")
QUOTE_CSV = os.path.join(FT_DATA, "iv_reconstruction_by_quote.csv")
METRICS_CSV = os.path.join(FT_DATA, "iv_metrics_by_maturity.csv")
EXCLUDED_CSV = os.path.join(FT_DATA, "excluded_quotes.csv")
METRICS_JSON = os.path.join(FT_DATA, "ivbs_metrics.json")
W2_SCRIPTS = {"pub_ivsmile": os.path.join(FT, "pub_ivsmile.py"),
              "pub_ivbs_analysis": os.path.join(FT, "pub_ivbs_analysis.py")}
VENDOR_CORE = os.path.join(M.PF, "vendor", "ivbs_core.py")


# ------------------------------------------------------------------ shared helpers ----
# (extract/bsbench.py imports these: both figures read the same W2 caches)
def rel(path):
    """`path` relative to the paper_figures folder, with forward slashes (machine independent)."""
    return os.path.relpath(path, M.PF).replace(os.sep, "/")


def source_record(path, role):
    """{"path", "sha256", "role"} of an input file, as listed in the meta `sources` block.

    role: "data" (read and used), "check" (cache used only to cross-check a recomputation),
    "definition" (W2 code whose constants / rules are parsed and verified), "vendored" (code that
    is executed), "reference" (the W2 figure script this one replaces; not executed).
    """
    return {"path": rel(path), "sha256": D.sha256(path), "role": role}


def w2_constant(name):
    """(value, line number) of a top-level ``NAME = number`` assignment in W2's analysis script."""
    with open(W2_SCRIPTS["pub_ivbs_analysis"]) as fh:
        for n, line in enumerate(fh, 1):
            m = re.match(rf"{name}\s*=\s*([0-9.]+)", line)
            if m:
                return float(m.group(1)), n
    raise AssertionError(f"{name} not found in {W2_SCRIPTS['pub_ivbs_analysis']}")


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(s):
    """float of a CSV cell; an empty cell (W2 writes NaN as '') becomes NaN."""
    return float("nan") if s == "" else float(s)


def load_cache():
    """The W2 npz as a plain dict, plus the checks that it is the cache this module expects."""
    with np.load(ARRAYS_NPZ) as z:
        arr = {k: z[k] for k in z.files}
    taus = tuple(float(t) for t in arr["taus"])
    if taus != M.TAUS:
        raise AssertionError(f"cache maturities {taus} differ from manifest.TAUS {M.TAUS}")
    if float(arr["S0"]) != M.S0 or float(arr["r"]) != M.R:
        raise AssertionError("cache S0 / r differ from the manifest constants")
    K = arr["K"]
    if not (K[0] == M.GRID_RANGE[0] and K[-1] == M.GRID_RANGE[1]
            and np.allclose(np.diff(K), float(arr["dK_primary"]), rtol=0.0, atol=1e-9)):
        raise AssertionError("cache strike grid is not the uniform 100..15000 grid")
    return arr


def quotes_of(arr, i):
    """(K, P, C_nn at the quotes) of maturity index `i`, strictly increasing in K."""
    Kq, Pq, Cq = arr[f"quotes_K_{i}"], arr[f"quotes_P_{i}"], arr[f"C_nn_at_quotes_{i}"]
    if not np.all(np.diff(Kq) > 0):
        raise AssertionError(f"quotes of maturity index {i} are not strictly increasing in K")
    return Kq, Pq, Cq


def implied_vols(prices, K, tau, S0, r):
    """Brent implied vols (NaN where the price is outside the no-arbitrage bracket)."""
    return np.array([C.implied_vol(p, S0, k, tau, r) for p, k in zip(prices, K)], dtype=float)


# ------------------------------------------------------------------- small stats ----
def _stats(res):
    """n / RMSE / MAE / max|.| over the finite entries of `res` (vol points)."""
    v = res[np.isfinite(res)]
    return dict(n=int(v.size), rmse=float(np.sqrt(np.mean(v ** 2))), mae=float(np.mean(np.abs(v))),
                max_abs=float(np.max(np.abs(v))))


def _wing(x, K, res, side):
    """Signed wing summary of `res` (model - market): side +1 = upside x > WING_X, -1 = downside."""
    m = np.isfinite(res) & ((x > WING_X) if side > 0 else (x < -WING_X))
    if not m.any():
        return dict(n=0, mean=None, min=None, min_K=None, max=None, max_K=None)
    v, k = res[m], K[m]
    return dict(n=int(m.sum()), mean=float(v.mean()), min=float(v.min()),
                min_K=float(k[np.argmin(v)]), max=float(v.max()), max_K=float(k[np.argmax(v)]))


# ----------------------------------------------------------------------- compute ----
def compute():
    """(arrays, meta) for figure 3.  Pure function of the snapshot; writes nothing."""
    arr = load_cache()
    taus = M.TAUS
    S0, r = M.S0, M.R
    K, f_all = arr["K"], arr["f"]
    n_tau = len(taus)
    wing_w2, wing_line = w2_constant("WING_X")
    if wing_w2 != WING_X:
        raise AssertionError(f"W2 WING_X = {wing_w2} (line {wing_line}) differs from {WING_X}")

    csv_rows = {(round(fnum(row["tau"]), 3), fnum(row["K"])): row for row in read_csv(QUOTE_CSV)}
    if len(csv_rows) != M.N_CALLS:
        raise AssertionError(f"W2 per-quote CSV has {len(csv_rows)} rows, expected {M.N_CALLS}")

    q = {name: [] for name in ("tau_idx", "tau", "K", "x", "P", "C_nn", "C_f", "iv_mkt", "iv_nn",
                               "iv_dens", "res_dens_nn_vp", "res_nn_mkt_vp", "vega", "price_err")}
    dense = {name: [] for name in ("K", "x", "C_f", "iv_dens")}
    per_tau, F_of = [], []
    cache_diff = dict(iv_dens=0.0, iv_mkt=0.0, C_f=0.0, C_nn=0.0, x=0.0)
    nan_pattern_ok = True

    for i, T in enumerate(taus):
        F = S0 * np.exp(r * T)
        F_of.append(F)
        Kq, Pq, Cq = quotes_of(arr, i)
        if (float(Kq.min()), float(Kq.max())) != M.QUOTED_RANGE[T]:
            raise AssertionError(f"tau={T}: quoted range differs from manifest.QUOTED_RANGE")
        x = np.log(Kq / F)

        iv_mkt = implied_vols(Pq, Kq, T, S0, r)
        iv_nn = implied_vols(Cq, Kq, T, S0, r)
        C_f = C.reconstruct_calls(K, f_all[i], T, r, Kq)            # RAW truncated integral
        iv_dens = implied_vols(C_f, Kq, T, S0, r)

        Kd = np.linspace(Kq.min(), Kq.max(), N_DENSE)
        C_fd = C.reconstruct_calls(K, f_all[i], T, r, Kd)
        iv_dd = implied_vols(C_fd, Kd, T, S0, r)

        res_dn = 100.0 * (iv_dens - iv_nn)                          # density - NN   (vol points)
        res_nm = 100.0 * (iv_nn - iv_mkt)                           # NN - market    (vol points)
        vega = np.where(np.isfinite(iv_mkt), C.bs_vega(S0, Kq, T, iv_mkt, r), np.nan)
        price_err = Cq - Pq                                         # C_nn - market  (index points)

        # ---- cross-check every recomputed quantity against the W2 per-quote cache ----
        for k_, x_, ivm, ivd, cf, cn in zip(Kq, x, iv_mkt, iv_dens, C_f, Cq):
            row = csv_rows[(round(T, 3), float(k_))]
            for name, mine, cached in (("iv_mkt", ivm, fnum(row["market_iv"])),
                                       ("iv_dens", ivd, fnum(row["iv_raw"]))):
                if np.isnan(mine) != np.isnan(cached):
                    nan_pattern_ok = False
                elif not np.isnan(mine):
                    cache_diff[name] = max(cache_diff[name], abs(mine - cached))
            cache_diff["C_f"] = max(cache_diff["C_f"], abs(cf - fnum(row["C_f_raw"])))
            cache_diff["C_nn"] = max(cache_diff["C_nn"], abs(cn - fnum(row["C_nn"])))
            cache_diff["x"] = max(cache_diff["x"], abs(x_ - fnum(row["x"])))

        undefined = ~(np.isfinite(iv_dens) & np.isfinite(iv_nn))
        defined = ~undefined & np.isfinite(iv_mkt)
        st = _stats(res_nm)
        up, dn = _wing(x, Kq, res_nm, +1), _wing(x, Kq, res_nm, -1)
        per_tau.append(dict(
            tau=T, F=float(F), x_lo=float(x[0]), x_hi=float(x[-1]), K_lo=float(Kq[0]),
            K_hi=float(Kq[-1]), n_quotes=int(Kq.size), n_defined=int(defined.sum()),
            n_undefined=int(undefined.sum()), n_mkt_undefined=int((~np.isfinite(iv_mkt)).sum()),
            rmse_nn_mkt_vp=st["rmse"], mae_nn_mkt_vp=st["mae"], max_abs_nn_mkt_vp=st["max_abs"],
            max_abs_Cf_minus_Cnn=float(np.max(np.abs(C_f - Cq))),
            max_abs_dens_nn_vp=float(np.nanmax(np.abs(res_dn))),
            n_dense_undefined=int((~np.isfinite(iv_dd)).sum()),
            up=up, down=dn,
            price_rmse_nn=float(np.sqrt(np.mean(price_err ** 2))),
            price_max_abs_nn=float(np.max(np.abs(price_err)))))

        q["tau_idx"].append(np.full(Kq.size, i, dtype=np.int64))
        q["tau"].append(np.full(Kq.size, T))
        for name, v in (("K", Kq), ("x", x), ("P", Pq), ("C_nn", Cq), ("C_f", C_f),
                        ("iv_mkt", iv_mkt), ("iv_nn", iv_nn), ("iv_dens", iv_dens),
                        ("res_dens_nn_vp", res_dn), ("res_nn_mkt_vp", res_nm), ("vega", vega),
                        ("price_err", price_err)):
            q[name].append(v)
        for name, v in (("K", Kd), ("x", np.log(Kd / F)), ("C_f", C_fd), ("iv_dens", iv_dd)):
            dense[name].append(v)

    qa = {name: np.concatenate(v) for name, v in q.items()}
    qa["undefined"] = ~(np.isfinite(qa["iv_dens"]) & np.isfinite(qa["iv_nn"]))
    da = {name: np.array(v) for name, v in dense.items()}
    n_all = int(qa["K"].size)

    # ---- hard checks: the recomputation IS the W2 cache, bit for bit up to solver tolerance ----
    if n_all != M.N_CALLS:
        raise AssertionError(f"{n_all} quotes, expected {M.N_CALLS}")
    if not nan_pattern_ok:
        raise AssertionError("defined / undefined implied-vol pattern differs from the W2 cache")
    for name, tol in (("iv_dens", TOL_IV), ("iv_mkt", TOL_IV), ("C_f", TOL_C), ("C_nn", TOL_C),
                      ("x", 1e-12)):
        if cache_diff[name] > tol:
            raise AssertionError(f"recomputed {name} differs from the W2 cache by "
                                 f"{cache_diff[name]:.3e} (> {tol:g})")

    # ---- the undefined quotes: exactly three, all at tau = 0.123 ----
    und = np.flatnonzero(qa["undefined"])
    want = [(0.123, 3800.0), (0.123, 3900.0), (0.123, 4000.0)]
    got = [(float(qa["tau"][j]), float(qa["K"][j])) for j in und]
    if got != want:
        raise AssertionError(f"undefined quotes are {got}, expected {want}")
    und_nn = [j for j in range(n_all) if not np.isfinite(qa["iv_nn"][j])]
    if und_nn != list(und):
        raise AssertionError("the NN prices and the density prices are undefined at different quotes")
    if np.isfinite(qa["iv_mkt"]).sum() != n_all:
        raise AssertionError("some market implied vols are undefined")
    excl = read_csv(EXCLUDED_CSV)
    if sorted((round(fnum(e["tau"]), 3), fnum(e["K"])) for e in excl) != sorted(want):
        raise AssertionError("the W2 excluded_quotes.csv lists different quotes")

    intrinsic = np.maximum(S0 - qa["K"][und] * np.exp(-r * qa["tau"][und]), 0.0)
    gap_f, gap_nn = intrinsic - qa["C_f"][und], intrinsic - qa["C_nn"][und]
    if not (np.all(gap_f > 0) and np.all(gap_nn > 0)):
        raise AssertionError("an undefined quote is not below discounted intrinsic value")
    xu = qa["x"][und]
    x123 = qa["x"][qa["tau_idx"] == I123]
    span_lo = float(xu[0] - 0.5 * (x123[1] - x123[0]))         # half a quote spacing either side
    span_hi = float(xu[-1] + 0.5 * (x123[len(und)] - xu[-1]))
    undefined = dict(
        tau=taus[I123], K=qa["K"][und], x=xu, market_price=qa["P"][und], discounted_intrinsic=intrinsic,
        C_f=qa["C_f"][und], C_nn=qa["C_nn"][und], gap_Cf=gap_f, gap_Cnn=gap_nn,
        gap_min=float(min(gap_f.min(), gap_nn.min())), gap_max=float(max(gap_f.max(), gap_nn.max())),
        price_err_nn=qa["price_err"][und], span_x=[span_lo, span_hi])

    # ---- pooled summaries (NN - market, vol points) ----
    res_nm = qa["res_nn_mkt_vp"]
    overall = dict(_stats(res_nm))
    overall.update(
        n_quotes=n_all, n_defined=overall["n"], n_undefined=int(und.size),
        max_abs_Cf_minus_Cnn=float(np.max(np.abs(qa["C_f"] - qa["C_nn"]))),
        max_abs_dens_nn_vp=float(np.nanmax(np.abs(qa["res_dens_nn_vp"]))),
        max_abs_dens_nn_vp_ex_tau123=float(np.nanmax(np.abs(
            qa["res_dens_nn_vp"][qa["tau_idx"] > 0]))),
        price_rmse_nn=float(np.sqrt(np.mean(qa["price_err"] ** 2))),
        price_mae_nn=float(np.mean(np.abs(qa["price_err"]))),
        price_max_abs_nn=float(np.max(np.abs(qa["price_err"]))),
        up=_wing(qa["x"], qa["K"], res_nm, +1), down=_wing(qa["x"], qa["K"], res_nm, -1))
    del overall["n"]

    # ---- the specific points the caption talks about ----
    def pick(tau_idx, mask_fn):
        m = (qa["tau_idx"] == tau_idx) & mask_fn(qa)
        return np.flatnonzero(m)

    far = pick(I373, lambda d: (d["K"] >= FAR_UPSIDE_K_FROM) & (d["x"] > WING_X))
    far_v = res_nm[far]
    upside_far_0373 = dict(K_from=FAR_UPSIDE_K_FROM, n=int(far.size), K=qa["K"][far],
                           res_vp=far_v, min=float(far_v.min()), max=float(far_v.max()),
                           mean=float(far_v.mean()),
                           # the same quotes in price terms: tiny prices, tiny vega, tiny price errors
                           P=qa["P"][far], price_err=qa["price_err"][far],
                           price_err_min=float(qa["price_err"][far].min()),
                           price_err_max=float(qa["price_err"][far].max()),
                           P_max=float(qa["P"][far].max()),
                           vega_per_volpt_max=float(qa["vega"][far].max()) / 100.0)
    itm = pick(I123, lambda d: (d["K"] >= ITM_K_RANGE[0]) & (d["K"] <= ITM_K_RANGE[1]))
    deep_itm_0123 = []
    for j in itm:
        deep_itm_0123.append(dict(
            K=float(qa["K"][j]), x=float(qa["x"][j]), iv_mkt_pct=100.0 * float(qa["iv_mkt"][j]),
            iv_nn_pct=100.0 * float(qa["iv_nn"][j]), res_nn_mkt_vp=float(res_nm[j]),
            vega=float(qa["vega"][j]), vega_per_volpt=float(qa["vega"][j]) / 100.0,
            price_err=float(qa["price_err"][j]),
            price_err_rel_pct=100.0 * float(qa["price_err"][j]) / float(qa["P"][j])))
    if [d["K"] for d in deep_itm_0123] != [4100.0, 4200.0, 4300.0, 4400.0, 4500.0, 4600.0]:
        raise AssertionError("unexpected deep in-the-money quote set at tau = 0.123")
    itm_first, itm_last = deep_itm_0123[0], deep_itm_0123[-1]

    m123 = np.flatnonzero(qa["tau_idx"] == I123)           # market quote nearest the forward, for contrast
    atm_j = int(m123[np.argmin(np.abs(qa["x"][m123]))])

    # ---- cross-check of the summary against W2's own tables (density - market) ----
    w2j = json.load(open(METRICS_JSON))
    if (w2j["quote_counts"]["n_calls_total"] != M.N_CALLS or w2j["overall_iv"]["n"] != overall["n_defined"]
            or w2j["n_excluded_total"] != und.size or w2j["wing_summary"]["n_upside"] != overall["up"]["n"]
            or w2j["wing_summary"]["n_downside"] != overall["down"]["n"]):
        raise AssertionError("quote counts / wing counts differ from W2's ivbs_metrics.json")
    w2_overall_gap = abs(w2j["overall_iv"]["rmse"] - overall["rmse"])
    w2_wing_gap = max(abs(w2j["wing_summary"]["upside_mean_err"] - overall["up"]["mean"]),
                      abs(w2j["wing_summary"]["downside_mean_err"] - overall["down"]["mean"]))
    if w2_overall_gap > 0.01 or w2_wing_gap > 0.01:
        raise AssertionError(f"pooled RMSE / wing means differ from W2 by {w2_overall_gap:.4f} / {w2_wing_gap:.4f}")
    w2 = {round(fnum(row["tau"]), 3): row for row in read_csv(METRICS_CSV)}
    w2_gap = max(abs(per_tau[i]["rmse_nn_mkt_vp"] - fnum(w2[round(T, 3)]["rmse"]))
                 for i, T in enumerate(taus))
    if w2_gap > 0.01:
        raise AssertionError(f"NN-market RMSE differs from W2's density-market RMSE by {w2_gap:.4f}")

    # ---- plotting hints derived here so that render stays a pure function of the data ----
    dense_ok = [int(np.isfinite(da["iv_dens"][i]).sum()) for i in range(n_tau)]
    meta = dict(
        key=KEY, figure=M.figure(KEY), panel_taus=list(PANEL_TAUS), n_dense=N_DENSE,
        sources={
            "ivbs_arrays": source_record(ARRAYS_NPZ, "data"),
            "iv_reconstruction_by_quote": source_record(QUOTE_CSV, "check"),
            "iv_metrics_by_maturity": source_record(METRICS_CSV, "check"),
            "excluded_quotes": source_record(EXCLUDED_CSV, "check"),
            "ivbs_metrics": source_record(METRICS_JSON, "check"),
            "ivbs_core_vendored": source_record(VENDOR_CORE, "vendored"),
            "pub_ivbs_analysis": source_record(W2_SCRIPTS["pub_ivbs_analysis"], "definition"),
            "pub_ivsmile": source_record(W2_SCRIPTS["pub_ivsmile"], "reference"),
        },
        constants=dict(S0=S0, r=r, taus=list(taus), wing_x=WING_X, dK=float(arr["dK_primary"]),
                       grid=[float(K[0]), float(K[-1])], n_grid=int(K.size)),
        overall=overall, per_tau=per_tau, undefined=undefined, upside_far_0373=upside_far_0373,
        upside_min=[dict(tau=T, K=pt["up"]["min_K"], res_vp=pt["up"]["min"])
                    for T, pt in zip(taus, per_tau)],
        deep_itm_0123=deep_itm_0123,
        itm_summary=dict(
            K_first=itm_first["K"], K_last=itm_last["K"],
            err_first=itm_first["res_nn_mkt_vp"], err_last=itm_last["res_nn_mkt_vp"],
            err_abs_min=float(min(abs(d["res_nn_mkt_vp"]) for d in deep_itm_0123)),
            err_abs_max=float(max(abs(d["res_nn_mkt_vp"]) for d in deep_itm_0123)),
            vega_first=itm_first["vega"], vega_last=itm_last["vega"],
            vega_per_volpt_first=itm_first["vega_per_volpt"],
            vega_per_volpt_last=itm_last["vega_per_volpt"],
            price_err_first=itm_first["price_err"], price_err_last=itm_last["price_err"],
            price_err_abs_min=float(min(abs(d["price_err"]) for d in deep_itm_0123)),
            price_err_abs_max=float(max(abs(d["price_err"]) for d in deep_itm_0123)),
            atm_quote_K=float(qa["K"][atm_j]), vega_atm_per_volpt=float(qa["vega"][atm_j]) / 100.0,
            all_underpriced=bool(all(d["price_err"] < 0.0 for d in deep_itm_0123)),
            price_err_abs_min_over_density_gap=float(
                min(abs(d["price_err"]) for d in deep_itm_0123) / overall["max_abs_Cf_minus_Cnn"]),
            vega_max_over_atm=float(max(d["vega_per_volpt"] for d in deep_itm_0123)
                                    / (float(qa["vega"][atm_j]) / 100.0))),
        claims=dict(
            density_reprices_nn=bool(overall["max_abs_Cf_minus_Cnn"] <= CF_CNN_BOUND),
            upside_error_opposite_sign_at_0123=bool(
                per_tau[I123]["up"]["mean"] > 0
                and all(p["up"]["mean"] < 0 for i, p in enumerate(per_tau) if i != I123)),
            three_prices_below_intrinsic=bool(und.size == 3 and np.all(gap_f > 0)
                                              and np.all(gap_nn > 0)),
            nn_below_market_in_upside_wing_for_tau_ge_0p2=bool(
                all(p["up"]["mean"] < 0 for i, p in enumerate(per_tau) if i != I123)),
            in_sample=True),
        derived=dict(
            definitions=dict(
                F="S0 * exp(r * tau)", x="log(K / F)",
                iv_mkt="Brent implied vol of the market price",
                iv_nn="Brent implied vol of the cached NN call price at the quote",
                iv_dens=("Brent implied vol of C_f = e^{-r tau} * trapezoid of (S - K) f(S) over the "
                         "100..15000 grid, with the RAW unclipped density: no tail correction, no "
                         "renormalisation"),
                res_dens_nn_vp="100 * (iv_dens - iv_nn), vol points, where both are defined",
                res_nn_mkt_vp="100 * (iv_nn - iv_mkt), vol points = model minus market",
                price_err="C_nn - market price, index points",
                vega="Black-Scholes vega at the market IV, index points per unit vol "
                     "(divide by 100 for index points per vol point)",
                wing="upside x > 0.15, downside x < -0.15, signed means of res_nn_mkt_vp",
                undefined_rule=("implied_vol is NaN unless discounted intrinsic + 1e-8 < price "
                                "< S0 - 1e-8"),
                undefined_span_x=("hatched span of the three undefined quotes: half a quote "
                                  "spacing left of the first, half the gap to the next quote "
                                  "right of the last")),
            checks=dict(
                iv_dens_vs_cache_max_abs=cache_diff["iv_dens"], iv_mkt_vs_cache_max_abs=cache_diff["iv_mkt"],
                C_f_vs_cache_max_abs=cache_diff["C_f"], C_nn_vs_cache_max_abs=cache_diff["C_nn"],
                x_vs_cache_max_abs=cache_diff["x"], tol_iv=TOL_IV, tol_C=TOL_C,
                undefined_exactly=[list(t) for t in want], n_undefined_density=int(und.size),
                n_undefined_nn=len(und_nn), n_undefined_market=0,
                rmse_vs_w2_density_rmse_max_gap_vp=float(w2_gap),
                pooled_rmse_vs_w2_gap_vp=float(w2_overall_gap), wing_means_vs_w2_gap_vp=float(w2_wing_gap),
                wing_x_vs_w2=[wing_w2, wing_line], dense_defined_counts=dense_ok),
            read_from_cache=[
                "arrays K, f (raw unclipped density), quotes_K_i, quotes_P_i, C_nn_at_quotes_i of "
                "ivbs_arrays.npz"],
            computed_here=[
                "q_iv_mkt, q_iv_nn, q_iv_dens, q_C_f, q_x, q_vega, q_price_err, q_res_*", "d_* (dense curve)",
                "every number under overall, per_tau, undefined, upside_far_0373, upside_min, "
                "deep_itm_0123, itm_summary, claims"],
            notes=dict(
                comparison="in-sample: the quotes shown also calibrated the NN surface",
                density_vs_nn=(f"max |C_f - C_nn| = {overall['max_abs_Cf_minus_Cnn']:.2e} index points "
                               f"over all {n_all} quotes: the upside-wing misfit at tau = 0.373 and "
                               f"0.871 is inherited from the market fit, not introduced by the "
                               f"density extraction")),
        ))

    arrays = dict(
        taus=np.array(taus), F=np.array(F_of),
        q_tau_idx=qa["tau_idx"], q_tau=qa["tau"], q_K=qa["K"], q_x=qa["x"], q_P=qa["P"],
        q_C_nn=qa["C_nn"], q_C_f=qa["C_f"], q_iv_mkt=qa["iv_mkt"], q_iv_nn=qa["iv_nn"],
        q_iv_dens=qa["iv_dens"], q_res_dens_nn_vp=qa["res_dens_nn_vp"],
        q_res_nn_mkt_vp=qa["res_nn_mkt_vp"], q_vega=qa["vega"], q_price_err=qa["price_err"],
        q_undefined=qa["undefined"],
        d_K=da["K"], d_x=da["x"], d_C_f=da["C_f"], d_iv_dens=da["iv_dens"])
    return arrays, meta


def extract(data_dir=None):
    """compute() and write data/ivsmile.{npz,json}; returns (arrays, meta, (npz, json))."""
    arrays, meta = compute()
    paths = D.save_data(KEY, arrays, meta, data_dir=data_dir)
    return arrays, meta, paths


def main():
    arrays, meta, paths = extract()
    o = meta["overall"]
    print(f"{KEY}: {o['n_defined']}/{o['n_quotes']} quotes with a defined IV; RMSE(NN - market) = "
          f"{o['rmse']:.3f} vol pts; max|C_f - C_nn| = {o['max_abs_Cf_minus_Cnn']:.2e}")
    print("wrote", *paths)


if __name__ == "__main__":
    main()
