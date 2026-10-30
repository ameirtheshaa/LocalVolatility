"""Per-figure macro registries.

Each module pfnumbers/<key>.py defines (the package is NOT called `numbers`: that name
would shadow the standard-library module numpy imports)

    ENTRIES = [dict(macro="PFDaxSpikeMin", path="per_tau.0.spike_ratio", fmt="{:.1f}",
                    desc="smallest raw-FD spike ratio over maturities"), ...]

`macro` is letters only and starts with "PF"; `path` is a dot-path into the meta dict of
data/<key>.json (an entry may carry its own `key="other_data_key"` to read data/other_data_key.json
instead, and `kind="text"` with `fmt="date"` for a caption-text date).  Per-maturity data are LISTS in
manifest.TAUS order, indexed by integers (e.g. "per_tau.2.spike_ratio" for tau = 0.373) -- never float
keys, whose dots would be ambiguous.
`fmt` is a full str.format string (e.g. "{:.2f}", "{:+.2f}", "{:d}", "{:,.0f}") or one of
"sci1"/"sci2" (mantissa digits; make_numbers.py typesets a\\times10^{b}).  Values carry NO
percent sign: write \\PFxxx\\% in LaTeX.  make_numbers.py wraps every value in \\ensuremath{}
so negative numbers get a true minus sign.  make_numbers.py collects every module's ENTRIES and
writes out/paper_numbers.{tex,json}.
"""
