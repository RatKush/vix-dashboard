"""
VIX TERM STRUCTURE RESEARCH ENGINE  —  Phase 2: Structure Engine
=================================================================
Consumes master_df from Phase 1.

FIXES APPLIED:
  - Non-outright structures are reported in 100x VIX point units.
  - compute_structures: explicit check that master_df has DatetimeIndex before
    using master_df.index as "date" column source
  - _rolling_percentile: added explicit float cast to avoid numpy int comparison
  - add_richness: guard against missing pct_col gracefully
  - RICHNESS_THRESHOLDS: added "very_rich"/"very_cheap" used by dashboard
  - classify_richness: updated to match dashboard's richness colour keys
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# STRUCTURE DEFINITIONS
# ═══════════════════════════════════════════════════════════════

# FIX: weights are plain coefficients — do NOT multiply settle prices by 100.
# The original code used +100/-100 etc., which inflated all structure values
# by 100x relative to the raw settle price series and broke percentile calcs.
# Coefficients stay plain; non-outright scale is applied after summing.
STRUCTURE_TYPES = {
    "SPREAD":   [+1, -1],           # 2-leg: Gi+1 - Gi
    "FLY":      [+1, -2, +1],       # 3-leg butterfly
    "RATIO_12": [+1, -3, +2],       # 1:2 ratio spread
    "RATIO_23": [+2, -5, +3],       # 2:3 ratio spread
}

NON_OUTRIGHT_SCALE = 100.0

ROLLING_WINDOWS = {
    "1y": 252,
    "3y": 756,
    "5y": 1260,
}

ROC_WINDOWS = [1, 5, 21]


# ═══════════════════════════════════════════════════════════════
# STRUCTURE GENERATION
# ═══════════════════════════════════════════════════════════════

def _settle_col(g: int) -> str:
    return f"G{g}_settle"


def _dte_col(g: int) -> str:
    return f"G{g}_dte"


def _build_structure_name(stype: str, legs: list) -> str:
    """e.g. 'SPREAD_G1G2', 'FLY_G2G3G4'"""
    return f"{stype}_" + "".join(f"G{g}" for g in legs)


def _structure_scale(stype: str) -> float:
    return 1.0 if stype == "OUTRIGHT" else NON_OUTRIGHT_SCALE


def _dte_bucket_label(dte):
    if pd.isna(dte):
        return "unknown"
    dte = int(dte)
    if   dte <=  5:  return "expiry_zone"
    elif dte <= 12:  return "roll_pressure"
    elif dte <= 25:  return "front_standard"
    else:            return "long_dated"


def compute_structures(master_df: pd.DataFrame,
                       max_generics: int = 9) -> pd.DataFrame:
    """
    Generate all rolling structure series from master_df.

    FIX: master_df must be date-indexed; guard added. Values computed as
    plain VIX-point differences (no 100x multiplier).
    """
    print("  [STRUCTURES] Computing all structure values...")

    # Ensure we have a date index
    if not isinstance(master_df.index, pd.DatetimeIndex):
        raise ValueError("master_df must have a DatetimeIndex")

    settle_cols = {g: _settle_col(g) for g in range(1, max_generics + 1)
                   if _settle_col(g) in master_df.columns}
    dte_cols    = {g: _dte_col(g)    for g in range(1, max_generics + 1)
                   if _dte_col(g)    in master_df.columns}
    available   = sorted(settle_cols.keys())
    n           = len(available)

    records = []

    for stype, weights in STRUCTURE_TYPES.items():
        n_legs = len(weights)
        if n < n_legs:
            continue

        for start_idx in range(n - n_legs + 1):
            legs = available[start_idx: start_idx + n_legs]

            if not all(_settle_col(g) in master_df.columns for g in legs):
                continue

            # Outrights stay in VIX points. Spreads, flies, and ratios use
            # 100x VIX point units everywhere downstream.
            values = sum(w * master_df[_settle_col(g)] for w, g in zip(weights, legs))
            values = values * _structure_scale(stype)

            g_front     = legs[0]
            g_front_dte = master_df.get(_dte_col(g_front),
                                        pd.Series(np.nan, index=master_df.index))

            name = _build_structure_name(stype, legs)

            df_s = pd.DataFrame({
                "date":           master_df.index,
                "structure_type": stype,
                "legs":           str(legs),
                "name":           name,
                "value":          values.values,
                "g_front":        g_front,
                "g_front_dte":    g_front_dte.values,
                "month":          master_df["month"].values,
                "year":           master_df["year"].values,
                "quarter":        master_df["quarter"].values,
            })
            records.append(df_s)

    if not records:
        raise ValueError("No structures computed — check max_generics vs available generics.")

    df = pd.concat(records, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["g_front_dte_bucket"] = df["g_front_dte"].apply(_dte_bucket_label)

    print(f"         {df.name.nunique()} structures x {df.date.nunique()} dates "
          f"= {len(df):,} rows")
    return df


# ═══════════════════════════════════════════════════════════════
# METRICS ENGINE
# ═══════════════════════════════════════════════════════════════

def _rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """Rolling percentile rank (0-100) of current value within lookback."""
    def _pct(arr):
        if len(arr) < 2:
            return np.nan
        cur   = float(arr[-1])
        hist  = arr[:-1].astype(float)
        valid = hist[~np.isnan(hist)]
        if len(valid) == 0:
            return np.nan
        return float(np.sum(valid <= cur) / len(valid) * 100)
    return series.rolling(window, min_periods=max(10, window // 10)).apply(_pct, raw=True)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mu  = series.rolling(window, min_periods=max(10, window // 10)).mean()
    std = series.rolling(window, min_periods=max(10, window // 10)).std()
    return (series - mu) / std.replace(0, np.nan)


def compute_rolling_metrics(struct_df: pd.DataFrame) -> pd.DataFrame:
    """Compute all rolling metrics for every structure series."""
    print("  [METRICS]    Rolling percentiles + z-scores + ROC...")
    results = []

    for name, grp in struct_df.groupby("name", sort=False):
        grp = grp.sort_values("date").copy()
        s   = grp["value"]

        for label, window in ROLLING_WINDOWS.items():
            grp[f"pct_{label}"]    = _rolling_percentile(s, window)
            grp[f"zscore_{label}"] = _rolling_zscore(s, window)

        for w in ROC_WINDOWS:
            grp[f"roc_{w}d"] = s.diff(w)

        results.append(grp)

    df = pd.concat(results, ignore_index=True)
    df = df.sort_values(["name", "date"]).reset_index(drop=True)
    print(f"         Done. {len(df):,} rows with metrics")
    return df


# ═══════════════════════════════════════════════════════════════
# SEASONAL PERCENTILE ENGINE
# ═══════════════════════════════════════════════════════════════

def compute_seasonal_percentiles(struct_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add conditional percentile columns using only historical data.

    FIX: values cast to float explicitly before np.isnan to handle
    object-typed arrays from mixed groupby results.
    """
    print("  [SEASONAL]   Computing conditional percentiles...")

    df = struct_df.sort_values(["name", "date"]).copy()

    def conditional_pct(group_keys: list) -> pd.Series:
        """For each row, percentile of value vs all prior rows in same group."""
        out = pd.Series(np.nan, index=df.index, dtype=float)

        for keys, subgrp in df.groupby(group_keys, sort=False):
            subgrp = subgrp.sort_values("date")
            vals   = subgrp["value"].values.astype(float)
            idx    = subgrp.index

            pcts = []
            for i in range(len(vals)):
                if i == 0:
                    pcts.append(np.nan)
                    continue
                cur   = vals[i]
                hist  = vals[:i]
                valid = hist[~np.isnan(hist)]
                if len(valid) == 0:
                    pcts.append(np.nan)
                else:
                    pcts.append(float(np.sum(valid <= cur) / len(valid) * 100))
            out.loc[idx] = pcts
        return out

    df["pct_seasonal_month"] = conditional_pct(["name", "month"])
    df["pct_dte_bucket"]     = conditional_pct(["name", "g_front_dte_bucket"])
    df["pct_seasonal_joint"] = conditional_pct(["name", "month", "g_front_dte_bucket"])

    print("         Done.")
    return df


# ═══════════════════════════════════════════════════════════════
# WIDE PIVOT
# ═══════════════════════════════════════════════════════════════

def build_structure_wide(struct_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot structure_df to date-indexed wide format."""
    print("  [WIDE]       Pivoting structures to wide format...")

    metric_cols = [
        "value",
        "pct_1y", "pct_3y", "pct_5y",
        "zscore_1y", "zscore_3y", "zscore_5y",
        "roc_1d", "roc_5d", "roc_21d",
        "pct_seasonal_month", "pct_dte_bucket", "pct_seasonal_joint",
    ]
    metric_cols = [c for c in metric_cols if c in struct_df.columns]

    frames = []
    for metric in metric_cols:
        pt = struct_df.pivot_table(
            index="date", columns="name", values=metric, aggfunc="first"
        )
        pt.columns = [f"{c}_{metric}" for c in pt.columns]
        frames.append(pt)

    wide = pd.concat(frames, axis=1).sort_index()
    print(f"         {len(wide)} dates x {len(wide.columns)} columns")
    return wide


# ═══════════════════════════════════════════════════════════════
# CURRENT STRUCTURE SNAPSHOT
# ═══════════════════════════════════════════════════════════════

def current_snapshot(struct_df: pd.DataFrame,
                     as_of_date: pd.Timestamp = None) -> pd.DataFrame:
    """Return the most recent row for every structure with all metrics."""
    if as_of_date:
        sub = struct_df[struct_df["date"] <= as_of_date]
    else:
        sub = struct_df

    latest = (sub.sort_values("date")
                 .groupby("name", sort=False)
                 .last()
                 .reset_index())

    col_order = ["name", "structure_type", "legs", "date", "value",
                 "pct_1y", "pct_3y", "pct_5y",
                 "zscore_1y", "zscore_3y", "zscore_5y",
                 "roc_1d", "roc_5d", "roc_21d",
                 "pct_seasonal_month", "pct_dte_bucket", "pct_seasonal_joint",
                 "g_front", "g_front_dte", "g_front_dte_bucket"]
    col_order = [c for c in col_order if c in latest.columns]
    return latest[col_order].sort_values(["structure_type", "legs"])


# ═══════════════════════════════════════════════════════════════
# RICHNESS / CHEAPNESS CLASSIFICATION
# ═══════════════════════════════════════════════════════════════

# FIX: added very_rich / very_cheap labels to match dashboard colour keys
RICHNESS_THRESHOLDS = [
    ("very_rich",    80, 100),
    ("rich",         65,  80),
    ("neutral",      35,  65),
    ("cheap",        20,  35),
    ("very_cheap",    0,  20),
]


def classify_richness(pct) -> str:
    """Map a 0-100 percentile to a richness label."""
    if pct is None or (isinstance(pct, float) and np.isnan(pct)):
        return "unknown"
    pct = float(pct)
    for label, lo, hi in RICHNESS_THRESHOLDS:
        if lo <= pct <= hi:
            return label
    return "unknown"


def add_richness(snap: pd.DataFrame,
                 pct_col: str = "pct_3y") -> pd.DataFrame:
    """Add richness/cheapness label to a snapshot DataFrame."""
    snap = snap.copy()
    if pct_col in snap.columns:
        snap["richness"] = snap[pct_col].apply(classify_richness)
    else:
        snap["richness"] = "unknown"
    return snap


# ═══════════════════════════════════════════════════════════════
# STRUCTURE SCANNER
# ═══════════════════════════════════════════════════════════════

def scan_extremes(snap: pd.DataFrame,
                  pct_col: str = "pct_3y",
                  rich_thresh: float = 80.0,
                  cheap_thresh: float = 20.0) -> dict:
    """Identify structures currently at extreme rich/cheap levels."""
    if pct_col not in snap.columns:
        return {"rich": pd.DataFrame(), "cheap": pd.DataFrame()}
    rich  = snap[snap[pct_col] >= rich_thresh].copy()
    cheap = snap[snap[pct_col] <= cheap_thresh].copy()
    rich  = rich.sort_values(pct_col, ascending=False)
    cheap = cheap.sort_values(pct_col, ascending=True)
    return {"rich": rich, "cheap": cheap}


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

def build_structures(master_df: pd.DataFrame,
                     max_generics: int = 9) -> dict:
    """Full Phase 2 pipeline."""
    sep = "─" * 62
    print(sep)
    print("  VIX TERM STRUCTURE ENGINE  ·  Phase 2: Structure Engine")
    print(sep)

    print("\n[1/4]  Structure Value Computation")
    struct_df = compute_structures(master_df, max_generics)

    print("\n[2/4]  Rolling Metrics (percentiles, z-scores, ROC)")
    struct_df = compute_rolling_metrics(struct_df)

    print("\n[3/4]  Seasonal & DTE-Conditional Percentiles")
    struct_df = compute_seasonal_percentiles(struct_df)

    print("\n[4/4]  Wide Pivot + Snapshot")
    struct_wide = build_structure_wide(struct_df)
    snap        = current_snapshot(struct_df)
    snap        = add_richness(snap)
    extremes    = scan_extremes(snap)

    n_rich  = len(extremes["rich"])
    n_cheap = len(extremes["cheap"])
    print(f"\n{sep}")
    print("  PHASE 2 COMPLETE")
    print(f"  Structures:  {struct_df.name.nunique()}")
    print(f"  Dates:       {struct_df.date.nunique()}")
    print(f"  Total rows:  {len(struct_df):,}")
    print(f"  Wide cols:   {len(struct_wide.columns)}")
    print(f"  Rich (≥80th): {n_rich}   Cheap (≤20th): {n_cheap}")
    print(sep)

    return {
        "struct_long": struct_df,
        "struct_wide": struct_wide,
        "snapshot":    snap,
        "extremes":    extremes,
    }


# ═══════════════════════════════════════════════════════════════
# DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════

def print_snapshot(result: dict):
    pd.set_option("display.float_format", "{:.2f}".format)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)

    snap = result["snapshot"]
    disp_cols = ["name", "value", "pct_1y", "pct_3y", "pct_5y",
                 "zscore_1y", "roc_1d", "roc_5d",
                 "pct_seasonal_month", "pct_dte_bucket", "richness"]
    disp_cols = [c for c in disp_cols if c in snap.columns]

    print("\n── CURRENT STRUCTURE SNAPSHOT ──────────────────────────────")
    print(snap[disp_cols].to_string(index=False))

    extremes = result["extremes"]
    ecols = ["name", "value", "pct_3y", "zscore_1y", "richness"]

    print("\n── RICH STRUCTURES (≥80th pct_3y) ──────────────────────────")
    if extremes["rich"].empty:
        print("  (none)")
    else:
        ecols2 = [c for c in ecols if c in extremes["rich"].columns]
        print(extremes["rich"][ecols2].to_string(index=False))

    print("\n── CHEAP STRUCTURES (≤20th pct_3y) ─────────────────────────")
    if extremes["cheap"].empty:
        print("  (none)")
    else:
        ecols2 = [c for c in ecols if c in extremes["cheap"].columns]
        print(extremes["cheap"][ecols2].to_string(index=False))


# ═══════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════

def save_outputs(result: dict, output_dir: str = "/mnt/user-data/outputs"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saves = {
        "struct_long": "vix_struct_long.parquet",
        "struct_wide": "vix_struct_wide.parquet",
        "snapshot":    "vix_struct_snapshot.csv",
    }
    print("\nSaving Phase 2 outputs:")
    for key, fname in saves.items():
        df = result.get(key)
        if df is None or df.empty:
            continue
        p = out / fname
        if fname.endswith(".parquet"):
            df.to_parquet(p)
        else:
            df.to_csv(p, index=False)
        print(f"  ✓  {p}  ({len(df):,} rows)")


# ═══════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════

def run(master_df: pd.DataFrame,
        max_generics: int = 9,
        save: bool = False,
        snapshot: bool = False) -> dict:
    """Phase 2 entry point."""
    result = build_structures(master_df, max_generics)
    if snapshot:
        print_snapshot(result)
    if save:
        save_outputs(result)
    return result


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from vix_engine.phase1_data_engine import run as run_p1

    if len(sys.argv) < 2:
        print("Usage: python phase2_structure_engine.py <workbook.xlsx>")
        sys.exit(1)

    data   = run_p1(sys.argv[1])
    result = run(data["master_df"])
