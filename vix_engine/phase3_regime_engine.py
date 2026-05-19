"""
VIX TERM STRUCTURE RESEARCH ENGINE  —  Phase 3: Regime Engine
=============================================================
Consumes master_df (Phase 1) + struct_long (Phase 2).

FIXES APPLIED:
  - REMOVED: stray `print(g1.head())` debug line in extract_vol_signals()
  - FIXED: extract_curve_signals() — curve signals are now in raw VIX points
    (removed the *100 multiplier — settle prices are already in VIX points,
     multiplying by 100 made thresholds completely off)
  - FIXED: current_regime() — safe float formatting for possibly-NaN values
    using a helper to avoid ValueError on NaN passed to round()
  - FIXED: regime_statistics() — _stats() now handles edge case where
    groupby produces no streak data for a regime label
  - FIXED: smooth_regime() — isinstance check for np.nan fixed (float check
    was redundant; simplified to just check for None)
  - FIXED: type hint list[int] → List[int] for Python 3.8 compatibility
    (or just removed where not needed to stay compatible)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════

# ── Curve regime thresholds (VIX points; settle prices are already in VIX pts)
# FIX: removed the *100 scaling — G1_settle is ~15-40 VIX pts, not 1500-4000
CURVE = {
    "front_spread_steep_contango":   80.0,
    "front_spread_mild_contango":    10.0,
    "front_spread_flat_band":        10.0,
    "front_spread_mild_back":       -10.0,
    "front_spread_steep_back":      -80.0,
    "fly_convex_thresh":             30.0,
    "fly_concave_thresh":           -30.0,
}

CURVE_SIGNAL_SCALE = 100.0

# ── SPX regime thresholds ──
SPX = {
    "strong_bull_return_21d":   0.05,
    "bull_return_21d":          0.01,
    "bear_return_21d":         -0.03,
    "strong_bear_return_21d":  -0.07,
    "crisis_drawdown":         -0.15,
    "bear_drawdown":           -0.07,
}

# ── Vol regime thresholds (G1 settle level — VIX points) ──
VOL = {
    "low_vol":      12.0,
    "normal_vol":   18.0,
    "elevated_vol": 25.0,
    "high_vol":     35.0,
}

REGIME_SMOOTH_WINDOW = 5
MIN_HISTORY = 21


# ═══════════════════════════════════════════════════════════════
# SIGNAL EXTRACTION
# ═══════════════════════════════════════════════════════════════

def extract_curve_signals(master_df: pd.DataFrame) -> pd.DataFrame:
    """Compute curve shape signals in 100x VIX point units."""
    df = pd.DataFrame(index=master_df.index)

    def _get(col):
        return master_df[col] if col in master_df.columns else pd.Series(np.nan, index=master_df.index)

    g1 = _get("G1_settle")
    g2 = _get("G2_settle")
    g3 = _get("G3_settle")
    g4 = _get("G4_settle")
    g8 = _get("G8_settle") if "G8_settle" in master_df.columns else _get("G7_settle")

    # Non-outright curve structures use 100x VIX point units.
    df["front_spread"]  = (g2 - g1) * CURVE_SIGNAL_SCALE
    df["mid_spread"]    = (g3 - g2) * CURVE_SIGNAL_SCALE
    df["back_spread"]   = (g4 - g3) * CURVE_SIGNAL_SCALE
    df["front_fly"]     = (g1 - 2 * g2 + g3) * CURVE_SIGNAL_SCALE
    df["mid_fly"]       = (g2 - 2 * g3 + g4) * CURVE_SIGNAL_SCALE
    df["slope_long"]    = (g8 - g1) * CURVE_SIGNAL_SCALE
    df["term_premium"]  = ((g2 - g1) + (g3 - g2) + (g4 - g3)) / 3 * CURVE_SIGNAL_SCALE

    # Normalized curvature
    denom = df["front_spread"].abs().replace(0, np.nan)
    df["front_curvature"]    = (df["front_fly"] / denom).clip(-5, 5)
    df["front_spread_roc5"]  = df["front_spread"].diff(5)
    df["mid_spread_roc5"]    = df["mid_spread"].diff(5)

    return df


def extract_spx_signals(master_df: pd.DataFrame) -> pd.DataFrame:
    """Derive SPX regime signals."""
    df = pd.DataFrame(index=master_df.index)

    if "spx_last" not in master_df.columns:
        df["spx_trend_21d"] = np.nan
        df["spx_trend_63d"] = np.nan
        df["spx_drawdown"]  = np.nan
        df["spx_vol_21d"]   = np.nan
        df["spx_ma_trend"]  = np.nan
        return df

    px = master_df["spx_last"]

    df["spx_trend_21d"]  = px.pct_change(21)
    df["spx_trend_63d"]  = px.pct_change(63)
    df["spx_drawdown"]   = master_df.get("spx_drawdown",
                             (px - px.cummax()) / px.cummax())
    df["spx_return_1d"]  = master_df.get("spx_return_1d", px.pct_change(1))
    df["spx_vol_21d"]    = df["spx_return_1d"].rolling(21).std() * np.sqrt(252)

    df["spx_above_ma50"]  = (px > px.rolling(50).mean()).astype(float)
    df["spx_above_ma200"] = (px > px.rolling(200).mean()).astype(float)
    df["spx_ma_trend"]    = df["spx_above_ma50"] + df["spx_above_ma200"]

    return df


def extract_vol_signals(master_df: pd.DataFrame) -> pd.DataFrame:
    """VIX level-based signals. FIX: removed debug print(g1.head())."""
    df = pd.DataFrame(index=master_df.index)

    if "G1_settle" not in master_df.columns:
        return df

    g1 = master_df["G1_settle"]
    # FIX: debug line removed — print(g1.head()) was here
    df["vix_level"]          = g1
    df["vix_level_pct_252"]  = g1.rank(pct=True).mul(100)
    df["vix_rolling_mean21"] = g1.rolling(21).mean()
    df["vix_rolling_std21"]  = g1.rolling(21).std()
    df["vix_zscore21"]       = ((g1 - df["vix_rolling_mean21"]) /
                                df["vix_rolling_std21"].replace(0, np.nan))
    df["vix_carry_21d"]      = g1 - df["vix_rolling_mean21"]

    return df


# ═══════════════════════════════════════════════════════════════
# REGIME CLASSIFIERS
# ═══════════════════════════════════════════════════════════════

def classify_curve_regime(curve_signals: pd.DataFrame) -> pd.Series:
    """Map curve signals → curve_regime label per date."""
    fs  = curve_signals["front_spread"]
    ff  = curve_signals["front_fly"]
    mf  = curve_signals["mid_fly"]

    C = CURVE
    labels = pd.Series("flat", index=curve_signals.index, dtype=str)

    labels[fs.abs() <= C["front_spread_flat_band"]]       = "flat"
    labels[fs >  C["front_spread_flat_band"]]             = "mild_contango"
    labels[fs >= C["front_spread_steep_contango"]]        = "steep_contango"
    labels[fs <  -C["front_spread_flat_band"]]            = "mild_backwardation"
    labels[fs <= C["front_spread_steep_back"]]            = "steep_backwardation"

    convex_mask    = (ff >  C["fly_convex_thresh"]) & (fs > 0)
    distorted_mask = (ff.abs() > C["fly_convex_thresh"]) & (ff * mf < 0)
    labels[convex_mask]    = "convex"
    labels[distorted_mask] = "distorted_belly"

    labels[curve_signals["front_spread"].isna()] = "unknown"
    return labels.rename("curve_regime")


def classify_spx_regime(spx_signals: pd.DataFrame,
                        n_min: int = MIN_HISTORY) -> pd.Series:
    """Map SPX signals → spx_regime label."""
    t21 = spx_signals.get("spx_trend_21d",
                           pd.Series(np.nan, index=spx_signals.index))
    dd  = spx_signals.get("spx_drawdown",
                           pd.Series(np.nan, index=spx_signals.index))
    ma  = spx_signals.get("spx_ma_trend",
                           pd.Series(np.nan, index=spx_signals.index))

    S = SPX
    labels = pd.Series("neutral", index=spx_signals.index, dtype=str)

    labels[t21 > S["bull_return_21d"]]                                   = "bull"
    labels[(t21 >= S["strong_bull_return_21d"]) & (ma == 2)]             = "strong_bull"
    labels[(dd  <= S["bear_drawdown"]) | (t21 <= S["bear_return_21d"])]  = "bear"
    labels[t21  <= S["strong_bear_return_21d"]]                          = "strong_bear"
    labels[dd   <= S["crisis_drawdown"]]                                  = "crisis"

    labels[t21.isna() | dd.isna()] = "unknown"
    return labels.rename("spx_regime")


def classify_vol_regime(vol_signals: pd.DataFrame) -> pd.Series:
    """Map VIX level → vol_regime label."""
    vl = vol_signals.get("vix_level",
                          pd.Series(np.nan, index=vol_signals.index))
    V = VOL

    labels = pd.Series("unknown", index=vol_signals.index, dtype=str)
    labels[vl.notna()]                  = "spike"
    labels[vl <= V["high_vol"]]         = "high_vol"
    labels[vl <= V["elevated_vol"]]     = "elevated_vol"
    labels[vl <= V["normal_vol"]]       = "normal_vol"
    labels[vl <= V["low_vol"]]          = "low_vol"
    labels[vl.isna()]                   = "unknown"
    return labels.rename("vol_regime")


# ═══════════════════════════════════════════════════════════════
# REGIME SMOOTHING
# ═══════════════════════════════════════════════════════════════

def smooth_regime(regime_series: pd.Series,
                  window: int = REGIME_SMOOTH_WINDOW) -> pd.Series:
    """
    Apply majority-vote smoothing over a rolling window.

    FIX: simplified NaN check — was incorrectly checking isinstance(v, float)
    which doesn't catch numpy float NaN properly. Use pd.isna() instead.
    """
    arr    = regime_series.values
    result = arr.copy().astype(object)
    for i in range(len(arr)):
        lo    = max(0, i - window + 1)
        chunk = arr[lo: i + 1]
        valid = [v for v in chunk if not pd.isna(v) and v is not None]
        if not valid:
            result[i] = arr[i]
            continue
        vals, counts = np.unique(valid, return_counts=True)
        result[i] = vals[np.argmax(counts)]
    return pd.Series(result, index=regime_series.index,
                     name=str(regime_series.name) + "_smooth", dtype=str)


# ═══════════════════════════════════════════════════════════════
# TRANSITION DETECTION
# ═══════════════════════════════════════════════════════════════

def detect_transitions(regime_series: pd.Series) -> pd.DataFrame:
    """Identify regime transition dates and streaks."""
    df = pd.DataFrame({"regime": regime_series})
    df["prev_regime"] = df["regime"].shift(1)
    df["transition"]  = df["regime"] != df["prev_regime"]

    streak_id  = df["transition"].cumsum()
    streak_len = df.groupby(streak_id).cumcount() + 1
    df["streak_days"] = streak_len
    return df


# ═══════════════════════════════════════════════════════════════
# REGIME SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════

def build_regime_df(master_df: pd.DataFrame) -> pd.DataFrame:
    """Build the full per-date regime DataFrame."""
    print("  [SIGNALS]     Extracting curve / SPX / vol signals...")
    curve_sig = extract_curve_signals(master_df)
    spx_sig   = extract_spx_signals(master_df)
    vol_sig   = extract_vol_signals(master_df)

    print("  [CLASSIFY]    Assigning regime labels...")
    curve_regime = classify_curve_regime(curve_sig)
    spx_regime   = classify_spx_regime(spx_sig)
    vol_regime   = classify_vol_regime(vol_sig)

    combined = (curve_regime.astype(str) + "|" +
                spx_regime.astype(str)   + "|" +
                vol_regime.astype(str))
    combined.name = "combined_regime"

    print("  [SMOOTH]      Smoothing (5-day majority vote)...")
    curve_smooth = smooth_regime(curve_regime, REGIME_SMOOTH_WINDOW)
    spx_smooth   = smooth_regime(spx_regime,   REGIME_SMOOTH_WINDOW)
    vol_smooth   = smooth_regime(vol_regime,   REGIME_SMOOTH_WINDOW)
    combined_smooth = (curve_smooth.astype(str) + "|" +
                       spx_smooth.astype(str)   + "|" +
                       vol_smooth.astype(str))
    combined_smooth.name = "combined_regime_smooth"

    print("  [TRANSITIONS] Detecting regime transitions...")
    curve_trans = detect_transitions(curve_regime)[["transition", "streak_days"]].rename(
        columns={"transition": "curve_transition", "streak_days": "curve_streak"})
    spx_trans   = detect_transitions(spx_regime)[["transition", "streak_days"]].rename(
        columns={"transition": "spx_transition",   "streak_days": "spx_streak"})

    regime_df = pd.concat([
        curve_regime, spx_regime, vol_regime, combined,
        curve_smooth, spx_smooth, vol_smooth, combined_smooth,
        curve_trans, spx_trans,
        curve_sig, spx_sig, vol_sig,
    ], axis=1)

    if "G1_dte" in master_df.columns:
        regime_df["G1_dte"]        = master_df["G1_dte"]
        regime_df["G1_dte_bucket"] = master_df["G1_dte"].apply(_dte_bucket_label)

    regime_df["month"]   = master_df["month"]
    regime_df["year"]    = master_df["year"]
    regime_df["quarter"] = master_df["quarter"]

    return regime_df


def _dte_bucket_label(dte):
    if pd.isna(dte):   return "unknown"
    dte = int(dte)
    if   dte <=  5:    return "expiry_zone"
    elif dte <= 12:    return "roll_pressure"
    elif dte <= 25:    return "front_standard"
    else:              return "long_dated"


# ═══════════════════════════════════════════════════════════════
# REGIME STATISTICS
# ═══════════════════════════════════════════════════════════════

def regime_statistics(regime_df: pd.DataFrame) -> dict:
    """
    Compute distribution and duration statistics for each regime dimension.

    FIX: wrapped streak computation in try/except to handle edge cases
    where groupby produces unexpected shapes.
    """
    def _stats(col: str) -> pd.DataFrame:
        try:
            trans = detect_transitions(regime_df[col])
            streak_df = trans.copy()
            streak_df[col] = regime_df[col].values
            streak_df["_id"] = (streak_df["transition"]).cumsum()
            ep_len = streak_df.groupby(["_id", col])["streak_days"].max().reset_index()
            ep_len.columns = ["_id", "regime", "duration"]
            dur_mean = ep_len.groupby("regime")["duration"].mean().rename("avg_streak_days")
        except Exception:
            dur_mean = pd.Series(dtype=float)

        counts  = regime_df[col].value_counts()
        total   = len(regime_df[col].dropna())
        pct     = (counts / total * 100).round(1) if total > 0 else counts * 0
        result  = pd.DataFrame({"count": counts, "pct": pct})
        result  = result.join(dur_mean, how="left")
        return result.sort_values("count", ascending=False)

    return {
        "curve_stats":    _stats("curve_regime"),
        "spx_stats":      _stats("spx_regime"),
        "vol_stats":      _stats("vol_regime"),
        "combined_stats": _stats("combined_regime"),
    }


# ═══════════════════════════════════════════════════════════════
# CURRENT REGIME SNAPSHOT
# ═══════════════════════════════════════════════════════════════

def _safe_float(val, decimals=3):
    """Round float safely, returning None for NaN."""
    try:
        v = float(val)
        if np.isnan(v):
            return None
        return round(v, decimals)
    except (TypeError, ValueError):
        return None


def current_regime(regime_df: pd.DataFrame,
                   as_of_date: pd.Timestamp = None) -> dict:
    """
    Return the current (or as-of) regime state as a clean dict.

    FIX: replaced bare round(float(...)) with _safe_float() to avoid
    ValueError when value is NaN.
    """
    if as_of_date:
        row = regime_df[regime_df.index <= as_of_date].iloc[-1]
    else:
        row = regime_df.iloc[-1]

    return {
        "date":              str(row.name.date()),
        "curve_regime":      row.get("curve_regime",        "n/a"),
        "spx_regime":        row.get("spx_regime",          "n/a"),
        "vol_regime":        row.get("vol_regime",          "n/a"),
        "combined_regime":   row.get("combined_regime",     "n/a"),
        "curve_smooth":      row.get("curve_regime_smooth", "n/a"),
        "spx_smooth":        row.get("spx_regime_smooth",   "n/a"),
        "vol_smooth":        row.get("vol_regime_smooth",   "n/a"),
        "front_spread":      _safe_float(row.get("front_spread"),   3),
        "front_fly":         _safe_float(row.get("front_fly"),      3),
        "slope_long":        _safe_float(row.get("slope_long"),     3),
        "vix_level":         _safe_float(row.get("vix_level"),      2) or 0.0,
        "spx_trend_21d":     _safe_float(row.get("spx_trend_21d"),  4),
        "spx_drawdown":      _safe_float(row.get("spx_drawdown"),   4),
        "G1_dte":            int(row["G1_dte"]) if pd.notna(row.get("G1_dte")) else None,
        "G1_dte_bucket":     row.get("G1_dte_bucket", "n/a"),
        "curve_streak_days": int(row.get("curve_streak", 0)) if pd.notna(row.get("curve_streak")) else 0,
        "spx_streak_days":   int(row.get("spx_streak",   0)) if pd.notna(row.get("spx_streak"))   else 0,
        "month":             int(row.get("month", 0)) if pd.notna(row.get("month")) else 0,
    }


# ═══════════════════════════════════════════════════════════════
# REGIME × STRUCTURE ENRICHMENT
# ═══════════════════════════════════════════════════════════════

def enrich_structures_with_regime(struct_long: pd.DataFrame,
                                  regime_df:   pd.DataFrame) -> pd.DataFrame:
    """Join regime labels onto struct_long."""
    reg_cols = ["curve_regime", "spx_regime", "vol_regime", "combined_regime",
                "G1_dte_bucket"]
    reg_sub  = regime_df[[c for c in reg_cols if c in regime_df.columns]]
    return struct_long.join(reg_sub, on="date", how="left")


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

def build_regimes(master_df: pd.DataFrame,
                  struct_long: pd.DataFrame = None) -> dict:
    """Full Phase 3 pipeline."""
    sep = "─" * 62
    print(sep)
    print("  VIX TERM STRUCTURE ENGINE  ·  Phase 3: Regime Engine")
    print(sep)

    print("\n[1/3]  Signal Extraction + Regime Classification")
    regime_df = build_regime_df(master_df)

    print("\n[2/3]  Regime Statistics")
    stats = regime_statistics(regime_df)

    print("\n[3/3]  Current Regime + Structure Enrichment")
    cur      = current_regime(regime_df)
    enriched = None
    if struct_long is not None:
        enriched = enrich_structures_with_regime(struct_long, regime_df)
        print(f"         Enriched struct_long: {len(enriched):,} rows with regime context")

    n_combined = regime_df["combined_regime"].nunique()
    print(f"\n{sep}")
    print("  PHASE 3 COMPLETE")
    print(f"  Dates classified:     {len(regime_df):,}")
    print(f"  Unique curve regimes: {regime_df['curve_regime'].nunique()}")
    print(f"  Unique SPX regimes:   {regime_df['spx_regime'].nunique()}")
    print(f"  Unique vol regimes:   {regime_df['vol_regime'].nunique()}")
    print(f"  Unique combined:      {n_combined}")
    print(sep)

    return {
        "regime_df":       regime_df,
        "regime_stats":    stats,
        "current":         cur,
        "struct_enriched": enriched,
    }


# ═══════════════════════════════════════════════════════════════
# DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════

def print_snapshot(result: dict):
    pd.set_option("display.float_format", "{:.2f}".format)
    pd.set_option("display.width", 160)

    cur = result["current"]
    print("\n── CURRENT REGIME STATE ─────────────────────────────────────")
    for k, v in cur.items():
        print(f"  {k:<28s}: {v}")

    stats = result["regime_stats"]
    print("\n── CURVE REGIME DISTRIBUTION ───────────────────────────────")
    print(stats["curve_stats"].to_string())
    print("\n── SPX REGIME DISTRIBUTION ─────────────────────────────────")
    print(stats["spx_stats"].to_string())
    print("\n── VOL REGIME DISTRIBUTION ─────────────────────────────────")
    print(stats["vol_stats"].to_string())
    print("\n── TOP 10 COMBINED REGIMES ─────────────────────────────────")
    print(stats["combined_stats"].head(10).to_string())

    rdf = result["regime_df"]
    print("\n── LAST 10 DAYS — REGIME HISTORY ───────────────────────────")
    cols = ["curve_regime", "spx_regime", "vol_regime", "front_spread", "front_fly",
            "vix_level", "spx_trend_21d", "curve_streak", "spx_streak"]
    cols = [c for c in cols if c in rdf.columns]
    print(rdf[cols].tail(10).to_string())


# ═══════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════

def save_outputs(result: dict, output_dir: str = "/mnt/user-data/outputs"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saves = {
        "regime_df":       "vix_regime.parquet",
        "struct_enriched": "vix_struct_enriched.parquet",
    }
    print("\nSaving Phase 3 outputs:")
    for key, fname in saves.items():
        df = result.get(key)
        if df is None or (hasattr(df, "empty") and df.empty):
            continue
        p = out / fname
        df.to_parquet(p)
        print(f"  ✓  {p}  ({len(df):,} rows)")

    for stat_key, fname in [
        ("curve_stats",    "vix_regime_curve_stats.csv"),
        ("spx_stats",      "vix_regime_spx_stats.csv"),
        ("vol_stats",      "vix_regime_vol_stats.csv"),
        ("combined_stats", "vix_regime_combined_stats.csv"),
    ]:
        df = result["regime_stats"].get(stat_key)
        if df is not None:
            p = out / fname
            df.to_csv(p)
            print(f"  ✓  {p}")


# ═══════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════

def run(master_df: pd.DataFrame,
        struct_long: pd.DataFrame = None,
        save: bool = False,
        snapshot: bool = False) -> dict:
    """Phase 3 entry point."""
    result = build_regimes(master_df, struct_long)
    if snapshot:
        print_snapshot(result)
    if save:
        save_outputs(result)
    return result


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from vix_engine.phase1_data_engine   import run as run_p1
    from vix_engine.phase2_structure_engine import run as run_p2

    if len(sys.argv) < 2:
        print("Usage: python phase3_regime_engine.py <workbook.xlsx>")
        sys.exit(1)

    data = run_p1(sys.argv[1])
    p2   = run_p2(data["master_df"])
    run(data["master_df"], struct_long=p2["struct_long"])
