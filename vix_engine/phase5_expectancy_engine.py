"""
VIX TERM STRUCTURE RESEARCH ENGINE  —  Phase 5: Expectancy Engine
==================================================================
Consumes struct_enriched (P2+P3) and analog outputs (P4).

For every structure × condition combination, computes:

  CONDITIONAL EXPECTANCY
  ──────────────────────
  Given the current percentile bucket, regime, DTE bucket and seasonal
  state of a structure, what has historically followed over 5/10/21d?

  Conditions stacked (from least to most specific):
    1. Unconditional          — all history for this structure
    2. Percentile bucket      — rich / neutral / cheap tercile
    3. Regime-conditional     — given current curve + SPX regime
    4. DTE-conditional        — given G1 DTE bucket
    5. Seasonal               — given calendar month
    6. Full joint             — percentile × regime × DTE × month

  FORWARD STATISTICS (per condition × window)
  ────────────────────────────────────────────
    mean_move       average value change over window
    median_move     median value change
    hit_ratio       % of cases where move was in dominant direction
    pos_ratio       % of cases where move was positive
    win_rate        % of cases better than unconditional mean
    mean_abs        average absolute move
    p10 / p25       10th / 25th percentile of forward distribution
    p75 / p90       75th / 90th percentile of forward distribution
    n_obs           sample size
    confidence      low / medium / high based on n_obs

  TRADE BIAS ENGINE
  ─────────────────
  Synthesizes all expectancy layers into:
    direction       LONG / SHORT / NEUTRAL
    conviction      high / medium / low
    expected_move   weighted average expected forward change
    hit_ratio       across conditions
    regime_aligned  bool — does current regime historically favour this direction
    best_window     which forward window has the strongest signal

  SIGNAL RANKING
  ──────────────
  Rank all structures by composite signal strength so the
  highest-conviction trades surface at the top.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════

FORWARD_WINDOWS   = [5, 10, 21]          # trading days
MIN_OBS_LOW       = 10                   # minimum sample for any statistic
MIN_OBS_MEDIUM    = 25
MIN_OBS_HIGH      = 50

# Percentile buckets (based on pct_3y column)
PCT_BINS   = [0, 20, 40, 60, 80, 100]
PCT_LABELS = ["very_cheap", "cheap", "neutral", "rich", "very_rich"]

# Conviction thresholds
HIT_RATIO_HIGH   = 0.65
HIT_RATIO_MEDIUM = 0.55
ZSCORE_STRONG    = 1.5
ZSCORE_MODERATE  = 0.8


# ═══════════════════════════════════════════════════════════════
# FORWARD RETURN BUILDER
# ═══════════════════════════════════════════════════════════════

def attach_forward_returns(struct_enriched: pd.DataFrame,
                           struct_wide:     pd.DataFrame = None,
                           windows:         list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    For every row in struct_enriched, attach the realized forward
    change in that structure's value over each window.

    Returns struct_enriched with added columns:
      fwd_{w}d_chg   — structure value change over next w trading days
      fwd_{w}d_dir   — sign of that change (+1 / -1 / 0)

    Note: struct_wide is accepted for API compatibility but not used;
    forward returns are computed directly from struct_enriched value series.
    """
    print("  [FWD_RETURNS]  Attaching forward returns to all structures...")

    df = struct_enriched.copy()
    df = df.sort_values(["name", "date"]).reset_index(drop=True)

    for w in windows:
        chg_col = f"fwd_{w}d_chg"
        dir_col = f"fwd_{w}d_dir"
        df[chg_col] = np.nan
        df[dir_col] = np.nan

    # Process each structure series independently
    for struct_name, grp in df.groupby("name", sort=False):
        grp_sorted = grp.sort_values("date")
        vals  = grp_sorted["value"].values
        idx   = grp_sorted.index

        for w in windows:
            chg_col = f"fwd_{w}d_chg"
            dir_col = f"fwd_{w}d_dir"
            n = len(vals)
            fwd_chg = np.full(n, np.nan)
            for i in range(n - w):
                fwd_chg[i] = vals[i + w] - vals[i]
            df.loc[idx, chg_col] = fwd_chg
            df.loc[idx, dir_col] = np.sign(fwd_chg)

    # Drop rows where forward returns can't be computed (last w rows)
    # Keep them but NaN forward cols — filtered during stats computation
    n_valid = df[f"fwd_{FORWARD_WINDOWS[0]}d_chg"].notna().sum()
    print(f"         {len(df):,} rows; {n_valid:,} have forward data")
    return df


# ═══════════════════════════════════════════════════════════════
# BUCKET ASSIGNMENT
# ═══════════════════════════════════════════════════════════════

def assign_pct_bucket(df: pd.DataFrame, pct_col: str = "pct_3y") -> pd.DataFrame:
    """Assign percentile bucket label based on pct_col."""
    df = df.copy()
    df["pct_bucket"] = pd.cut(
        df[pct_col], bins=PCT_BINS, labels=PCT_LABELS,
        include_lowest=True
    ).astype(str)
    df.loc[df[pct_col].isna(), "pct_bucket"] = "unknown"
    return df


# ═══════════════════════════════════════════════════════════════
# CORE STATISTICS FUNCTION
# ═══════════════════════════════════════════════════════════════

def _compute_stats(fwd_series: pd.Series, window: int) -> dict:
    """
    Compute full distribution statistics for a forward return series.
    """
    vals = fwd_series.dropna().values
    n    = len(vals)

    if n < MIN_OBS_LOW:
        return {"n_obs": n, "confidence": "insufficient"}

    pos   = vals[vals > 0]
    neg   = vals[vals < 0]
    dominant_dir = "positive" if len(pos) >= len(neg) else "negative"
    hit   = len(pos) / n if dominant_dir == "positive" else len(neg) / n

    confidence = ("high"   if n >= MIN_OBS_HIGH   else
                  "medium" if n >= MIN_OBS_MEDIUM  else "low")

    return {
        "n_obs":        n,
        "confidence":   confidence,
        "mean_move":    round(float(np.mean(vals)),    4),
        "median_move":  round(float(np.median(vals)),  4),
        "mean_abs":     round(float(np.mean(np.abs(vals))), 4),
        "std_move":     round(float(np.std(vals)),     4),
        "pos_ratio":    round(float(len(pos) / n),     4),
        "hit_ratio":    round(float(hit),              4),
        "dominant_dir": dominant_dir,
        "p10":          round(float(np.percentile(vals, 10)), 4),
        "p25":          round(float(np.percentile(vals, 25)), 4),
        "p75":          round(float(np.percentile(vals, 75)), 4),
        "p90":          round(float(np.percentile(vals, 90)), 4),
        "window":       window,
    }


# ═══════════════════════════════════════════════════════════════
# EXPECTANCY TABLES
# ═══════════════════════════════════════════════════════════════

def compute_unconditional(df: pd.DataFrame,
                          windows: list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Unconditional forward statistics per structure per window.
    Baseline: all historical observations.
    """
    rows = []
    for struct_name, grp in df.groupby("name"):
        for w in windows:
            col  = f"fwd_{w}d_chg"
            stat = _compute_stats(grp[col], w)
            rows.append({"name": struct_name, "condition": "unconditional",
                         "condition_value": "all", **stat})
    return pd.DataFrame(rows)


def compute_percentile_conditional(df: pd.DataFrame,
                                   windows: list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Forward statistics conditioned on percentile bucket.
    e.g. 'When SPREAD_G1G2 is in the very_rich bucket, what follows?'
    """
    rows = []
    for (struct_name, bucket), grp in df.groupby(["name", "pct_bucket"]):
        for w in windows:
            stat = _compute_stats(grp[f"fwd_{w}d_chg"], w)
            rows.append({"name": struct_name, "condition": "pct_bucket",
                         "condition_value": bucket, **stat})
    return pd.DataFrame(rows)


def compute_regime_conditional(df: pd.DataFrame,
                               regime_col: str    = "combined_regime",
                               windows:    list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Forward statistics conditioned on regime label.
    """
    rows = []
    for (struct_name, regime), grp in df.groupby(["name", regime_col]):
        for w in windows:
            stat = _compute_stats(grp[f"fwd_{w}d_chg"], w)
            rows.append({"name": struct_name, "condition": regime_col,
                         "condition_value": regime, **stat})
    return pd.DataFrame(rows)


def compute_dte_conditional(df: pd.DataFrame,
                            windows: list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Forward statistics conditioned on G1 DTE bucket.
    """
    rows = []
    for (struct_name, bucket), grp in df.groupby(["name", "G1_dte_bucket"]):
        for w in windows:
            stat = _compute_stats(grp[f"fwd_{w}d_chg"], w)
            rows.append({"name": struct_name, "condition": "G1_dte_bucket",
                         "condition_value": bucket, **stat})
    return pd.DataFrame(rows)


def compute_seasonal_conditional(df: pd.DataFrame,
                                 windows: list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Forward statistics conditioned on calendar month.
    """
    rows = []
    for (struct_name, month), grp in df.groupby(["name", "month"]):
        for w in windows:
            stat = _compute_stats(grp[f"fwd_{w}d_chg"], w)
            rows.append({"name": struct_name, "condition": "month",
                         "condition_value": int(month), **stat})
    return pd.DataFrame(rows)


def compute_joint_conditional(df: pd.DataFrame,
                              windows: list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Full joint condition: pct_bucket × curve_regime × spx_regime × G1_dte_bucket.
    Most specific — fewest observations but highest relevance.
    """
    rows = []
    group_cols = ["name", "pct_bucket", "curve_regime", "spx_regime", "G1_dte_bucket"]
    group_cols = [c for c in group_cols if c in df.columns]

    for keys, grp in df.groupby(group_cols):
        key_dict = dict(zip(group_cols, keys if isinstance(keys, tuple) else [keys]))
        cond_val = "|".join(str(v) for v in list(keys)[1:])
        for w in windows:
            stat = _compute_stats(grp[f"fwd_{w}d_chg"], w)
            rows.append({"name": key_dict["name"], "condition": "joint",
                         "condition_value": cond_val, **stat,
                         **{k: v for k, v in key_dict.items() if k != "name"}})
    return pd.DataFrame(rows)


def build_expectancy_table(df: pd.DataFrame,
                           windows: list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Combine all expectancy layers into one master table.
    """
    print("  [EXPECTANCY]   Building conditional expectancy table...")
    layers = [
        compute_unconditional(df, windows),
        compute_percentile_conditional(df, windows),
        compute_regime_conditional(df, "curve_regime", windows),
        compute_regime_conditional(df, "spx_regime", windows),
        compute_regime_conditional(df, "combined_regime", windows),
        compute_dte_conditional(df, windows),
        compute_seasonal_conditional(df, windows),
        compute_joint_conditional(df, windows),
    ]
    table = pd.concat([l for l in layers if not l.empty], ignore_index=True)
    table = table[table["confidence"] != "insufficient"].copy()
    print(f"         {len(table):,} expectancy rows  "
          f"({table.name.nunique()} structures × "
          f"{table.condition.nunique()} condition types × "
          f"{len(windows)} windows)")
    return table


# ═══════════════════════════════════════════════════════════════
# CURRENT CONDITION LOOKUP
# ═══════════════════════════════════════════════════════════════

def get_current_conditions(struct_enriched: pd.DataFrame,
                            regime_df:       pd.DataFrame) -> dict:
    """
    Extract the current state for every structure to enable
    expectancy lookups.

    Returns dict: struct_name → {pct_bucket, curve_regime,
                                  spx_regime, combined_regime,
                                  G1_dte_bucket, month, value,
                                  pct_3y, zscore_3y}
    """
    latest_date = struct_enriched["date"].max()
    latest = struct_enriched[struct_enriched["date"] == latest_date].copy()

    conditions = {}
    for _, row in latest.iterrows():
        pct = row.get("pct_3y", np.nan)
        bucket = "unknown"
        if pd.notna(pct):
            for label, (lo, hi) in zip(PCT_LABELS, zip(PCT_BINS[:-1], PCT_BINS[1:])):
                if lo <= pct <= hi:
                    bucket = label
                    break

        conditions[row["name"]] = {
            "pct_bucket":      bucket,
            "curve_regime":    row.get("curve_regime",    "unknown"),
            "spx_regime":      row.get("spx_regime",      "unknown"),
            "combined_regime": row.get("combined_regime", "unknown"),
            "G1_dte_bucket":   row.get("G1_dte_bucket",   "unknown"),
            "month":           int(row.get("month", 0)),
            "value":           row.get("value",    np.nan),
            "pct_3y":          row.get("pct_3y",   np.nan),
            "zscore_3y":       row.get("zscore_3y",np.nan),
            "roc_5d":          row.get("roc_5d",   np.nan),
        }
    return conditions


# ═══════════════════════════════════════════════════════════════
# EXPECTANCY LOOKUP FOR CURRENT STATE
# ═══════════════════════════════════════════════════════════════

def lookup_current_expectancy(struct_name:   str,
                               conditions:    dict,
                               exp_table:     pd.DataFrame,
                               window:        int = 5) -> pd.DataFrame:
    """
    For a given structure, pull all expectancy rows that match
    the current condition state.

    Returns DataFrame sorted from most-specific to least-specific match.
    """
    cond = conditions.get(struct_name)
    if cond is None:
        return pd.DataFrame()

    sub = exp_table[(exp_table["name"] == struct_name) &
                    (exp_table["window"] == window)].copy()

    if sub.empty:
        return sub

    # Score each row by specificity (more conditions matched = higher score)
    def specificity(row):
        score = 0
        cv = str(row["condition_value"])
        c  = row["condition"]
        if c == "unconditional":
            score = 0
        elif c == "pct_bucket" and cv == cond["pct_bucket"]:
            score = 1
        elif c == "curve_regime" and cv == cond["curve_regime"]:
            score = 2
        elif c == "spx_regime" and cv == cond["spx_regime"]:
            score = 2
        elif c == "G1_dte_bucket" and cv == cond["G1_dte_bucket"]:
            score = 2
        elif c == "month" and str(cv) == str(cond["month"]):
            score = 2
        elif c == "combined_regime" and cv == cond["combined_regime"]:
            score = 3
        elif c == "joint" and cond["pct_bucket"] in cv and cond["curve_regime"] in cv:
            score = 4
        else:
            score = -1   # non-matching condition — exclude
        return score

    sub["specificity"] = sub.apply(specificity, axis=1)
    sub = sub[sub["specificity"] >= 0].sort_values("specificity", ascending=False)
    return sub.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
# TRADE BIAS SYNTHESIS
# ═══════════════════════════════════════════════════════════════

def synthesize_trade_bias(struct_name:  str,
                          conditions:   dict,
                          exp_table:    pd.DataFrame,
                          windows:      list[int] = FORWARD_WINDOWS) -> dict:
    """
    Synthesize all expectancy layers into a single trade bias recommendation.

    Logic:
      1. Pull matching expectancy rows for each window
      2. Weight by specificity and confidence
      3. Compute weighted expected move and hit ratio
      4. Assign LONG / SHORT / NEUTRAL + conviction
      5. Flag regime alignment

    Returns dict with full trade bias context.
    """
    cond = conditions.get(struct_name, {})
    if not cond:
        return {"name": struct_name, "direction": "NEUTRAL", "conviction": "none",
                "reason": "no current condition data"}

    window_results = {}
    for w in windows:
        lookup = lookup_current_expectancy(struct_name, conditions, exp_table, window=w)
        if lookup.empty:
            continue

        # Weight rows: specificity^2 × confidence_multiplier × log(n_obs)
        conf_mult = {"high": 3.0, "medium": 2.0, "low": 1.0, "insufficient": 0.0}
        lookup["conf_mult"] = lookup["confidence"].map(conf_mult).fillna(0)
        lookup["weight"]    = (lookup["specificity"] ** 2 *
                               lookup["conf_mult"] *
                               np.log1p(lookup["n_obs"].clip(1)))
        total_w = lookup["weight"].sum()

        if total_w < 1e-8:
            continue

        wt_mean   = (lookup["mean_move"]  * lookup["weight"]).sum() / total_w
        wt_hit    = (lookup["hit_ratio"]  * lookup["weight"]).sum() / total_w
        wt_pos    = (lookup["pos_ratio"]  * lookup["weight"]).sum() / total_w
        wt_p25    = (lookup["p25"]        * lookup["weight"]).sum() / total_w
        wt_p75    = (lookup["p75"]        * lookup["weight"]).sum() / total_w
        n_matched = lookup["n_obs"].max()

        window_results[w] = {
            "expected_move": round(float(wt_mean), 4),
            "hit_ratio":     round(float(wt_hit),  4),
            "pos_ratio":     round(float(wt_pos),  4),
            "p25":           round(float(wt_p25),  4),
            "p75":           round(float(wt_p75),  4),
            "n_matched":     int(n_matched),
            "n_conditions":  len(lookup),
            "best_specificity": int(lookup["specificity"].max()),
        }

    if not window_results:
        return {"name": struct_name, "direction": "NEUTRAL", "conviction": "none",
                "reason": "no matching expectancy data"}

    # ── Pick best window (highest |expected_move| × hit_ratio) ──
    scores = {w: abs(r["expected_move"]) * r["hit_ratio"]
              for w, r in window_results.items()}
    best_w = max(scores, key=scores.get)
    best   = window_results[best_w]

    # ── Direction ──
    direction = ("LONG"  if best["expected_move"] > 0 else
                 "SHORT" if best["expected_move"] < 0 else "NEUTRAL")

    # ── Conviction ──
    hit   = best["hit_ratio"]
    n_obs = best["n_matched"]
    if   hit >= HIT_RATIO_HIGH   and n_obs >= MIN_OBS_MEDIUM:  conviction = "high"
    elif hit >= HIT_RATIO_MEDIUM and n_obs >= MIN_OBS_LOW:     conviction = "medium"
    else:                                                        conviction = "low"

    # ── Regime alignment check ──
    cur_combined = cond.get("combined_regime", "")
    regime_row   = exp_table[(exp_table["name"] == struct_name) &
                              (exp_table["condition"] == "combined_regime") &
                              (exp_table["condition_value"] == cur_combined) &
                              (exp_table["window"] == best_w)]
    regime_aligned = False
    if not regime_row.empty:
        r_dir = "LONG" if regime_row.iloc[0]["mean_move"] > 0 else "SHORT"
        regime_aligned = (r_dir == direction)

    # ── Z-score richness context ──
    zscore = cond.get("zscore_3y", np.nan)
    pct    = cond.get("pct_3y",    np.nan)

    return {
        "name":            struct_name,
        "direction":       direction,
        "conviction":      conviction,
        "best_window":     best_w,
        "expected_move":   best["expected_move"],
        "hit_ratio":       best["hit_ratio"],
        "pos_ratio":       best["pos_ratio"],
        "p25":             best["p25"],
        "p75":             best["p75"],
        "n_matched":       best["n_matched"],
        "regime_aligned":  regime_aligned,
        "pct_3y":          round(float(pct),    2) if pd.notna(pct)    else np.nan,
        "zscore_3y":       round(float(zscore), 3) if pd.notna(zscore) else np.nan,
        "pct_bucket":      cond.get("pct_bucket",    ""),
        "curve_regime":    cond.get("curve_regime",  ""),
        "spx_regime":      cond.get("spx_regime",    ""),
        "G1_dte_bucket":   cond.get("G1_dte_bucket", ""),
        "month":           cond.get("month",         0),
        "all_windows":     window_results,
    }


# ═══════════════════════════════════════════════════════════════
# SIGNAL RANKING
# ═══════════════════════════════════════════════════════════════

def rank_signals(bias_list: list[dict]) -> pd.DataFrame:
    """
    Rank all trade biases by composite signal strength.

    Composite score:
      hit_ratio × |expected_move| × conviction_mult × regime_bonus
    """
    conv_mult = {"high": 3.0, "medium": 2.0, "low": 1.0, "none": 0.0}

    rows = []
    for b in bias_list:
        if b.get("direction") == "NEUTRAL":
            continue
        cm = conv_mult.get(b.get("conviction", "none"), 0)
        rb = 1.3 if b.get("regime_aligned") else 1.0
        composite = (b.get("hit_ratio", 0) *
                     abs(b.get("expected_move", 0)) *
                     cm * rb)
        rows.append({**b, "composite_signal": round(composite, 6)})

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("composite_signal", ascending=False).reset_index(drop=True)
    df["signal_rank"] = df.index + 1
    return df


# ═══════════════════════════════════════════════════════════════
# ANALOG-BASED EXPECTANCY
# ═══════════════════════════════════════════════════════════════

def analog_expectancy(analog_df: pd.DataFrame,
                      windows:   list[int] = FORWARD_WINDOWS) -> pd.DataFrame:
    """
    Derive expectancy directly from the Phase 4 analog set.
    Treats analogs as a weighted bootstrap sample.

    Returns summary stats for SPX and key structures
    weighted by analog composite_score.
    """
    rows = []
    weight_col = "composite_score"

    if weight_col not in analog_df.columns:
        return pd.DataFrame()

    weights = analog_df[weight_col].values.astype(float)
    # Guard against all-NaN or all-zero weights
    weights = np.where(np.isnan(weights), 0.0, weights)
    total_w = weights.sum()
    if total_w < 1e-10:
        return pd.DataFrame()
    weights = weights / total_w          # normalize to sum=1

    for w in windows:
        for col in [c for c in analog_df.columns
                    if f"{w}d" in c and ("fwd" in c or "_chg" in c)]:
            vals = analog_df[col].values.astype(float)
            valid = ~np.isnan(vals)
            if valid.sum() < 3:
                continue
            wv = weights[valid]
            vv = vals[valid]
            wv = wv / wv.sum()

            wmean   = float(np.dot(wv, vv))
            wstd    = float(np.sqrt(np.dot(wv, (vv - wmean) ** 2)))
            pos_r   = float(np.sum(wv[vv > 0]))
            dom_dir = "positive" if pos_r >= 0.5 else "negative"
            hit_r   = pos_r if dom_dir == "positive" else 1 - pos_r

            rows.append({
                "metric":         col,
                "window":         w,
                "weighted_mean":  round(wmean, 4),
                "weighted_std":   round(wstd,  4),
                "pos_ratio":      round(pos_r, 4),
                "hit_ratio":      round(hit_r, 4),
                "dominant_dir":   dom_dir,
                "n_analogs":      int(valid.sum()),
            })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

def build_expectancy(struct_enriched: pd.DataFrame,
                     struct_wide:     pd.DataFrame,
                     regime_df:       pd.DataFrame,
                     analog_df:       pd.DataFrame = None,
                     windows:         list[int]    = FORWARD_WINDOWS) -> dict:
    """
    Full Phase 5 pipeline.

    Returns dict:
      exp_table        — master conditional expectancy table
      conditions       — current state per structure
      trade_biases     — trade direction/conviction per structure
      signal_ranking   — ranked trade signals
      analog_exp       — expectancy derived from Phase 4 analog set
      fwd_df           — struct_enriched with forward returns attached
    """
    sep = "─" * 62
    print(sep)
    print("  VIX TERM STRUCTURE ENGINE  ·  Phase 5: Expectancy Engine")
    print(sep)

    print("\n[1/5]  Attaching Forward Returns...")
    fwd_df = attach_forward_returns(struct_enriched, struct_wide, windows)
    fwd_df = assign_pct_bucket(fwd_df)

    print("\n[2/5]  Building Conditional Expectancy Table...")
    exp_table = build_expectancy_table(fwd_df, windows)

    print("\n[3/5]  Extracting Current Conditions...")
    conditions = get_current_conditions(fwd_df, regime_df)
    print(f"         {len(conditions)} structures with current state")

    print("\n[4/5]  Synthesizing Trade Biases...")
    bias_list = []
    for struct_name in sorted(conditions.keys()):
        bias = synthesize_trade_bias(struct_name, conditions, exp_table, windows)
        bias_list.append(bias)

    signal_df = rank_signals(bias_list)
    n_long    = sum(1 for b in bias_list if b.get("direction") == "LONG")
    n_short   = sum(1 for b in bias_list if b.get("direction") == "SHORT")
    n_neutral = sum(1 for b in bias_list if b.get("direction") == "NEUTRAL")
    print(f"         LONG: {n_long}  SHORT: {n_short}  NEUTRAL: {n_neutral}")

    print("\n[5/5]  Analog-Based Expectancy...")
    analog_exp = pd.DataFrame()
    if analog_df is not None and not analog_df.empty:
        analog_exp = analog_expectancy(analog_df, windows)
        print(f"         {len(analog_exp)} analog expectancy rows")
    else:
        print("         (no analog_df provided — skipping)")

    n_high = sum(1 for b in bias_list if b.get("conviction") == "high")
    print(f"\n{sep}")
    print("  PHASE 5 COMPLETE")
    print(f"  Expectancy rows:   {len(exp_table):,}")
    print(f"  Structures:        {exp_table.name.nunique()}")
    print(f"  Signals generated: {len(signal_df)}  (high conviction: {n_high})")
    print(sep)

    return {
        "exp_table":      exp_table,
        "conditions":     conditions,
        "trade_biases":   bias_list,
        "signal_ranking": signal_df,
        "analog_exp":     analog_exp,
        "fwd_df":         fwd_df,
    }


# ═══════════════════════════════════════════════════════════════
# DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════

def print_snapshot(result: dict):
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns",  22)
    pd.set_option("display.width",        200)
    pd.set_option("display.max_colwidth", 35)

    print("\n── TOP TRADE SIGNALS ────────────────────────────────────────")
    sr = result["signal_ranking"]
    if not sr.empty:
        cols = ["signal_rank","name","direction","conviction","best_window",
                "expected_move","hit_ratio","regime_aligned",
                "pct_bucket","pct_3y","zscore_3y","composite_signal"]
        cols = [c for c in cols if c in sr.columns]
        print(sr[cols].head(15).to_string(index=False))
    else:
        print("  (no ranked signals)")

    print("\n── ANALOG-BASED EXPECTANCY ─────────────────────────────────")
    ae = result["analog_exp"]
    if not ae.empty:
        print(ae[ae["window"] == 5].to_string(index=False))
    else:
        print("  (no analog expectancy)")

    print("\n── SAMPLE EXPECTANCY DETAIL: SPREAD_G1G2 (window=5) ────────")
    et = result["exp_table"]
    sub = et[(et["name"] == "SPREAD_G1G2") & (et["window"] == 5)]
    if not sub.empty:
        cols = ["condition","condition_value","n_obs","confidence",
                "mean_move","hit_ratio","pos_ratio","p25","p75"]
        cols = [c for c in cols if c in sub.columns]
        print(sub[cols].sort_values("condition").to_string(index=False))

    print("\n── CURRENT CONDITIONS (sample) ──────────────────────────────")
    conds = result["conditions"]
    for name in list(conds.keys())[:5]:
        c = conds[name]
        print(f"  {name:<28s}  pct={c['pct_3y']:.1f}  "
              f"bucket={c['pct_bucket']:<12}  "
              f"curve={c['curve_regime']:<20}  "
              f"spx={c['spx_regime']}")


# ═══════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════

def save_outputs(result: dict, output_dir: str = "/mnt/user-data/outputs"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saves = {
        "exp_table":      "vix_expectancy_table.parquet",
        "signal_ranking": "vix_signal_ranking.csv",
        "analog_exp":     "vix_analog_expectancy.csv",
    }
    print("\nSaving Phase 5 outputs:")
    for key, fname in saves.items():
        df = result.get(key)
        if df is None or (hasattr(df, "empty") and df.empty):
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

def run(struct_enriched: pd.DataFrame,
        struct_wide:     pd.DataFrame,
        regime_df:       pd.DataFrame,
        analog_df:       pd.DataFrame = None,
        windows:         list[int]    = FORWARD_WINDOWS,
        save:            bool         = False,
        snapshot:        bool         = False) -> dict:
    """
    Phase 5 entry point.

    Usage:
        from phase1_data_engine      import run as run_p1
        from phase2_structure_engine import run as run_p2
        from phase3_regime_engine    import run as run_p3
        from phase4_analog_engine    import run as run_p4
        from phase5_expectancy_engine import run as run_p5

        data = run_p1("vix voxx seasonal.xlsx")
        p2   = run_p2(data["master_df"])
        p3   = run_p3(data["master_df"], struct_long=p2["struct_long"])
        p4   = run_p4(data["master_df"], p2["struct_wide"], p3["regime_df"])
        p5   = run_p5(p3["struct_enriched"], p2["struct_wide"],
                      p3["regime_df"], analog_df=p4["analogs"])

        p5["signal_ranking"]   # ranked trade signals with direction + conviction
        p5["exp_table"]        # full conditional expectancy table
        p5["analog_exp"]       # expectancy from Phase 4 analog bootstrap
        p5["conditions"]       # current state per structure

    Single structure deep-dive:
        from phase5_expectancy_engine import lookup_current_expectancy
        detail = lookup_current_expectancy(
            "SPREAD_G1G2", p5["conditions"], p5["exp_table"], window=5
        )
    """
    result = build_expectancy(
        struct_enriched, struct_wide, regime_df,
        analog_df=analog_df, windows=windows
    )
    if snapshot:
        print_snapshot(result)
    if save:
        save_outputs(result)
    return result


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/vix_engine")
    from phase1_data_engine       import run as run_p1
    from phase2_structure_engine  import run as run_p2
    from phase3_regime_engine     import run as run_p3
    from phase4_analog_engine     import run as run_p4

    if len(sys.argv) < 2:
        print("Usage: python phase5_expectancy_engine.py <workbook.xlsx>")
        sys.exit(1)

    data = run_p1(sys.argv[1])
    p2   = run_p2(data["master_df"])
    p3   = run_p3(data["master_df"], struct_long=p2["struct_long"])
    p4   = run_p4(data["master_df"], p2["struct_wide"], p3["regime_df"])
    run(p3["struct_enriched"], p2["struct_wide"], p3["regime_df"],
        analog_df=p4["analogs"])
