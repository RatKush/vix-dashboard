"""
VIX TERM STRUCTURE RESEARCH ENGINE  —  Phase 6: Daily Report & Dashboard
=========================================================================
The final synthesis layer. Pulls from all five prior phases and produces:

  A.  TEXT REPORT      — structured daily output (markdown + plain text)
  B.  HTML DASHBOARD   — self-contained interactive HTML file

Report sections:
  1.  HEADER               date, data freshness, report generation time
  2.  REGIME STATE         curve / SPX / vol regimes + streak + signals
  3.  CURVE SNAPSHOT       G1..G8 settle chain, DTE, front/mid/back spreads
  4.  STRUCTURE SCANNER    all 25 structures — value, pct, zscore, richness
  5.  TOP TRADE SIGNALS    ranked signals with direction / conviction / expectancy
  6.  HISTORICAL ANALOGS   top-10 closest dates + forward context
  7.  ANALOG EXPECTANCY    weighted forward expectancy from analog set
  8.  CONDITIONAL DETAIL   deep-dive on top-3 signals across all condition layers
  9.  EXTREMES ALERT       any structure at ≥ 90th or ≤ 10th pct
  10. SEASONAL CONTEXT     current month seasonal tendencies
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# Phase 5 lookup — used by _sec_conditional_detail; imported here to avoid repeated inline imports
try:
    from phase5_expectancy_engine import lookup_current_expectancy as _p5_lookup
except ImportError:
    def _p5_lookup(struct_name, conditions, exp_table, window=5):
        return pd.DataFrame()

REPORT_VERSION = "2.0"

CONV_EMOJI  = {"high": "🔴", "medium": "🟡", "low": "⚪"}
DIR_EMOJI   = {"LONG": "▲", "SHORT": "▼", "NEUTRAL": "─"}
REGIME_DESC = {
    "steep_contango":     "Strong risk-on carry, curve pricing calm ahead",
    "mild_contango":      "Normal contango, modest term premium",
    "flat":               "Transition zone — curve pricing uncertainty",
    "mild_backwardation": "Front elevated, mild stress signal",
    "steep_backwardation":"Inverted curve — active stress / spike regime",
    "convex":             "Elevated belly richness — uncertainty priced mid-curve",
    "distorted_belly":    "Curve instability — convexity distortion at front",
    "unknown":            "Insufficient data",
}
SPX_DESC = {
    "strong_bull": "Strong uptrend, above both MAs, broad participation",
    "bull":        "Positive trend, SPX above 50-day MA",
    "neutral":     "Directionless, mixed MA signals",
    "bear":        "Negative trend or elevated drawdown",
    "strong_bear": "Significant downtrend, broad deterioration",
    "crisis":      "Drawdown ≥ 15% from high — stress regime",
    "unknown":     "Insufficient data",
}
VOL_DESC = {
    "low_vol":      "VIX ≤ 12 — suppressed volatility",
    "normal_vol":   "VIX 12–18 — normal operating range",
    "elevated_vol": "VIX 18–25 — above-average uncertainty",
    "high_vol":     "VIX 25–35 — high volatility regime",
    "spike":        "VIX > 35 — volatility spike / crisis",
    "unknown":      "Insufficient data",
}
MONTH_NAMES = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
               7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

SEP1 = "═" * 72
SEP2 = "─" * 72
SEP3 = "·" * 72


# ═══════════════════════════════════════════════════════════════
# SECTION BUILDERS  (text)
# ═══════════════════════════════════════════════════════════════

def _sec_header(report_date: str, generated_at: str, data_range: tuple) -> str:
    lines = [
        SEP1,
        f"  VIX TERM STRUCTURE RESEARCH ENGINE  ·  Daily Report v{REPORT_VERSION}",
        SEP1,
        f"  Report Date  : {report_date}",
        f"  Generated    : {generated_at}",
        f"  Data Range   : {data_range[0]}  →  {data_range[1]}",
        SEP2,
    ]
    return "\n".join(lines)


def _sec_regime(cur: dict) -> str:
    cr = cur.get("curve_regime",    "?")
    sr = cur.get("spx_regime",      "?")
    vr = cur.get("vol_regime",      "?")
    cb = cur.get("combined_regime", "?")
    cs = cur.get("curve_smooth",    "?")
    ss = cur.get("spx_smooth",      "?")

    lines = [
        "",
        "  ┌─ SECTION 1 · REGIME STATE ──────────────────────────────────────┐",
        f"  │  Curve Regime   : {cr:<24}  (smooth: {cs})",
        f"  │  SPX Regime     : {sr:<24}  (smooth: {ss})",
        f"  │  Vol Regime     : {vr}",
        f"  │  Combined       : {cb}",
        "  │",
        f"  │  Curve streak   : {cur.get('curve_streak_days','?')} days",
        f"  │  SPX streak     : {cur.get('spx_streak_days','?')} days",
        "  │",
        f"  │  CURVE  : {REGIME_DESC.get(cr,'?')}",
        f"  │  SPX    : {SPX_DESC.get(sr,'?')}",
        f"  │  VOL    : {VOL_DESC.get(vr,'?')}",
        "  └─────────────────────────────────────────────────────────────────┘",
    ]
    return "\n".join(lines)


def _sec_curve_snapshot(master_df: pd.DataFrame, cur: dict) -> str:
    last = master_df.iloc[-1]
    settle_cols = sorted([c for c in master_df.columns if c.endswith("_settle")])
    dte_cols    = {c.replace("_settle","_dte"): c.replace("_settle","") for c in settle_cols}

    lines = ["", "  ┌─ SECTION 2 · CURVE SNAPSHOT ────────────────────────────────────┐"]
    lines.append(f"  │  {'Generic':<8} {'Settle':>8} {'DTE':>6}  {'Ticker':<16}")
    lines.append("  │  " + "─"*48)

    for sc in settle_cols:
        gname = sc.replace("_settle","")
        dc    = sc.replace("_settle","_dte")
        tc    = sc.replace("_settle","_ticker")
        settle = last.get(sc,  np.nan)
        dte    = last.get(dc,  np.nan)
        ticker = last.get(tc,  "")
        if pd.notna(settle):
            dtes = f"{int(dte):>4}d" if pd.notna(dte) else "  n/a"
            lines.append(f"  │  {gname:<8} {settle:>8.3f} {dtes}  {str(ticker):<16}")

    lines.append("  │")
    fs = cur.get("front_spread", np.nan)
    ff = cur.get("front_fly",    np.nan)
    sl = cur.get("slope_long",   np.nan)
    tp = cur.get("front_spread", np.nan)  # proxy

    def _fmtv(v): return f"{v:+.3f}" if pd.notna(v) else "  n/a"
    lines.append(f"  │  Front Spread (G2-G1) : {_fmtv(fs)}")
    lines.append(f"  │  Front Fly (G1-2G2+G3): {_fmtv(ff)}")
    lines.append(f"  │  Slope Long (Gn-G1)   : {_fmtv(sl)}")
    lines.append(f"  │  VIX Level  (G1)      : {cur.get('vix_level', np.nan):.2f}")
    lines.append(f"  │  G1 DTE               : {cur.get('G1_dte','?')} days  [{cur.get('G1_dte_bucket','?')}]")
    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_spx(cur: dict) -> str:
    lines = ["", "  ┌─ SECTION 3 · SPX STATE ─────────────────────────────────────────┐"]
    t21 = cur.get("spx_trend_21d", np.nan)
    dd  = cur.get("spx_drawdown",  np.nan)

    def _pct(v): return f"{v*100:+.2f}%" if pd.notna(v) else "n/a"
    lines.append(f"  │  SPX Trend 21d  : {_pct(t21)}")
    lines.append(f"  │  SPX Drawdown   : {_pct(dd)}")
    lines.append(f"  │  SPX Regime     : {cur.get('spx_regime','?')}  |  streak {cur.get('spx_streak_days','?')}d")
    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_structure_scanner(snapshot: pd.DataFrame, extremes: dict) -> str:
    lines = ["", "  ┌─ SECTION 4 · STRUCTURE SCANNER ─────────────────────────────────┐"]
    lines.append(f"  │  {'Structure':<24} {'Value':>8} {'Pct3y':>6} {'Z3y':>6} {'Richness':<14} {'ROC1d':>7}")
    lines.append("  │  " + "─"*65)

    for _, row in snapshot.iterrows():
        name     = str(row.get("name",""))[:24]
        value    = row.get("value",    np.nan)
        pct      = row.get("pct_3y",   np.nan)
        z        = row.get("zscore_3y",np.nan)
        richness = str(row.get("richness",""))[:14]
        roc      = row.get("roc_1d",   np.nan)

        vstr = f"{value:>8.3f}" if pd.notna(value) else "     n/a"
        pstr = f"{pct:>5.1f}" if pd.notna(pct) else "  n/a"
        zstr = f"{z:>+5.2f}"  if pd.notna(z)   else "  n/a"
        rstr = f"{roc:>+6.3f}" if pd.notna(roc)  else "  n/a"
        flag = " ◄◄" if (pd.notna(pct) and (pct >= 90 or pct <= 10)) else ""
        lines.append(f"  │  {name:<24} {vstr} {pstr} {zstr} {richness:<14} {rstr}{flag}")

    r_count = len(extremes.get("rich",  pd.DataFrame()))
    c_count = len(extremes.get("cheap", pd.DataFrame()))
    lines.append(f"  │")
    lines.append(f"  │  Rich (≥80th): {r_count}   Cheap (≤20th): {c_count}   ◄◄ = extreme (90/10)")
    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_top_signals(signal_ranking: pd.DataFrame, n: int = 10) -> str:
    lines = ["", "  ┌─ SECTION 5 · TOP TRADE SIGNALS ────────────────────────────────┐"]
    lines.append(f"  │  {'#':>2} {'Structure':<24} {'Dir':>5} {'Conv':<8} {'Win':>4}"
                 f" {'ExpMv':>7} {'Hit%':>6} {'Regime':>7} {'Pct3y':>6}")
    lines.append("  │  " + "─"*70)

    top = signal_ranking.head(n)
    for _, row in top.iterrows():
        rk   = int(row.get("signal_rank", 0))
        name = str(row.get("name",""))[:24]
        dire = row.get("direction","?")
        conv = row.get("conviction","?")
        win  = row.get("best_window", 0)
        emv  = row.get("expected_move", np.nan)
        hit  = row.get("hit_ratio", np.nan)
        ral  = "✓" if row.get("regime_aligned") else "✗"
        pct  = row.get("pct_3y", np.nan)

        de   = DIR_EMOJI.get(dire, "?")
        ce   = CONV_EMOJI.get(conv, "⚪")
        emvs = f"{emv:>+7.3f}" if pd.notna(emv) else "    n/a"
        hits = f"{hit*100:>5.1f}%" if pd.notna(hit) else "  n/a"
        pcts = f"{pct:>5.1f}" if pd.notna(pct) else "  n/a"
        lines.append(f"  │  {rk:>2} {name:<24} {de}{dire:<4} {ce}{conv:<7} {win:>4}d"
                     f" {emvs} {hits}  {ral}     {pcts}")

    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_analogs(analog_df: pd.DataFrame, n: int = 10) -> str:
    lines = ["", "  ┌─ SECTION 6 · HISTORICAL ANALOGS ───────────────────────────────┐"]
    lines.append(f"  │  {'#':>2} {'Date':<12} {'Score':>6}  {'Curve':<20} {'SPX':<10}"
                 f" {'VIX':>6} {'SPX5d':>7} {'Sprd5d':>7} {'Fly5d':>7}")
    lines.append("  │  " + "─"*70)

    for _, row in analog_df.head(n).iterrows():
        rk    = int(row.get("rank",0))
        adate = str(row.get("analog_date",""))[:10]
        score = row.get("composite_score", np.nan)
        cr    = str(row.get("curve_regime",""))[:20]
        sr    = str(row.get("spx_regime",""))[:10]
        vix   = row.get("vix_level", np.nan)
        s5    = row.get("spx_5d_fwd_pct",    np.nan)
        sp5   = row.get("spread_G1G2_5d_chg",np.nan)
        fl5   = row.get("fly_G1G2G3_5d_chg", np.nan)

        scs  = f"{score:.4f}" if pd.notna(score) else "  n/a"
        vixs = f"{vix:>5.2f}" if pd.notna(vix) else "  n/a"
        s5s  = f"{s5:>+6.2f}%" if pd.notna(s5)  else "  n/a "
        sp5s = f"{sp5:>+6.3f}" if pd.notna(sp5) else "  n/a "
        fl5s = f"{fl5:>+6.3f}" if pd.notna(fl5) else "  n/a "
        lines.append(f"  │  {rk:>2} {adate:<12} {scs}  {cr:<20} {sr:<10}"
                     f" {vixs} {s5s} {sp5s} {fl5s}")

    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_analog_expectancy(analog_exp: pd.DataFrame) -> str:
    if analog_exp.empty:
        return ""
    lines = ["", "  ┌─ SECTION 7 · ANALOG-BASED EXPECTANCY ──────────────────────────┐"]
    lines.append(f"  │  {'Metric':<30} {'Win':>4} {'WtdMean':>9} {'Hit%':>7} {'Dir':<10}")
    lines.append("  │  " + "─"*58)

    for _, row in analog_exp.iterrows():
        metric = str(row.get("metric",""))[:30]
        win    = row.get("window",0)
        wmean  = row.get("weighted_mean", np.nan)
        hit    = row.get("hit_ratio", np.nan)
        ddir   = str(row.get("dominant_dir",""))[:10]
        wms    = f"{wmean:>+9.4f}" if pd.notna(wmean) else "      n/a"
        hits   = f"{hit*100:>6.1f}%" if pd.notna(hit) else "   n/a"
        lines.append(f"  │  {metric:<30} {win:>4}d {wms} {hits} {ddir}")

    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_conditional_detail(signal_ranking: pd.DataFrame,
                             exp_table:      pd.DataFrame,
                             conditions:     dict,
                             n_top: int = 3) -> str:
    lines = ["", "  ┌─ SECTION 8 · CONDITIONAL EXPECTANCY DETAIL (top signals) ──────┐"]

    for _, row in signal_ranking.head(n_top).iterrows():
        name = row.get("name","")
        dire = row.get("direction","?")
        lines.append(f"  │")
        lines.append(f"  │  {name}  →  {dire}  (5d window)")
        lines.append(f"  │  {'Condition':<18} {'Value':<38} {'N':>4} {'Mean':>7} {'Hit%':>6}")
        lines.append(f"  │  {'─'*70}")

        detail = _p5_lookup(name, conditions, exp_table, window=5)
        if not detail.empty:
            for _, drow in detail.head(8).iterrows():
                cond  = str(drow.get("condition",""))[:18]
                cval  = str(drow.get("condition_value",""))[:38]
                n_obs = drow.get("n_obs", 0)
                mean  = drow.get("mean_move", np.nan)
                hit   = drow.get("hit_ratio",  np.nan)
                ms    = f"{mean:>+7.3f}" if pd.notna(mean) else "    n/a"
                hs    = f"{hit*100:>5.1f}%" if pd.notna(hit) else "  n/a"
                lines.append(f"  │  {cond:<18} {cval:<38} {n_obs:>4} {ms} {hs}")

    lines.append("  │")
    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_extremes(extremes: dict) -> str:
    rich  = extremes.get("rich",  pd.DataFrame())
    cheap = extremes.get("cheap", pd.DataFrame())
    if rich.empty and cheap.empty:
        return ""

    lines = ["", "  ┌─ SECTION 9 · EXTREMES ALERT ────────────────────────────────────┐"]

    if not rich.empty:
        lines.append("  │  ▲ RICH  (≥ 80th percentile):")
        for _, row in rich.head(8).iterrows():
            lines.append(f"  │    {row['name']:<28}  pct={row.get('pct_3y',np.nan):>5.1f}  "
                         f"z={row.get('zscore_3y',np.nan):>+5.2f}  val={row.get('value',np.nan):>+8.3f}")
    if not cheap.empty:
        lines.append("  │  ▼ CHEAP (≤ 20th percentile):")
        for _, row in cheap.head(8).iterrows():
            lines.append(f"  │    {row['name']:<28}  pct={row.get('pct_3y',np.nan):>5.1f}  "
                         f"z={row.get('zscore_3y',np.nan):>+5.2f}  val={row.get('value',np.nan):>+8.3f}")

    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


def _sec_seasonal(exp_table: pd.DataFrame, cur: dict, top_n: int = 5) -> str:
    month = cur.get("month") or datetime.now().month
    mname = MONTH_NAMES.get(month, str(month))

    lines = [
        "",
        f"  ┌─ SECTION 10 · SEASONAL CONTEXT  [{mname}] ──────────────────────────┐",
        f"  │  {'Structure':<28} {'N':>4} {'MeanMv':>8} {'Hit%':>7} {'P25':>7} {'P75':>7}",
        "  │  " + "─"*60,
    ]

    sub = exp_table[
        (exp_table["condition"] == "month") &
        (exp_table["condition_value"] == month) &
        (exp_table["window"] == 5)
    ].copy()

    if not sub.empty:
        sub = sub.sort_values("hit_ratio", ascending=False)
        for _, row in sub.head(top_n).iterrows():
            name = str(row.get("name",""))[:28]
            n    = row.get("n_obs",0)
            mm   = row.get("mean_move",np.nan)
            hit  = row.get("hit_ratio",np.nan)
            p25  = row.get("p25",np.nan)
            p75  = row.get("p75",np.nan)
            mms  = f"{mm:>+8.3f}" if pd.notna(mm)  else "     n/a"
            hs   = f"{hit*100:>6.1f}%" if pd.notna(hit) else "   n/a"
            p25s = f"{p25:>+7.3f}" if pd.notna(p25) else "    n/a"
            p75s = f"{p75:>+7.3f}" if pd.notna(p75) else "    n/a"
            lines.append(f"  │  {name:<28} {n:>4} {mms} {hs} {p25s} {p75s}")
    else:
        lines.append("  │  (no seasonal data for this month)")

    lines.append("  └─────────────────────────────────────────────────────────────────┘")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# TEXT REPORT ASSEMBLER
# ═══════════════════════════════════════════════════════════════

def build_text_report(master_df:      pd.DataFrame,
                      p2_result:      dict,
                      p3_result:      dict,
                      p4_result:      dict,
                      p5_result:      dict) -> str:
    """Assemble the full daily text report."""
    report_date  = str(master_df.index.max().date())
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data_range   = (str(master_df.index.min().date()),
                    str(master_df.index.max().date()))

    cur          = p3_result["current"]
    snapshot     = p2_result["snapshot"]
    extremes     = p2_result["extremes"]
    analog_df    = p4_result["analogs"]
    signal_df    = p5_result["signal_ranking"]
    exp_table    = p5_result["exp_table"]
    conditions   = p5_result["conditions"]
    analog_exp   = p5_result["analog_exp"]

    parts = [
        _sec_header(report_date, generated_at, data_range),
        _sec_regime(cur),
        _sec_curve_snapshot(master_df, cur),
        _sec_spx(cur),
        _sec_structure_scanner(snapshot, extremes),
        _sec_top_signals(signal_df),
        _sec_analogs(analog_df),
        _sec_analog_expectancy(analog_exp),
        _sec_conditional_detail(signal_df, exp_table, conditions),
        _sec_extremes(extremes),
        _sec_seasonal(exp_table, cur),
        "",
        SEP2,
        f"  END OF REPORT  ·  {report_date}",
        SEP2,
    ]
    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════
# HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════

def _html_regime_badge(label: str, colour: str) -> str:
    return f'<span class="badge" style="background:{colour}">{label}</span>'


def _regime_colour(label: str) -> str:
    m = {
        "steep_contango": "#22c55e", "mild_contango": "#86efac",
        "flat": "#facc15", "mild_backwardation": "#fb923c",
        "steep_backwardation": "#ef4444", "distorted_belly": "#a78bfa",
        "convex": "#60a5fa", "unknown": "#9ca3af",
        "strong_bull": "#16a34a", "bull": "#4ade80",
        "neutral": "#fbbf24", "bear": "#f87171",
        "strong_bear": "#dc2626", "crisis": "#7f1d1d",
        "low_vol": "#bbf7d0", "normal_vol": "#6ee7b7",
        "elevated_vol": "#fde68a", "high_vol": "#fca5a5",
        "spike": "#f43f5e",
    }
    return m.get(label, "#9ca3af")


def _direction_colour(d: str) -> str:
    return {"LONG": "#22c55e", "SHORT": "#ef4444", "NEUTRAL": "#9ca3af"}.get(d, "#9ca3af")


def _richness_colour(r: str) -> str:
    m = {"very_rich": "#ef4444", "rich": "#fb923c", "neutral": "#d1d5db",
         "cheap": "#60a5fa", "very_cheap": "#3b82f6", "unknown": "#9ca3af"}
    return m.get(str(r), "#9ca3af")


def build_html_dashboard(master_df:  pd.DataFrame,
                         p2_result:  dict,
                         p3_result:  dict,
                         p4_result:  dict,
                         p5_result:  dict) -> str:
    """Build a self-contained HTML dashboard."""

    report_date = str(master_df.index.max().date())
    cur         = p3_result["current"]
    snapshot    = p2_result["snapshot"]
    extremes    = p2_result["extremes"]
    analog_df   = p4_result["analogs"]
    signal_df   = p5_result["signal_ranking"]
    analog_exp  = p5_result["analog_exp"]
    exp_table   = p5_result["exp_table"]

    # ── helper: html table from df ──
    def df_to_html(df, cols, fmts=None, colour_col=None, colour_fn=None,
                   max_rows=None, classes=""):
        if df.empty:
            return "<p><em>(no data)</em></p>"
        sub = df[cols].copy() if all(c in df.columns for c in cols) else df.copy()
        if max_rows:
            sub = sub.head(max_rows)
        fmts = fmts or {}
        rows_html = ""
        for _, row in sub.iterrows():
            cells = ""
            for col in cols:
                val = row.get(col, "")
                fmt = fmts.get(col)
                if fmt and pd.notna(val):
                    try:
                        val = fmt.format(val)
                    except Exception:
                        pass
                style = ""
                if colour_col and colour_fn and col == colour_col:
                    bg = colour_fn(val)
                    style = f' style="background:{bg};color:#111;font-weight:600;padding:2px 8px;border-radius:4px"'
                cells += f"<td{style}>{val}</td>"
            rows_html += f"<tr>{cells}</tr>"
        headers = "".join(f"<th>{c}</th>" for c in cols)
        return f'<table class="data-table {classes}"><thead><tr>{headers}</tr></thead><tbody>{rows_html}</tbody></table>'

    # ── curve chain ──
    last = master_df.iloc[-1]
    chain_rows = ""
    for g in range(1, 10):
        sc = f"G{g}_settle"
        dc = f"G{g}_dte"
        tc = f"G{g}_ticker"
        if sc not in master_df.columns:
            break
        settle = last.get(sc, np.nan)
        if pd.isna(settle):
            break
        dte    = last.get(dc, np.nan)
        ticker = last.get(tc, "")
        dtes   = f"{int(dte)}d" if pd.notna(dte) else "—"
        chain_rows += f"<tr><td>G{g}</td><td>{settle:.3f}</td><td>{dtes}</td><td>{ticker}</td></tr>"

    # ── regime badges ──
    cr    = cur.get("curve_regime", "?")
    sr    = cur.get("spx_regime",   "?")
    vr    = cur.get("vol_regime",   "?")
    cr_c  = _regime_colour(cr)
    sr_c  = _regime_colour(sr)
    vr_c  = _regime_colour(vr)

    # ── structure table ──
    struct_rows = ""
    for _, row in snapshot.iterrows():
        name  = row.get("name","")
        val   = row.get("value",    np.nan)
        pct   = row.get("pct_3y",   np.nan)
        z     = row.get("zscore_3y",np.nan)
        rich  = row.get("richness", "")
        roc   = row.get("roc_1d",   np.nan)
        rc    = _richness_colour(rich)
        flag  = "◄◄" if pd.notna(pct) and (pct >= 90 or pct <= 10) else ""
        vs    = f"{val:+.3f}" if pd.notna(val)  else "—"
        ps    = f"{pct:.1f}"  if pd.notna(pct)  else "—"
        zs    = f"{z:+.2f}"   if pd.notna(z)    else "—"
        rs    = f"{roc:+.3f}" if pd.notna(roc)  else "—"
        struct_rows += (
            f"<tr><td>{name}</td><td>{vs}</td><td>{ps}</td><td>{zs}</td>"
            f'<td><span style="background:{rc};color:#111;padding:1px 6px;border-radius:3px">{rich}</span></td>'
            f"<td>{rs}</td><td>{flag}</td></tr>"
        )

    # ── signal table ──
    sig_rows = ""
    for _, row in signal_df.head(15).iterrows():
        rk   = int(row.get("signal_rank",0))
        name = row.get("name","")
        dire = row.get("direction","?")
        conv = row.get("conviction","?")
        win  = row.get("best_window",0)
        emv  = row.get("expected_move", np.nan)
        hit  = row.get("hit_ratio", np.nan)
        ral  = "✓" if row.get("regime_aligned") else "✗"
        pct  = row.get("pct_3y", np.nan)
        dc   = _direction_colour(dire)
        cc   = {"high":"#ef4444","medium":"#f59e0b","low":"#9ca3af"}.get(conv,"#9ca3af")
        emvs = f"{emv:+.3f}" if pd.notna(emv)  else "—"
        hits = f"{hit*100:.1f}%" if pd.notna(hit) else "—"
        pcts = f"{pct:.1f}" if pd.notna(pct) else "—"
        sig_rows += (
            f"<tr><td>{rk}</td><td>{name}</td>"
            f'<td><span style="background:{dc};color:#fff;padding:1px 8px;border-radius:3px;font-weight:700">{dire}</span></td>'
            f'<td><span style="background:{cc};color:#111;padding:1px 6px;border-radius:3px">{conv}</span></td>'
            f"<td>{win}d</td><td>{emvs}</td><td>{hits}</td><td>{ral}</td><td>{pcts}</td></tr>"
        )

    # ── analog table ──
    analog_rows = ""
    for _, row in analog_df.head(10).iterrows():
        rk   = int(row.get("rank",0))
        adate= str(row.get("analog_date",""))[:10]
        score= row.get("composite_score", np.nan)
        cr2  = str(row.get("curve_regime",""))
        sr2  = str(row.get("spx_regime",""))
        vix  = row.get("vix_level", np.nan)
        s5   = row.get("spx_5d_fwd_pct",    np.nan)
        sp5  = row.get("spread_G1G2_5d_chg",np.nan)
        fl5  = row.get("fly_G1G2G3_5d_chg", np.nan)
        scs  = f"{score:.4f}" if pd.notna(score) else "—"
        vixs = f"{vix:.2f}"   if pd.notna(vix)  else "—"
        s5s  = f"{s5:+.2f}%"  if pd.notna(s5)   else "—"
        sp5s = f"{sp5:+.3f}"  if pd.notna(sp5)  else "—"
        fl5s = f"{fl5:+.3f}"  if pd.notna(fl5)  else "—"
        cr2c = _regime_colour(cr2)
        sr2c = _regime_colour(sr2)
        analog_rows += (
            f"<tr><td>{rk}</td><td>{adate}</td><td>{scs}</td>"
            f'<td><span style="background:{cr2c};color:#111;padding:1px 5px;border-radius:3px">{cr2}</span></td>'
            f'<td><span style="background:{sr2c};color:#111;padding:1px 5px;border-radius:3px">{sr2}</span></td>'
            f"<td>{vixs}</td><td>{s5s}</td><td>{sp5s}</td><td>{fl5s}</td></tr>"
        )

    # ── analog expectancy table ──
    ae_rows = ""
    for _, row in analog_exp.iterrows():
        metric = row.get("metric","")
        win    = row.get("window",0)
        wmean  = row.get("weighted_mean", np.nan)
        hit    = row.get("hit_ratio", np.nan)
        ddir   = row.get("dominant_dir","")
        dc2    = "#22c55e" if ddir == "positive" else "#ef4444"
        wms    = f"{wmean:+.4f}" if pd.notna(wmean) else "—"
        hs     = f"{hit*100:.1f}%" if pd.notna(hit) else "—"
        ae_rows += (
            f"<tr><td>{metric}</td><td>{win}d</td><td>{wms}</td><td>{hs}</td>"
            f'<td><span style="background:{dc2};color:#fff;padding:1px 6px;border-radius:3px">{ddir}</span></td></tr>'
        )

    # ── SPX signals ──
    t21 = cur.get("spx_trend_21d", np.nan)
    dd  = cur.get("spx_drawdown",  np.nan)
    t21s = f"{t21*100:+.2f}%" if pd.notna(t21) else "—"
    dds  = f"{dd*100:+.2f}%"  if pd.notna(dd)  else "—"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VIX Term Structure Report · {report_date}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0f1117;color:#e2e8f0;font-size:13px}}
  .container{{max-width:1400px;margin:0 auto;padding:16px}}
  h1{{font-size:1.4rem;font-weight:700;color:#f8fafc;margin-bottom:4px}}
  h2{{font-size:0.85rem;font-weight:600;color:#94a3b8;letter-spacing:.08em;text-transform:uppercase;margin:16px 0 8px}}
  .subtitle{{color:#64748b;font-size:0.78rem;margin-bottom:16px}}
  .grid{{display:grid;gap:12px}}
  .grid-2{{grid-template-columns:repeat(2,1fr)}}
  .grid-3{{grid-template-columns:repeat(3,1fr)}}
  .grid-4{{grid-template-columns:repeat(4,1fr)}}
  .card{{background:#1e2130;border:1px solid #2d3148;border-radius:8px;padding:14px}}
  .card-title{{font-size:0.75rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.06em;margin-bottom:10px}}
  .badge{{display:inline-block;padding:3px 10px;border-radius:5px;font-size:0.78rem;font-weight:700;color:#111}}
  .kv{{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid #2d3148}}
  .kv:last-child{{border-bottom:none}}
  .kv-label{{color:#94a3b8;font-size:0.78rem}}
  .kv-val{{font-weight:600;font-size:0.82rem}}
  .data-table{{width:100%;border-collapse:collapse;font-size:0.76rem}}
  .data-table th{{background:#252840;color:#94a3b8;padding:6px 8px;text-align:left;font-weight:600;font-size:0.72rem;text-transform:uppercase;letter-spacing:.05em;position:sticky;top:0}}
  .data-table td{{padding:5px 8px;border-bottom:1px solid #1e2130}}
  .data-table tr:hover td{{background:#252840}}
  .table-wrap{{overflow-x:auto;max-height:400px;overflow-y:auto}}
  .chain-table td{{padding:4px 10px;border-bottom:1px solid #252840}}
  .chain-table td:nth-child(2){{font-weight:700;color:#f8fafc;font-size:0.88rem}}
  .stat-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}}
  .stat-box{{background:#252840;border-radius:5px;padding:8px;text-align:center}}
  .stat-box .val{{font-size:1.1rem;font-weight:700;color:#f8fafc}}
  .stat-box .lbl{{font-size:0.68rem;color:#64748b;text-transform:uppercase;margin-top:2px}}
  @media(max-width:900px){{.grid-3,.grid-4{{grid-template-columns:1fr 1fr}}.grid-2{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div class="container">

  <h1>VIX Term Structure Research Engine</h1>
  <p class="subtitle">Daily Report &nbsp;·&nbsp; {report_date} &nbsp;·&nbsp; v{REPORT_VERSION}</p>

  <!-- ROW 1: Regime -->
  <h2>Regime State</h2>
  <div class="grid grid-4">
    <div class="card">
      <div class="card-title">Curve Regime</div>
      {_html_regime_badge(cr, cr_c)}
      <p style="font-size:0.72rem;color:#94a3b8;margin-top:6px">{REGIME_DESC.get(cr,'')}</p>
      <div class="kv" style="margin-top:8px"><span class="kv-label">Streak</span><span class="kv-val">{cur.get('curve_streak_days','?')}d</span></div>
      <div class="kv"><span class="kv-label">Smooth</span><span class="kv-val">{cur.get('curve_smooth','?')}</span></div>
    </div>
    <div class="card">
      <div class="card-title">SPX Regime</div>
      {_html_regime_badge(sr, sr_c)}
      <p style="font-size:0.72rem;color:#94a3b8;margin-top:6px">{SPX_DESC.get(sr,'')}</p>
      <div class="kv" style="margin-top:8px"><span class="kv-label">21d Return</span><span class="kv-val">{t21s}</span></div>
      <div class="kv"><span class="kv-label">Drawdown</span><span class="kv-val">{dds}</span></div>
      <div class="kv"><span class="kv-label">Streak</span><span class="kv-val">{cur.get('spx_streak_days','?')}d</span></div>
    </div>
    <div class="card">
      <div class="card-title">Vol Regime</div>
      {_html_regime_badge(vr, vr_c)}
      <p style="font-size:0.72rem;color:#94a3b8;margin-top:6px">{VOL_DESC.get(vr,'')}</p>
      <div class="kv" style="margin-top:8px"><span class="kv-label">VIX Level</span><span class="kv-val">{float(cur['vix_level']):.2f if cur.get('vix_level') is not None else '—'}</span></div>
    </div>
    <div class="card">
      <div class="card-title">Curve Signals</div>
      <div class="kv"><span class="kv-label">Front Spread</span><span class="kv-val">{cur.get('front_spread',np.nan):+.3f}</span></div>
      <div class="kv"><span class="kv-label">Front Fly</span><span class="kv-val">{cur.get('front_fly',np.nan):+.3f}</span></div>
      <div class="kv"><span class="kv-label">G1 DTE</span><span class="kv-val">{cur.get('G1_dte','?')}d [{cur.get('G1_dte_bucket','?')}]</span></div>
    </div>
  </div>

  <!-- ROW 2: Chain + Top Signals -->
  <div class="grid grid-2" style="margin-top:12px">
    <div class="card">
      <div class="card-title">Generic Chain</div>
      <table class="data-table chain-table">
        <thead><tr><th>Generic</th><th>Settle</th><th>DTE</th><th>Ticker</th></tr></thead>
        <tbody>{chain_rows}</tbody>
      </table>
    </div>
    <div class="card">
      <div class="card-title">Top Trade Signals</div>
      <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>#</th><th>Structure</th><th>Dir</th><th>Conv</th><th>Win</th><th>ExpMv</th><th>Hit%</th><th>Reg</th><th>Pct3y</th></tr></thead>
        <tbody>{sig_rows}</tbody>
      </table>
      </div>
    </div>
  </div>

  <!-- ROW 3: Structure Scanner -->
  <h2 style="margin-top:12px">Structure Scanner</h2>
  <div class="card">
    <div class="table-wrap">
    <table class="data-table">
      <thead><tr><th>Structure</th><th>Value</th><th>Pct3y</th><th>Z3y</th><th>Richness</th><th>ROC1d</th><th>Alert</th></tr></thead>
      <tbody>{struct_rows}</tbody>
    </table>
    </div>
  </div>

  <!-- ROW 4: Analogs + Analog Expectancy -->
  <div class="grid grid-2" style="margin-top:12px">
    <div class="card">
      <div class="card-title">Historical Analogs (top 10)</div>
      <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>#</th><th>Date</th><th>Score</th><th>Curve</th><th>SPX</th><th>VIX</th><th>SPX5d</th><th>Sprd5d</th><th>Fly5d</th></tr></thead>
        <tbody>{analog_rows}</tbody>
      </table>
      </div>
    </div>
    <div class="card">
      <div class="card-title">Analog-Weighted Expectancy</div>
      <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>Metric</th><th>Win</th><th>WtdMean</th><th>Hit%</th><th>Direction</th></tr></thead>
        <tbody>{ae_rows}</tbody>
      </table>
      </div>
    </div>
  </div>

  <p style="text-align:center;color:#374151;font-size:0.7rem;margin-top:20px">
    VIX Term Structure Research Engine · Phase 6 · {report_date}
  </p>

</div>
</body>
</html>"""
    return html


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

def build_report(master_df:  pd.DataFrame,
                 p2_result:  dict,
                 p3_result:  dict,
                 p4_result:  dict,
                 p5_result:  dict) -> dict:
    """Full Phase 6 pipeline."""
    sep = "─" * 62
    print(sep)
    print("  VIX TERM STRUCTURE ENGINE  ·  Phase 6: Daily Report")
    print(sep)

    print("\n[1/2]  Building text report...")
    text_report = build_text_report(master_df, p2_result, p3_result, p4_result, p5_result)
    print(f"         {len(text_report):,} chars, {text_report.count(chr(10))} lines")

    print("\n[2/2]  Building HTML dashboard...")
    html_dashboard = build_html_dashboard(master_df, p2_result, p3_result, p4_result, p5_result)
    print(f"         {len(html_dashboard):,} chars")

    report_date = str(master_df.index.max().date())
    print(f"\n{sep}")
    print("  PHASE 6 COMPLETE")
    print(f"  Report date: {report_date}")
    print(sep)

    return {"text_report": text_report, "html_dashboard": html_dashboard,
            "report_date": report_date}


# ═══════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════

def save_outputs(result: dict, output_dir: str = "/mnt/user-data/outputs"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rd = result["report_date"]

    txt_path  = out / f"vix_daily_report_{rd}.txt"
    html_path = out / f"vix_dashboard_{rd}.html"

    txt_path.write_text(result["text_report"],   encoding="utf-8")
    html_path.write_text(result["html_dashboard"], encoding="utf-8")

    print("\nSaving Phase 6 outputs:")
    print(f"  ✓  {txt_path}")
    print(f"  ✓  {html_path}")
    return txt_path, html_path


# ═══════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════

def run(master_df:  pd.DataFrame,
        p2_result:  dict,
        p3_result:  dict,
        p4_result:  dict,
        p5_result:  dict,
        save:       bool = False,
        print_text: bool = False) -> dict:
    """
    Phase 6 entry point.

    Usage:
        from phase6_daily_report import run as run_p6

        result = run_p6(data["master_df"], p2, p3, p4, p5)
        result["text_report"]    # full text report string
        result["html_dashboard"] # self-contained HTML file content
    """
    result = build_report(master_df, p2_result, p3_result, p4_result, p5_result)
    if print_text:
        print("\n" + result["text_report"])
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
    from phase5_expectancy_engine import run as run_p5

    if len(sys.argv) < 2:
        print("Usage: python phase6_daily_report.py <workbook.xlsx>")
        sys.exit(1)

    wb   = sys.argv[1]
    data = run_p1(wb)
    p2   = run_p2(data["master_df"])
    p3   = run_p3(data["master_df"], struct_long=p2["struct_long"])
    p4   = run_p4(data["master_df"], p2["struct_wide"], p3["regime_df"])
    p5   = run_p5(p3["struct_enriched"], p2["struct_wide"], p3["regime_df"],
                  analog_df=p4["analogs"])
    run(data["master_df"], p2, p3, p4, p5)
