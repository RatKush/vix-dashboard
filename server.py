"""
VIX Term Structure Research Engine — Flask Server
==================================================
Runs all 6 phases on startup, serves interactive dashboard.

Usage:
    python server.py --workbook "vix voxx seasonal.xlsx" [--port 5000]

Routes:
    /               → main dashboard (HTML)
    /api/data       → full JSON payload (all engine outputs)
    /api/refresh    → re-run all phases, reload data
    /api/analog     → query analogs for arbitrary date
"""

import sys, os, json, argparse, threading, time, io
from contextlib import redirect_stdout
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request, send_from_directory

sys.path.append(str(Path(__file__).parent / "vix_engine"))

from phase1_data_engine       import run as run_p1
from phase2_structure_engine  import run as run_p2
from phase3_regime_engine     import run as run_p3
from phase4_analog_engine     import run as run_p4
from phase5_expectancy_engine import run as run_p5

app = Flask(__name__)

# ── Global state ──
STATE = {
    "ready":      False,
    "loading":    False,
    "error":      None,
    "payload":    None,
    "loaded_at":  None,
    "workbook":   None,
}


# ═══════════════════════════════════════════════════
# DATA BUILDER
# ═══════════════════════════════════════════════════

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):   return int(obj)
        if isinstance(obj, (np.floating,)):  return None if np.isnan(obj) else float(obj)
        if isinstance(obj, np.ndarray):      return obj.tolist()
        if isinstance(obj, pd.Timestamp):    return str(obj.date())
        if isinstance(obj, float) and np.isnan(obj): return None
        return super().default(obj)


def _safe(v):
    """Convert nan/NaT to None for JSON."""
    if v is None: return None
    if isinstance(v, float) and np.isnan(v): return None
    if isinstance(v, (np.floating,)): return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):  return int(v)
    if isinstance(v, pd.Timestamp):   return str(v.date())
    return v


def _row(r, cols):
    return {c: _safe(r.get(c)) for c in cols}


def _contract_code(ticker) -> str | None:
    if ticker is None or (isinstance(ticker, float) and np.isnan(ticker)):
        return None
    text = str(ticker).strip()
    if text.upper().startswith("UX"):
        text = text[2:]
    return text.replace(" Index", "").strip() or None


def fetch_vix_spot() -> dict:
    """Best-effort 15-minute delayed VIX spot quote from Yahoo Finance."""
    quote = {"value": None, "source": "Yahoo Finance ^VIX", "delay": "15 min", "error": None}
    try:
        import yfinance as yf

        hist = yf.Ticker("^VIX").history(period="1d", interval="1m")
        if hist.empty:
            quote["error"] = "No quote returned"
            return quote

        last = hist.dropna(subset=["Close"]).iloc[-1]
        quote["value"] = round(float(last["Close"]), 2)
        if getattr(last, "name", None) is not None:
            quote["as_of"] = str(last.name)
    except Exception as exc:
        quote["error"] = str(exc)
    return quote


def build_payload(wb_path: str) -> dict:
    """Run all phases and assemble the full JSON payload."""
    # Phase modules keep rich diagnostic printouts for standalone research use.
    # Server mode keeps the terminal operational; analysis belongs in the UI.
    with redirect_stdout(io.StringIO()):
        data = run_p1(wb_path, save=False, snapshot=False)
        r2   = run_p2(data["master_df"], save=False, snapshot=False)
        r3   = run_p3(data["master_df"], struct_long=r2["struct_long"], save=False, snapshot=False)
        r4   = run_p4(data["master_df"], r2["struct_wide"], r3["regime_df"],
                      save=False, snapshot=False)
        r5   = run_p5(r3["struct_enriched"], r2["struct_wide"], r3["regime_df"],
                      analog_df=r4["analogs"], save=False, snapshot=False)

    master     = data["master_df"]
    vix_raw    = data["vix_raw"]
    generic_df = data["generic_df"]
    tenure_df  = data["tenure"]

    # ── 1. Regime / header ──
    cur       = r3["current"]
    reg_stats = r3["regime_stats"]

    # ── 2. Curve chain ──
    last  = master.iloc[-1]
    chain = []
    for g in range(1, 10):
        sc = f"G{g}_settle"; dc = f"G{g}_dte"; tc = f"G{g}_ticker"
        if sc not in master.columns: break
        s = last.get(sc); d = last.get(dc); t = last.get(tc)
        if pd.isna(s): break
        chain.append({"generic": f"G{g}", "settle": round(float(s),3),
                       "dte": int(d) if pd.notna(d) else None,
                       "ticker": str(t) if pd.notna(t) else "",
                       "contract": _contract_code(t)})

    g1_contract = chain[0]["contract"] if chain else None
    cur["G1_contract"] = g1_contract
    cur["G1_ticker"] = chain[0]["ticker"] if chain else None
    cur["vix_spot"] = fetch_vix_spot()

    # ── 3. Curve history (last 252 days) for sparklines ──
    hist_cols = [c for c in master.columns if c.endswith("_settle")][:8]
    curve_history = []
    for dt, row in master.tail(252).iterrows():
        entry = {"date": str(dt.date())}
        for c in hist_cols:
            gn = c.replace("_settle","")
            v  = row.get(c)
            entry[gn] = round(float(v),3) if pd.notna(v) else None
        if "spx_last" in master.columns:
            spx = row.get("spx_last")
            entry["spx"] = round(float(spx),2) if pd.notna(spx) else None
        curve_history.append(entry)

    # ── 4. Structure snapshot ──
    snap_cols = ["name","structure_type","value","pct_1y","pct_3y","pct_5y",
                 "zscore_1y","zscore_3y","roc_1d","roc_5d","roc_21d",
                 "pct_seasonal_month","pct_dte_bucket","pct_seasonal_joint","richness"]
    snap = r2["snapshot"]
    if "richness" not in snap.columns:
        try:
            from phase2_structure_engine import classify_richness
        except ImportError:
            def classify_richness(pct):
                if pct is None or (isinstance(pct, float) and pct != pct): return "unknown"
                if pct >= 80: return "very_rich" if pct >= 90 else "rich"
                if pct <= 20: return "very_cheap" if pct <= 10 else "cheap"
                return "neutral"
        snap = snap.copy()
        snap["richness"] = snap["pct_3y"].apply(classify_richness)
    structures = [_row(r, snap_cols) for _, r in snap.iterrows()]

    # ── 5. Signal ranking ──
    sig_cols = ["signal_rank","name","direction","conviction","best_window",
                "expected_move","hit_ratio","pos_ratio","p25","p75",
                "n_matched","regime_aligned","pct_3y","zscore_3y",
                "pct_bucket","composite_signal","all_windows"]
    sig_cols_safe = [c for c in sig_cols if c in r5["signal_ranking"].columns]
    signals = [_row(r, sig_cols_safe) for _, r in r5["signal_ranking"].iterrows()]

    # ── 6. Analogs ──
    a_cols = ["rank","analog_date","composite_score","distance_euclidean",
              "similarity_cosine","curve_regime","spx_regime","vol_regime",
              "front_spread","front_fly","vix_level","spx_trend_21d",
              "G1_dte","spx_5d_fwd_pct","spx_10d_fwd_pct","spx_21d_fwd_pct",
              "spread_G1G2_5d_chg","spread_G1G2_10d_chg","spread_G1G2_21d_chg",
              "fly_G1G2G3_5d_chg","fly_G1G2G3_10d_chg","fly_G1G2G3_21d_chg"]
    a_cols_safe = [c for c in a_cols if c in r4["analogs"].columns]
    analogs = [_row(r, a_cols_safe) for _, r in r4["analogs"].iterrows()]

    # ── 7. Analog expectancy ──
    ae_cols = ["metric","window","weighted_mean","weighted_std","pos_ratio","hit_ratio","dominant_dir","n_analogs"]
    ae_cols_safe = [c for c in ae_cols if c in r5["analog_exp"].columns]
    _ae_df = r5.get("analog_exp", pd.DataFrame())
    analog_exp = [_row(r, ae_cols_safe) for _, r in _ae_df.iterrows()] if not _ae_df.empty else []

    # ── 8. Expectancy table (current conditions) ──
    et = r5["exp_table"]
    from phase5_expectancy_engine import lookup_current_expectancy
    conditions = r5["conditions"]
    exp_detail = {}
    for sname in sorted(conditions.keys()):
        detail = lookup_current_expectancy(sname, conditions, et, window=5)
        if not detail.empty:
            d_cols = ["condition","condition_value","n_obs","confidence",
                      "mean_move","median_move","hit_ratio","pos_ratio",
                      "p25","p75","specificity","window"]
            d_cols_safe = [c for c in d_cols if c in detail.columns]
            exp_detail[sname] = [_row(r, d_cols_safe) for _, r in detail.head(10).iterrows()]

    # ── 9. CONTRACT seasonality (indexed by DTE) ──
    #  For each contract letter, build years → {dte[], settle[]}
    #  Also compute "most resonant year" from analog distribution
    analog_year_counts = r4["analogs"]["analog_date"].dt.year.value_counts().to_dict()
    most_resonant_year = str(max(analog_year_counts, key=analog_year_counts.get)) if analog_year_counts else None

    contract_seasonal = {}
    for letter, grp in vix_raw.groupby("letter"):
        month_num = grp["month"].iloc[0]
        years_data = {}
        for year, ygrp in grp.groupby("year"):
            merged = ygrp.merge(
                generic_df[["date","contract_id","dte"]].drop_duplicates(),
                on=["date","contract_id"], how="left"
            ).dropna(subset=["dte"]).sort_values("dte", ascending=False)
            if len(merged) < 5: continue
            years_data[str(year)] = {
                "dte":    [int(x) for x in merged["dte"].tolist()],
                "settle": [round(float(x),3) for x in merged["settle"].tolist()],
                "contract_id": merged["contract_id"].iloc[0]
            }
        if years_data:
            # find current year entry
            all_years = sorted(years_data.keys(), reverse=True)
            contract_seasonal[letter] = {
                "month": month_num,
                "current_year": all_years[0] if all_years else None,
                "most_resonant_year": most_resonant_year if most_resonant_year in years_data else (all_years[1] if len(all_years) > 1 else None),
                "years": years_data
            }

    # ── 10. STRUCTURE seasonality (indexed by g_front_dte) ──
    sl = r3["struct_enriched"]
    struct_seasonal = {}
    for sname, grp in sl.groupby("name"):
        years_data = {}
        for year, ygrp in grp.groupby("year"):
            ygrp2 = ygrp.dropna(subset=["g_front_dte","value"]).sort_values("g_front_dte", ascending=False)
            if len(ygrp2) < 5: continue
            years_data[str(year)] = {
                "dte":   [int(x) for x in ygrp2["g_front_dte"].tolist()],
                "value": [round(float(x),4) for x in ygrp2["value"].tolist()]
            }
        if years_data:
            all_years = sorted(years_data.keys(), reverse=True)
            struct_seasonal[sname] = {
                "current_year": all_years[0] if all_years else None,
                "most_resonant_year": most_resonant_year if most_resonant_year in years_data else (all_years[1] if len(all_years) > 1 else None),
                "years": years_data
            }

    # ── 11. Regime distribution stats ──
    regime_dist = {}
    for dim in ["curve_stats","spx_stats","vol_stats"]:
        df_s = reg_stats.get(dim, pd.DataFrame())
        if not df_s.empty:
            regime_dist[dim] = df_s.reset_index().rename(columns={"index":"regime"}).to_dict(orient="records")

    # ── 12. SPX history ──
    spx_hist = []
    if "spx_last" in master.columns:
        spx_df = master[["spx_last","spx_return_1d","spx_drawdown"]].tail(252).dropna(subset=["spx_last"])
        for dt, row in spx_df.iterrows():
            spx_hist.append({
                "date": str(dt.date()),
                "close": round(float(row["spx_last"]),2),
                "ret1d": round(float(row["spx_return_1d"]),5) if pd.notna(row.get("spx_return_1d")) else None,
                "dd":    round(float(row["spx_drawdown"]),5)  if pd.notna(row.get("spx_drawdown")) else None,
            })

    # ── 13. Feature contributions from P4 ──
    contrib = r4["contributions"]
    feat_contrib = []
    if not contrib.empty:
        for dt, row in contrib.iterrows():
            entry = {"analog_date": str(dt.date()) if hasattr(dt,"date") else str(dt)}
            for c in contrib.columns:
                entry[c] = _safe(row[c])
            feat_contrib.append(entry)

    # ── 14. Regime timeline (last 252 days) ──
    rdf = r3["regime_df"].tail(252)
    regime_timeline = []
    for dt, row in rdf.iterrows():
        regime_timeline.append({
            "date":         str(dt.date()),
            "curve_regime": str(row.get("curve_regime","")),
            "spx_regime":   str(row.get("spx_regime","")),
            "vol_regime":   str(row.get("vol_regime","")),
            "front_spread": _safe(row.get("front_spread")),
            "front_fly":    _safe(row.get("front_fly")),
            "vix_level":    _safe(row.get("vix_level")),
        })

    # ── Current conditions dict ──
    conditions_clean = {}
    for k, v in conditions.items():
        conditions_clean[k] = {ck: _safe(cv) for ck, cv in v.items() if ck != "all_windows"}

    payload = {
        "meta": {
            "report_date":   str(master.index.max().date()),
            "loaded_at":     datetime.now().isoformat(),
            "workbook":      str(wb_path),
            "date_range":    [str(master.index.min().date()), str(master.index.max().date())],
            "n_dates":       len(master),
            "n_structures":  len(structures),
            "most_resonant_year": most_resonant_year,
        },
        "regime":          cur,
        "regime_dist":     regime_dist,
        "regime_timeline": regime_timeline,
        "chain":           chain,
        "curve_history":   curve_history,
        "spx_history":     spx_hist,
        "structures":      structures,
        "signals":         signals,
        "analogs":         analogs,
        "analog_exp":      analog_exp,
        "feat_contrib":    feat_contrib,
        "exp_detail":      exp_detail,
        "conditions":      conditions_clean,
        "contract_seasonal": contract_seasonal,
        "struct_seasonal":   struct_seasonal,
    }
    return payload


def load_data(wb_path: str):
    STATE["loading"] = True
    STATE["error"]   = None
    try:
        started_at = time.perf_counter()
        print(f"Loading dashboard data from {wb_path} ...")
        payload = build_payload(wb_path)
        STATE["payload"]   = payload
        STATE["ready"]     = True
        STATE["loaded_at"] = datetime.now().isoformat()
        elapsed = time.perf_counter() - started_at
        meta = payload.get("meta", {})
        print(
            "Dashboard data ready "
            f"({meta.get('report_date', 'unknown date')}, "
            f"{meta.get('n_dates', 0):,} dates, "
            f"{meta.get('n_structures', 0):,} structures, "
            f"{elapsed:.1f}s)"
        )
    except Exception as e:
        import traceback
        STATE["error"]  = str(e)
        STATE["ready"]  = False
        print(f"Error loading dashboard data: {e}")
        traceback.print_exc()
    finally:
        STATE["loading"] = False


# ═══════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════

@app.route("/")
def index():
    template_path = Path(__file__).parent / "templates" / "dashboard.html"
    if not template_path.exists():
        return "dashboard.html not found in templates/", 404
    html = template_path.read_text(encoding="utf-8")
    return app.response_class(response=html, mimetype="text/html")


@app.route("/api/data")
def api_data():
    if STATE["loading"]:
        return jsonify({"status": "loading"}), 202
    if STATE["error"]:
        return jsonify({"status": "error", "error": STATE["error"]}), 500
    if not STATE["ready"]:
        return jsonify({"status": "not_ready"}), 503
    return app.response_class(
        response=json.dumps(STATE["payload"], cls=NpEncoder),
        mimetype="application/json"
    )


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    if STATE["loading"]:
        return jsonify({"status": "already_loading"}), 409
    wb = STATE.get("workbook") or request.json.get("workbook")
    if not wb:
        return jsonify({"error": "no workbook specified"}), 400
    thread = threading.Thread(target=load_data, args=(wb,))
    thread.daemon = True
    thread.start()
    return jsonify({"status": "refreshing"})


@app.route("/api/status")
def api_status():
    return jsonify({
        "ready":     STATE["ready"],
        "loading":   STATE["loading"],
        "error":     STATE["error"],
        "loaded_at": STATE["loaded_at"],
        "workbook":  STATE["workbook"],
    })


# ═══════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════

if __name__ == "__main__":

    # HARDCODED EXCEL PATH
    wb_path = Path(
        "C:\\Users\\ARB\\OneDrive\\Documents\\python\\vix-dashboard-main\\vix voxx seasonal.xlsx"
    ).resolve()

    if not wb_path.exists():
        print(f"ERROR: workbook not found: {wb_path}")
        sys.exit(1)

    STATE["workbook"] = str(wb_path)

    HOST = "127.0.0.1"
    PORT = 5002

    print(f"Workbook : {wb_path}")
    print(f"Dashboard: http://{HOST}:{PORT}")
    load_data(str(wb_path))

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True
    )
