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

import sys, os, json, argparse, threading, time
import calendar
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request, send_from_directory

# ── Resolve the vix_engine directory relative to this file ──
_HERE = Path(__file__).resolve().parent
_ENGINE_DIR = _HERE / "vix_engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from phase1_data_engine       import run as run_p1
from phase2_structure_engine  import run as run_p2
from phase3_regime_engine     import run as run_p3
from phase4_analog_engine     import run as run_p4
from phase5_expectancy_engine import run as run_p5
from seasonal_signal_engine import compute_seasonal_signals, seasonal_signal_report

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


MONTH_LETTERS = {
    1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
    7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z",
}

SEASONAL_STRUCTURES = {
    "OUTRIGHT": {"label": "Outright", "weights": [1], "offsets": [0], "scale": 1.0},
    "SPREAD":   {"label": "Spread",   "weights": [1, -1], "offsets": [0, 1], "scale": 100.0},
    "FLY":      {"label": "Fly",      "weights": [1, -2, 1], "offsets": [0, 1, 2], "scale": 100.0},
    "RATIO_12": {"label": "1:2",      "weights": [1, -3, 2], "offsets": [0, 1, 2], "scale": 100.0},
    "RATIO_23": {"label": "2:3",      "weights": [2, -5, 3], "offsets": [0, 1, 2], "scale": 100.0},
}


def _contract_id_for(month: int, year: int) -> str:
    return f"{MONTH_LETTERS[month]}{str(year)[-2:]}"


def _add_months(month: int, year: int, offset: int) -> tuple[int, int]:
    idx = (year * 12 + (month - 1)) + offset
    return (idx % 12) + 1, idx // 12


def _estimate_vix_maturity(month: int, year: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    third_fri = first + pd.Timedelta(days=(4 - first.dayofweek) % 7 + 14)
    return third_fri - pd.Timedelta(days=30)


def _percentile_rank(value, values) -> float | None:
    vals = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    if value is None or pd.isna(value) or len(vals) == 0:
        return None
    return round(float(np.sum(vals <= float(value)) / len(vals) * 100), 1)


def _series_resemblance(cur_dte, cur_val, other_dte, other_val) -> float | None:
    cur = pd.DataFrame({"dte": cur_dte, "value": cur_val}).dropna().sort_values("dte")
    oth = pd.DataFrame({"dte": other_dte, "value": other_val}).dropna().sort_values("dte")
    if len(cur) < 5 or len(oth) < 5:
        return None
    lo = max(float(cur["dte"].min()), float(oth["dte"].min()))
    hi = min(float(cur["dte"].max()), float(oth["dte"].max()))
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, 30)
    cur_interp = np.interp(grid, cur["dte"], cur["value"])
    oth_interp = np.interp(grid, oth["dte"], oth["value"])
    cur_std = np.std(cur_interp)
    oth_std = np.std(oth_interp)
    if cur_std == 0 or oth_std == 0:
        return None
    corr = float(np.corrcoef((cur_interp - cur_interp.mean()) / cur_std,
                             (oth_interp - oth_interp.mean()) / oth_std)[0, 1])
    if np.isnan(corr):
        return None
    return round(max(0.0, min(100.0, (corr + 1.0) * 50.0)), 1)


def build_absolute_month_seasonality(vix_raw: pd.DataFrame, tenure_df: pd.DataFrame) -> dict:
    """Build seasonality from original monthly contracts, not generic chain data."""
    px = vix_raw.pivot_table(index="date", columns="contract_id", values="settle", aggfunc="first").sort_index()
    maturity_map = {
        str(row["contract_id"]).strip(): pd.Timestamp(row["maturity_date"])
        for _, row in tenure_df.iterrows()
        if row.get("contract_id") and pd.notna(row.get("maturity_date"))
    }
    available = set(px.columns)
    result = {}

    for base_month in range(1, 13):
        month_name = calendar.month_abbr[base_month]
        years = sorted(vix_raw.loc[vix_raw["month"] == base_month, "year"].dropna().astype(int).unique())
        # Keep only 2022 onward (exclude 2021 and older)
        years = [y for y in years if y >= 2022]

        for stype, spec in SEASONAL_STRUCTURES.items():
            key = f"{month_name} {spec['label']}"
            years_data = {}

            for year in years:
                leg_ids = []
                leg_months = []
                for offset in spec["offsets"]:
                    m, y = _add_months(base_month, year, offset)
                    cid = _contract_id_for(m, y)
                    leg_ids.append(cid)
                    leg_months.append(calendar.month_abbr[m])
                if not all(cid in available for cid in leg_ids):
                    continue

                frame = pd.DataFrame(index=px.index)
                for weight, cid in zip(spec["weights"], leg_ids):
                    frame[cid] = px[cid]
                    frame["value"] = frame.get("value", 0) + weight * px[cid]
                frame["value"] = frame["value"] * spec["scale"]
                base_maturity = maturity_map.get(leg_ids[0]) or _estimate_vix_maturity(base_month, year)
                frame["dte"] = (base_maturity - pd.DatetimeIndex(frame.index)).days
                frame = frame.dropna(subset=["value", "dte"])
                frame = frame[frame["dte"] > 0].sort_values("dte", ascending=True)
                if len(frame) < 5:
                    continue

                years_data[str(year)] = {
                    "dte": [int(x) for x in frame["dte"].tolist()],
                    "value": [round(float(x), 4) for x in frame["value"].tolist()],
                    "contract_id": leg_ids[0],
                    "legs": leg_ids,
                    "leg_label": "-".join(leg_ids),
                }

            if not years_data:
                continue

            all_years = sorted(years_data.keys(), reverse=True)
            current_year = all_years[0]
            current_series = years_data[current_year]
            current_value = current_series["value"][0] if current_series["value"] else None
            own_pct = _percentile_rank(current_value, current_series["value"])

            def pooled_pct(n_years):
                pool_years = all_years[:n_years]
                vals = []
                for yr in pool_years:
                    vals.extend(years_data[yr]["value"])
                return _percentile_rank(current_value, vals)

            best_year, best_score = None, None
            for yr in all_years[1:]:
                score = _series_resemblance(
                    current_series["dte"], current_series["value"],
                    years_data[yr]["dte"], years_data[yr]["value"],
                )
                if score is not None and (best_score is None or score > best_score):
                    best_year, best_score = yr, score

            result[key] = {
                "month": base_month,
                "month_name": month_name,
                "structure_type": stype,
                "structure_label": spec["label"],
                "leg_months": "-".join(leg_months) if years_data else "",
                "current_year": current_year,
                "current_value": round(float(current_value), 4) if current_value is not None else None,
                "pct_own": own_pct,
                "pct_3yr": pooled_pct(3),
                "pct_5yr": pooled_pct(5),
                "best_resemblance_year": best_year,
                "best_resemblance_score": best_score,
                "years": years_data,
            }

    return result


def build_payload(wb_path: str) -> dict:
    """Run all phases and assemble the full JSON payload."""
    print(f"  Loading: {wb_path}")
    data = run_p1(wb_path, save=False, snapshot=False)
    r2   = run_p2(data["master_df"], save=False, snapshot=False)
    r3   = run_p3(data["master_df"], struct_long=r2["struct_long"], save=False, snapshot=False)
    r4   = run_p4(data["master_df"], r2["struct_wide"], r3["regime_df"], save=False, snapshot=False)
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
                       "dte": int(d) if pd.notna(d) else None, "ticker": str(t) if pd.notna(t) else ""})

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
        from phase2_structure_engine import classify_richness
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
              "G1_dte",
              "spread_G1G2_5d_chg","spread_G1G2_10d_chg","spread_G1G2_21d_chg",
              "fly_G1G2G3_5d_chg","fly_G1G2G3_10d_chg","fly_G1G2G3_21d_chg",
              "ratio12_G1G2G3_5d_chg","ratio12_G1G2G3_10d_chg","ratio12_G1G2G3_21d_chg"]
    a_cols_safe = [c for c in a_cols if c in r4["analogs"].columns]
    analogs = [_row(r, a_cols_safe) for _, r in r4["analogs"].iterrows()]

    # ── 7. Analog expectancy ──
    ae_cols = ["metric","window","weighted_mean","weighted_std","pos_ratio","hit_ratio","dominant_dir","n_analogs"]
    ae_cols_safe = [c for c in ae_cols if c in r5["analog_exp"].columns]
    analog_exp = [_row(r, ae_cols_safe) for _, r in r5["analog_exp"].iterrows()] if not r5["analog_exp"].empty else []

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

    # ── 9. CONTRACT seasonality ──
    analog_year_counts = r4["analogs"]["analog_date"].dt.year.value_counts().to_dict()
    most_resonant_year = str(max(analog_year_counts, key=analog_year_counts.get)) if analog_year_counts else None

    contract_seasonal = {}
    for letter, grp in vix_raw.groupby("letter"):
        month_num = grp["month"].iloc[0]
        years_data = {}
        for year, ygrp in grp.groupby("year"):
            if year < 2022: continue
            merged = ygrp.merge(
                generic_df[["date","contract_id","dte"]].drop_duplicates(),
                on=["date","contract_id"], how="left"
            ).dropna(subset=["dte"]).sort_values("dte", ascending=True)
            if len(merged) < 5: continue
            years_data[str(year)] = {
                "dte":    [int(x) for x in merged["dte"].tolist()],
                "settle": [round(float(x),3) for x in merged["settle"].tolist()],
                "contract_id": merged["contract_id"].iloc[0]
            }
        if years_data:
            all_years = sorted(years_data.keys(), reverse=True)
            contract_seasonal[letter] = {
                "month": month_num,
                "current_year": all_years[0] if all_years else None,
                "most_resonant_year": most_resonant_year if most_resonant_year in years_data else (all_years[1] if len(all_years) > 1 else None),
                "years": years_data
            }

    # ── 10. STRUCTURE seasonality ──
    sl = r3["struct_enriched"]
    struct_seasonal = {}
    for sname, grp in sl.groupby("name"):
        years_data = {}
        for year, ygrp in grp.groupby("year"):
            if year < 2022: continue
            ygrp2 = ygrp.dropna(subset=["g_front_dte","value"]).sort_values("g_front_dte", ascending=True)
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

    # ── 10b. ABSOLUTE MONTH seasonality for dashboard tab ──
    seasonal_all = build_absolute_month_seasonality(vix_raw, tenure_df)

    # ── 10c. SEASONAL TRADE SIGNALS ──
    seasonal_signals = compute_seasonal_signals(seasonal_all, current_regime=cur)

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
        "seasonal_all":      seasonal_all,
        "seasonal_signals":  seasonal_signals,
    }
    return payload


def load_data(wb_path: str):
    STATE["loading"] = True
    STATE["error"]   = None
    try:
        payload = build_payload(wb_path)
        STATE["payload"]   = payload
        STATE["ready"]     = True
        STATE["loaded_at"] = datetime.now().isoformat()
        seasonal_sigs = STATE["payload"].get("seasonal_signals", [])
        if seasonal_sigs:
            print(seasonal_signal_report(seasonal_sigs, top_n=8))
        print(f"  ✓ Data loaded at {datetime.now().strftime('%H:%M:%S')}")
    except Exception as e:
        import traceback
        STATE["error"]  = str(e)
        STATE["ready"]  = False
        print(f"  ✗ Error: {e}")
        traceback.print_exc()
    finally:
        STATE["loading"] = False


# ═══════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════

@app.route("/")
def index():
    # Serve dashboard from same directory as this file
    template_path = _HERE / "templates" / "dashboard.html"
    return template_path.read_text(encoding="utf-8")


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

    # HARDCODED EXCEL PATH — update to your local path
    wb_path = Path(
        "/Users/ratneshkushwaha/Downloads/vix dashboard/vix voxx seasonal.xlsx"
    ).resolve()

    if not wb_path.exists():
        print(f"ERROR: workbook not found: {wb_path}")
        sys.exit(1)

    STATE["workbook"] = str(wb_path)

    HOST = "127.0.0.1"
    PORT = 5002

    print(f"  Server: http://{HOST}:{PORT}")
    load_data(str(wb_path))

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True
    )
