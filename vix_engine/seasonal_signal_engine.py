#!/usr/bin/env python3
"""
Seasonal Trade Signal Engine – v1.0
───────────────────────────────────
Generates trade signals for VIX term-structure instruments by comparing
a current contract/month against its **historical seasonal analogues** on
a like-for-like basis (same calendar month, prior years).

What this provides:
  • For each seasonal structure (e.g. "Jun Spread G1G2") → direction,
    conviction, expected move, hit rate across five DTE partitions.
  • Partition-aware analysis so signals reflect the contract's life stage.
  • Major-Level detection (flag when a metric hits 3y highs/lows).
  • Seasonal behaviour metadata (typical direction per window).

Signals are returned as a list of dicts, mirroring the Phase‑5 signal
schema so the front‑end dashboard tabs work without structural changes.
"""

from __future__ import annotations
import math
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore


# ── Helpers ──────────────────────────────────────────────────────────

def _percentile_rank(value: Optional[float], series: list[float]) -> Optional[float]:
    """Return the percentile of *value* within *series* (0–100)."""
    if value is None or not series:
        return None
    arr = np.array(series, dtype=float)
    if np.isnan(value) or len(arr) < 5:
        return None
    p = percentileofscore(arr, float(value), kind="rank")
    return round(float(p), 1)


def _series_resemblance(
    ref_dte: list[int], ref_val: list[float],
    cmp_dte: list[int], cmp_val: list[float],
    n_points: int = 30,
) -> Optional[float]:
    """
    Cosine‑type similarity between two DTE‑aligned series.
    Higher = more similar shape / magnitude.
    """
    if not ref_dte or not cmp_dte or len(ref_dte) < 5 or len(cmp_dte) < 5:
        return None
    # Interpolate both onto a common DTE grid
    common = np.linspace(max(min(ref_dte), min(cmp_dte)),
                         min(max(ref_dte), max(cmp_dte)),
                         n_points)
    try:
        r = np.interp(common, ref_dte[::-1], ref_val[::-1])
        c = np.interp(common, cmp_dte[::-1], cmp_val[::-1])
    except Exception:
        return None
    # Cosine similarity (allow negative for anti‑correlation)
    dot = np.dot(r, c)
    nr = np.linalg.norm(r)
    nc = np.linalg.norm(c)
    if nr == 0 or nc == 0:
        return None
    cos_sim = float(dot / (nr * nc))
    # Shift from [-1, 1] to [0, 1] and scale by magnitude alignment
    mag_ratio = min(nr, nc) / max(nr, nc) if max(nr, nc) > 0 else 0
    return round(cos_sim * 0.6 + mag_ratio * 0.4, 4)


# ── DTE partition definitions ───────────────────────────────────────

DTE_PARTITIONS: list[dict] = [
    {"name": "Early",  "dte_min": 120, "dte_max": 999},
    {"name": "Mid‑1",  "dte_min": 60,  "dte_max": 119},
    {"name": "Mid‑2",  "dte_min": 30,  "dte_max": 59},
    {"name": "Late",   "dte_min": 10,  "dte_max": 29},
    {"name": "Expiry", "dte_min": 0,   "dte_max": 9},
]


def _partition_dte(dte: int) -> str:
    """Return partition label for a given DTE value."""
    for p in DTE_PARTITIONS:
        if p["dte_min"] <= dte <= p["dte_max"]:
            return p["name"]
    return "Early"


# ── Major level detection ───────────────────────────────────────────

def _check_major_level(
    current_value: float,
    historical_values: list[float],
    threshold_pct: float = 2.0,
) -> dict:
    """
    Determine whether *current_value* is at a major level relative to its
    historical distribution.

    Returns a dict with keys:
      major       – bool
      kind        – "high" | "low" | None
      description – human‑readable summary
    """
    if not historical_values or len(historical_values) < 10:
        return {"major": False, "kind": None, "description": ""}
    arr = np.array(historical_values)
    p95 = np.percentile(arr, 95)
    p05 = np.percentile(arr, 5)
    mean = np.mean(arr)
    std = np.std(arr)

    major = False
    kind = None
    desc = ""

    # Z‑score method
    if std > 0:
        z = (current_value - mean) / std
        if abs(z) >= threshold_pct:
            major = True
            kind = "high" if z > 0 else "low"
            desc = (
                f"{kind.upper()}·{abs(z):.1f}σ vs history "
                f"({p05:.3f}–{p95:.3f})"
            )

    # Percentile method
    if not major:
        p_rank = percentileofscore(arr, current_value, kind="rank") / 100
        if p_rank >= 0.95:
            major, kind, desc = True, "high", f"≥95th percentile (p={p_rank:.0%})"
        elif p_rank <= 0.05:
            major, kind, desc = True, "low", f"≤5th percentile (p={p_rank:.0%})"

    return {"major": major, "kind": kind, "description": desc}


# ── Signal generator ────────────────────────────────────────────────

def compute_seasonal_signals(
    seasonal_all: dict,
    current_regime: Optional[dict] = None,
) -> list[dict]:
    """
    Generate trade signals from the *seasonal_all* dictionary built by
    ``build_absolute_month_seasonality()``.

    Parameters
    ----------
    seasonal_all : dict
        Output of ``build_absolute_month_seasonality()`` — keyed by e.g.
        "Jun Spread G1G2", each value containing ``years`` (year → {dte,
        value, ...}), ``current_value``, ``pct_3yr``, etc.
    current_regime : dict or None
        Optional current regime snapshot (curve_regime, vix_level, …).
        Used for regime‑alignment checks.

    Returns
    -------
    list[dict]
        Each dict has the Phase‑5 signal schema fields that the dashboard
        ``renderSignals()`` expects.
    """
    signals: list[dict] = []

    for key, data in seasonal_all.items():
        if not data.get("years"):
            continue

        years = data["years"]
        all_years = sorted(years.keys(), reverse=True)
        current_year = all_years[0]
        if len(all_years) < 2:
            continue

        current_series = years[current_year]
        current_dtes = current_series.get("dte", [])
        current_vals = current_series.get("value", [])

        if len(current_vals) < 3:
            continue

        current_value = current_vals[0] if current_vals else None
        if current_value is None:
            continue

        # ── Per‑partition analysis ──
        partition_results = {}
        for partition in DTE_PARTITIONS:
            pname = partition["name"]
            # Collect values from the current year in this DTE range
            cur_p_vals = [
                v for d, v in zip(current_dtes, current_vals)
                if partition["dte_min"] <= d <= partition["dte_max"]
            ]
            if len(cur_p_vals) < 2:
                continue

            cur_p_val = cur_p_vals[0]  # most recent (lowest DTE within partition)

            # Collect values from prior years in this DTE range
            prior_p_vals = []
            for yr in all_years[1:]:
                yr_dte = years[yr].get("dte", [])
                yr_val = years[yr].get("value", [])
                for d, v in zip(yr_dte, yr_val):
                    if partition["dte_min"] <= d <= partition["dte_max"]:
                        prior_p_vals.append(v)

            if len(prior_p_vals) < 5:
                continue

            # Expected move relative to median of prior years
            prior_median = float(np.median(prior_p_vals))
            exp_move = round(current_value - prior_median, 4)

            # Direction / conviction
            p_rank = _percentile_rank(current_value, prior_p_vals)
            if p_rank is None:
                continue

            # Direction: SHORT when expensive (high percentile), LONG when cheap
            direction = "SHORT" if p_rank >= 55 else "LONG" if p_rank <= 45 else "NEUTRAL"
            if direction == "NEUTRAL":
                continue

            # Hit ratio: what % of prior observations would have been profitable?
            if direction == "SHORT":
                profitable = sum(1 for v in prior_p_vals if v > current_value)
            else:
                profitable = sum(1 for v in prior_p_vals if v < current_value)
            hit_ratio = profitable / len(prior_p_vals) if prior_p_vals else 0

            # Conviction
            conv_dist = abs(p_rank - 50)
            if conv_dist >= 35:
                conviction = "high"
            elif conv_dist >= 20:
                conviction = "medium"
            else:
                conviction = "low"

            # Major level check on the full series
            major_info = _check_major_level(current_value, prior_p_vals)

            # Regime alignment (stub — expand as needed)
            regime_aligned = True
            if current_regime:
                # Very basic check: avoid fading extreme VIX
                vix_lvl = current_regime.get("vix_level", 25)
                if direction == "SHORT" and vix_lvl < 14:
                    regime_aligned = False
                if direction == "LONG" and vix_lvl > 35:
                    regime_aligned = False

            # Composite score: hit_ratio × conviction_factor × (1 + move_boost)
            conv_factor = {"high": 1.5, "medium": 1.0, "low": 0.5}[conviction]
            move_boost = min(abs(exp_move) * 5, 0.5)
            composite = round(hit_ratio * conv_factor * (1 + move_boost), 4)

            # P25/P75 for range context
            p25 = float(np.percentile(prior_p_vals, 25))
            p75 = float(np.percentile(prior_p_vals, 75))

            partition_results[pname] = {
                "direction": direction,
                "conviction": conviction,
                "expected_move": exp_move,
                "hit_ratio": hit_ratio,
                "p_rank": p_rank,
                "p25": p25,
                "p75": p75,
                "composite_signal": composite,
                "regime_aligned": regime_aligned,
                "major": major_info["major"],
                "major_kind": major_info["kind"],
                "major_desc": major_info["description"],
                "n_matched": len(prior_p_vals),
            }

        if not partition_results:
            continue

        # ── Aggregate across partitions for an overall signal ──
        best_partition = max(
            partition_results.values(),
            key=lambda x: x["composite_signal"],
        )

        overall_direction = best_partition["direction"]
        overall_conviction = best_partition["conviction"]

        # Weighted average expected move
        total_weight = sum(r["n_matched"] for r in partition_results.values())
        weighted_exp_move = sum(
            r["expected_move"] * r["n_matched"] for r in partition_results.values()
        ) / total_weight if total_weight else best_partition["expected_move"]

        # Weighted hit ratio
        weighted_hit = sum(
            r["hit_ratio"] * r["n_matched"] for r in partition_results.values()
        ) / total_weight if total_weight else best_partition["hit_ratio"]

        # Overall composite
        overall_composite = max(
            r["composite_signal"] for r in partition_results.values()
        )

        # Regime aligned if majority of partitions are aligned
        n_aligned = sum(1 for r in partition_results.values() if r["regime_aligned"])
        overall_regime_aligned = n_aligned >= len(partition_results) / 2

        # P25/P75 from the partition with most observations
        richest_part = max(
            partition_results.values(),
            key=lambda x: x["n_matched"],
        )

        # All‑window data for metadata
        all_windows = []
        for pname, pr in partition_results.items():
            all_windows.append({
                "partition": pname,
                "direction": pr["direction"],
                "conviction": pr["conviction"],
                "expected_move": pr["expected_move"],
                "hit_ratio": pr["hit_ratio"],
                "n_matched": pr["n_matched"],
            })

        signal = {
            "name": key,
            "signal_rank": None,  # set after sorting
            "direction": overall_direction,
            "conviction": overall_conviction,
            "expected_move": round(weighted_exp_move, 4),
            "hit_ratio": round(weighted_hit, 4),
            "composite_signal": round(overall_composite, 4),
            "best_window": richest_part.get("p_rank", ""),
            "regime_aligned": overall_regime_aligned,
            "pct_3y": data.get("pct_3yr"),
            "pct_bucket": "Seasonal",
            "zscore_3y": None,
            "p25": richest_part["p25"],
            "p75": richest_part["p75"],
            "n_matched": richest_part["n_matched"],
            "pos_ratio": round(best_partition["hit_ratio"], 4),
            "all_windows": all_windows,
            "partitions": partition_results,
            "current_value": current_value,
            "month": data.get("month"),
            "month_name": data.get("month_name"),
            "structure_type": data.get("structure_type"),
            "seasonality_pct_own": data.get("pct_own"),
            "seasonality_pct_3yr": data.get("pct_3yr"),
            "seasonality_pct_5yr": data.get("pct_5yr"),
            "seasonality_best_resemblance_year": data.get("best_resemblance_year"),
            "seasonality_best_resemblance_score": data.get("best_resemblance_score"),
        }
        signals.append(signal)

    # ── Rank by composite score ──
    signals.sort(key=lambda s: s["composite_signal"], reverse=True)
    for rank, sig in enumerate(signals, start=1):
        sig["signal_rank"] = rank

    return signals


# ── Convenience wrapper for the Phase 7 report ──────────────────────

def seasonal_signal_report(signals: list[dict], top_n: int = 10) -> str:
    """Return a printable summary of the top *top_n* seasonal signals."""
    lines = [
        "",
        "  ┌─ SEASONAL SIGNALS ──────────────────────────────────────┐",
    ]
    header = (
        f"  │  {'#':>2} {'Structure':<28} {'Dir':>5} {'Conv':<7} "
        f"{'ExpMv':>8} {'Hit%':>6} {'Major':>7}"
    )
    lines.append(header)
    lines.append("  │" + "─" * (len(header) - 5) + "│")

    for s in signals[:top_n]:
        major_flag = "◄◄" if s.get("partitions") and any(
            p.get("major") for p in s["partitions"].values()
        ) else ""
        lines.append(
            f"  │  {s['signal_rank']:>2} "
            f"{s['name']:<28} "
            f"{s['direction']:>5} "
            f"{s['conviction']:<7} "
            f"{s['expected_move']:>8.4f} "
            f"{s['hit_ratio']:>6.0%} "
            f"{major_flag:>7}"
        )

    lines.append("  └" + "─" * (len(header) - 5) + "┘")
    lines.append("")
    return "\n".join(lines)
