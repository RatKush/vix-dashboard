"""
VIX TERM STRUCTURE RESEARCH ENGINE - Phase 1: Data Engine
============================================================
Parses 'vix voxx seasonal.xlsx'  (sheets: vix, tenure, spx)

FIXES APPLIED:
  - next() with generator in load_tenure_sheet replaced with explicit loop
    (avoids StopIteration being silently swallowed in some Python versions)
  - excel_serial_to_date: guard against non-numeric NaT-returning path
  - build_generic_chain: lambda 'r' shadowed loop var - renamed inner var
  - No spurious 'print(g1.head())' debug line (was in phase3, fixed there)
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------

EXCEL_EPOCH = pd.Timestamp("1899-12-30")

CONTRACT_LETTER_TO_MONTH = {
    "F": 1,  "G": 2,  "H": 3,  "J": 4,
    "K": 5,  "M": 6,  "N": 7,  "Q": 8,
    "U": 9,  "V": 10, "X": 11, "Z": 12,
}

DTE_BUCKETS = {
    "expiry_zone":    (0,   5),
    "roll_pressure":  (6,  12),
    "front_standard": (13, 25),
    "long_dated":     (26, 9999),
}

# ---------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------

def excel_serial_to_date(val):
    """Convert Excel serial number to pandas Timestamp, or NaT on failure."""
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return pd.NaT
        return EXCEL_EPOCH + pd.Timedelta(days=int(float(val)))
    except Exception:
        return pd.NaT


def parse_any_date(val):
    if pd.isna(val):
        return pd.NaT
    if isinstance(val, (int, float)) and val > 40000:
        return excel_serial_to_date(val)
    try:
        return pd.Timestamp(val)
    except Exception:
        return pd.NaT


def parse_contract_ticker(raw):
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    m = re.match(r"UX([A-Z])(\d{2,4})(?:\s+Index)?$", raw)
    if not m:
        return None
    letter, yr_str = m.group(1), m.group(2)
    month = CONTRACT_LETTER_TO_MONTH.get(letter)
    if not month:
        return None
    year = int(yr_str) + 2000 if len(yr_str) == 2 else int(yr_str)
    return {
        "ticker": raw, "letter": letter, "month": month,
        "year": year, "contract_id": f"{letter}{str(year)[-2:]}"
    }


def classify_dte(dte):
    for bucket, (lo, hi) in DTE_BUCKETS.items():
        if lo <= dte <= hi:
            return bucket
    return "long_dated"


def estimate_vix_maturity(month, year):
    """Approximate VIX expiry: 3rd Friday of month - 30 days."""
    first = pd.Timestamp(year=year, month=month, day=1)
    third_fri = first + pd.Timedelta(days=(4 - first.dayofweek) % 7 + 14)
    return third_fri - pd.Timedelta(days=30)


# ---------------------------------------------------------------
# LOADER: VIX SHEET
# ---------------------------------------------------------------

def load_vix_sheet(wb_path, sheet_name="VIX"):
    """Parse VIX settle prices into a tidy long DataFrame."""
    print(f"  [VIX]    sheet='{sheet_name}'")
    raw = pd.read_excel(wb_path, sheet_name=sheet_name, header=None)

    # Find date-header row: col[1] is large serial AND col[0] is NOT a UX ticker
    date_row_idx = None
    for i in range(len(raw)):
        row = raw.iloc[i]
        col_b = row.iloc[1]
        col_a = str(row.iloc[0]) if pd.notna(row.iloc[0]) else ""
        if isinstance(col_b, (int, float)) and col_b > 40000 and not col_a.startswith("UX"):
            date_row_idx = i

    if date_row_idx is None:
        raise ValueError("Cannot find date-header row in vix sheet.")
    print(f"         Date-header row index: {date_row_idx}")

    date_row = raw.iloc[date_row_idx]
    col_dates = {}
    for ci in range(1, len(date_row)):
        dt = excel_serial_to_date(date_row.iloc[ci])
        if dt is not pd.NaT and pd.notna(dt):
            col_dates[ci] = dt
    print(f"         {len(col_dates)} date columns")

    records = []
    for i in range(date_row_idx + 1, len(raw)):
        row = raw.iloc[i]
        parsed = parse_contract_ticker(str(row.iloc[0]))
        if parsed is None:
            continue
        for ci, dt in col_dates.items():
            val = row.iloc[ci]
            if pd.notna(val):
                try:
                    records.append({**parsed, "date": dt, "settle": float(val)})
                except (ValueError, TypeError):
                    pass

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No data parsed from vix sheet.")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "year", "month"]).reset_index(drop=True)
    print(f"         {df['ticker'].nunique()} contracts x {df['date'].nunique()} dates = {len(df):,} rows")
    return df


# ---------------------------------------------------------------
# LOADER: TENURE SHEET
# ---------------------------------------------------------------

def load_tenure_sheet(wb_path, sheet_name="tenure"):
    """Parse maturity dates and tenure windows."""
    print(f"  [TENURE] sheet='{sheet_name}'")
    raw = pd.read_excel(wb_path, sheet_name=sheet_name, header=None)

    # FIX: replaced next(generator) with explicit loop to avoid silent StopIteration
    header_idx = 4
    for i in range(len(raw)):
        row = raw.iloc[i]
        if "month" in str(row.iloc[0]).lower():
            header_idx = i
            break
    print(f"         Header row: {header_idx}")

    records = []
    for _, row in raw.iloc[header_idx + 1:].reset_index(drop=True).iterrows():
        try:
            month = int(float(row.iloc[0])) if pd.notna(row.iloc[0]) else None
            year  = int(float(row.iloc[1])) if pd.notna(row.iloc[1]) else None
        except (ValueError, TypeError):
            continue
        if not month or not year:
            continue
        cid_raw = row.iloc[5] if len(row) > 5 else None
        cid = str(cid_raw).strip() if pd.notna(cid_raw) and str(cid_raw) != "nan" else None
        records.append({
            "month":           month,
            "year":            year,
            "third_friday":    parse_any_date(row.iloc[2] if len(row) > 2 else None),
            "maturity_date":   parse_any_date(row.iloc[3] if len(row) > 3 else None),
            "start_of_tenure": parse_any_date(row.iloc[4] if len(row) > 4 else None),
            "contract_id":     cid,
        })

    df = pd.DataFrame(records)
    df["contract_ticker"] = df["contract_id"].apply(
        lambda c: f"UX{c} Index" if c else None)
    print(f"         {len(df)} records")
    return df


# ---------------------------------------------------------------
# LOADER: SPX SHEET
# ---------------------------------------------------------------

def load_spx_sheet(wb_path, sheet_name="SPX"):
    """Parse SPX/SX5E OHLC from three stacked blocks."""
    print(f"  [SPX]    sheet='{sheet_name}'")
    raw = pd.read_excel(wb_path, sheet_name=sheet_name, header=None)

    block_rows = {}
    for i in range(len(raw)):
        row = raw.iloc[i]
        val = str(row.iloc[2]).strip().upper() if pd.notna(row.iloc[2]) else ""
        if val in ("PX_LAST", "PX_HIGH", "PX_LOW"):
            block_rows[val] = i
    if not block_rows:
        block_rows = {"PX_LAST": 1, "PX_HIGH": 7, "PX_LOW": 12}
    print(f"         Blocks at rows: {block_rows}")

    spx_data = {}
    for block_name, bstart in block_rows.items():
        suffix = block_name.replace("PX_", "").lower()
        col_dates = {}
        date_row_idx = None
        for offset in range(1, 6):
            ri = bstart + offset
            if ri >= len(raw):
                break
            row = raw.iloc[ri]
            cands = {}
            for ci in range(1, len(row)):
                dt = excel_serial_to_date(row.iloc[ci])
                if dt is not pd.NaT and pd.notna(dt):
                    cands[ci] = dt
            if len(cands) >= 3:
                date_row_idx = ri
                col_dates = cands
                break
        if not col_dates:
            continue
        for row_offset in range(1, 5):
            ri = date_row_idx + row_offset
            if ri >= len(raw):
                break
            tv = raw.iloc[ri, 0]
            if not isinstance(tv, str):
                continue
            tu = tv.strip().upper()
            prefix = "spx" if "SPX" in tu else ("sx5e" if "SX5E" in tu else None)
            if not prefix:
                continue
            for ci, dt in col_dates.items():
                val = raw.iloc[ri, ci]
                if pd.notna(val):
                    spx_data.setdefault(dt, {})[f"{prefix}_{suffix}"] = float(val)

    spx_df = pd.DataFrame.from_dict(spx_data, orient="index")
    spx_df.index = pd.to_datetime(spx_df.index)
    spx_df.index.name = "date"
    spx_df = spx_df.sort_index()
    if "spx_last" in spx_df.columns:
        spx_df["spx_return_1d"]  = spx_df["spx_last"].pct_change()
        spx_df["spx_return_5d"]  = spx_df["spx_last"].pct_change(5)
        spx_df["spx_return_21d"] = spx_df["spx_last"].pct_change(21)
        roll_max = spx_df["spx_last"].cummax()
        spx_df["spx_drawdown"]   = (spx_df["spx_last"] - roll_max) / roll_max
    print(f"         {len(spx_df)} dates  cols: {list(spx_df.columns)}")
    return spx_df


# ---------------------------------------------------------------
# GENERIC CHAIN + DTE ENGINE
# ---------------------------------------------------------------

def build_generic_chain(vix_df, tenure_df):
    """
    Assign G1..Gn per trading date (G1 = front = smallest positive DTE).
    Returns long-format DataFrame with dte_bucket column.

    FIX: renamed inner loop variable from 'r' to 'rec' to avoid
         shadowing the outer loop's row object.
    """
    print("  [GENERIC] Building chain...")
    maturity_map = {
        str(row["contract_id"]).strip(): pd.Timestamp(row["maturity_date"])
        for _, row in tenure_df.iterrows()
        if row["contract_id"] and pd.notna(row["maturity_date"])
    }

    records = []
    for trade_date, grp in vix_df.groupby("date"):
        date_ts = pd.Timestamp(trade_date)
        enriched = []
        for _, row in grp.iterrows():
            contract_id = row["contract_id"]
            month = int(row["month"])
            year = int(row["year"])
            mat = maturity_map.get(contract_id) or estimate_vix_maturity(month, year)
            dte = (mat - date_ts).days
            enriched.append({
                "date": date_ts, "ticker": row["ticker"], "letter": row["letter"],
                "month": month, "year": year, "contract_id": contract_id,
                "settle": row["settle"], "maturity_date": mat, "dte": dte,
            })
        live    = sorted([rec for rec in enriched if rec["dte"] > 0], key=lambda x: x["dte"])
        expired = [rec for rec in enriched if rec["dte"] <= 0]
        for i, rec in enumerate(live, 1):
            rec.update(generic=f"G{i}", generic_num=i, dte_bucket=classify_dte(rec["dte"]))
            records.append(rec)
        for rec in expired:
            rec.update(generic="EXPIRED", generic_num=99, dte_bucket="expired")
            records.append(rec)

    df = pd.DataFrame(records)
    df = df[df["generic"] != "EXPIRED"].sort_values(["date", "generic_num"]).reset_index(drop=True)
    print(f"         {df['generic'].nunique()} generics  {df['date'].nunique()} dates  {len(df):,} rows")
    return df


# ---------------------------------------------------------------
# WIDE MATRIX
# ---------------------------------------------------------------

def build_wide_settle(generic_df, max_g=9):
    """Pivot to date by G1..G9 settle / dte / ticker wide format."""
    print(f"  [WIDE]   Pivoting to G1..G{max_g}")
    sub = generic_df[generic_df["generic_num"] <= max_g].copy()

    def pivot(col):
        pt = sub.pivot_table(index="date", columns="generic", values=col, aggfunc="first")
        pt.columns = [f"{c}_{col}" for c in pt.columns]
        return pt

    wide = pd.concat([pivot("settle"), pivot("dte"), pivot("ticker")], axis=1).sort_index()
    print(f"         {len(wide)} dates x {len(wide.columns)} cols")
    return wide


# ---------------------------------------------------------------
# MASTER PIPELINE
# ---------------------------------------------------------------

def build_master(wb_path, vix_sheet="VIX", tenure_sheet="tenure", spx_sheet="SPX"):
    """Run full Phase 1 pipeline. Returns dict of DataFrames."""
    sep = "-" * 62
    print(sep)
    print("  VIX TERM STRUCTURE ENGINE  -  Phase 1: Data Engine")
    print(sep)
    print(f"  Workbook: {wb_path}\n")

    print("[1/5]  VIX Sheet")
    vix_raw = load_vix_sheet(wb_path, vix_sheet)
    print("\n[2/5]  Tenure Sheet")
    tenure_df = load_tenure_sheet(wb_path, tenure_sheet)
    print("\n[3/5]  SPX Sheet")
    spx_df = load_spx_sheet(wb_path, spx_sheet)
    print("\n[4/5]  Generic Chain + DTE Buckets")
    generic_df = build_generic_chain(vix_raw, tenure_df)
    print("\n[5/5]  Wide Matrix + SPX Merge")
    wide_df   = build_wide_settle(generic_df)
    master_df = wide_df.join(spx_df, how="left")
    date_index = pd.DatetimeIndex(master_df.index)
    master_df["year"]    = date_index.year
    master_df["month"]   = date_index.month
    master_df["quarter"] = date_index.quarter
    master_df["weekday"] = date_index.dayofweek

    print(f"\n{sep}")
    print("  PHASE 1 COMPLETE")
    print(f"  Rows:     {len(master_df):,}")
    print(f"  Columns:  {len(master_df.columns)}")
    print(f"  Dates:    {date_index.min().date()} -> {date_index.max().date()}")
    gens = sorted([c.replace("_settle", "") for c in master_df.columns if c.endswith("_settle")])
    print(f"  Generics: {gens}")
    print(sep)

    return {"vix_raw": vix_raw, "tenure": tenure_df, "spx": spx_df,
            "generic_df": generic_df, "wide_df": wide_df, "master_df": master_df}


# ---------------------------------------------------------------
# DIAGNOSTICS
# ---------------------------------------------------------------

def print_snapshot(data, n=5):
    master = data["master_df"]
    pd.set_option("display.float_format", "{:.3f}".format)
    pd.set_option("display.max_columns", 22)
    pd.set_option("display.width", 180)

    settle_cols = sorted([c for c in master.columns if c.endswith("_settle")])[:6]
    dte_cols    = sorted([c for c in master.columns if c.endswith("_dte")])[:6]
    spx_cols    = [c for c in ["spx_last", "spx_return_1d", "spx_drawdown"] if c in master.columns]

    print("\n-- LATEST ROWS ------------------------------------------------")
    print(master[settle_cols + dte_cols + spx_cols].dropna(subset=settle_cols[:1]).tail(n).to_string())

    print("\n-- G1 DTE BUCKET DISTRIBUTION --------------------------------")
    g1 = data["generic_df"][data["generic_df"]["generic"] == "G1"]
    print(g1["dte_bucket"].value_counts().to_string())

    print("\n-- CONTRACT COVERAGE -----------------------------------------")
    cov = (data["vix_raw"].groupby("contract_id")["date"]
           .agg(first_date="min", last_date="max", n_obs="count")
           .sort_values("first_date"))
    print(cov.to_string())


# ---------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------

def save_outputs(data, output_dir="outputs"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saves = {
        "master_df":  "vix_master.parquet",
        "generic_df": "vix_generic_chain.parquet",
        "vix_raw":    "vix_raw_tidy.parquet",
        "spx":        "spx_data.parquet",
        "tenure":     "tenure_data.parquet",
    }
    print("\nSaving:")
    for key, fname in saves.items():
        df = data.get(key)
        if df is not None and not df.empty:
            p = out / fname
            try:
                df.to_parquet(p)
                print(f"  OK  {p}  ({len(df):,} rows)")
            except (ImportError, ValueError):
                csv_p = p.with_suffix(".csv")
                df.to_csv(csv_p)
                print(f"  OK  {csv_p}  ({len(df):,} rows, CSV fallback)")
    csv_p = out / "vix_master_preview.csv"
    data["master_df"].tail(250).to_csv(csv_p)
    print(f"  OK  {csv_p}  (preview: last 250 rows)")


# ---------------------------------------------------------------
# PUBLIC API
# ---------------------------------------------------------------

def run(wb_path, vix_sheet="VIX", tenure_sheet="tenure", spx_sheet="SPX",
        save=False, snapshot=False):
    """Main entry point."""
    data = build_master(wb_path, vix_sheet, tenure_sheet, spx_sheet)
    if snapshot:
        print_snapshot(data)
    if save:
        save_outputs(data)
    return data


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python phase1_data_engine.py <workbook.xlsx> [vix_sheet] [tenure_sheet] [spx_sheet]")
        sys.exit(1)
    run(sys.argv[1],
        vix_sheet    = sys.argv[2] if len(sys.argv) > 2 else "VIX",
        tenure_sheet = sys.argv[3] if len(sys.argv) > 3 else "tenure",
        spx_sheet    = sys.argv[4] if len(sys.argv) > 4 else "SPX")
