import zipfile
from pathlib import Path

import pandas as pd

ZIP_DIR       = Path("data/eiopa_zips")
PROCESSED_DIR = Path("data/processed")
OUTPUT_CSV    = PROCESSED_DIR / "eiopa_panel.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_DATES = pd.date_range(start="2015-12-31", end="2025-12-31", freq="ME")

# ---------------------------------------------------------------------------
# PARSE FUNCTION
#
# Confirmed layout (from inspecting a real EIOPA file):
#   Row 0  : blank
#   Row 1  : col 0 = "Main menu" | col 1+ = country names
#   Rows 2-9: metadata (LLP, UFR, alpha, VA …)
#   Row 10+: col 0 = maturity integer (1..150) | col 1+ = spot rates (decimals)
# ---------------------------------------------------------------------------
def parse_zip(zip_path, ref_date):
    """
    Open one EIOPA ZIP, extract RFR_spot_no_VA sheet, return tidy long DataFrame.
    Columns: date | country | maturity | yield
    """
    with zipfile.ZipFile(zip_path) as zf:
        # Find the Term_Structures Excel inside the ZIP
        xlsx_name = next(
            (n for n in zf.namelist()
             if "Term_Structures" in n and n.endswith(".xlsx")),
            None
        )
        if xlsx_name is None:
            raise FileNotFoundError(
                f"No Term_Structures xlsx found inside {zip_path.name}. "
                f"Files in ZIP: {zf.namelist()}"
            )

        with zf.open(xlsx_name) as f:
            df_raw = pd.read_excel(f, sheet_name="RFR_spot_no_VA", header=None)

    # --- Extract country names from row 1, columns 2 onward ---
    country_names = df_raw.iloc[1, 2:].tolist()

    # --- Extract data block: rows 10+, col 1 = maturity, col 2+ = yields ---
    block = df_raw.iloc[10:, 1:].copy()
    block.columns = ["maturity"] + country_names
    block = block.reset_index(drop=True)

    # Coerce types and filter to maturities 1–150
    block["maturity"] = pd.to_numeric(block["maturity"], errors="coerce")
    block = block.dropna(subset=["maturity"])
    block = block[block["maturity"].between(1, 150)]
    block["maturity"] = block["maturity"].astype(int)

    # Wide → long format
    df_long = block.melt(id_vars="maturity", var_name="country", value_name="yield")
    df_long["date"]  = ref_date
    df_long["yield"] = pd.to_numeric(df_long["yield"], errors="coerce")
    df_long = df_long.dropna(subset=["yield"])

    return df_long[["date", "country", "maturity", "yield"]]

# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
all_frames = []
missing    = []
errors     = []

for ref_date in REFERENCE_DATES:
    fname    = f"EIOPA_RFR_{ref_date.strftime('%Y%m%d')}.zip"
    zip_path = ZIP_DIR / fname
    label    = ref_date.strftime("%Y-%m-%d")

    if not zip_path.exists():
        missing.append(fname)
        continue

    try:
        df_month = parse_zip(zip_path, ref_date)
        all_frames.append(df_month)
        print(f"  Parsed {label}:  {df_month['country'].nunique()} countries, "
              f"{len(df_month):,} rows")
    except Exception as exc:
        print(f"  ERROR  {label}:  {exc}")
        errors.append((fname, str(exc)))


# ---------------------------------------------------------------------------
# COMBINE & SAVE
# ---------------------------------------------------------------------------
if not all_frames:
    print("\nNo files parsed. Check that your ZIPs are in data/eiopa_zips/")
    raise SystemExit(1)

print(f"\nCombining {len(all_frames)} months ...")
panel = (
    pd.concat(all_frames, ignore_index=True)
    .sort_values(["date", "country", "maturity"])
    .reset_index(drop=True)
)
panel.to_csv(OUTPUT_CSV, index=False)

# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------
print("\n" + "=" * 55)
print("DONE")
print("=" * 55)
print(f"  Months parsed : {len(all_frames)} / {len(REFERENCE_DATES)}")
print(f"  Total rows    : {len(panel):,}")
print(f"  Countries     : {panel['country'].nunique()}")
print(f"  Date range    : {panel['date'].min().date()}  to  {panel['date'].max().date()}")
print(f"  Maturities    : {panel['maturity'].min()} to {panel['maturity'].max()}")
print(f"  Saved to      : {OUTPUT_CSV}")

if missing:
    print(f"\n  {len(missing)} ZIP(s) not found — download these and re-run:")
    for f in missing:
        print(f"    {f}")

if errors:
    print(f"\n  {len(errors)} ZIP(s) failed to parse:")
    for f, e in errors:
        print(f"    {f}: {e}")


# ---------------------------------------------------------------------------
# SANITY CHECKS
# ---------------------------------------------------------------------------
print("\n" + "=" * 55)
print("SANITY CHECKS")
print("=" * 55)

countries = sorted(panel["country"].unique())
print(f"\n{len(countries)} countries:")
for j, c in enumerate(countries):
    print(f"  {c:<28}", end="\n" if (j + 1) % 3 == 0 else "")
print()

print(f"\nUnique months: {panel['date'].nunique()}  (expected 73)")

# Euro yields in Dec 2020 should be negative / near zero
euro = next((c for c in countries if c.lower() == "euro"), None)
if euro:
    sample = (
        panel[
            (panel["country"] == euro) &
            (panel["date"] == pd.Timestamp("2020-12-31"))
        ]
        .sort_values("maturity")
        .head(10)
    )
    if len(sample):
        print(f"\n{euro} yields Dec 2020, maturities 1-10:")
        print(sample[["maturity", "yield"]].to_string(index=False))
        print("  (Euro yields in 2020 were negative — if you see this, data is correct)")

print(f"\nLoad later with:")
print(f"  panel = pd.read_csv('{OUTPUT_CSV}', parse_dates=['date'])")