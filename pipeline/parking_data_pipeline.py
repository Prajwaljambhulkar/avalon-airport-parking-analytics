import pandas as pd
import numpy as np
import re

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
CAVU_PATH = "C:/Users/Beetlejuice/Desktop/Copy of Car Park - CAVU.xlsx"
SKIDATA_PATH = "C:/Users/Beetlejuice/Desktop/Avalon Airport - Carpark Data - 30.05.26- 31.07.26 1000.xlsx"
OUTPUT_PATH = "C:/Users/Beetlejuice/Desktop/consolidated_parking_data.xlsx"

# Card types in SKIDATA that represent an online booking made through CAVU.
# Note: some card values have a numeric suffix (e.g. "CAVRES_507") -- matching
# is done with a prefix check below, not an exact set membership check.
ONLINE_CARD_PREFIXES = ("Plate As Ticket", "CAVRES", "External Card Systems")

# Customers often book for a time (e.g. 13:00) but actually arrive earlier
# or later than that. Rather than a flat cutoff, the match tolerance scales
# with how long the booking is: a short 2-hour booking gets a tighter window,
# a 10-day booking allows more slack, since a few hours' difference matters
# less on a long stay.
EARLY_ARRIVAL_BUFFER_HOURS = 6   # how early someone might reasonably show up
LATE_ARRIVAL_BUFFER_HOURS = 6    # extra slack on top of the booking's own length

# Grace period after the booked Exit before we call it an overstay.
OVERSTAY_GRACE_MINUTES = 15


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize_plate(series: pd.Series) -> pd.Series:
    """Uppercase, strip whitespace/dashes, drop obviously bad reads."""
    cleaned = (
        series.astype(str)
        .str.upper()
        .str.replace(r"[\s\-]", "", regex=True)
        .str.strip()
    )
    # Known bad/unreadable gate scans -> treat as missing, not a real plate
    bad_values = {"", "NAN", "#", "NONE", "NULL"}
    cleaned = cleaned.where(~cleaned.isin(bad_values), other=np.nan)
    return cleaned


def robust_parse_datetime(series: pd.Series, label: str = "") -> pd.Series:
    """
    Multi-pass datetime parsing:
    1. Try a list of known-good explicit formats first (fast, exact, and
       avoids a pandas quirk where automatic format-guessing can silently
       fail on a subset of rows even when they match a format the rest of
       the column uses -- confirmed happening on CAVU's Entry column).
    2. Whatever doesn't match ANY explicit format falls through to pandas'
       automatic parser.
    3. Whatever still fails gets one more retry with a per-element dateutil
       parse after stripping invisible/non-standard whitespace characters.
    """
    from dateutil import parser as dateutil_parser

    raw = series.copy()

    # Known formats seen in this project's exports. Add more here if a new
    # source format shows up.
    KNOWN_FORMATS = [
        "%d %b %Y %I:%M%p",   # e.g. "20 Mar 2026 03:00pm" 
        "%d %b %Y %H:%M",     # e.g. "20 Mar 2026 15:00"
        "%m/%d/%Y %H:%M",     # e.g. "5/30/2026 7:42"
        "%d/%m/%Y %H:%M",
    ]

    parsed = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    remaining_mask = raw.notna()

    for fmt in KNOWN_FORMATS:
        if not remaining_mask.any():
            break
        subset_idx = raw[remaining_mask].index
        attempt = pd.to_datetime(raw.loc[subset_idx], format=fmt, errors="coerce")
        newly_parsed_idx = attempt[attempt.notna()].index
        parsed.loc[newly_parsed_idx] = attempt.loc[newly_parsed_idx]
        remaining_mask.loc[newly_parsed_idx] = False

    n_after_explicit = remaining_mask.sum()
    if n_after_explicit > 0:
        # Fall back to automatic parsing for whatever no explicit format matched
        subset_idx = raw[remaining_mask].index
        auto_attempt = pd.to_datetime(raw.loc[subset_idx], errors="coerce")
        parsed.loc[subset_idx] = auto_attempt

    failed_mask = parsed.isna() & raw.notna()
    n_failed = failed_mask.sum()

    if n_failed > 0:
        def clean_and_parse(val):
            if pd.isna(val):
                return pd.NaT
            text = str(val)
            for bad_char in ["\xa0", "\u202f", "\u200b", "\u2009", "\ufeff"]:
                text = text.replace(bad_char, " ")
            text = text.strip()
            try:
                return pd.Timestamp(dateutil_parser.parse(text))
            except (ValueError, OverflowError, TypeError):
                return pd.NaT

        retried = raw[failed_mask].apply(clean_and_parse)
        parsed.loc[failed_mask] = retried
        n_recovered = retried.notna().sum()
        n_still_failed = n_failed - n_recovered
        print(f"[INFO] {label}: {n_failed} value(s) needed the slow retry path; "
              f"{n_recovered} recovered, {n_still_failed} still unparseable.")
        if n_still_failed > 0:
            still_bad_mask = parsed.isna() & raw.notna()
            print(f"[WARNING] {label}: {n_still_failed} value(s) genuinely could not "
                  f"be parsed as dates. Sample (up to 5): "
                  f"{raw[still_bad_mask].head(5).tolist()}")

    return parsed


def load_cavu(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["License Plate"] = normalize_plate(df["License Plate"])

    if "Booking status" in df.columns:
        status_counts = df["Booking status"].value_counts()
        print(f"[INFO] CAVU Booking status breakdown: {status_counts.to_dict()}")

        n_before = len(df)
        df = df[df["Booking status"].astype(str).str.strip().str.lower() != "cancelled"].copy()
        n_removed = n_before - len(df)
        if n_removed > 0:
            print(f"[INFO] CAVU: excluded {n_removed} Cancelled booking(s). "
                  f"{len(df)} Confirmed (or other non-cancelled) rows remain.")
    else:
        print("[WARNING] CAVU: no 'Booking status' column found -- "
              "cancelled bookings could NOT be excluded.")

    df["Entry"] = robust_parse_datetime(df["Entry"], label="CAVU Entry")
    df["Exit"] = robust_parse_datetime(df["Exit"], label="CAVU Exit")

    df["Product Native Price"] = pd.to_numeric(
        df["Product Native Price"], errors="coerce"
    ).fillna(0)
    return df


def load_skidata(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    # Ticket number sometimes lands in scientific notation via Excel;
    # force to string to avoid losing precision / mismatched joins.
    df["Ticket number"] = df["Ticket number"].astype(str)
    df["License pl."] = normalize_plate(df["License pl."])

    df["Date/time"] = robust_parse_datetime(df["Date/time"], label="SKIDATA Date/time")
    df["Entry"] = robust_parse_datetime(df["Entry"], label="SKIDATA Entry")
    if "Exit" in df.columns:
        df["Exit"] = robust_parse_datetime(df["Exit"], label="SKIDATA Exit")

    df["Revenue"] = pd.to_numeric(df["Revenue"], errors="coerce").fillna(0)
    return df


def diagnose_plate(plate: str, cavu: pd.DataFrame, skidata: pd.DataFrame):
    """
    Debug helper: pass a plate you KNOW appears in both files, and this
    prints exactly which step is excluding it from a match.
    """
    plate_norm = normalize_plate(pd.Series([plate])).iloc[0]
    print(f"\n--- Diagnosing plate: {plate} (normalized: {plate_norm}) ---")

    cavu_rows = cavu[cavu["License Plate"] == plate_norm]
    skidata_rows = skidata[skidata["License pl."] == plate_norm]

    print(f"CAVU rows found for this plate: {len(cavu_rows)}")
    if not cavu_rows.empty:
        print(cavu_rows[["License Plate", "Entry", "Exit", "Product Native Price"]].to_string())

    print(f"\nSKIDATA rows found for this plate: {len(skidata_rows)}")
    if not skidata_rows.empty:
        print(skidata_rows[["License pl.", "Date/time", "Card", "Revenue"]].to_string())

    if cavu_rows.empty:
        print("\n=> No CAVU rows matched this plate after normalization. "
              "Check for formatting differences (spaces, O/0, I/1, extra characters).")
        return

    if skidata_rows.empty:
        print("\n=> No SKIDATA rows matched this plate after normalization.")
        return

    bad_cards = [c for c in skidata_rows["Card"].unique() if not str(c).startswith(ONLINE_CARD_PREFIXES)]
    if bad_cards:
        print(f"\n=> WARNING: this plate's SKIDATA Card value(s) {bad_cards} "
              f"do NOT start with any of ONLINE_CARD_PREFIXES {ONLINE_CARD_PREFIXES}. "
              f"This row is being treated as drive-up and will NEVER be checked "
              f"against CAVU. Add the correct prefix to ONLINE_CARD_PREFIXES if "
              f"this should count as an online booking.")
        return

    # Check entry-to-entry match tolerance (the actual matching key)
    for _, sk_row in skidata_rows.iterrows():
        if pd.isna(sk_row["Entry"]):
            print(f"\n=> WARNING: this SKIDATA row's Entry value is NaT (failed to "
                  f"parse). It will be dropped before matching even starts.")
            continue
        for _, cv_row in cavu_rows.iterrows():
            if pd.isna(cv_row["Entry"]):
                print(f"\n=> WARNING: this CAVU row's Entry value is NaT (failed to "
                      f"parse). It will be dropped before matching even starts.")
                continue
            diff = abs(sk_row["Entry"] - cv_row["Entry"])
            stay_len = cv_row["Exit"] - cv_row["Entry"]
            tolerance = (
                pd.Timedelta(hours=EARLY_ARRIVAL_BUFFER_HOURS)
                + pd.Timedelta(hours=LATE_ARRIVAL_BUFFER_HOURS)
                + stay_len
            )
            status = "WITHIN tolerance -> SHOULD MATCH" if diff <= tolerance else "OUTSIDE tolerance"
            print(f"\nSKIDATA Entry {sk_row['Entry']} vs CAVU Entry {cv_row['Entry']}: "
                  f"diff={diff}, tolerance={tolerance} -> {status}")
            if not pd.isna(sk_row.get("Date/time")) and not pd.isna(cv_row.get("Exit")):
                overstay_diff = sk_row["Date/time"] - cv_row["Exit"]
                print(f"  Overstay check: SKIDATA Date/time {sk_row['Date/time']} vs "
                      f"CAVU Exit {cv_row['Exit']}: diff={overstay_diff} "
                      f"({'OVERSTAY' if overstay_diff > pd.Timedelta(minutes=OVERSTAY_GRACE_MINUTES) else 'no overstay'})")



def build_consolidated_dataset(cavu: pd.DataFrame, skidata: pd.DataFrame) -> pd.DataFrame:
    skidata = skidata.copy()

    # Exclude Windcave taxi rows from revenue totals (separate gate, not parking)
    is_taxi = skidata.get("Type", pd.Series(dtype=str)).astype(str).str.contains(
        "taxi", case=False, na=False
    )
    skidata["Excluded_Taxi"] = is_taxi

    # Split SKIDATA into rows eligible for a CAVU join vs SKIDATA-only rows
    eligible_mask = skidata["Card"].astype(str).str.startswith(ONLINE_CARD_PREFIXES) & skidata["License pl."].notna()
    eligible = skidata[eligible_mask].copy()
    skidata_only = skidata[~eligible_mask].copy()

    # --- Match eligible SKIDATA rows to CAVU bookings ---
    # KEY FIX: match on each system's own ENTRY field (real gate entry vs
    # booked entry) -- NOT on SKIDATA's Date/time, which is actually the
    # exit/transaction scan time, not an entry event.
    cavu_valid = cavu.dropna(subset=["License Plate", "Entry"]).sort_values("Entry")
    eligible_valid = eligible.dropna(subset=["License pl.", "Entry"]).sort_values(
        "Entry"
    )

    matched_frames = []
    unmatched_frames = []

    for plate, group in eligible_valid.groupby("License pl."):
        cavu_candidates = cavu_valid[cavu_valid["License Plate"] == plate]
        if cavu_candidates.empty:
            unmatched_frames.append(group)
            continue

        # Tolerance scales with this plate's longest candidate booking, so a
        # customer arriving late (or early) relative to their booked Entry
        # is still matched, proportional to how long their stay is.
        longest_stay = (cavu_candidates["Exit"] - cavu_candidates["Entry"]).max()
        tolerance = (
            pd.Timedelta(hours=EARLY_ARRIVAL_BUFFER_HOURS)
            + pd.Timedelta(hours=LATE_ARRIVAL_BUFFER_HOURS)
            + longest_stay
        )

        merged = pd.merge_asof(
            group.sort_values("Entry"),
            cavu_candidates.sort_values("Entry"),
            left_on="Entry",
            right_on="Entry",
            direction="nearest",
            tolerance=tolerance,
            suffixes=("_skidata", "_cavu"),
        )
        matched_frames.append(merged)

    matched = (
        pd.concat(matched_frames, ignore_index=True)
        if matched_frames
        else pd.DataFrame()
    )
    unmatched_online = (
        pd.concat(unmatched_frames, ignore_index=True)
        if unmatched_frames
        else pd.DataFrame()
    )

    # --- Overstay detection ---
    # SKIDATA "Date/time" is the actual exit/transaction scan time.
    # Note: both CAVU and SKIDATA have an "Exit" column, so after the merge
    # CAVU's becomes "Exit_cavu" (SKIDATA's own Exit is a near-duplicate of
    # its Date/time and isn't needed here).
    # If Date/time is later than the booked CAVU Exit (plus grace), that gap
    # is an overstay, and SKIDATA's Revenue for this row is expected to be
    # the overstay charge (should be $0 if no overstay occurred).
    if not matched.empty and "Exit_cavu" in matched.columns:
        grace = pd.Timedelta(minutes=OVERSTAY_GRACE_MINUTES)
        matched["Overstay"] = matched["Date/time"] > (matched["Exit_cavu"] + grace)
        matched["Overstay_Duration"] = np.where(
            matched["Overstay"], matched["Date/time"] - matched["Exit_cavu"], pd.Timedelta(0)
        )


    # --- Tag and compute revenue ---
    # Three columns, always together: Revenue_CAVU, Revenue_SKIDATA, Total_Revenue
    if not matched.empty:
        matched["Match_Type"] = np.where(
            matched["License Plate"].notna(), "Online (matched)", "Online (unmatched CAVU)"
        )
        matched["Revenue_CAVU"] = matched["Product Native Price"].fillna(0)
        matched["Revenue_SKIDATA"] = matched["Revenue"].fillna(0)
        matched["Total_Revenue"] = matched["Revenue_CAVU"] + matched["Revenue_SKIDATA"]

    if not unmatched_online.empty:
        unmatched_online["Match_Type"] = "Online (unmatched CAVU)"
        unmatched_online["Revenue_CAVU"] = 0
        unmatched_online["Revenue_SKIDATA"] = unmatched_online["Revenue"].fillna(0)
        unmatched_online["Total_Revenue"] = unmatched_online["Revenue_SKIDATA"]

    skidata_only["Match_Type"] = "Drive-up"
    skidata_only["Revenue_CAVU"] = 0
    skidata_only["Revenue_SKIDATA"] = np.where(
        skidata_only["Excluded_Taxi"], 0, skidata_only["Revenue"]
    )
    skidata_only["Total_Revenue"] = skidata_only["Revenue_SKIDATA"]

    consolidated = pd.concat(
        [matched, unmatched_online, skidata_only], ignore_index=True, sort=False
    )

    # Reorder so the key identifying + revenue columns are grouped together
    # at the front, rest of the columns follow in their existing order.
    front_cols = [
        c for c in [
            "License pl.", "Ticket number", "License Plate", "Match_Type",
            "Revenue_CAVU", "Revenue_SKIDATA", "Total_Revenue",
            "Overstay", "Overstay_Duration",
        ]
        if c in consolidated.columns
    ]
    remaining_cols = [c for c in consolidated.columns if c not in front_cols]
    consolidated = consolidated[front_cols + remaining_cols]

    return consolidated


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cavu_df = load_cavu(CAVU_PATH)
    skidata_df = load_skidata(SKIDATA_PATH)

    # --- DEBUGGING: uncomment and put in a plate you KNOW exists in both files ---
    # diagnose_plate("ABC123", cavu_df, skidata_df)

    # --- Also useful: see all distinct Card values actually in your SKIDATA file,
    # to check ONLINE_CARD_TYPES matches your real data exactly ---
    print("Unique SKIDATA Card values found:")
    print(skidata_df["Card"].unique())

    result = build_consolidated_dataset(cavu_df, skidata_df)

    print(f"CAVU rows: {len(cavu_df)}")
    print(f"SKIDATA rows: {len(skidata_df)}")
    print(f"Consolidated rows: {len(result)}")
    print(result["Match_Type"].value_counts())

    result.to_excel(OUTPUT_PATH, index=False)
    print(f"Saved to {OUTPUT_PATH}")
