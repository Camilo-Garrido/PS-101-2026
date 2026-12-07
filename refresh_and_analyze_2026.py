import csv
import os
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
import warnings
import zipfile
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.formula.api as smf

# =========================================================
# GLOBAL CONTROL FLAGS & CONFIGURATION
# =========================================================
REFRESH_2026_FEC_DATA = True
REFRESH_2026_VOTES_DATA = True

GENERAL_ELECTION_ONLY = True
MIN_SPENDING_THRESHOLD = 5000
REDISTRICTING_YEARS = {2002, 2012, 2022}

# Set to True to re-process 1998-2024 historical files from scratch
FORCE_RECALCULATE_HISTORICAL = False

PARTIAL_2026_DISCLAIMER = (
    "Note: 2026 FEC and vote share figures reflect partial, unofficial data "
    "as ballots are still being counted."
)

BASE_DIR = Path(__file__).resolve().parent

# Remote data sources
FEC_BASE_URL = "https://www.fec.gov/files/bulk-downloads/2026"
DIRECT_SUMMARY_URL = f"{FEC_BASE_URL}/webl26.zip"
COMMITTEE_SUMMARY_URL = f"{FEC_BASE_URL}/committee_summary_2026.csv"
INDEPENDENT_EXPENDITURES_URL = f"{FEC_BASE_URL}/independent_expenditure_2026.csv"
GREEN_PAPERS_DROPBOX_URL = (
    "https://www.dropbox.com/scl/fo/sy1achjsj31vl5acilii3/"
    "AOIK1BJbD0gr2jCzZPVfvd0?dl=0&e=1&preview=G-politicians.xls"
    "&rlkey=hn7a6ioxlllckixbul5pwr520&st=gifh6gmp"
)

# Local file paths
DIRECT_SUMMARY_PATH = BASE_DIR / "house_and_senate_direct" / "webl26" / "webl26.txt"
COMMITTEE_SUMMARY_PATH = BASE_DIR / "committee_summaries" / "committee_summary_2026.csv"
INDEPENDENT_EXPENDITURES_PATH = (
    BASE_DIR / "independent_expenditures" / "independent_expenditure_2026.csv"
)
GREEN_PAPERS_2026_PATH = BASE_DIR / "election_results" / "G-politicians.xls"

hist_house_path = os.path.join(BASE_DIR, "election_results", "1976-2024-house.tab")
hist_senate_path = os.path.join(BASE_DIR, "election_results", "1976-2024-senate-state.csv")

output_fig_dir = os.path.join(BASE_DIR, "output_figures")
cache_dir = os.path.join(BASE_DIR, "processed_cache")
os.makedirs(output_fig_dir, exist_ok=True)
os.makedirs(cache_dir, exist_ok=True)

cache_df_all_path = os.path.join(cache_dir, "cached_df_all_1998_2024.csv")
cache_df_macro_path = os.path.join(cache_dir, "cached_df_macro_1998_2024.csv")
cache_df_macro_chamber_path = os.path.join(
    cache_dir, "cached_df_macro_chamber_1998_2024.csv"
)

NON_VOTING_DELEGATE_MEMBERS = ["AS", "GU", "MP", "PR", "VI", "DC"]

DIRECT_SUMMARY_FIELD_COUNT = 30
COMMITTEE_SUMMARY_FIELDS = {
    "CMTE_ID",
    "CAND_ID",
    "FEC_ELECTION_YR",
    "COORD_EXP_BY_PTY_CMTE",
}
INDEPENDENT_EXPENDITURE_FIELDS = {
    "cand_id",
    "spe_id",
    "exp_amo",
    "sup_opp",
    "fec_election_yr",
    "dissem_dt",
}

warnings.filterwarnings("ignore", category=FutureWarning)


# =========================================================
# 2026 DATA DOWNLOAD & VALIDATION HELPERS
# =========================================================
def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url, headers={"User-Agent": "PS-101-2026 Data Refresh"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output)


def build_dropbox_direct_url(shared_url: str) -> str:
    parsed = urllib.parse.urlparse(shared_url)
    query_params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    query_params["dl"] = ["1"]
    query_params.pop("preview", None)
    new_query = urllib.parse.urlencode(query_params, doseq=True)
    return urllib.parse.urlunparse(parsed._replace(query=new_query))


def extract_direct_summary(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        try:
            member = archive.open("webl26.txt")
        except KeyError as error:
            raise ValueError("FEC archive does not contain webl26.txt") from error
        with member, destination.open("wb") as output:
            shutil.copyfileobj(member, output)


def validate_direct_summary(path: Path) -> None:
    with path.open("r", encoding="utf-8", newline="") as summary:
        rows = csv.reader(summary, delimiter="|")
        row_count = 0
        for row in rows:
            if len(row) != DIRECT_SUMMARY_FIELD_COUNT:
                raise ValueError(
                    f"Unexpected FEC candidate summary row width "
                    f"{len(row)} (expected {DIRECT_SUMMARY_FIELD_COUNT})"
                )
            row_count += 1
    if row_count == 0:
        raise ValueError("FEC candidate summary is empty")


def validate_independent_expenditures(path: Path) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as data_file:
        rows = csv.DictReader(data_file)
        missing_fields = INDEPENDENT_EXPENDITURE_FIELDS.difference(
            rows.fieldnames or []
        )
        if missing_fields:
            raise ValueError(
                "FEC independent expenditure file is missing required columns: "
                + ", ".join(sorted(missing_fields))
            )
        if next(rows, None) is None:
            raise ValueError("FEC independent expenditure file has no data rows")


def validate_committee_summary(path: Path) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as data_file:
        rows = csv.DictReader(data_file)
        missing_fields = COMMITTEE_SUMMARY_FIELDS.difference(
            rows.fieldnames or []
        )
        if missing_fields:
            raise ValueError(
                "FEC committee summary file is missing required columns: "
                + ", ".join(sorted(missing_fields))
            )
        if next(rows, None) is None:
            raise ValueError("FEC committee summary file has no data rows")


def refresh_2026_sources() -> None:
    """Downloads latest 2026 FEC bulk files and Green Papers vote file."""
    print("=" * 75)
    print("  REFRESHING 2026 FEC BULK FILES & GREEN PAPERS VOTE DATA  ")
    print("=" * 75)

    with tempfile.TemporaryDirectory(
        prefix=".data-refresh-", dir=BASE_DIR
    ) as temporary_directory:
        tmp_path = Path(temporary_directory)

        if REFRESH_2026_FEC_DATA:
            direct_archive = tmp_path / "webl26.zip"
            staged_direct = tmp_path / "webl26.txt"
            staged_comm = tmp_path / "committee_summary_2026.csv"
            staged_ie = tmp_path / "independent_expenditure_2026.csv"

            print("--> Downloading 2026 House & Senate candidate summary (webl26)...")
            download_file(DIRECT_SUMMARY_URL, direct_archive)
            extract_direct_summary(direct_archive, staged_direct)
            validate_direct_summary(staged_direct)

            print("--> Downloading 2026 FEC committee summary...")
            download_file(COMMITTEE_SUMMARY_URL, staged_comm)
            validate_committee_summary(staged_comm)

            print("--> Downloading 2026 FEC independent expenditures...")
            download_file(INDEPENDENT_EXPENDITURES_URL, staged_ie)
            validate_independent_expenditures(staged_ie)

            DIRECT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
            COMMITTEE_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
            INDEPENDENT_EXPENDITURES_PATH.parent.mkdir(parents=True, exist_ok=True)

            os.replace(staged_direct, DIRECT_SUMMARY_PATH)
            os.replace(staged_comm, COMMITTEE_SUMMARY_PATH)
            os.replace(staged_ie, INDEPENDENT_EXPENDITURES_PATH)
            print("--> 2026 FEC files updated successfully.")

        if REFRESH_2026_VOTES_DATA:
            print("--> Downloading 2026 Green Papers vote file (G-politicians.xls)...")
            dropbox_dl_url = build_dropbox_direct_url(GREEN_PAPERS_DROPBOX_URL)
            raw_download = tmp_path / "dropbox_download.bin"
            staged_gp = tmp_path / "G-politicians.xls"

            download_file(dropbox_dl_url, raw_download)

            if zipfile.is_zipfile(raw_download):
                with zipfile.ZipFile(raw_download) as archive:
                    target_member = next(
                        (
                            name
                            for name in archive.namelist()
                            if Path(name).name.lower() == "g-politicians.xls"
                        ),
                        None,
                    )
                    if target_member is None:
                        raise ValueError(
                            "Dropbox folder archive did not contain G-politicians.xls. "
                            f"Found: {archive.namelist()}"
                        )
                    with archive.open(target_member) as src, staged_gp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            else:
                shutil.copyfile(raw_download, staged_gp)

            if staged_gp.stat().st_size == 0:
                raise ValueError("Downloaded G-politicians.xls is empty.")

            GREEN_PAPERS_2026_PATH.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_gp, GREEN_PAPERS_2026_PATH)
            print(f"--> Saved Green Papers 2026 file to {GREEN_PAPERS_2026_PATH}")


# =========================================================
# GREEN PAPERS 2026 VOTE PARSER & MATCHING HELPERS
# =========================================================
def load_green_papers_2026(file_path: Path) -> pd.DataFrame:
    """Parses The Green Papers G-politicians.xls ('Incumbents and Candidates' sheet)."""
    if not os.path.exists(file_path):
        print(f"    [Warning] Missing Green Papers file at {file_path}")
        return pd.DataFrame()

    # Use xlrd for legacy BIFF8 .xls files (avoids calamine UTF-16 null-byte padding)
    try:
        xls = pd.ExcelFile(file_path, engine="xlrd")
    except Exception:
        xls = pd.ExcelFile(file_path, engine="calamine")

    def clean_nulls(df_in: pd.DataFrame) -> pd.DataFrame:
        df_out = df_in.copy()
        df_out.columns = [str(c).replace("\x00", "").strip() for c in df_out.columns]
        for col in df_out.select_dtypes(include=["object", "string"]).columns:
            df_out[col] = df_out[col].apply(
                lambda v: v.replace("\x00", "") if isinstance(v, str) else v
            )
        return df_out

    # Log workbook timestamp from Manifest sheet if present
    if "Manifest" in xls.sheet_names:
        manifest_df = clean_nulls(pd.read_excel(xls, sheet_name="Manifest", header=None))
        for _, row in manifest_df.iterrows():
            vals = [str(v).strip() for v in row.tolist() if pd.notna(v)]
            if "Last update UTC ISO8601" in vals:
                idx = vals.index("Last update UTC ISO8601")
                if idx + 1 < len(vals):
                    print(f"--> Green Papers workbook timestamp (UTC): {vals[idx + 1]}")
                break

    target_sheet = (
        "Incumbents and Candidates"
        if "Incumbents and Candidates" in xls.sheet_names
        else xls.sheet_names[0]
    )

    df = clean_nulls(pd.read_excel(xls, sheet_name=target_sheet))

    # 1. Keep Candidate rows ('C') only (excludes 'I' officeholder roster rows)
    df = df[df["Candidate/Incumbent"].astype(str).str.strip().str.upper() == "C"].copy()

    # 2. Keep U.S. House ('H') and U.S. Senate ('S') contests in 2026 (excludes 2028/2030 filers)
    df["chamber"] = df["Category"].astype(str).str.strip().str.upper()
    df = df[
        df["chamber"].isin(["H", "S"])
        & df["Date up for election"].astype(str).str.contains("2026", na=False)
    ].copy()

    # 3. Standardize state abbreviation & drop non-voting territories
    df["state_po"] = df["State abbreviation"].astype(str).str.strip().str.upper()
    df = df[~df["state_po"].isin(NON_VOTING_DELEGATE_MEMBERS)].copy()

    # 4. Build standardized race_id (H_ST_D or S_ST_0) from Office abbreviation (e.g., H00, H01, S2)
    def build_race_id(row):
        st = row["state_po"]
        if row["chamber"] == "S":
            return f"S_{st}_0"
        oabbr = str(row["Office abbreviation"]).strip().upper()
        match = re.search(r"(\d+)", oabbr)
        dist = int(match.group(1)) if match else 0
        return f"H_{st}_{dist}"

    df["race_id"] = df.apply(build_race_id, axis=1)

    # 5. Parse popular vote
    raw_votes = (
        df["Popular vote"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["popular_vote"] = pd.to_numeric(raw_votes, errors="coerce").fillna(0.0)

    # 6. Normalize party affiliation (including fusion tickets)
    def classify_gp_party(row):
        b_pty = str(row["Balloted party(ies)"]).upper() if pd.notna(row["Balloted party(ies)"]) else ""
        u_pty = str(row["Unballoted party(ies)"]).upper() if pd.notna(row["Unballoted party(ies)"]) else ""
        combined = f"{b_pty} {u_pty}"
        if "DEMOCRAT" in combined or "DFL" in combined:
            return "DEM"
        if "REPUBLICAN" in combined or "GOP" in combined:
            return "REP"
        return "IND/OTH"

    df["party_code"] = df.apply(classify_gp_party, axis=1)
    df["fec_id_clean"] = df["FEC identifier"].fillna("").astype(str).str.strip().str.upper()

    first_s = df['First middle "nick"'].fillna("").astype(str).str.strip()
    last_s = df["Last"].fillna("").astype(str).str.strip()
    df["full_name"] = (first_s + " " + last_s).str.strip()

    n_house = df[(df["chamber"] == "H") & (df["popular_vote"] > 0)]["race_id"].nunique()
    n_senate = df[(df["chamber"] == "S") & (df["popular_vote"] > 0)]["race_id"].nunique()
    print(
        f"--> Parsed {len(df):,} 2026 Congressional candidate rows from Green Papers "
        f"({n_house} House races and {n_senate} Senate races with reported votes)."
    )
    return df


def lookup_2026_pair_votes(
    gp_race_df: pd.DataFrame, inc_row: pd.Series, chal_row: pd.Series
):
    """Finds 2026 popular votes for incumbent and challenger via FEC ID or party."""
    if gp_race_df.empty:
        return np.nan, np.nan

    inc_id = str(inc_row["cand_id"]).strip().upper()
    chal_id = str(chal_row["cand_id"]).strip().upper()

    inc_match = gp_race_df[gp_race_df["fec_id_clean"] == inc_id]
    chal_match = gp_race_df[gp_race_df["fec_id_clean"] == chal_id]

    inc_votes = inc_match["popular_vote"].sum() if not inc_match.empty else None
    chal_votes = chal_match["popular_vote"].sum() if not chal_match.empty else None

    # Fallback: match by party within the race if FEC ID was blank in Green Papers
    if inc_votes is None:
        inc_pty = (
            "DEM"
            if assign_P_value(inc_row["cand_pty_aff"]) == 1.0
            else ("REP" if assign_P_value(inc_row["cand_pty_aff"]) == 0.0 else "IND/OTH")
        )
        inc_pty_rows = gp_race_df[gp_race_df["party_code"] == inc_pty]
        inc_votes = inc_pty_rows["popular_vote"].sum() if not inc_pty_rows.empty else 0.0

    if chal_votes is None:
        chal_pty = (
            "DEM"
            if assign_P_value(chal_row["cand_pty_aff"]) == 1.0
            else ("REP" if assign_P_value(chal_row["cand_pty_aff"]) == 0.0 else "IND/OTH")
        )
        chal_pty_rows = gp_race_df[gp_race_df["party_code"] == chal_pty]
        chal_votes = chal_pty_rows["popular_vote"].sum() if not chal_pty_rows.empty else 0.0

    return float(inc_votes), float(chal_votes)


def lookup_2026_actual_winner(gp_race_df: pd.DataFrame):
    """Identifies the true 2026 race winner across ALL candidates (handles <50% plurality & unopposed)."""
    if gp_race_df.empty:
        return "Pending", "Pending", np.nan, False

    total_all_votes = gp_race_df["popular_vote"].sum()

    # 1. Check Green Papers' official 'Elected' disposition FIRST (even if 0 votes were cast unopposed)
    elected = gp_race_df[
        gp_race_df["Disposition"].astype(str).str.strip().str.lower() == "elected"
    ]
    if not elected.empty:
        winner = elected.sort_values("popular_vote", ascending=False).iloc[0]
        win_party = winner["party_code"]
        win_name = winner["full_name"] if winner["full_name"] else str(winner["Last"])
        win_total_share = (
            (winner["popular_vote"] / total_all_votes) * 100.0
            if total_all_votes > 0
            else 100.0
        )
        is_plurality_under_50 = total_all_votes > 0 and win_total_share < 50.0
        return win_party, win_name, win_total_share, is_plurality_under_50

    # 2. If not marked 'Elected', fall back to current vote leader if votes are reported
    if total_all_votes <= 0:
        return "Pending", "Pending", np.nan, False

    winner = gp_race_df.sort_values("popular_vote", ascending=False).iloc[0]
    win_party = winner["party_code"]
    win_name = winner["full_name"] if winner["full_name"] else str(winner["Last"])
    win_total_share = (winner["popular_vote"] / total_all_votes) * 100.0
    is_plurality_under_50 = win_total_share < 50.0

    return win_party, win_name, win_total_share, is_plurality_under_50


def incumbent_ran_in_2026_general(gp_race_df: pd.DataFrame, inc_row: pd.Series) -> bool:
    """Returns True if the FEC-coded incumbent actually ran in the 2026 general election."""
    if gp_race_df.empty:
        return False

    # Exclude write-in entries from general-election ballot verification
    balloted_mask = ~gp_race_df["Balloted party(ies)"].fillna("").astype(str).str.upper().str.contains("WRITE-IN")
    gp_balloted = gp_race_df[balloted_mask]
    if gp_balloted.empty:
        return False

    # 1. Exact FEC candidate ID match
    inc_id = str(inc_row["cand_id"]).strip().upper()
    if inc_id and (gp_balloted["fec_id_clean"] == inc_id).any():
        return True

    # 2. Fallback: last-name match when FEC identifier is blank in Green Papers
    raw_fec_name = str(inc_row["cand_name"]).strip().upper()
    fec_last = re.sub(r"[^A-Z]", "", raw_fec_name.split(",")[0])
    if len(fec_last) >= 3:
        gp_no_id = gp_balloted[gp_balloted["fec_id_clean"] == ""]
        for gp_last_raw in gp_no_id["Last"].dropna().astype(str):
            gp_last = re.sub(r"[^A-Z]", "", gp_last_raw.upper())
            if gp_last == fec_last:
                return True

    return False

# =========================================================
# CORE HELPER FUNCTIONS
# =========================================================
def assign_P_value(pty_str):
    """Assigns P = 1.0 (Dem), P = 0.0 (Rep), P = 0.5 (Neutral/Other)."""
    if pd.isna(pty_str):
        return 0.5
    pty = str(pty_str).upper().strip()
    if pty in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL", "DEMOCRATIC-FARMER-LABOR"]:
        return 1.0
    elif pty in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"]:
        return 0.0
    else:
        return 0.5


def multi_layer_sanity_filter(df, min_spending_threshold):
    filter_results = []
    for idx, row in df.iterrows():
        reasons = []
        off = str(row["office_letter"])

        if off == "S":
            clean_dist = 0
        else:
            try:
                clean_dist = int(float(row["cand_office_district"]))
            except (ValueError, TypeError):
                clean_dist = 0
                reasons.append("Unparseable/Missing District Number")

        if row["ttl_receipts"] <= 0 and row["ttl_disb"] > 0:
            reasons.append("Zero Receipts despite Direct Disbursements")

        if 0 < row["ttl_disb"] < min_spending_threshold:
            reasons.append(f"Low Spending (< ${min_spending_threshold:,})")

        filter_results.append(
            {
                "cand_id": row["cand_id"],
                "clean_district": clean_dist,
                "is_valid": len(reasons) == 0,
                "reasons": "; ".join(reasons) if reasons else "Valid",
            }
        )

    return pd.DataFrame(filter_results)


def compute_macro_stats(fec_yr_df, yr, df_h2h_source=None):
    """Generates standardized macro trend aggregations for a single election year."""
    if fec_yr_df.empty:
        return None

    pty_clean = fec_yr_df["cand_pty_aff"].astype(str).str.strip().str.upper()

    dem_variants = ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL", "DEMOCRATIC-FARMER-LABOR"]
    rep_variants = ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"]

    is_dem = pty_clean.isin(dem_variants)
    is_rep = pty_clean.isin(rep_variants)
    is_ind = ~(is_dem | is_rep)

    incs = fec_yr_df[fec_yr_df["cand_ici"].astype(str).str.upper() == "I"].copy()
    chals = fec_yr_df[fec_yr_df["cand_ici"].astype(str).str.upper() == "C"].copy()
    tot_incs = len(incs)

    if tot_incs == 0:
        return None

    incs_pty = incs["cand_pty_aff"].astype(str).str.strip().str.upper()
    dem_incs = incs_pty.isin(dem_variants).sum()
    rep_incs = incs_pty.isin(rep_variants).sum()
    ind_incs = tot_incs - (dem_incs + rep_incs)

    # Determine which chamber(s) fec_yr_df represents ('H', 'S', or both)
    active_chambers = set()
    if "office_type" in fec_yr_df.columns:
        for ot in fec_yr_df["office_type"].dropna().unique():
            if str(ot).strip().lower() == "house":
                active_chambers.add("H")
            elif str(ot).strip().lower() == "senate":
                active_chambers.add("S")
    if not active_chambers:
        active_chambers = {"H", "S"}

    inc_win_pct, chal_win_pct = np.nan, np.nan
    dem_win_pct, rep_win_pct, ind_win_pct = np.nan, np.nan, np.nan

    # Use ground-truth Green Papers results directly for 2026
    if yr == 2026 and "df_gp_2026" in globals() and not df_gp_2026.empty:
        gp_sub = df_gp_2026[df_gp_2026["chamber"].isin(active_chambers)]
        win_parties = []
        for _, r_grp in gp_sub.groupby("race_id"):
            w_pty, _, _, _ = lookup_2026_actual_winner(r_grp)
            if w_pty != "Pending":
                win_parties.append(w_pty)
        if win_parties:
            s_win = pd.Series(win_parties)
            tot_w = len(s_win)
            dem_win_pct = ((s_win == "DEM").sum() / tot_w) * 100.0
            rep_win_pct = ((s_win == "REP").sum() / tot_w) * 100.0
            ind_win_pct = ((s_win == "IND/OTH").sum() / tot_w) * 100.0

    # Resolve head-to-head source safely whether df_all_hist or df_all is active
    if df_h2h_source is None:
        df_h2h_source = globals().get("df_all")
        if df_h2h_source is None:
            df_h2h_source = globals().get("df_all_hist")

    # Compute H2H incumbent/challenger win rates (and 1998-2024 party win rates)
    df_h2h_yr = (
        df_h2h_source[
            (df_h2h_source["year"] == yr) & (df_h2h_source["chamber"].isin(active_chambers))
        ]
        if df_h2h_source is not None and not df_h2h_source.empty
        else None
    )
    if df_h2h_yr is not None and not df_h2h_yr.empty:
        decided = df_h2h_yr.dropna(subset=["CV"]).copy()
        total_races = len(decided)
        if total_races > 0:
            chal_wins = decided["CV"] > 50
            inc_wins = ~chal_wins

            inc_win_pct = (inc_wins.sum() / total_races) * 100.0
            chal_win_pct = (chal_wins.sum() / total_races) * 100.0

            if yr != 2026 or np.isnan(dem_win_pct):
                inc_p_series = decided["inc_P"] if "inc_P" in decided.columns else (1.0 - decided["P"])
                winner_P = np.where(chal_wins, decided["P"], inc_p_series)
                dem_win_pct = ((winner_P == 1.0).sum() / total_races) * 100.0
                rep_win_pct = ((winner_P == 0.0).sum() / total_races) * 100.0
                ind_win_pct = ((winner_P == 0.5).sum() / total_races) * 100.0

    return {
        "year": yr,
        "dem_incs_pct": dem_incs / tot_incs,
        "rep_incs_pct": rep_incs / tot_incs,
        "ind_incs_pct": ind_incs / tot_incs,
        "inc_exp": incs["total_expenditure"].sum(),
        "chal_exp": chals["total_expenditure"].sum(),
        "dem_exp": fec_yr_df.loc[is_dem, "total_expenditure"].sum(),
        "rep_exp": fec_yr_df.loc[is_rep, "total_expenditure"].sum(),
        "ind_exp": fec_yr_df.loc[is_ind, "total_expenditure"].sum(),
        "dem_dir": fec_yr_df.loc[is_dem, "candidate_raised_spending"].sum(),
        "dem_com": fec_yr_df.loc[is_dem, "party_committee_spending_total"].sum(),
        "dem_ind": fec_yr_df.loc[is_dem, "total_indirect_spending"].sum(),
        "rep_dir": fec_yr_df.loc[is_rep, "candidate_raised_spending"].sum(),
        "rep_com": fec_yr_df.loc[is_rep, "party_committee_spending_total"].sum(),
        "rep_ind": fec_yr_df.loc[is_rep, "total_indirect_spending"].sum(),
        "ind_dir": fec_yr_df.loc[is_ind, "candidate_raised_spending"].sum(),
        "ind_com": fec_yr_df.loc[is_ind, "party_committee_spending_total"].sum(),
        "ind_ind": fec_yr_df.loc[is_ind, "total_indirect_spending"].sum(),
        "inc_win_pct": inc_win_pct,
        "chal_win_pct": chal_win_pct,
        "dem_win_pct": dem_win_pct,
        "rep_win_pct": rep_win_pct,
        "ind_win_pct": ind_win_pct,
    }


# =========================================================
# HELPER DATA LOADERS FOR SINGLE YEAR ELECTION DATA
# =========================================================
def load_year_fec_data(year, base_dir, general_only=True):
    year_str = str(year)[-2:]
    webl_path = os.path.join(
        base_dir, "house_and_senate_direct", f"webl{year_str}", f"webl{year_str}.txt"
    )
    if not os.path.exists(webl_path):
        return pd.DataFrame()

    webl_cols = [
        "cand_id", "cand_name", "cand_ici", "pty_cd", "cand_pty_aff",
        "ttl_receipts", "trans_from_auth", "ttl_disb", "trans_to_auth",
        "coh_bop", "coh_cop", "cand_contrib", "cand_loans", "other_loans",
        "cand_loan_repay", "other_loan_repay", "debts_owed_by", "ttl_indiv_contrib",
        "cand_office_st", "cand_office_district", "spec_election", "prim_election",
        "run_election", "gen_election", "gen_election_precent", "other_pol_cmte_contrib",
        "pol_pty_contrib", "cvg_end_dt", "indiv_refunds", "cmte_refunds",
    ]

    df_webl = pd.read_csv(
        webl_path, sep="|", header=None, names=webl_cols, low_memory=False
    )

    df_webl["clean_disb"] = df_webl["ttl_disb"] - df_webl["trans_to_auth"].fillna(0)
    df_webl["clean_receipts"] = df_webl["ttl_receipts"] - df_webl["trans_from_auth"].fillna(0)
    df_webl["office_letter"] = df_webl["cand_id"].str[0]
    df_webl = df_webl[df_webl["office_letter"].isin(["H", "S"])].copy()
    df_webl = df_webl[
        ~df_webl["cand_office_st"].str.upper().isin(NON_VOTING_DELEGATE_MEMBERS)
    ].copy()
    df_webl = df_webl[df_webl["ttl_disb"] > 0].copy()

    filter_df = multi_layer_sanity_filter(
        df_webl, min_spending_threshold=MIN_SPENDING_THRESHOLD
    )
    df_webl = df_webl.merge(filter_df, on="cand_id")
    df_webl = df_webl[df_webl["is_valid"]].copy()

    office_map = {"H": "[H]", "S": "[S]"}
    df_webl["office_code"] = df_webl["office_letter"].map(office_map)
    df_webl["office_type"] = df_webl["office_letter"].map({"H": "House", "S": "Senate"})

    def get_party_label(pty):
        if pd.isna(pty):
            return "(I)"
        pty = str(pty).upper().strip()
        if pty in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"]:
            return "(D)"
        elif pty in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"]:
            return "(R)"
        return "(I)"

    df_webl["cand_label"] = df_webl.apply(
        lambda row: f"{row['cand_name']} {get_party_label(row['cand_pty_aff'])} {row['office_code']}",
        axis=1,
    )
    df_webl["race_id"] = (
        df_webl["office_letter"]
        + "_"
        + df_webl["cand_office_st"]
        + "_"
        + df_webl["clean_district"].astype(str)
    )

    # Candidate selection for opposition IE routing (highest spender per party)
    sort_col = (
        "ttl_disb"
        if "ttl_disb" in df_webl.columns
        else ("ttl_receipts" if "ttl_receipts" in df_webl.columns else None)
    )
    if sort_col:
        df_webl_sorted = df_webl.sort_values(
            by=["race_id", sort_col], ascending=[True, False]
        )
    else:
        df_webl_sorted = df_webl.copy()

    idx_dem_sorted = df_webl_sorted["cand_pty_aff"].isin(
        ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"]
    )
    idx_rep_sorted = df_webl_sorted["cand_pty_aff"].isin(
        ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"]
    )

    main_dems = (
        df_webl_sorted.loc[idx_dem_sorted]
        .drop_duplicates(subset=["race_id"], keep="first")
        .set_index("race_id")["cand_id"]
        .to_dict()
    )
    main_reps = (
        df_webl_sorted.loc[idx_rep_sorted]
        .drop_duplicates(subset=["race_id"], keep="first")
        .set_index("race_id")["cand_id"]
        .to_dict()
    )

    comm_path = os.path.join(
        base_dir, "committee_summaries", f"committee_summary_{year}.csv"
    )
    if os.path.exists(comm_path):
        df_party = pd.read_csv(comm_path, low_memory=False)
        if "transaction_tp" in df_party.columns:
            df_party["transaction_tp"] = df_party["transaction_tp"].astype(str).str.upper()
            if general_only and "fec_election_tp" in df_party.columns:
                df_party_coord = df_party[
                    (df_party["cand_id"].notna())
                    & (df_party["cand_id"] != "")
                    & (df_party["transaction_tp"] == "24C")
                    & (
                        df_party["fec_election_tp"]
                        .astype(str)
                        .str.strip()
                        .str.upper()
                        .str.startswith("G")
                    )
                ].copy()
            else:
                df_party_coord = df_party[
                    (df_party["cand_id"].notna())
                    & (df_party["cand_id"] != "")
                    & (df_party["transaction_tp"] == "24C")
                ].copy()
            party_contrib_agg = (
                df_party_coord.groupby("cand_id")["transaction_amt"].sum().reset_index()
            )
            party_contrib_agg.rename(
                columns={"transaction_amt": "party_coordinated_expenditures"},
                inplace=True,
            )
        else:
            party_contrib_agg = pd.DataFrame(
                columns=["cand_id", "party_coordinated_expenditures"]
            )
    else:
        party_contrib_agg = pd.DataFrame(
            columns=["cand_id", "party_coordinated_expenditures"]
        )

    ie_path = os.path.join(
        base_dir, "independent_expenditures", f"independent_expenditure_{year}.csv"
    )
    if os.path.exists(ie_path):
        df_ie = pd.read_csv(ie_path, low_memory=False)
        if {"spe_id", "cand_id", "dissem_dt", "exp_amo"}.issubset(df_ie.columns):
            df_ie = df_ie.sort_values(
                by=["spe_id", "cand_id", "dissem_dt"]
            ).drop_duplicates(
                subset=["spe_id", "cand_id", "dissem_dt", "exp_amo"], keep="last"
            )
        if general_only:
            ele_col = (
                "fec_election_tp"
                if "fec_election_tp" in df_ie.columns
                else ("can_office_ele" if "can_office_ele" in df_ie.columns else None)
            )
            if ele_col and ele_col in df_ie.columns:
                df_ie = df_ie[
                    df_ie[ele_col]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .str.startswith("G")
                ].copy()

        df_ie["can_office_dis_clean"] = (
            pd.to_numeric(df_ie["can_office_dis"], errors="coerce").fillna(0).astype(int)
        )
        if "can_office" in df_ie.columns:
            df_ie.loc[df_ie["can_office"] == "S", "can_office_dis_clean"] = 0
            df_ie["race_id"] = (
                df_ie["can_office"]
                + "_"
                + df_ie["can_office_state"]
                + "_"
                + df_ie["can_office_dis_clean"].astype(str)
            )

        ie_agg = (
            df_ie.groupby(["cand_id", "sup_opp"])["exp_amo"]
            .sum()
            .unstack(fill_value=0)
            .reset_index()
        )
        if "S" not in ie_agg.columns:
            ie_agg["S"] = 0
        if "O" not in ie_agg.columns:
            ie_agg["O"] = 0

        opp_transfers = []
        for idx, row in df_ie[df_ie["sup_opp"] == "O"].iterrows():
            race = row.get("race_id", "")
            target_party = str(row.get("cand_pty_aff", "")).upper().strip()
            if target_party in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"] and race in main_reps:
                opp_transfers.append(
                    {"cand_id": main_reps[race], "opp_benefit": row["exp_amo"]}
                )
            elif target_party in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"] and race in main_dems:
                opp_transfers.append(
                    {"cand_id": main_dems[race], "opp_benefit": row["exp_amo"]}
                )

        df_opp_transfers = pd.DataFrame(opp_transfers)
        if not df_opp_transfers.empty:
            df_opp_transfers = (
                df_opp_transfers.groupby("cand_id")["opp_benefit"].sum().reset_index()
            )
        else:
            df_opp_transfers = pd.DataFrame(columns=["cand_id", "opp_benefit"])
    else:
        ie_agg = pd.DataFrame(columns=["cand_id", "S", "O"])
        df_opp_transfers = pd.DataFrame(columns=["cand_id", "opp_benefit"])

    final_df = df_webl[
        [
            "cand_id", "cand_name", "cand_label", "cand_pty_aff", "cand_ici",
            "office_type", "race_id", "ttl_receipts", "ttl_disb", "trans_to_auth",
            "trans_from_auth", "pol_pty_contrib", "other_pol_cmte_contrib",
            "gen_election", "prim_election", "cvg_end_dt",
        ]
    ].copy()

    final_df = final_df.merge(ie_agg[["cand_id", "S", "O"]], on="cand_id", how="left")
    final_df = final_df.merge(df_opp_transfers, on="cand_id", how="left")
    final_df = final_df.merge(party_contrib_agg, on="cand_id", how="left")

    numeric_cols = [
        "S", "O", "opp_benefit", "party_coordinated_expenditures",
        "trans_to_auth", "trans_from_auth", "pol_pty_contrib", "other_pol_cmte_contrib",
    ]
    for col in numeric_cols:
        if col in final_df.columns:
            final_df[col] = pd.to_numeric(final_df[col], errors="coerce").fillna(0.0)

    if general_only:
        gen_disb = pd.to_numeric(final_df["gen_election"], errors="coerce").fillna(0)
        final_df["direct_spending"] = np.where(
            gen_disb > 0, gen_disb, final_df["ttl_disb"] - final_df["trans_to_auth"].fillna(0)
        )
    else:
        final_df["direct_spending"] = final_df["ttl_disb"] - final_df["trans_to_auth"].fillna(0)

    final_df["incoming_party_pac_funding"] = (
        final_df["trans_from_auth"].fillna(0)
        + final_df["pol_pty_contrib"].fillna(0)
        + final_df["other_pol_cmte_contrib"].fillna(0)
    )
    final_df["candidate_raised_spending"] = (
        final_df["direct_spending"] - final_df["incoming_party_pac_funding"]
    ).clip(lower=0)
    final_df["party_committee_spending_total"] = (
        final_df["incoming_party_pac_funding"] + final_df["party_coordinated_expenditures"]
    )
    final_df["independent_support"] = final_df["S"]
    final_df["independent_opposition_benefit"] = final_df["opp_benefit"]
    final_df["total_indirect_spending"] = (
        final_df["independent_support"] + final_df["independent_opposition_benefit"]
    )

    final_df["total_expenditure"] = (
        final_df["candidate_raised_spending"]
        + final_df["party_committee_spending_total"]
        + final_df["total_indirect_spending"]
    )
    final_df["year"] = year
    return final_df


def load_historical_file(file_path):
    try:
        df = pd.read_csv(file_path, low_memory=False)
        if len(df.columns) > 1:
            return df
    except Exception:
        pass
    try:
        return pd.read_csv(file_path, sep="\t", low_memory=False)
    except Exception:
        return pd.read_csv(file_path, sep=None, engine="python")


# =========================================================
# STEP 1: REFRESH 2026 REMOTE DATA SOURCES
# =========================================================
if REFRESH_2026_FEC_DATA or REFRESH_2026_VOTES_DATA:
    refresh_2026_sources()


# =========================================================
# STEP 2: LOAD CACHE OR RUN HISTORICAL PROCESSING (1998-2024)
# =========================================================
print("\n" + "=" * 75)
print("  MULTI-YEAR CAMPAIGN FINANCE & REGRESSION ANALYSIS (1998-2026)  ")
print("=" * 75)

df_hist_house = load_historical_file(hist_house_path)
if "stage" in df_hist_house.columns:
    df_hist_house = df_hist_house[
        df_hist_house["stage"].astype(str).str.upper() == "GEN"
    ].copy()
district_col = (
    "district"
    if "district" in df_hist_house.columns
    else ("dist" if "dist" in df_hist_house.columns else df_hist_house.columns[7])
)
df_hist_house["office_letter"] = "H"
df_hist_house["clean_district"] = (
    pd.to_numeric(df_hist_house[district_col], errors="coerce").fillna(0).astype(int)
)
df_hist_house["race_id"] = (
    "H_"
    + df_hist_house["state_po"].astype(str).str.upper()
    + "_"
    + df_hist_house["clean_district"].astype(str)
)

if (
    not FORCE_RECALCULATE_HISTORICAL
    and os.path.exists(cache_df_all_path)
    and os.path.exists(cache_df_macro_path)
):
    print("--> CHECKPOINT LOADED: Reading historical 1998-2024 dataset from cache...")
    df_all_hist = pd.read_csv(cache_df_all_path)
    df_macro_hist = pd.read_csv(cache_df_macro_path)
    print(f"--> Loaded {len(df_all_hist):,} historical race observations (1998-2024).")
else:
    print("--> CACHE MISS/OVERRIDE: Processing historical dataset from raw files (1998-2024)...")
    df_hist_senate = load_historical_file(hist_senate_path)
    if "stage" in df_hist_senate.columns:
        df_hist_senate = df_hist_senate[
            df_hist_senate["stage"].astype(str).str.upper() == "GEN"
        ].copy()
    df_hist_senate["race_id"] = (
        "S_" + df_hist_senate["state_po"].astype(str).str.upper() + "_0"
    )

    hist_years = list(range(1998, 2025, 2))
    all_years_pairs = []

    for yr in hist_years:
        print(f"    [Pass 1] Processing H2H Races for Year {yr}...")
        fec_yr_df = load_year_fec_data(yr, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)
        if fec_yr_df.empty:
            continue

        hist_yr_h = df_hist_house[df_hist_house["year"] == yr].copy()
        hist_yr_dem_rep_h = hist_yr_h[
            hist_yr_h["party"]
            .astype(str)
            .str.upper()
            .isin(["DEMOCRAT", "DEMOCRATIC", "REPUBLICAN", "DEM", "REP"])
        ].copy()

        hist_yr_s = df_hist_senate[df_hist_senate["year"] == yr].copy()
        party_col_s = "party_detailed" if "party_detailed" in hist_yr_s.columns else "party"
        vote_col_s = "candidatevotes" if "candidatevotes" in hist_yr_s.columns else "votes"
        hist_yr_dem_rep_s = hist_yr_s[
            hist_yr_s[party_col_s]
            .astype(str)
            .str.upper()
            .isin(["DEMOCRAT", "DEMOCRATIC", "REPUBLICAN", "DEM", "REP"])
        ].copy()

        is_redistricting_yr = yr in REDISTRICTING_YEARS
        hist_prev_h = df_hist_house[df_hist_house["year"] == (yr - 2)].copy()
        prev_party_shares = {}

        if not is_redistricting_yr and not hist_prev_h.empty:
            prev_dem_rep = hist_prev_h[
                hist_prev_h["party"]
                .astype(str)
                .str.upper()
                .isin(["DEMOCRAT", "DEMOCRATIC", "REPUBLICAN", "DEM", "REP"])
            ].copy()
            for r_id, r_grp in prev_dem_rep.groupby("race_id"):
                tot_v = r_grp["candidatevotes"].sum()
                if tot_v > 0:
                    dem_v = r_grp[
                        r_grp["party"]
                        .astype(str)
                        .str.upper()
                        .isin(["DEMOCRAT", "DEMOCRATIC", "DEM"])
                    ]["candidatevotes"].sum()
                    rep_v = r_grp[
                        r_grp["party"].astype(str).str.upper().isin(["REPUBLICAN", "REP"])
                    ]["candidatevotes"].sum()
                    prev_party_shares[r_id] = {
                        "DEM": (dem_v / tot_v) * 100,
                        "REP": (rep_v / tot_v) * 100,
                    }

        for race_id, group in fec_yr_df.groupby("race_id"):
            chamber = "H" if race_id.startswith("H_") else "S"
            incumbents = group[group["cand_ici"].astype(str).str.upper() == "I"]
            challengers = group[group["cand_ici"].astype(str).str.upper() == "C"]

            if not incumbents.empty and not challengers.empty:
                inc = incumbents.nlargest(1, "total_expenditure").iloc[0]
                chal = challengers.nlargest(1, "total_expenditure").iloc[0]

                P = assign_P_value(chal["cand_pty_aff"])
                chal_party_code = "DEM" if P == 1.0 else ("REP" if P == 0.0 else "IND/OTH")

                if chamber == "H":
                    hist_race = hist_yr_dem_rep_h[hist_yr_dem_rep_h["race_id"] == race_id]
                    tot_votes = hist_race["candidatevotes"].sum()
                    if tot_votes > 0:
                        chal_party_rows = hist_race[
                            hist_race["party"]
                            .astype(str)
                            .str.upper()
                            .isin(
                                ["DEMOCRAT", "DEMOCRATIC", "DEM"]
                                if P == 1.0
                                else ["REPUBLICAN", "REP"]
                            )
                        ]
                        chal_votes = (
                            chal_party_rows["candidatevotes"].sum()
                            if not chal_party_rows.empty
                            else 0
                        )
                        CV = (chal_votes / tot_votes) * 100
                    else:
                        CV = np.nan

                    CPS = (
                        prev_party_shares[race_id].get(chal_party_code, np.nan)
                        if not is_redistricting_yr and race_id in prev_party_shares
                        else np.nan
                    )
                    inc_name_clean = str(inc["cand_name"]).strip().upper()
                    prev_inc_match = (
                        hist_prev_h[
                            (hist_prev_h["race_id"] == race_id)
                            & (
                                hist_prev_h["candidate"]
                                .astype(str)
                                .str.upper()
                                .str.contains(inc_name_clean[:5], na=False)
                            )
                        ]
                        if not hist_prev_h.empty
                        else pd.DataFrame()
                    )
                    IP = 1 if not prev_inc_match.empty else 0

                    yrs_count, curr_yr = 0, yr - 2
                    while True:
                        hist_check = df_hist_house[
                            (df_hist_house["year"] == curr_yr)
                            & (df_hist_house["race_id"] == race_id)
                        ]
                        inc_win = hist_check[
                            hist_check["candidate"]
                            .astype(str)
                            .str.upper()
                            .str.contains(inc_name_clean[:5], na=False)
                        ]
                        if not inc_win.empty:
                            yrs_count += 2
                            curr_yr -= 2
                        else:
                            break
                    YRS = yrs_count
                else:
                    hist_race = hist_yr_dem_rep_s[hist_yr_dem_rep_s["race_id"] == race_id]
                    tot_votes = hist_race[vote_col_s].sum()
                    if tot_votes > 0:
                        chal_party_rows = hist_race[
                            hist_race[party_col_s]
                            .astype(str)
                            .str.upper()
                            .isin(
                                ["DEMOCRAT", "DEMOCRATIC", "DEM"]
                                if P == 1.0
                                else ["REPUBLICAN", "REP"]
                            )
                        ]
                        chal_votes = (
                            chal_party_rows[vote_col_s].sum()
                            if not chal_party_rows.empty
                            else 0
                        )
                        CV = (chal_votes / tot_votes) * 100
                    else:
                        CV = np.nan
                    CPS, IP, YRS = np.nan, np.nan, np.nan

                CE = chal["total_expenditure"] / 1000.0
                IE = inc["total_expenditure"] / 1000.0

                all_years_pairs.append(
                    {
                        "year": yr,
                        "race_id": race_id,
                        "chamber": chamber,
                        "CV": CV,
                        "CE": CE,
                        "IE": IE,
                        "P": P,
                        "inc_P": assign_P_value(inc["cand_pty_aff"]),
                        "CPS": CPS,
                        "IP": IP,
                        "YRS": YRS,
                        "lnCE": np.log(max(chal["total_expenditure"], 1.0)),
                        "lnIE": np.log(max(inc["total_expenditure"], 1.0)),
                    }
                )

    df_all_hist = pd.DataFrame(all_years_pairs)

    macro_data = []
    for yr in hist_years:
        fec_yr_df = load_year_fec_data(yr, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)
        if fec_yr_df.empty:
            continue
        macro_stat = compute_macro_stats(fec_yr_df, yr, df_h2h_source=df_all_hist)
        if macro_stat:
            macro_data.append(macro_stat)

    df_macro_hist = pd.DataFrame(macro_data)
    df_all_hist.to_csv(cache_df_all_path, index=False)
    df_macro_hist.to_csv(cache_df_macro_path, index=False)
    print("--> CHECKPOINT CREATED: Saved 1998-2024 processed data to cache directory.")

if not FORCE_RECALCULATE_HISTORICAL and os.path.exists(cache_df_macro_chamber_path):
    df_macro_chamber_hist = pd.read_csv(cache_df_macro_chamber_path)
else:
    macro_chamber_data = []
    for yr in range(1998, 2025, 2):
        fec_yr_df = load_year_fec_data(yr, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)
        if fec_yr_df.empty:
            continue
        for chamber, office_type in [("House", "House"), ("Senate", "Senate")]:
            c_code = "H" if chamber == "House" else "S"
            df_h2h_c = df_all_hist[
                (df_all_hist["year"] == yr) & (df_all_hist["chamber"] == c_code)
            ]
            chamber_stats = compute_macro_stats(
                fec_yr_df[fec_yr_df["office_type"] == office_type],
                yr,
                df_h2h_source=df_all_hist,
            )
            if chamber_stats:
                chamber_stats["chamber"] = chamber
                macro_chamber_data.append(chamber_stats)
    df_macro_chamber_hist = pd.DataFrame(macro_chamber_data)
    df_macro_chamber_hist.to_csv(cache_df_macro_chamber_path, index=False)


# =========================================================
# STEP 3: INTEGRATE 2026 FEC & GREEN PAPERS VOTE DATA
# =========================================================
print("\n" + "=" * 75)
print("  BUILDING 2026 HEAD-TO-HEAD DATASET WITH PARTIAL VOTE SHARES  ")
print("=" * 75)

fec_2026 = load_year_fec_data(2026, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)
df_gp_2026 = load_green_papers_2026(GREEN_PAPERS_2026_PATH)

# 2024 baseline party shares for 2026 House CPS
hist_2024_house = df_hist_house[df_hist_house["year"] == 2024].copy()
prev_house_shares_26 = {}
if not hist_2024_house.empty:
    prev_dem_rep_24 = hist_2024_house[
        hist_2024_house["party"]
        .astype(str)
        .str.upper()
        .isin(["DEMOCRAT", "DEMOCRATIC", "REPUBLICAN", "DEM", "REP"])
    ].copy()
    for r_id, r_grp in prev_dem_rep_24.groupby("race_id"):
        tot_v = r_grp["candidatevotes"].sum()
        if tot_v > 0:
            dem_v = r_grp[
                r_grp["party"].astype(str).str.upper().isin(["DEMOCRAT", "DEMOCRATIC", "DEM"])
            ]["candidatevotes"].sum()
            rep_v = r_grp[
                r_grp["party"].astype(str).str.upper().isin(["REPUBLICAN", "REP"])
            ]["candidatevotes"].sum()
            prev_house_shares_26[r_id] = {
                "DEM": (dem_v / tot_v) * 100,
                "REP": (rep_v / tot_v) * 100,
            }

pairs_2026 = []
excluded_non_running_inc = 0

if not fec_2026.empty:
    for race_id, group in fec_2026.groupby("race_id"):
        chamber = "H" if race_id.startswith("H_") else "S"
        incumbents = group[group["cand_ici"].astype(str).str.upper() == "I"]
        challengers = group[group["cand_ici"].astype(str).str.upper() == "C"]

        if not incumbents.empty and not challengers.empty:
            inc = incumbents.nlargest(1, "total_expenditure").iloc[0]
            chal = challengers.nlargest(1, "total_expenditure").iloc[0]

            gp_race = (
                df_gp_2026[df_gp_2026["race_id"] == race_id]
                if not df_gp_2026.empty
                else pd.DataFrame()
            )

            # Exclude races where the FEC incumbent retired or lost their primary
            if not df_gp_2026.empty and not incumbent_ran_in_2026_general(gp_race, inc):
                excluded_non_running_inc += 1
                continue

            P = assign_P_value(chal["cand_pty_aff"])
            chal_party_code = "DEM" if P == 1.0 else ("REP" if P == 0.0 else "IND/OTH")

            inc_votes, chal_votes = lookup_2026_pair_votes(gp_race, inc, chal)
            if (
                pd.notna(inc_votes)
                and pd.notna(chal_votes)
                and (inc_votes + chal_votes) > 0
            ):
                CV = (chal_votes / (inc_votes + chal_votes)) * 100.0
            else:
                CV = np.nan

            if chamber == "H":
                CPS = prev_house_shares_26.get(race_id, {}).get(chal_party_code, np.nan)
                inc_name_clean = str(inc["cand_name"]).strip().upper()
                prev_inc_match = (
                    hist_2024_house[
                        (hist_2024_house["race_id"] == race_id)
                        & (
                            hist_2024_house["candidate"]
                            .astype(str)
                            .str.upper()
                            .str.contains(inc_name_clean[:5], na=False)
                        )
                    ]
                    if not hist_2024_house.empty
                    else pd.DataFrame()
                )
                IP = 1 if not prev_inc_match.empty else 0

                yrs_count, curr_yr = 0, 2024
                while True:
                    hist_check = df_hist_house[
                        (df_hist_house["year"] == curr_yr)
                        & (df_hist_house["race_id"] == race_id)
                    ]
                    inc_win = hist_check[
                        hist_check["candidate"]
                        .astype(str)
                        .str.upper()
                        .str.contains(inc_name_clean[:5], na=False)
                    ]
                    if not inc_win.empty:
                        yrs_count += 2
                        curr_yr -= 2
                    else:
                        break
                YRS = yrs_count
            else:
                CPS, IP, YRS = np.nan, np.nan, np.nan

            CE = chal["total_expenditure"] / 1000.0
            IE = inc["total_expenditure"] / 1000.0

            pairs_2026.append(
                {
                    "year": 2026,
                    "race_id": race_id,
                    "chamber": chamber,
                    "CV": CV,
                    "CE": CE,
                    "IE": IE,
                    "P": P,
                    "inc_P": assign_P_value(inc["cand_pty_aff"]),
                    "CPS": CPS,
                    "IP": IP,
                    "YRS": YRS,
                    "lnCE": np.log(max(chal["total_expenditure"], 1.0)),
                    "lnIE": np.log(max(inc["total_expenditure"], 1.0)),
                }
            )

df_2026_pairs = pd.DataFrame(pairs_2026)
if not df_2026_pairs.empty:
    n_house_26 = df_2026_pairs[df_2026_pairs["chamber"] == "H"]["CV"].notna().sum()
    n_senate_26 = df_2026_pairs[df_2026_pairs["chamber"] == "S"]["CV"].notna().sum()
    print(
        f"--> Matched 2026 H2H races with reported votes: "
        f"{n_house_26} House races, {n_senate_26} Senate races."
    )
    df_all = pd.concat([df_all_hist, df_2026_pairs], ignore_index=True)
else:
    df_all = df_all_hist.copy()

if excluded_non_running_inc > 0:
    print(
        f"--> Excluded {excluded_non_running_inc} races where the FEC incumbent "
        "did not run in the 2026 general election (primary loss or retirement)."
    )

# Build combined macro datasets (1998-2026)
if not fec_2026.empty:
    macro_2026 = compute_macro_stats(fec_2026, 2026, df_h2h_source=df_all)
    df_macro = (
        pd.concat([df_macro_hist, pd.DataFrame([macro_2026])], ignore_index=True)
        if macro_2026
        else df_macro_hist.copy()
    )

    macro_chamber_2026 = []
    for chamber, office_type in [("House", "House"), ("Senate", "Senate")]:
        c_code = "H" if chamber == "House" else "S"
        chamber_stats = compute_macro_stats(
            fec_2026[fec_2026["office_type"] == office_type],
            2026,
            df_h2h_source=df_all,
        )
        if chamber_stats:
            chamber_stats["chamber"] = chamber
            macro_chamber_2026.append(chamber_stats)
    df_macro_chamber = pd.concat(
        [df_macro_chamber_hist, pd.DataFrame(macro_chamber_2026)], ignore_index=True
    )
else:
    df_macro = df_macro_hist.copy()
    df_macro_chamber = df_macro_chamber_hist.copy()


# =========================================================
# STEP 4: RUN REGRESSIONS (1998-2026) & SAVE CSV TABLES
# =========================================================
print("\n" + "=" * 75)
print("  RUNNING REGRESSIONS (1998-2026) & SAVING CSV TABLES  ")
print("=" * 75)

reg_years = [y for y in range(1998, 2027, 2) if y in df_all["year"].unique()]
model1_res, model2_res, model3_res = [], [], []
csv_table_data = []
coefs_m1, coefs_m3 = [], []
rmses_m1, rmses_m3 = [], []

# --- JACOBSON 1972/1974 REFERENCE DATA ---
model1_res.extend(
    [
        {"year": 1972, "variable": "CE", "std_coef": 0.51, "std_ci_lower": 0.51, "std_ci_upper": 0.51},
        {"year": 1972, "variable": "IE", "std_coef": -0.01, "std_ci_lower": -0.01, "std_ci_upper": -0.01},
        {"year": 1972, "variable": "P", "std_coef": -0.03, "std_ci_lower": -0.03, "std_ci_upper": -0.03},
        {"year": 1972, "variable": "CPS", "std_coef": 0.33, "std_ci_lower": 0.33, "std_ci_upper": 0.33},
        {"year": 1974, "variable": "CE", "std_coef": 0.48, "std_ci_lower": 0.48, "std_ci_upper": 0.48},
        {"year": 1974, "variable": "IE", "std_coef": -0.11, "std_ci_lower": -0.11, "std_ci_upper": -0.11},
        {"year": 1974, "variable": "P", "std_coef": 0.42, "std_ci_lower": 0.42, "std_ci_upper": 0.42},
        {"year": 1974, "variable": "CPS", "std_coef": 0.28, "std_ci_lower": 0.28, "std_ci_upper": 0.28},
    ]
)
csv_table_data.extend(
    [
        {"Year": 1972, "N": 296, "Model": "Model 1 (CV OLS - House)", "Variable": "Intercept (a)", "Coefficient": 20.7, "t_ratio": np.nan, "Std_Coefficient": np.nan, "R_squared": 0.49, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 1 (CV OLS - House)", "Variable": "CE", "Coefficient": 0.112, "t_ratio": 9.42, "Std_Coefficient": 0.51, "R_squared": 0.49, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 1 (CV OLS - House)", "Variable": "IE", "Coefficient": -0.002, "t_ratio": -0.14, "Std_Coefficient": -0.01, "R_squared": 0.49, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 1 (CV OLS - House)", "Variable": "P", "Coefficient": -0.47, "t_ratio": -0.61, "Std_Coefficient": -0.03, "R_squared": 0.49, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 1 (CV OLS - House)", "Variable": "CPS", "Coefficient": 0.299, "t_ratio": 6.94, "Std_Coefficient": 0.33, "R_squared": 0.49, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 1 (CV OLS - House)", "Variable": "Intercept (a)", "Coefficient": 15.6, "t_ratio": np.nan, "Std_Coefficient": np.nan, "R_squared": 0.65, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 1 (CV OLS - House)", "Variable": "CE", "Coefficient": 0.121, "t_ratio": 10.45, "Std_Coefficient": 0.48, "R_squared": 0.65, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 1 (CV OLS - House)", "Variable": "IE", "Coefficient": -0.028, "t_ratio": -2.34, "Std_Coefficient": -0.11, "R_squared": 0.65, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 1 (CV OLS - House)", "Variable": "P", "Coefficient": 9.78, "t_ratio": 11.19, "Std_Coefficient": 0.42, "R_squared": 0.65, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 1 (CV OLS - House)", "Variable": "CPS", "Coefficient": 0.351, "t_ratio": 7.75, "Std_Coefficient": 0.28, "R_squared": 0.65, "Data_Status": "Final"},
    ]
)

model2_res.extend(
    [
        {"year": 1972, "variable": "CE", "std_coef": 0.54, "std_ci_lower": 0.54, "std_ci_upper": 0.54},
        {"year": 1972, "variable": "P", "std_coef": 0.04, "std_ci_lower": 0.04, "std_ci_upper": 0.04},
        {"year": 1972, "variable": "CPS", "std_coef": 0.06, "std_ci_lower": 0.06, "std_ci_upper": 0.06},
        {"year": 1972, "variable": "IP", "std_coef": 0.13, "std_ci_lower": 0.13, "std_ci_upper": 0.13},
        {"year": 1972, "variable": "YRS", "std_coef": -0.15, "std_ci_lower": -0.15, "std_ci_upper": -0.15},
        {"year": 1974, "variable": "CE", "std_coef": 0.51, "std_ci_lower": 0.51, "std_ci_upper": 0.51},
        {"year": 1974, "variable": "P", "std_coef": 0.14, "std_ci_lower": 0.14, "std_ci_upper": 0.14},
        {"year": 1974, "variable": "CPS", "std_coef": 0.14, "std_ci_lower": 0.14, "std_ci_upper": 0.14},
        {"year": 1974, "variable": "IP", "std_coef": 0.00, "std_ci_lower": 0.00, "std_ci_upper": 0.00},
        {"year": 1974, "variable": "YRS", "std_coef": -0.01, "std_ci_lower": -0.01, "std_ci_upper": -0.01},
    ]
)
csv_table_data.extend(
    [
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "Intercept (a)", "Coefficient": 28.08, "t_ratio": np.nan, "Std_Coefficient": np.nan, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "CE", "Coefficient": 0.522, "t_ratio": 10.33, "Std_Coefficient": 0.54, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "P", "Coefficient": 3.31, "t_ratio": 0.87, "Std_Coefficient": 0.04, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "CPS", "Coefficient": 0.224, "t_ratio": 1.05, "Std_Coefficient": 0.06, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "IP", "Coefficient": 10.50, "t_ratio": 2.69, "Std_Coefficient": 0.13, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "YRS", "Coefficient": -0.789, "t_ratio": -2.69, "Std_Coefficient": -0.15, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "PO", "Coefficient": 3.10, "t_ratio": 0.69, "Std_Coefficient": 0.03, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1972, "N": 296, "Model": "Model 2 (IE OLS - House)", "Variable": "L", "Coefficient": 0.89, "t_ratio": 0.14, "Std_Coefficient": 0.01, "R_squared": 0.39, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "Intercept (a)", "Coefficient": 14.11, "t_ratio": np.nan, "Std_Coefficient": np.nan, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "CE", "Coefficient": 0.495, "t_ratio": 10.30, "Std_Coefficient": 0.51, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "P", "Coefficient": 12.69, "t_ratio": 2.88, "Std_Coefficient": 0.14, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "CPS", "Coefficient": 0.673, "t_ratio": 3.05, "Std_Coefficient": 0.14, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "IP", "Coefficient": 0.10, "t_ratio": 0.02, "Std_Coefficient": 0.00, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "YRS", "Coefficient": -0.035, "t_ratio": -0.11, "Std_Coefficient": -0.01, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "PO", "Coefficient": 6.79, "t_ratio": 1.45, "Std_Coefficient": 0.07, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 319, "Model": "Model 2 (IE OLS - House)", "Variable": "L", "Coefficient": -12.50, "t_ratio": -2.00, "Std_Coefficient": -0.10, "R_squared": 0.47, "Data_Status": "Final"},
    ]
)

model3_res.extend(
    [
        {"year": 1972, "variable": "lnCE", "std_coef": 0.78, "std_ci_lower": 0.78, "std_ci_upper": 0.78},
        {"year": 1972, "variable": "lnIE", "std_coef": -0.49, "std_ci_lower": -0.49, "std_ci_upper": -0.49},
        {"year": 1972, "variable": "P", "std_coef": 0.14, "std_ci_lower": 0.14, "std_ci_upper": 0.14},
        {"year": 1974, "variable": "lnCE", "std_coef": 0.78, "std_ci_lower": 0.78, "std_ci_upper": 0.78},
        {"year": 1974, "variable": "lnIE", "std_coef": -0.20, "std_ci_lower": -0.20, "std_ci_upper": -0.20},
        {"year": 1974, "variable": "P", "std_coef": 0.55, "std_ci_lower": 0.55, "std_ci_upper": 0.55},
    ]
)
csv_table_data.extend(
    [
        {"Year": 1972, "N": 25, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "Intercept (a)", "Coefficient": 41.8, "t_ratio": np.nan, "Std_Coefficient": np.nan, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1972, "N": 25, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "lnCE", "Coefficient": 5.55, "t_ratio": 4.15, "Std_Coefficient": 0.78, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1972, "N": 25, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "lnIE", "Coefficient": -4.81, "t_ratio": -2.77, "Std_Coefficient": -0.49, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1972, "N": 25, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "P", "Coefficient": 2.49, "t_ratio": 0.81, "Std_Coefficient": 0.14, "R_squared": 0.47, "Data_Status": "Final"},
        {"Year": 1974, "N": 22, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "Intercept (a)", "Coefficient": 35.4, "t_ratio": np.nan, "Std_Coefficient": np.nan, "R_squared": 0.81, "Data_Status": "Final"},
        {"Year": 1974, "N": 22, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "lnCE", "Coefficient": 3.77, "t_ratio": 3.69, "Std_Coefficient": 0.78, "R_squared": 0.81, "Data_Status": "Final"},
        {"Year": 1974, "N": 22, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "lnIE", "Coefficient": -1.39, "t_ratio": -0.98, "Std_Coefficient": -0.20, "R_squared": 0.81, "Data_Status": "Final"},
        {"Year": 1974, "N": 22, "Model": "Model 3 (CV Semilog - Senate)", "Variable": "P", "Coefficient": 8.26, "t_ratio": 5.18, "Std_Coefficient": 0.55, "R_squared": 0.81, "Data_Status": "Final"},
    ]
)


def add_jacobson_confidence_intervals(coefficient_rows, model_name, predictor_count):
    """Approximate 95% standardized-coefficient CIs from Jacobson's rounded tables."""
    for coefficient in coefficient_rows:
        if coefficient["year"] >= 1998:
            continue
        table_row = next(
            row
            for row in csv_table_data
            if row["Year"] == coefficient["year"]
            and row["Model"] == model_name
            and row["Variable"] == coefficient["variable"]
        )
        degrees_freedom = table_row["N"] - predictor_count - 1
        critical_value = stats.t.ppf(0.975, degrees_freedom)
        std_coef = coefficient["std_coef"]
        t_ratio = table_row["t_ratio"]

        if std_coef == 0:
            rounding_bound = 0.005
            min_abs_t = max(abs(t_ratio) - 0.005, 0.005)
            margin = critical_value * rounding_bound / min_abs_t + rounding_bound
        else:
            margin = critical_value * abs(std_coef / t_ratio)

        coefficient["std_ci_lower"] = std_coef - margin
        coefficient["std_ci_upper"] = std_coef + margin


add_jacobson_confidence_intervals(
    model1_res, "Model 1 (CV OLS - House)", predictor_count=4
)
add_jacobson_confidence_intervals(
    model2_res, "Model 2 (IE OLS - House)", predictor_count=7
)
add_jacobson_confidence_intervals(
    model3_res, "Model 3 (CV Semilog - Senate)", predictor_count=3
)

# --- MODERN DATA REGRESSION LOOP (1998-2026) ---
for y in reg_years:
    status_label = "Partial (Ballots Still Counting)" if y > 2024 else "Final"

    # Model 1: CV OLS (HOUSE ONLY)
    model1_variables = ["CE", "IE", "P"]
    if y not in REDISTRICTING_YEARS:
        model1_variables.append("CPS")
    sub = (
        df_all[(df_all["year"] == y) & (df_all["chamber"] == "H")]
        .dropna(subset=["CV", *model1_variables])
        .copy()
    )
    if len(sub) > 20:
        m1 = smf.ols(f"CV ~ {' + '.join(model1_variables)}", data=sub).fit()
        if y <= 2024:
            rmses_m1.append(np.sqrt(m1.mse_resid))
            m1_dict = m1.params.to_dict()
            m1_dict["year"] = y
            coefs_m1.append(m1_dict)

        csv_table_data.append(
            {
                "Year": y,
                "N": len(sub),
                "Model": "Model 1 (CV OLS - House)",
                "Variable": "Intercept (a)",
                "Coefficient": round(m1.params["Intercept"], 3),
                "t_ratio": round(m1.tvalues["Intercept"], 2),
                "Std_Coefficient": np.nan,
                "R_squared": round(m1.rsquared, 3),
                "Data_Status": status_label,
            }
        )

        for var in model1_variables:
            std_coef = m1.params[var] * (sub[var].std() / sub["CV"].std())
            model1_res.append(
                {
                    "year": y,
                    "variable": var,
                    "std_coef": std_coef,
                    "std_ci_lower": m1.conf_int().loc[var, 0] * (sub[var].std() / sub["CV"].std()),
                    "std_ci_upper": m1.conf_int().loc[var, 1] * (sub[var].std() / sub["CV"].std()),
                }
            )
            csv_table_data.append(
                {
                    "Year": y,
                    "N": len(sub),
                    "Model": "Model 1 (CV OLS - House)",
                    "Variable": var,
                    "Coefficient": round(m1.params[var], 3),
                    "t_ratio": round(m1.tvalues[var], 2),
                    "Std_Coefficient": round(std_coef, 3),
                    "R_squared": round(m1.rsquared, 3),
                    "Data_Status": status_label,
                }
            )

    # Model 2: IE OLS (HOUSE ONLY)
    model2_variables = ["CE", "P", "IP", "YRS"]
    if y not in REDISTRICTING_YEARS:
        model2_variables.insert(2, "CPS")
    sub2 = (
        df_all[(df_all["year"] == y) & (df_all["chamber"] == "H")]
        .dropna(subset=["IE", *model2_variables])
        .copy()
    )
    if len(sub2) > 20:
        m2 = smf.ols(f"IE ~ {' + '.join(model2_variables)}", data=sub2).fit()
        csv_table_data.append(
            {
                "Year": y,
                "N": len(sub2),
                "Model": "Model 2 (IE OLS - House)",
                "Variable": "Intercept (a)",
                "Coefficient": round(m2.params["Intercept"], 3),
                "t_ratio": round(m2.tvalues["Intercept"], 2),
                "Std_Coefficient": np.nan,
                "R_squared": round(m2.rsquared, 3),
                "Data_Status": status_label,
            }
        )
        for var in model2_variables:
            std_c = m2.params[var] * (sub2[var].std() / sub2["IE"].std())
            model2_res.append(
                {
                    "year": y,
                    "variable": var,
                    "std_coef": std_c,
                    "std_ci_lower": m2.conf_int().loc[var, 0] * (sub2[var].std() / sub2["IE"].std()),
                    "std_ci_upper": m2.conf_int().loc[var, 1] * (sub2[var].std() / sub2["IE"].std()),
                }
            )
            csv_table_data.append(
                {
                    "Year": y,
                    "N": len(sub2),
                    "Model": "Model 2 (IE OLS - House)",
                    "Variable": var,
                    "Coefficient": round(m2.params[var], 3),
                    "t_ratio": round(m2.tvalues[var], 2),
                    "Std_Coefficient": round(std_c, 3),
                    "R_squared": round(m2.rsquared, 3),
                    "Data_Status": status_label,
                }
            )

    # Model 3: CV Semilog (SENATE ONLY: CV ~ lnCE + lnIE + P)
    sub3 = (
        df_all[(df_all["year"] == y) & (df_all["chamber"] == "S")]
        .dropna(subset=["CV", "lnCE", "lnIE", "P"])
        .copy()
    )
    if len(sub3) > 10:
        m3 = smf.ols("CV ~ lnCE + lnIE + P", data=sub3).fit()
        if y <= 2024:
            rmses_m3.append(np.sqrt(m3.mse_resid))
            m3_dict = m3.params.to_dict()
            m3_dict["year"] = y
            coefs_m3.append(m3_dict)

        csv_table_data.append(
            {
                "Year": y,
                "N": len(sub3),
                "Model": "Model 3 (CV Semilog - Senate)",
                "Variable": "Intercept (a)",
                "Coefficient": round(m3.params["Intercept"], 3),
                "t_ratio": round(m3.tvalues["Intercept"], 2),
                "Std_Coefficient": np.nan,
                "R_squared": round(m3.rsquared, 3),
                "Data_Status": status_label,
            }
        )
        for var in ["lnCE", "lnIE", "P"]:
            std_c = m3.params[var] * (sub3[var].std() / sub3["CV"].std())
            model3_res.append(
                {
                    "year": y,
                    "variable": var,
                    "std_coef": std_c,
                    "std_ci_lower": m3.conf_int().loc[var, 0] * (sub3[var].std() / sub3["CV"].std()),
                    "std_ci_upper": m3.conf_int().loc[var, 1] * (sub3[var].std() / sub3["CV"].std()),
                }
            )
            csv_table_data.append(
                {
                    "Year": y,
                    "N": len(sub3),
                    "Model": "Model 3 (CV Semilog - Senate)",
                    "Variable": var,
                    "Coefficient": round(m3.params[var], 3),
                    "t_ratio": round(m3.tvalues[var], 2),
                    "Std_Coefficient": round(std_c, 3),
                    "R_squared": round(m3.rsquared, 3),
                    "Data_Status": status_label,
                }
            )

df_csv_output = pd.DataFrame(csv_table_data)
df_csv_output.to_csv(
    os.path.join(output_fig_dir, "regression_tables_formatted.csv"), index=False
)

df_coefs_m1 = pd.DataFrame(coefs_m1)
df_coefs_m3 = pd.DataFrame(coefs_m3)
df_coefs_m1.to_csv(os.path.join(output_fig_dir, "ols_cv_coefficients.csv"), index=False)
df_coefs_m3.to_csv(
    os.path.join(output_fig_dir, "semilog_cv_coefficients_senate.csv"), index=False
)
print("--> Saved all regression coefficient tables (1972-2026) to CSVs.")


# =========================================================
# STEP 5: PLOTTING FUNCTIONS (WITH 2026 DATA & DISCLAIMERS)
# =========================================================
def add_partial_disclaimer_footer(fig):
    fig.text(
        0.5,
        0.005,
        PARTIAL_2026_DISCLAIMER,
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#333333",
    )


def plot_model_time_series(
    df_res, model_title, filename, vars_to_plot, highlight_redistricting=True
):
    if df_res.empty:
        return

    VAR_LABELS = {
        "CE": "Challenger Expenditure (CE)",
        "IE": "Incumbent Expenditure (IE)",
        "P": "Party (P)",
        "CPS": "Challenger's Party Strength (CPS)",
        "IP": "Incumbent Primary Opposition (IP)",
        "YRS": "Years in Office (YRS)",
        "lnCE": "Log Challenger Expenditure (lnCE)",
        "lnIE": "Log Incumbent Expenditure (lnIE)",
    }

    fig, axes = plt.subplots(
        len(vars_to_plot), 1, figsize=(10.5, 3.2 * len(vars_to_plot)), sharex=True
    )
    if len(vars_to_plot) == 1:
        axes = [axes]

    has_2026 = (df_res["year"] > 2024).any()

    for ax, var in zip(axes, vars_to_plot):
        vdf = df_res[df_res["variable"] == var].sort_values(by="year")
        hist_mask = vdf["year"] <= 1974
        mod_final_mask = (vdf["year"] >= 1998) & (vdf["year"] <= 2024)
        mod_2026_mask = vdf["year"] > 2024

        # 1970s Jacobson Reference Data
        if hist_mask.any():
            reference_df = vdf.loc[hist_mask]
            ax.errorbar(
                reference_df["year"],
                reference_df["std_coef"],
                yerr=np.vstack(
                    (
                        reference_df["std_coef"] - reference_df["std_ci_lower"],
                        reference_df["std_ci_upper"] - reference_df["std_coef"],
                    )
                ),
                fmt="D",
                color="#ff7f0e",
                ecolor="#ff7f0e",
                capsize=3,
                linestyle="None",
                label="Jacobson ('72-'74)",
            )

        # 1998-2024 FEC Final Estimates
        if mod_final_mask.any():
            fec_df = vdf.loc[mod_final_mask]
            groups = (
                (
                    (False, fec_df[~fec_df["year"].isin(REDISTRICTING_YEARS)]),
                    (True, fec_df[fec_df["year"].isin(REDISTRICTING_YEARS)]),
                )
                if highlight_redistricting
                else ((False, fec_df),)
            )
            for is_redistricting, year_df in groups:
                if year_df.empty:
                    continue
                ax.errorbar(
                    year_df["year"],
                    year_df["std_coef"],
                    yerr=np.vstack(
                        (
                            year_df["std_coef"] - year_df["std_ci_lower"],
                            year_df["std_ci_upper"] - year_df["std_coef"],
                        )
                    ),
                    fmt="o",
                    color="#1f77b4",
                    ecolor="#1f77b4",
                    capsize=3,
                    linestyle="None",
                    alpha=0.35 if is_redistricting else 1.0,
                    label=(
                        "Redistricting year (CPS omitted)"
                        if is_redistricting
                        else "F.E.C. estimate (95% CI)"
                    ),
                )

        # 2026 Partial Estimate (Hollow Circle)
        if mod_2026_mask.any():
            df_26 = vdf.loc[mod_2026_mask]
            ax.errorbar(
                df_26["year"],
                df_26["std_coef"],
                yerr=np.vstack(
                    (
                        df_26["std_coef"] - df_26["std_ci_lower"],
                        df_26["std_ci_upper"] - df_26["std_coef"],
                    )
                ),
                fmt="o",
                color="#1f77b4",
                mfc="white",
                mew=1.8,
                ecolor="#1f77b4",
                capsize=3,
                linestyle="None",
                label="2026 Partial Estimate (95% CI)",
            )

        ax.axhline(0, color="red", linestyle="--", alpha=0.7)
        var_display = VAR_LABELS.get(var, var)
        ax.set_title(f"Effect of {var_display} Over Time (Standardized)")
        ax.set_ylabel("Std. Coefficient (\u03B2)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", fontsize=8)
        ax.set_ylim(-1, 1)

        if has_2026:
            ax.axvline(2024.5, color="black", linestyle="--", alpha=0.5)
            ax.text(
                2024.7,
                -0.92,
                "2026 Partial\n(Counting)",
                fontsize=8,
                alpha=0.85,
            )

    axes[-1].set_xlabel("Election Year")
    fig.suptitle(model_title, fontsize=14, fontweight="bold", y=0.995)
    if has_2026:
        add_partial_disclaimer_footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(os.path.join(output_fig_dir, filename), dpi=300, bbox_inches="tight")
    plt.close(fig)


plot_model_time_series(
    pd.DataFrame(model1_res),
    "House Challenger Vote Share (CV) OLS Standardized Coefficients (1972-2026)",
    "model1_standardized.png",
    ["CE", "IE", "P", "CPS"],
)
plot_model_time_series(
    pd.DataFrame(model2_res),
    "House Incumbent Expenditure (IE) OLS Standardized Coefficients (1972-2026)",
    "model2_standardized.png",
    ["CE", "P", "CPS", "IP", "YRS"],
)
plot_model_time_series(
    pd.DataFrame(model3_res),
    "Senate Challenger Vote Share (CV) Semilog Standardized Coefficients (1972-2026)",
    "model3_standardized_senate.png",
    ["lnCE", "lnIE", "P"],
    highlight_redistricting=False,
)


def plot_macro_trends(df_macro, title_scope="Congressional", filename_prefix="macro_"):
    if df_macro.empty:
        return

    def plot_trend(ax_or_plt, x, y, color, label, marker="o", linestyle="-", alpha=1.0, linewidth=1.5):
        hist_mask = x <= 2024
        curr_mask = x > 2024

        ax_or_plt.plot(
            x, y, color=color, linestyle=linestyle, label=label, alpha=alpha, linewidth=linewidth
        )
        if hist_mask.any():
            ax_or_plt.plot(
                x[hist_mask], y[hist_mask], color=color, marker=marker, linestyle="None", alpha=alpha
            )
        if curr_mask.any():
            ax_or_plt.plot(
                x[curr_mask],
                y[curr_mask],
                color=color,
                marker=marker,
                markerfacecolor="white",
                markeredgewidth=1.5,
                linestyle="None",
                alpha=alpha,
            )

    has_2026 = (df_macro["year"] > 2024).any()

    # Figure 1: Incumbents Up for Election by Party Stackplot
    fig = plt.figure(figsize=(10, 6))
    plt.stackplot(
        df_macro["year"],
        df_macro["dem_incs_pct"] * 100,
        df_macro["rep_incs_pct"] * 100,
        df_macro["ind_incs_pct"] * 100,
        labels=["Democrat", "Republican", "Other"],
        colors=["#1f77b4", "#d62728", "#2ca02c"],
        alpha=0.8,
    )

    if has_2026:
        plt.axvline(2024, color="black", linestyle="--", alpha=0.5)
        plt.text(2024.2, 5, "2026\nPartial\nData", fontsize=9, alpha=0.8)
        plt.title(
            f"Percentage of {title_scope} Incumbents Up for Election by Party (1998-2026)",
            fontweight="bold",
        )
        add_partial_disclaimer_footer(fig)
    else:
        plt.title(
            f"Percentage of {title_scope} Incumbents Up for Election by Party (1998-2024)",
            fontweight="bold",
        )

    plt.gca().yaxis.set_major_locator(plt.MultipleLocator(10))
    plt.ylabel("Percentage (%)")
    plt.ylim(0, 100)
    plt.xlabel("Election Year")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.savefig(
        os.path.join(output_fig_dir, f"{filename_prefix}incumbents_by_party.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Figure 2: Incumbents vs Challengers Expenditure & Win %
    fig = plt.figure(figsize=(11, 6))
    total_ici = (df_macro["inc_exp"] + df_macro["chal_exp"]).replace(0, np.nan)
    inc_exp_pct = (df_macro["inc_exp"] / total_ici) * 100
    chal_exp_pct = (df_macro["chal_exp"] / total_ici) * 100

    plot_trend(plt, df_macro["year"], inc_exp_pct, "purple", "Incumbent Expenditure Share (%)", linestyle="--")
    plot_trend(plt, df_macro["year"], chal_exp_pct, "orange", "Challenger Expenditure Share (%)", linestyle="--")

    if "inc_win_pct" in df_macro.columns and df_macro["inc_win_pct"].notna().any():
        plot_trend(plt, df_macro["year"], df_macro["inc_win_pct"], "purple", "Incumbent Win Rate (%)", linestyle="-")
        plot_trend(plt, df_macro["year"], df_macro["chal_win_pct"], "orange", "Challenger Win Rate (%)", linestyle="-")

    plt.title(
        f"Share of {title_scope} Campaign Expenditures and Win Rates: Incumbents vs Challengers",
        fontweight="bold",
    )
    plt.ylabel("Percentage (%)")
    plt.ylim(0, 100)
    plt.xlabel("Election Year")
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)

    if has_2026:
        plt.axvline(2024, color="black", linestyle="--", alpha=0.5)
        plt.text(2024.2, 5, "2026\nPartial\nData", fontsize=9, alpha=0.8)
        add_partial_disclaimer_footer(fig)

    plt.savefig(
        os.path.join(output_fig_dir, f"{filename_prefix}expenditure_inc_vs_chal.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Figure 3: Expenditures by Party and Win %
    fig = plt.figure(figsize=(11, 6))
    total_party = (df_macro["dem_exp"] + df_macro["rep_exp"] + df_macro["ind_exp"]).replace(0, np.nan)
    dem_exp_pct = (df_macro["dem_exp"] / total_party) * 100
    rep_exp_pct = (df_macro["rep_exp"] / total_party) * 100
    ind_exp_pct = (df_macro["ind_exp"] / total_party) * 100

    plot_trend(plt, df_macro["year"], dem_exp_pct, "blue", "Democrat Expenditure Share (%)", linestyle="--")
    plot_trend(plt, df_macro["year"], rep_exp_pct, "red", "Republican Expenditure Share (%)", linestyle="--")
    plot_trend(plt, df_macro["year"], ind_exp_pct, "green", "Other Expenditure Share (%)", linestyle="--")

    if "dem_win_pct" in df_macro.columns and df_macro["dem_win_pct"].notna().any():
        plot_trend(plt, df_macro["year"], df_macro["dem_win_pct"], "blue", "Democrat Win Rate (%)", linestyle="-")
        plot_trend(plt, df_macro["year"], df_macro["rep_win_pct"], "red", "Republican Win Rate (%)", linestyle="-")
        plot_trend(plt, df_macro["year"], df_macro["ind_win_pct"], "green", "Other Win Rate (%)", linestyle="-")

    plt.title(
        f"Share of {title_scope} Campaign Expenditures and Win Rates by Party",
        fontweight="bold",
    )
    plt.ylabel("Percentage (%)")
    plt.ylim(0, 100)
    plt.xlabel("Election Year")
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)

    if has_2026:
        plt.axvline(2024, color="black", linestyle="--", alpha=0.5)
        plt.text(2024.2, 5, "2026\nPartial\nData", fontsize=9, alpha=0.8)
        add_partial_disclaimer_footer(fig)

    plt.savefig(
        os.path.join(output_fig_dir, f"{filename_prefix}expenditure_by_party.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Figure 4: Subplots for Spend Breakdown
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    parties = [
        ("Democrats", "dem_dir", "dem_com", "dem_ind", "blue"),
        ("Republicans", "rep_dir", "rep_com", "rep_ind", "red"),
        ("Other", "ind_dir", "ind_com", "ind_ind", "green"),
    ]
    for ax, (title, dir_col, com_col, ind_col, color) in zip(axes, parties):
        tot = (df_macro[dir_col] + df_macro[com_col] + df_macro[ind_col]).replace(0, 1)
        plot_trend(ax, df_macro["year"], (df_macro[dir_col] / tot) * 100, color, "Direct Spending", marker="o", linestyle="-")
        plot_trend(ax, df_macro["year"], (df_macro[com_col] / tot) * 100, color, "Committee Transfers", marker="s", linestyle="--", alpha=0.7)
        plot_trend(ax, df_macro["year"], (df_macro[ind_col] / tot) * 100, "black", "Independent Expenditures", marker="^", linestyle=":")
        ax.set_title(f"{title}: Spending Type Breakdown", fontweight="bold")
        ax.set_ylabel("% of Total Party Spend")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()
        ax.set_ylim(0, 100)
        if has_2026:
            ax.axvline(2024, color="black", linestyle="--", alpha=0.5)
            ax.text(2024.2, 5, "2026\nPartial\nData", fontsize=9, alpha=0.8)

    axes[-1].set_xlabel("Election Year")
    if has_2026:
        add_partial_disclaimer_footer(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(
        os.path.join(output_fig_dir, f"{filename_prefix}spend_types_by_party.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Figure 5: Absolute Expenditures by Party
    fig = plt.figure(figsize=(10, 6))
    plot_trend(plt, df_macro["year"], df_macro["dem_exp"] / 1e6, "blue", "Democrats", linewidth=2.0)
    plot_trend(plt, df_macro["year"], df_macro["rep_exp"] / 1e6, "red", "Republicans", linewidth=2.0)
    plot_trend(plt, df_macro["year"], df_macro["ind_exp"] / 1e6, "green", "Other", linewidth=2.0)
    plt.title(f"Total {title_scope} Campaign Expenditures by Party", fontweight="bold")
    plt.ylabel("Total Expenditure (Millions of USD)")
    plt.xlabel("Election Year")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "${:,.0f}M".format(x)))

    if has_2026:
        plt.axvline(2024, color="black", linestyle="--", alpha=0.5)
        plt.text(2024.2, plt.ylim()[1] * 0.05, "2026\nPartial\nData", fontsize=9, alpha=0.8)
        add_partial_disclaimer_footer(fig)

    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.savefig(
        os.path.join(output_fig_dir, f"{filename_prefix}total_expenditure_absolute_by_party.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# =========================================================
# ECOSYSTEM EXPENDITURE VISUALIZATIONS
# =========================================================
def generate_ecosystem_expenditure_plots(df, year_label, output_dir):
    if df.empty:
        print(f"    [Warning] No data available to generate ecosystem plots for {year_label}.")
        return

    bar_width = 0.6
    df_filtered = df[df["ttl_receipts"] > 0].copy()

    # Top 20 Candidates
    top_20_filtered = df_filtered.nlargest(20, "total_expenditure")
    fig = plt.figure(figsize=(14, 8))
    indices_filtered = np.arange(len(top_20_filtered))

    bf1 = top_20_filtered["candidate_raised_spending"]
    bf2 = bf1 + top_20_filtered["party_committee_spending_total"]
    bf3 = bf2 + top_20_filtered["independent_support"]

    plt.bar(indices_filtered, top_20_filtered["candidate_raised_spending"], bar_width, label="Candidate-Raised Direct Spending", color="skyblue")
    plt.bar(indices_filtered, top_20_filtered["party_committee_spending_total"], bar_width, bottom=bf1, label="Party/PAC Transfers & Coordinated Spending", color="lightgreen")
    plt.bar(indices_filtered, top_20_filtered["independent_support"], bar_width, bottom=bf2, label="Independent Support Spending", color="sandybrown")
    plt.bar(indices_filtered, top_20_filtered["independent_opposition_benefit"], bar_width, bottom=bf3, label="Independent Attack Spending (Benefiting)", color="salmon")

    plt.xticks(indices_filtered, top_20_filtered["cand_label"], rotation=45, ha="right", fontsize=9)
    plt.ylabel("Total Expenditure ($)")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${x/1e6:,.1f}M"))
    plt.title(f"Top 20 Midterm Candidates by Ecosystem Expenditure ({year_label} Partial)", fontsize=14, fontweight="bold")
    plt.legend(loc="upper right")
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    add_partial_disclaimer_footer(fig)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(os.path.join(output_dir, f"top_20_candidates_expenditure_{year_label}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Party Totals
    def categorize_party(pty):
        if pd.isna(pty):
            return "Other"
        pty = str(pty).upper().strip()
        if pty in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"]:
            return "Democratic"
        elif pty in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"]:
            return "Republican"
        return "Other"

    df_filtered["party_group"] = df_filtered["cand_pty_aff"].apply(categorize_party)
    party_breakdown = (
        df_filtered.groupby("party_group")[
            ["candidate_raised_spending", "party_committee_spending_total", "total_indirect_spending"]
        ]
        .sum()
        .reindex(["Democratic", "Republican", "Other"])
        .fillna(0)
    )

    fig = plt.figure(figsize=(10, 6))
    p_indices = np.arange(len(party_breakdown.index))
    bp1 = party_breakdown["candidate_raised_spending"]
    bp2 = bp1 + party_breakdown["party_committee_spending_total"]

    plt.bar(p_indices, party_breakdown["candidate_raised_spending"], width=0.5, label="Candidate-Raised Direct Spending", color="skyblue")
    plt.bar(p_indices, party_breakdown["party_committee_spending_total"], width=0.5, bottom=bp1, label="Party/PAC Transfers & Coordinated Spending", color="sandybrown")
    plt.bar(p_indices, party_breakdown["total_indirect_spending"], width=0.5, bottom=bp2, label="Indirect Outside Spending", color="salmon")

    plt.xticks(p_indices, party_breakdown.index, fontsize=11, fontweight="bold")
    plt.ylabel("Total Expenditure ($)", fontsize=11)
    ax = plt.gca()
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, loc: f"${x/1e9:,.2f}B" if x >= 1e9 else f"${x/1e6:,.0f}M")
    )
    plt.title(f"Midterm Party Total Expenditures Itemized by Source ({year_label} Partial)", fontsize=14, fontweight="bold")
    plt.legend(loc="upper right")
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)

    totals = party_breakdown.sum(axis=1)
    for i, total in enumerate(totals):
        plt.text(
            p_indices[i],
            total + (max(totals) * 0.02),
            f"${total/1e9:,.2f}B" if total >= 1e9 else f"${total/1e6:,.1f}M",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    plt.ylim(0, max(totals) * 1.15)
    add_partial_disclaimer_footer(fig)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(os.path.join(output_dir, f"party_total_expenditures_itemized_{year_label}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Saved ecosystem figures for {year_label}")


def generate_2026_spending_timeline_plots(candidate_summary, output_dir):
    """Plot cumulative report snapshots and dated independent expenditures."""
    candidate_required = {
        "cand_id",
        "cand_pty_aff",
        "cvg_end_dt",
        "candidate_raised_spending",
        "party_committee_spending_total",
    }
    missing_candidate = candidate_required.difference(candidate_summary.columns)
    if missing_candidate:
        raise ValueError(
            "2026 candidate summary is missing timeline fields: "
            + ", ".join(sorted(missing_candidate))
        )

    party_map = {
        "DEM": "Democrats",
        "DEMOCRATIC": "Democrats",
        "DEMOCRATIC PARTY": "Democrats",
        "DFL": "Democrats",
        "REP": "Republicans",
        "REPUBLICAN": "Republicans",
        "REPUBLICAN PARTY": "Republicans",
        "GOP": "Republicans",
    }
    party_summaries = candidate_summary.copy()
    party_summaries["party_group"] = (
        party_summaries["cand_pty_aff"].astype(str).str.strip().str.upper().map(party_map)
    )
    party_summaries["report_end_date"] = pd.to_datetime(
        party_summaries["cvg_end_dt"], format="%m/%d/%Y", errors="coerce"
    )
    party_summaries = party_summaries.dropna(
        subset=["party_group", "report_end_date"]
    ).copy()
    party_summaries = party_summaries.sort_values("report_end_date").drop_duplicates(
        "cand_id", keep="last"
    )
    party_summaries["report_month"] = party_summaries["report_end_date"].dt.to_period("M")

    if not INDEPENDENT_EXPENDITURES_PATH.exists():
        raise FileNotFoundError(
            f"Cannot create dated indirect-spending series; missing {INDEPENDENT_EXPENDITURES_PATH}"
        )
    ie_data = pd.read_csv(INDEPENDENT_EXPENDITURES_PATH, low_memory=False)
    required_ie_fields = {
        "spe_id", "cand_id", "cand_pty_aff", "can_office", "can_office_state",
        "exp_amo", "sup_opp", "dissem_dt",
    }
    missing_ie = required_ie_fields.difference(ie_data.columns)
    if missing_ie:
        raise ValueError(
            "2026 independent expenditure file is missing timeline fields: "
            + ", ".join(sorted(missing_ie))
        )
    ie_data = ie_data.drop_duplicates(
        subset=["spe_id", "cand_id", "dissem_dt", "exp_amo"], keep="last"
    )
    ie_data["dissem_date"] = pd.to_datetime(
        ie_data["dissem_dt"], format="%d-%b-%y", errors="coerce"
    )
    ie_data["exp_amo"] = pd.to_numeric(ie_data["exp_amo"], errors="coerce")
    ie_data["target_party"] = (
        ie_data["cand_pty_aff"].astype(str).str.strip().str.upper().map(party_map)
    )
    ie_data["support_opposition"] = (
        ie_data["sup_opp"].astype(str).str.strip().str.upper()
    )
    ie_data["party_group"] = ie_data["target_party"]
    opposition = ie_data["support_opposition"] == "O"
    ie_data.loc[opposition, "party_group"] = ie_data.loc[
        opposition, "target_party"
    ].map({"Democrats": "Republicans", "Republicans": "Democrats"})
    ie_data = (
        ie_data[
            ie_data["can_office"].isin(["H", "S"])
            & ~ie_data["can_office_state"].isin(NON_VOTING_DELEGATE_MEMBERS)
            & ie_data["support_opposition"].isin(["S", "O"])
        ]
        .dropna(subset=["party_group", "dissem_date", "exp_amo"])
        .copy()
    )
    ie_data["report_month"] = ie_data["dissem_date"].dt.to_period("M")

    latest_date = max(
        party_summaries["report_end_date"].max(),
        ie_data["dissem_date"].max(),
    )
    months = pd.period_range("2025-01", latest_date.to_period("M"), freq="M")
    month_dates = months.to_timestamp(how="end").normalize()

    def cumulative_monthly_values(data, value_column, party):
        monthly = (
            data.loc[data["party_group"] == party]
            .groupby("report_month")[value_column]
            .sum()
        )
        return monthly.reindex(months, fill_value=0).cumsum().to_numpy()

    series = []
    current_date = pd.Timestamp.now().normalize()
    for party in ["Democrats", "Republicans"]:
        direct = cumulative_monthly_values(party_summaries, "candidate_raised_spending", party)
        committee = cumulative_monthly_values(party_summaries, "party_committee_spending_total", party)
        indirect = cumulative_monthly_values(ie_data, "exp_amo", party)
        for index, date in enumerate(month_dates):
            if date <= current_date:
                series.append(
                    {
                        "date": date,
                        "party": party,
                        "direct": direct[index],
                        "pac_party_committee": committee[index],
                        "indirect": indirect[index],
                        "total": direct[index] + committee[index] + indirect[index],
                    }
                )
    timeline = pd.DataFrame(series)
    timeline.to_csv(os.path.join(output_dir, "2026_spending_time_series.csv"), index=False)

    def format_millions(value, _position):
        return f"${value / 1e6:,.0f}M"

    def style_spending_axis(ax):
        ax.yaxis.set_major_formatter(plt.FuncFormatter(format_millions))
        ax.set_ylabel("Cumulative reported spending (USD)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()

    fig, ax = plt.subplots(figsize=(11, 6))
    for party, color in [("Democrats", "#1f77b4"), ("Republicans", "#d62728")]:
        party_data = timeline[timeline["party"] == party]
        ax.plot(
            party_data["date"],
            party_data["total"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=3,
            label=party,
        )
    ax.set_title("2026 Midterm Spending by Party", fontweight="bold")
    ax.set_xlabel("Month")
    style_spending_axis(ax)
    fig.text(
        0.5,
        0.01,
        "Direct and PAC/party totals are latest cumulative candidate-summary snapshots "
        "grouped by report coverage-end month; indirect spending is cumulative by FEC "
        "dissemination date. Partial data as post-election filings continue.",
        ha="center",
        fontsize=8,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(
        os.path.join(output_dir, "2026_party_spending_over_time.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    spending_types = [
        ("direct", "Direct (candidate-raised)", "#1f77b4"),
        ("pac_party_committee", "PAC/party committee support", "#ff7f0e"),
        ("indirect", "Indirect (independent expenditures)", "#2ca02c"),
    ]
    for ax, party in zip(axes, ["Democrats", "Republicans"]):
        party_data = timeline[timeline["party"] == party]
        for column, label, color in spending_types:
            ax.plot(
                party_data["date"],
                party_data[column],
                color=color,
                linewidth=1.8,
                marker="o",
                markersize=3,
                label=label,
            )
        ax.set_title(party)
        style_spending_axis(ax)
    axes[-1].set_xlabel("Month")
    fig.suptitle("2026 Midterm Spending by Type and Party", fontsize=14, fontweight="bold")
    fig.text(
        0.5,
        0.01,
        "Direct and PAC/party totals are latest cumulative candidate-summary snapshots "
        "grouped by report coverage-end month; indirect spending is cumulative by FEC "
        "dissemination date. Partial data as post-election filings continue.",
        ha="center",
        fontsize=8,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(
        os.path.join(output_dir, "2026_spending_types_by_party_over_time.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("--> Saved 2026 spending timeline figures and CSV.")


def plot_closest_races(
    year: int,
    top_x: int = 5,
    sort_by: str = "closest",
    output_dir: str = output_fig_dir,
    fec_yr_df: pd.DataFrame | None = None,
    gp_2026_df: pd.DataFrame | None = None,
) -> None:
    """
    Plots actual vote share (Left Frontrunner | Gray Other | Right Frontrunner)
    and frontrunner spending (bar widths proportional to spend share; labels in $M)
    for the `top_x` House and Senate races in `year`.

    Parameters
    ----------
    sort_by : {"closest", "incumbent_spending", "challenger_spending"}
        - "closest" (default): smallest vote-share margin between top two candidates.
        - "incumbent_spending": highest-to-lowest incumbent expenditure ($).
        - "challenger_spending": highest-to-lowest challenger expenditure ($).
    """
    import matplotlib.patches as patches

    sort_key = sort_by.strip().lower().replace("-", "_").replace(" ", "_")
    valid_sorts = {
        "closest": "closest",
        "incumbent_spending": "incumbent_spending",
        "incumbent": "incumbent_spending",
        "challenger_spending": "challenger_spending",
        "challenger": "challenger_spending",
    }
    if sort_key not in valid_sorts:
        raise ValueError(
            f"Invalid sort_by={sort_by!r}. Choose from 'closest', 'incumbent_spending', or 'challenger_spending'."
        )
    sort_mode = valid_sorts[sort_key]

    PARTY_STYLE = {
        "DEM": {"vote": "#1f77b4", "spend": "#6baed6", "tag": "Dem"},
        "REP": {"vote": "#d62728", "spend": "#ef8a8b", "tag": "Rep"},
        "IND": {"vote": "#2ca02c", "spend": "#74c476", "tag": "Ind"},
    }
    OTH_VOTE_COLOR = "#b0b0b0"

    DEM_PARTIES = {"DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL", "DEMOCRAT"}
    REP_PARTIES = {"REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"}

    def classify_ballot_party_str(raw_pty: str) -> str:
        u = str(raw_pty).strip().upper()
        if any(tok in u for tok in ("DEMOCRAT", "DFL")) or u == "DEM":
            return "DEM"
        if any(tok in u for tok in ("REPUBLICAN", "GOP")) or u == "REP":
            return "REP"
        return "IND"

    def classify_gp_ballot_party(row: pd.Series) -> str:
        """Uses Balloted party(ies) so endorsed Independents (e.g., Bodnar, Osborn) stay IND."""
        b_pty = str(row.get("Balloted party(ies)", "")).strip() if pd.notna(row.get("Balloted party(ies)")) else ""
        u_pty = str(row.get("Unballoted party(ies)", "")).strip() if pd.notna(row.get("Unballoted party(ies)")) else ""
        target = b_pty if b_pty and b_pty.lower() != "nan" else u_pty
        return classify_ballot_party_str(target)

    def format_full_name_from_fec(raw_name: str) -> str:
        name = str(raw_name).strip()
        if "," in name:
            last_part, first_part = [p.strip() for p in name.split(",", 1)]
            return f"{first_part} {last_part}".title().strip()
        return name.title()

    def format_full_name_from_gp(row: pd.Series) -> str:
        first_mid = str(row.get('First middle "nick"', "")).strip() if pd.notna(row.get('First middle "nick"')) else ""
        last = str(row.get("Last", "")).strip() if pd.notna(row.get("Last")) else ""
        suffix = str(row.get("Suffix", "")).strip() if pd.notna(row.get("Suffix")) else ""
        parts = [p for p in [first_mid, last, suffix] if p and p.lower() != "nan"]
        return " ".join(parts)

    def format_race_title(race_id: str) -> str:
        parts = race_id.split("_")
        st = parts[1]
        if parts[0] == "S":
            return f"{st} Senate"
        dist = int(parts[2])
        return f"{st} At-Large" if dist == 0 else f"{st} District {dist:02d}"

    def format_spend_millions(spend_usd: float) -> str:
        millions = spend_usd / 1e6
        if 0 < millions < 1.0:
            return f"${millions:.2f}M"
        return f"${millions:.1f}M"

    def match_fec_candidate(
        race_fec: pd.DataFrame,
        party_code: str,
        fec_id: str = "",
        last_name: str = "",
    ) -> pd.Series | None:
        if race_fec.empty:
            return None
        if fec_id:
            id_hit = race_fec[race_fec["cand_id"].astype(str).str.strip().str.upper() == fec_id]
            if not id_hit.empty:
                return id_hit.iloc[0]

        fec_pty = race_fec["cand_pty_aff"].astype(str).str.strip().str.upper()
        if party_code == "DEM":
            pty_sub = race_fec[fec_pty.isin(DEM_PARTIES)]
        elif party_code == "REP":
            pty_sub = race_fec[fec_pty.isin(REP_PARTIES)]
        else:
            pty_sub = race_fec[~fec_pty.isin(DEM_PARTIES | REP_PARTIES)]

        if pty_sub.empty:
            pty_sub = race_fec

        if last_name:
            clean_last = re.sub(r"[^A-Z]", "", last_name.upper())
            if len(clean_last) >= 3:
                name_hits = pty_sub[
                    pty_sub["cand_name"]
                    .astype(str)
                    .str.upper()
                    .apply(lambda s: clean_last in re.sub(r"[^A-Z]", "", s.split(",")[0]))
                ]
                if not name_hits.empty:
                    return name_hits.sort_values("total_expenditure", ascending=False).iloc[0]

        return None

    def resolve_roles(
        left_fec: pd.Series | None,
        right_fec: pd.Series | None,
    ) -> tuple[str, str]:
        l_ici = (
            str(left_fec["cand_ici"]).strip().upper()
            if left_fec is not None and pd.notna(left_fec.get("cand_ici"))
            else ""
        )
        r_ici = (
            str(right_fec["cand_ici"]).strip().upper()
            if right_fec is not None and pd.notna(right_fec.get("cand_ici"))
            else ""
        )

        l_is_inc = l_ici == "I"
        r_is_inc = r_ici == "I"

        if l_is_inc and r_is_inc:
            return "Incumbent", "Incumbent"
        if l_is_inc:
            return "Incumbent", "Challenger"
        if r_is_inc:
            return "Challenger", "Incumbent"
        return "Open Seat", "Open Seat"

    def extract_role_spending(
        left_role: str,
        right_role: str,
        left_spend: float,
        right_spend: float,
    ) -> tuple[bool, bool, float, float]:
        l_inc = left_role == "Incumbent"
        r_inc = right_role == "Incumbent"
        has_inc = l_inc or r_inc
        has_chal = (l_inc and not r_inc) or (r_inc and not l_inc)

        if l_inc and r_inc:
            return True, False, max(left_spend, right_spend), 0.0
        if l_inc:
            return True, True, left_spend, right_spend
        if r_inc:
            return True, True, right_spend, left_spend
        return False, False, 0.0, 0.0

    def orient_pair(cand_a: dict, cand_b: dict) -> tuple[dict, dict]:
        """Places Dem on left and Rep on right; for Ind matchups, puts Ind opposite its major-party opponent."""
        pa, pb = cand_a["party"], cand_b["party"]
        if pa == "DEM" and pb != "DEM":
            return cand_a, cand_b
        if pb == "DEM" and pa != "DEM":
            return cand_b, cand_a
        if pa == "REP" and pb != "REP":
            return cand_b, cand_a
        if pb == "REP" and pa != "REP":
            return cand_a, cand_b
        return (cand_a, cand_b) if cand_a["votes"] >= cand_b["votes"] else (cand_b, cand_a)

    # 1. Load FEC expenditure data
    if fec_yr_df is None:
        if year == 2026 and "fec_2026" in globals() and not fec_2026.empty:
            fec_df = fec_2026.copy()
        else:
            fec_df = load_year_fec_data(year, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)
    else:
        fec_df = fec_yr_df.copy()

    # 2. Load vote-share source
    if year == 2026:
        gp_df = (
            gp_2026_df
            if gp_2026_df is not None
            else (df_gp_2026 if "df_gp_2026" in globals() else pd.DataFrame())
        )
        if gp_df.empty:
            print("    [Warning] No 2026 Green Papers vote data available.")
            return
    else:
        hist_h = (
            df_hist_house[df_hist_house["year"] == year].copy()
            if "df_hist_house" in globals()
            else pd.DataFrame()
        )
        if "df_hist_senate" in globals():
            hist_s = df_hist_senate[df_hist_senate["year"] == year].copy()
        else:
            hist_s = load_historical_file(hist_senate_path)
            if "stage" in hist_s.columns:
                hist_s = hist_s[hist_s["stage"].astype(str).str.upper() == "GEN"].copy()
            hist_s["race_id"] = "S_" + hist_s["state_po"].astype(str).str.upper() + "_0"
            hist_s = hist_s[hist_s["year"] == year].copy()

    # 3. Extract top 2 vote-getters per race from vote-share data
    for chamber_code, chamber_label in [("H", "House"), ("S", "Senate")]:
        race_records = []

        if year == 2026:
            gp_ch = gp_df[gp_df["chamber"] == chamber_code]
            for race_id, r_grp in gp_ch.groupby("race_id"):
                total_all_votes = r_grp["popular_vote"].sum()
                if total_all_votes <= 0:
                    continue

                top2 = r_grp.sort_values("popular_vote", ascending=False).head(2)
                if len(top2) < 2 or top2["popular_vote"].iloc[1] <= 0:
                    continue

                c1_row, c2_row = top2.iloc[0], top2.iloc[1]
                c1 = {
                    "party": classify_gp_ballot_party(c1_row),
                    "full_name": format_full_name_from_gp(c1_row),
                    "votes": float(c1_row["popular_vote"]),
                    "fec_id": str(c1_row.get("fec_id_clean", "")).strip().upper(),
                    "last_name": str(c1_row.get("Last", "")),
                }
                c2 = {
                    "party": classify_gp_ballot_party(c2_row),
                    "full_name": format_full_name_from_gp(c2_row),
                    "votes": float(c2_row["popular_vote"]),
                    "fec_id": str(c2_row.get("fec_id_clean", "")).strip().upper(),
                    "last_name": str(c2_row.get("Last", "")),
                }

                left_c, right_c = orient_pair(c1, c2)
                race_fec = fec_df[fec_df["race_id"] == race_id] if not fec_df.empty else pd.DataFrame()
                left_fec = match_fec_candidate(race_fec, left_c["party"], left_c["fec_id"], left_c["last_name"])
                right_fec = match_fec_candidate(race_fec, right_c["party"], right_c["fec_id"], right_c["last_name"])

                left_role, right_role = resolve_roles(left_fec, right_fec)
                left_spend = float(left_fec["total_expenditure"]) if left_fec is not None else 0.0
                right_spend = float(right_fec["total_expenditure"]) if right_fec is not None else 0.0
                tot_spend = left_spend + right_spend
                has_inc, has_chal, inc_spend_usd, chal_spend_usd = extract_role_spending(
                    left_role, right_role, left_spend, right_spend
                )

                oth_v = max(total_all_votes - (left_c["votes"] + right_c["votes"]), 0.0)
                left_vote_pct = (left_c["votes"] / total_all_votes) * 100.0
                right_vote_pct = (right_c["votes"] / total_all_votes) * 100.0
                oth_vote_pct = (oth_v / total_all_votes) * 100.0

                race_records.append(
                    {
                        "race_id": race_id,
                        "race_label": format_race_title(race_id),
                        "margin": abs(left_vote_pct - right_vote_pct),
                        "has_inc": has_inc,
                        "has_chal": has_chal,
                        "inc_spend_usd": inc_spend_usd,
                        "chal_spend_usd": chal_spend_usd,
                        "left_party": left_c["party"],
                        "right_party": right_c["party"],
                        "left_name": f"{left_c['full_name']} ({PARTY_STYLE[left_c['party']]['tag']})",
                        "left_role": left_role,
                        "right_name": f"{right_c['full_name']} ({PARTY_STYLE[right_c['party']]['tag']})",
                        "right_role": right_role,
                        "left_vote_pct": left_vote_pct,
                        "oth_vote_pct": oth_vote_pct,
                        "right_vote_pct": right_vote_pct,
                        "left_spend_pct": (left_spend / tot_spend) * 100.0 if tot_spend > 0 else 50.0,
                        "right_spend_pct": (right_spend / tot_spend) * 100.0 if tot_spend > 0 else 50.0,
                        "left_spend_usd": left_spend,
                        "right_spend_usd": right_spend,
                    }
                )
        else:
            hist_src = hist_h if chamber_code == "H" else hist_s
            if hist_src.empty:
                continue
            p_col = "party" if chamber_code == "H" else ("party_detailed" if "party_detailed" in hist_src.columns else "party")
            v_col = "candidatevotes" if "candidatevotes" in hist_src.columns else "votes"
            c_col = "candidate" if "candidate" in hist_src.columns else None

            for race_id, r_grp in hist_src.groupby("race_id"):
                r_clean = r_grp.copy()
                r_clean["_v"] = pd.to_numeric(r_clean[v_col], errors="coerce").fillna(0.0)
                total_all_votes = r_clean["_v"].sum()
                if total_all_votes <= 0:
                    continue

                if c_col:
                    r_clean = r_clean[
                        ~r_clean[c_col].astype(str).str.upper().str.contains("WRITE-IN|SCATTERING|BLANK|OVER VOTE|UNDER VOTE", na=False)
                    ]
                top2 = r_clean.sort_values("_v", ascending=False).head(2)
                if len(top2) < 2 or top2["_v"].iloc[1] <= 0:
                    continue

                c1_row, c2_row = top2.iloc[0], top2.iloc[1]
                raw1 = str(c1_row[c_col]).strip() if c_col and pd.notna(c1_row[c_col]) else "Candidate 1"
                raw2 = str(c2_row[c_col]).strip() if c_col and pd.notna(c2_row[c_col]) else "Candidate 2"

                c1 = {
                    "party": classify_ballot_party_str(c1_row[p_col]),
                    "full_name": format_full_name_from_fec(raw1),
                    "votes": float(c1_row["_v"]),
                    "last_name": raw1.split(",")[0].split()[-1] if raw1 else "",
                }
                c2 = {
                    "party": classify_ballot_party_str(c2_row[p_col]),
                    "full_name": format_full_name_from_fec(raw2),
                    "votes": float(c2_row["_v"]),
                    "last_name": raw2.split(",")[0].split()[-1] if raw2 else "",
                }

                left_c, right_c = orient_pair(c1, c2)
                race_fec = fec_df[fec_df["race_id"] == race_id] if not fec_df.empty else pd.DataFrame()
                left_fec = match_fec_candidate(race_fec, left_c["party"], last_name=left_c["last_name"])
                right_fec = match_fec_candidate(race_fec, right_c["party"], last_name=right_c["last_name"])

                left_role, right_role = resolve_roles(left_fec, right_fec)
                left_spend = float(left_fec["total_expenditure"]) if left_fec is not None else 0.0
                right_spend = float(right_fec["total_expenditure"]) if right_fec is not None else 0.0
                tot_spend = left_spend + right_spend
                has_inc, has_chal, inc_spend_usd, chal_spend_usd = extract_role_spending(
                    left_role, right_role, left_spend, right_spend
                )

                oth_v = max(total_all_votes - (left_c["votes"] + right_c["votes"]), 0.0)
                left_vote_pct = (left_c["votes"] / total_all_votes) * 100.0
                right_vote_pct = (right_c["votes"] / total_all_votes) * 100.0
                oth_vote_pct = (oth_v / total_all_votes) * 100.0

                race_records.append(
                    {
                        "race_id": race_id,
                        "race_label": format_race_title(race_id),
                        "margin": abs(left_vote_pct - right_vote_pct),
                        "has_inc": has_inc,
                        "has_chal": has_chal,
                        "inc_spend_usd": inc_spend_usd,
                        "chal_spend_usd": chal_spend_usd,
                        "left_party": left_c["party"],
                        "right_party": right_c["party"],
                        "left_name": f"{left_c['full_name']} ({PARTY_STYLE[left_c['party']]['tag']})",
                        "left_role": left_role,
                        "right_name": f"{right_c['full_name']} ({PARTY_STYLE[right_c['party']]['tag']})",
                        "right_role": right_role,
                        "left_vote_pct": left_vote_pct,
                        "oth_vote_pct": oth_vote_pct,
                        "right_vote_pct": right_vote_pct,
                        "left_spend_pct": (left_spend / tot_spend) * 100.0 if tot_spend > 0 else 50.0,
                        "right_spend_pct": (right_spend / tot_spend) * 100.0 if tot_spend > 0 else 50.0,
                        "left_spend_usd": left_spend,
                        "right_spend_usd": right_spend,
                    }
                )

        if not race_records:
            print(f"    [Warning] No {chamber_label} races with vote data found for {year}.")
            continue

        # Sort according to `sort_mode`
        if sort_mode == "closest":
            selected = sorted(race_records, key=lambda r: r["margin"])[:top_x]
        elif sort_mode == "incumbent_spending":
            selected = sorted(
                race_records,
                key=lambda r: (r["has_inc"], r["inc_spend_usd"], -r["margin"]),
                reverse=True,
            )[:top_x]
        else:  # "challenger_spending"
            selected = sorted(
                race_records,
                key=lambda r: (r["has_chal"], r["chal_spend_usd"], -r["margin"]),
                reverse=True,
            )[:top_x]

        n_races = len(selected)

        # 4. Render horizontal paired bars
        fig_height = max(3.4, 1.50 * n_races + 1.3)
        fig, ax = plt.subplots(figsize=(13.5, fig_height))
        ax.set_xlim(-64, 164)
        ax.set_ylim(-0.25, n_races + 0.45)
        ax.axis("off")

        title_suffix = " (Partial Data)" if year > 2024 else ""
        if sort_mode == "closest":
            main_title = f"{n_races} Closest {chamber_label} Races in {year}{title_suffix}"
            out_filename = f"closest_{n_races}_{chamber_label.lower()}_races_{year}.png"
        elif sort_mode == "incumbent_spending":
            main_title = f"Top {n_races} {chamber_label} Races by Incumbent Spending in {year}{title_suffix}"
            out_filename = f"top_{n_races}_incumbent_spending_{chamber_label.lower()}_races_{year}.png"
        else:
            main_title = f"Top {n_races} {chamber_label} Races by Challenger Spending in {year}{title_suffix}"
            out_filename = f"top_{n_races}_challenger_spending_{chamber_label.lower()}_races_{year}.png"

        ax.text(
            50,
            n_races + 0.22,
            main_title,
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#111111",
        )

        h_win, h_lose, h_oth, h_spend = 0.29, 0.20, 0.22, 0.22

        for idx, r in enumerate(selected):
            y_mid = (n_races - 1 - idx) + 0.40
            l_style = PARTY_STYLE[r["left_party"]]
            r_style = PARTY_STYLE[r["right_party"]]
            left_won = r["left_vote_pct"] >= r["right_vote_pct"]
            h_left_v = h_win if left_won else h_lose
            h_right_v = h_lose if left_won else h_win

            ax.text(
                50,
                y_mid + h_win + 0.11,
                r["race_label"],
                ha="center",
                va="bottom",
                fontsize=11.5,
                fontweight="bold",
                color="#111111",
            )

            # Top row: Vote Share (Left | Gray Other | Right), winner bar taller
            ax.add_patch(
                patches.Rectangle(
                    (0, y_mid),
                    r["left_vote_pct"],
                    h_left_v,
                    facecolor=l_style["vote"],
                    edgecolor="white",
                    linewidth=0.8,
                )
            )
            if r["oth_vote_pct"] > 0:
                ax.add_patch(
                    patches.Rectangle(
                        (r["left_vote_pct"], y_mid),
                        r["oth_vote_pct"],
                        h_oth,
                        facecolor=OTH_VOTE_COLOR,
                        edgecolor="white",
                        linewidth=0.8,
                    )
                )
            right_x0 = r["left_vote_pct"] + r["oth_vote_pct"]
            ax.add_patch(
                patches.Rectangle(
                    (right_x0, y_mid),
                    r["right_vote_pct"],
                    h_right_v,
                    facecolor=r_style["vote"],
                    edgecolor="white",
                    linewidth=0.8,
                )
            )

            # Bottom row: Spending Share (proportional widths, actual $M labels)
            ax.add_patch(
                patches.Rectangle(
                    (0, y_mid - h_spend),
                    r["left_spend_pct"],
                    h_spend,
                    facecolor=l_style["spend"],
                    edgecolor="white",
                    linewidth=0.8,
                )
            )
            ax.add_patch(
                patches.Rectangle(
                    (r["left_spend_pct"], y_mid - h_spend),
                    r["right_spend_pct"],
                    h_spend,
                    facecolor=r_style["spend"],
                    edgecolor="white",
                    linewidth=0.8,
                )
            )

            def draw_bar_text(x_start, width, y_center, full_label, short_label):
                if width >= 22:
                    txt = full_label
                elif width >= 10:
                    txt = short_label
                else:
                    return
                ax.text(
                    x_start + width / 2.0,
                    y_center,
                    txt,
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.8,
                    fontweight="bold",
                )

            draw_bar_text(
                0,
                r["left_vote_pct"],
                y_mid + h_left_v / 2.0,
                f"{l_style['tag']} vote: {r['left_vote_pct']:.1f}%",
                f"{r['left_vote_pct']:.1f}%",
            )
            if r["oth_vote_pct"] >= 10:
                draw_bar_text(
                    r["left_vote_pct"],
                    r["oth_vote_pct"],
                    y_mid + h_oth / 2.0,
                    f"Other: {r['oth_vote_pct']:.1f}%",
                    f"{r['oth_vote_pct']:.1f}%",
                )
            draw_bar_text(
                right_x0,
                r["right_vote_pct"],
                y_mid + h_right_v / 2.0,
                f"{r_style['tag']} vote: {r['right_vote_pct']:.1f}%",
                f"{r['right_vote_pct']:.1f}%",
            )

            left_spend_str = format_spend_millions(r["left_spend_usd"])
            right_spend_str = format_spend_millions(r["right_spend_usd"])
            draw_bar_text(
                0,
                r["left_spend_pct"],
                y_mid - h_spend / 2.0,
                f"{l_style['tag']} spend: {left_spend_str}",
                left_spend_str,
            )
            draw_bar_text(
                r["left_spend_pct"],
                r["right_spend_pct"],
                y_mid - h_spend / 2.0,
                f"{r_style['tag']} spend: {right_spend_str}",
                right_spend_str,
            )

            # Side labels
            ax.text(
                -2.2,
                y_mid + 0.04,
                r["left_name"],
                ha="right",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color="#111111",
            )
            ax.text(
                -2.2,
                y_mid - 0.13,
                r["left_role"],
                ha="right",
                va="center",
                fontsize=9.0,
                style="italic",
                color="#555555",
            )
            ax.text(
                102.2,
                y_mid + 0.04,
                r["right_name"],
                ha="left",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color="#111111",
            )
            ax.text(
                102.2,
                y_mid - 0.13,
                r["right_role"],
                ha="left",
                va="center",
                fontsize=9.0,
                style="italic",
                color="#555555",
            )

        if year > 2024:
            add_partial_disclaimer_footer(fig)

        out_path = os.path.join(output_dir, out_filename)
        fig.tight_layout(rect=(0, 0.03 if year > 2024 else 0, 1, 1))
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"--> Saved {chamber_label} races figure ({sort_mode}) to {out_path}")

# =========================================================
# STEP 6: RENDER UPDATED MACRO & ECOSYSTEM FIGURES + FORECAST COMPARISON
# =========================================================
print("\n" + "=" * 75)
print("  GENERATING UPDATED FIGURES (1998-2026) & FORECAST BENCHMARKS  ")
print("=" * 75)

plot_macro_trends(df_macro)
for chamber in ["House", "Senate"]:
    plot_macro_trends(
        df_macro_chamber[df_macro_chamber["chamber"] == chamber],
        title_scope=chamber,
        filename_prefix=f"macro_{chamber.lower()}_",
    )

if not fec_2026.empty:
    generate_ecosystem_expenditure_plots(fec_2026, "2026", output_fig_dir)
    generate_2026_spending_timeline_plots(fec_2026, output_fig_dir)

    # --- HOUSE 2026 MODEL PREDICTIONS VS PARTIAL ACTUAL RESULTS ---
    pred_house_data = []
    for race_id, group in fec_2026.groupby("race_id"):
        if not race_id.startswith("H_"):
            continue

        notes = []
        dems = group[
            group["cand_pty_aff"]
            .astype(str)
            .str.upper()
            .isin(["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"])
        ].sort_values(by="total_expenditure", ascending=False)
        reps = group[
            group["cand_pty_aff"]
            .astype(str)
            .str.upper()
            .isin(["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"])
        ].sort_values(by="total_expenditure", ascending=False)
        others = group[
            ~group["cand_pty_aff"]
            .astype(str)
            .str.upper()
            .isin(
                ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL", "REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"]
            )
        ].sort_values(by="total_expenditure", ascending=False)

        top_dem = dems.iloc[0] if not dems.empty else None
        top_rep = reps.iloc[0] if not reps.empty else None

        if top_dem is not None and top_rep is not None:
            cand_a, cand_b = top_dem, top_rep
        elif top_dem is not None:
            cand_a, cand_b = top_dem, (others.iloc[0] if not others.empty else None)
            if cand_b is not None:
                notes.append("Third-Party / Independent Challenger Matchup")
        elif top_rep is not None:
            cand_a, cand_b = top_rep, (others.iloc[0] if not others.empty else None)
            if cand_b is not None:
                notes.append("Third-Party / Independent Challenger Matchup")
        else:
            continue

        if cand_b is None:
            continue

        if str(cand_a["cand_ici"]).strip().upper() == "I":
            inc, chal = cand_a, cand_b
        elif str(cand_b["cand_ici"]).strip().upper() == "I":
            inc, chal = cand_b, cand_a
        else:
            if cand_a["total_expenditure"] >= cand_b["total_expenditure"]:
                inc, chal = cand_a, cand_b
            else:
                inc, chal = cand_b, cand_a
            notes.append("Open Seat Matchup")

        formal_incs = group[group["cand_ici"].astype(str).str.upper() == "I"]
        if not formal_incs.empty:
            actual_inc = formal_incs.sort_values(by="total_expenditure", ascending=False).iloc[0]
            if actual_inc["cand_id"] != inc["cand_id"] and actual_inc["cand_id"] != chal["cand_id"]:
                notes.append("Formal Incumbent Outspent/Defeated in Primary")

        chal_pty_str = str(chal["cand_pty_aff"]).upper()
        inc_pty_str = str(inc["cand_pty_aff"]).upper()

        chal_party_code = (
            "DEM"
            if chal_pty_str in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"]
            else ("REP" if chal_pty_str in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"] else "IND/OTH")
        )
        inc_party_code = (
            "DEM"
            if inc_pty_str in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"]
            else ("REP" if inc_pty_str in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"] else "IND/OTH")
        )

        P = 1.0 if chal_party_code == "DEM" else (0.0 if chal_party_code == "REP" else 0.5)
        CPS_val = prev_house_shares_26.get(race_id, {}).get(chal_party_code, np.nan)
        if pd.isna(CPS_val):
            CPS = 50.0
            if "Third-Party" not in " ".join(notes):
                notes.append("No historical CPS data available for district (CPS defaulted to 50.0)")
        else:
            CPS = CPS_val

        CE = max(chal["total_expenditure"] / 1000.0, 0.001)
        IE = max(inc["total_expenditure"] / 1000.0, 0.001)

        gp_race = (
            df_gp_2026[df_gp_2026["race_id"] == race_id]
            if not df_gp_2026.empty
            else pd.DataFrame()
        )
        inc_v, chal_v = lookup_2026_pair_votes(gp_race, inc, chal)
        actual_cv = (
            (chal_v / (inc_v + chal_v)) * 100.0
            if pd.notna(inc_v) and pd.notna(chal_v) and (inc_v + chal_v) > 0
            else np.nan
        )

        act_party, act_name, act_tot_share, is_under_50 = lookup_2026_actual_winner(gp_race)
        if is_under_50:
            notes.append(f"Plurality Win (<50% of Total Vote: {act_tot_share:.1f}%)")

        parts = race_id.split("_")
        pred_house_data.append(
            {
                "state": parts[1],
                "district": parts[2],
                "inc_name": inc["cand_name"],
                "chal_name": chal["cand_name"],
                "inc_party_code": inc_party_code,
                "chal_party_code": chal_party_code,
                "CE": CE,
                "IE": IE,
                "P": P,
                "CPS": CPS,
                "actual_CV": actual_cv,
                "actual_winner_party": act_party,
                "actual_winner_name": act_name,
                "actual_total_share": act_tot_share,
                "is_plurality_under_50": is_under_50,
                "notes": " | ".join(notes) if notes else "Valid match-up",
            }
        )

    df_pred_house = pd.DataFrame(pred_house_data)

    # --- SENATE 2026 MODEL PREDICTIONS VS PARTIAL ACTUAL RESULTS ---
    pred_senate_data = []
    for race_id, group in fec_2026.groupby("race_id"):
        if not race_id.startswith("S_"):
            continue

        notes = []
        dems = group[
            group["cand_pty_aff"]
            .astype(str)
            .str.upper()
            .isin(["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"])
        ].sort_values(by="total_expenditure", ascending=False)
        reps = group[
            group["cand_pty_aff"]
            .astype(str)
            .str.upper()
            .isin(["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"])
        ].sort_values(by="total_expenditure", ascending=False)
        others = group[
            ~group["cand_pty_aff"]
            .astype(str)
            .str.upper()
            .isin(
                ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL", "REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"]
            )
        ].sort_values(by="total_expenditure", ascending=False)

        top_dem = dems.iloc[0] if not dems.empty else None
        top_rep = reps.iloc[0] if not reps.empty else None

        if top_dem is not None and top_rep is not None:
            cand_a, cand_b = top_dem, top_rep
        elif top_dem is not None:
            cand_a, cand_b = top_dem, (others.iloc[0] if not others.empty else None)
            if cand_b is not None:
                notes.append("Third-Party / Independent Challenger Matchup")
        elif top_rep is not None:
            cand_a, cand_b = top_rep, (others.iloc[0] if not others.empty else None)
            if cand_b is not None:
                notes.append("Third-Party / Independent Challenger Matchup")
        else:
            continue

        if cand_b is None:
            continue

        if str(cand_a["cand_ici"]).strip().upper() == "I":
            inc, chal = cand_a, cand_b
        elif str(cand_b["cand_ici"]).strip().upper() == "I":
            inc, chal = cand_b, cand_a
        else:
            if cand_a["total_expenditure"] >= cand_b["total_expenditure"]:
                inc, chal = cand_a, cand_b
            else:
                inc, chal = cand_b, cand_a
            notes.append("Open Seat Matchup")

        formal_incs = group[group["cand_ici"].astype(str).str.upper() == "I"]
        if not formal_incs.empty:
            actual_inc = formal_incs.sort_values(by="total_expenditure", ascending=False).iloc[0]
            if actual_inc["cand_id"] != inc["cand_id"] and actual_inc["cand_id"] != chal["cand_id"]:
                notes.append("Formal Incumbent Outspent/Defeated in Primary")

        chal_pty_str = str(chal["cand_pty_aff"]).upper()
        inc_pty_str = str(inc["cand_pty_aff"]).upper()

        chal_party_code = (
            "DEM"
            if chal_pty_str in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"]
            else ("REP" if chal_pty_str in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"] else "IND/OTH")
        )
        inc_party_code = (
            "DEM"
            if inc_pty_str in ["DEM", "DEMOCRATIC", "DEMOCRATIC PARTY", "DFL"]
            else ("REP" if inc_pty_str in ["REP", "REPUBLICAN", "REPUBLICAN PARTY", "GOP"] else "IND/OTH")
        )

        P = 1.0 if chal_party_code == "DEM" else (0.0 if chal_party_code == "REP" else 0.5)
        state = race_id.split("_")[1]
        CE = max(chal["total_expenditure"] / 1000.0, 0.001)
        IE = max(inc["total_expenditure"] / 1000.0, 0.001)

        gp_race = (
            df_gp_2026[df_gp_2026["race_id"] == race_id]
            if not df_gp_2026.empty
            else pd.DataFrame()
        )
        inc_v, chal_v = lookup_2026_pair_votes(gp_race, inc, chal)
        actual_cv = (
            (chal_v / (inc_v + chal_v)) * 100.0
            if pd.notna(inc_v) and pd.notna(chal_v) and (inc_v + chal_v) > 0
            else np.nan
        )

        act_party, act_name, act_tot_share, is_under_50 = lookup_2026_actual_winner(gp_race)
        if is_under_50:
            notes.append(f"Plurality Win (<50% of Total Vote: {act_tot_share:.1f}%)")

        pred_senate_data.append(
            {
                "state": state,
                "inc_name": inc["cand_name"],
                "chal_name": chal["cand_name"],
                "inc_party_code": inc_party_code,
                "chal_party_code": chal_party_code,
                "P": P,
                "lnCE": np.log(CE * 1000.0),
                "lnIE": np.log(IE * 1000.0),
                "actual_CV": actual_cv,
                "actual_winner_party": act_party,
                "actual_winner_name": act_name,
                "actual_total_share": act_tot_share,
                "is_plurality_under_50": is_under_50,
                "notes": " | ".join(notes) if notes else "Valid match-up",
            }
        )

    df_pred_senate = pd.DataFrame(pred_senate_data)

    # House & Senate race comparison bars
    plot_closest_races(2026, top_x=15)                                 # default: closest races
    plot_closest_races(2026, top_x=15, sort_by="incumbent_spending")   # top incumbent spenders
    plot_closest_races(2026, top_x=15, sort_by="challenger_spending")  # top challenger spenders

    def build_pred_output(df, cv_series, rmse, model_name, is_senate=False):
        cols = ["state"] if is_senate else ["state", "district"]
        out = df[cols].copy()
        chal_win = cv_series > 50

        out["Party"] = np.where(chal_win, df["chal_party_code"], df["inc_party_code"])
        out["predicted_winner"] = np.where(chal_win, df["chal_name"], df["inc_name"])
        out["predicted_two_party_share"] = np.where(
            chal_win, cv_series, 100 - cv_series
        ).round(2)
        out["confidence_head_to_head"] = stats.norm.cdf(abs(cv_series - 50) / rmse).round(4)

        # True reported winner across ALL candidates (handles <50% plurality & 3rd-party winners)
        out["reported_actual_party_partial"] = df["actual_winner_party"]
        out["reported_actual_winner_partial"] = df["actual_winner_name"]
        out["reported_actual_total_vote_share_partial"] = df["actual_total_share"].round(2)
        out["plurality_win_under_50pct"] = df["is_plurality_under_50"]

        out["model_type"] = model_name
        out["Incumbent (Y/N)"] = np.where(chal_win, "N", "Y")
        out["NOTES"] = df["notes"]
        return out

    c24_m1 = df_coefs_m1[df_coefs_m1["year"] == 2024].iloc[0] if not df_coefs_m1.empty else None
    c24_m3 = df_coefs_m3[df_coefs_m3["year"] == 2024].iloc[0] if not df_coefs_m3.empty else None
    rmse_m1 = rmses_m1[-1] if rmses_m1 else 1.0
    rmse_m3 = rmses_m3[-1] if rmses_m3 else 1.0

    cMean_m1 = (
        df_coefs_m1.loc[df_coefs_m1["CPS"].notna()]
        .drop("year", axis=1, errors="ignore")
        .mean()
        if not df_coefs_m1.empty
        else None
    )
    cMean_m3 = (
        df_coefs_m3.drop("year", axis=1, errors="ignore").mean()
        if not df_coefs_m3.empty
        else None
    )
    rmse_mean_m1 = np.mean(rmses_m1) if rmses_m1 else 1.0
    rmse_mean_m3 = np.mean(rmses_m3) if rmses_m3 else 1.0

    if not df_pred_house.empty and c24_m1 is not None:
        cv_h_m1_24 = (
            c24_m1["Intercept"]
            + c24_m1["CE"] * df_pred_house["CE"]
            + c24_m1["IE"] * df_pred_house["IE"]
            + c24_m1["P"] * df_pred_house["P"]
            + c24_m1["CPS"] * df_pred_house["CPS"]
        )
        cv_h_m1_mean = (
            cMean_m1["Intercept"]
            + cMean_m1["CE"] * df_pred_house["CE"]
            + cMean_m1["IE"] * df_pred_house["IE"]
            + cMean_m1["P"] * df_pred_house["P"]
            + cMean_m1["CPS"] * df_pred_house["CPS"]
        )
        build_pred_output(df_pred_house, cv_h_m1_24, rmse_m1, "House_OLS_2024_Coefs").to_csv(
            os.path.join(output_fig_dir, "predictions_2026_house_ols_recent.csv"), index=False
        )
        build_pred_output(
            df_pred_house, cv_h_m1_mean, rmse_mean_m1, "House_OLS_Mean_Coefs"
        ).to_csv(
            os.path.join(output_fig_dir, "predictions_2026_house_ols_historic_mean.csv"),
            index=False,
        )

    if not df_pred_senate.empty and c24_m3 is not None:
        cv_s_m3_24 = (
            c24_m3["Intercept"]
            + c24_m3["lnCE"] * df_pred_senate["lnCE"]
            + c24_m3["lnIE"] * df_pred_senate["lnIE"]
            + c24_m3["P"] * df_pred_senate["P"]
        )
        cv_s_m3_mean = (
            cMean_m3["Intercept"]
            + cMean_m3["lnCE"] * df_pred_senate["lnCE"]
            + cMean_m3["lnIE"] * df_pred_senate["lnIE"]
            + cMean_m3["P"] * df_pred_senate["P"]
        )
        build_pred_output(
            df_pred_senate, cv_s_m3_24, rmse_m3, "Senate_Semilog_2024_Coefs", is_senate=True
        ).to_csv(
            os.path.join(output_fig_dir, "predictions_2026_senate_semilog_recent.csv"),
            index=False,
        )
        build_pred_output(
            df_pred_senate, cv_s_m3_mean, rmse_mean_m3, "Senate_Semilog_Mean_Coefs", is_senate=True
        ).to_csv(
            os.path.join(output_fig_dir, "predictions_2026_senate_semilog_historic_mean.csv"),
            index=False,
        )

    print("\n" + "=" * 75)
    print("  2026 MODEL FORECASTS VS. PARTIAL REPORTED RESULTS (GREEN PAPERS)  ")
    print(f"  ({PARTIAL_2026_DISCLAIMER})")
    print("=" * 75)


    def summarize_chamber(df_pred, cv_rec, cv_avg, label, chamber_code):
        if df_pred.empty:
            return
        pred_rec_p = np.where(cv_rec > 50, df_pred["chal_party_code"], df_pred["inc_party_code"])
        pred_avg_p = np.where(cv_avg > 50, df_pred["chal_party_code"], df_pred["inc_party_code"])
        reported = df_pred[df_pred["actual_winner_party"] != "Pending"]
        act_p = reported["actual_winner_party"]

        print(f"\n--- {label} (Contested H2H Races: {len(df_pred)} | With Partial Votes: {len(reported)}) ---")
        print(
            f"    2024 Coefs Forecast    -> DEM: {(pred_rec_p == 'DEM').sum():<3} | "
            f"REP: {(pred_rec_p == 'REP').sum():<3} | IND/OTH: {(pred_rec_p == 'IND/OTH').sum():<3}"
        )
        print(
            f"    Historic Mean Forecast -> DEM: {(pred_avg_p == 'DEM').sum():<3} | "
            f"REP: {(pred_avg_p == 'REP').sum():<3} | IND/OTH: {(pred_avg_p == 'IND/OTH').sum():<3}"
        )
        # if len(reported) > 0:
        #     print(
        #         f"    Reported Partial (H2H Subset)-> DEM: {(act_p == 'DEM').sum():<3} | "
        #         f"REP: {(act_p == 'REP').sum():<3} | IND/OTH: {(act_p == 'IND/OTH').sum():<3} "
        #         f"(Plurality <50% wins: {reported['is_plurality_under_50'].sum()})"
        #     )

        # Full-chamber tally across ALL seats in Green Papers (including uncontested & same-party races)
        if not df_gp_2026.empty:
            gp_ch = df_gp_2026[df_gp_2026["chamber"] == chamber_code]
            full_called, full_all = [], []
            for _, r_grp in gp_ch.groupby("race_id"):
                w_pty, _, _, _ = lookup_2026_actual_winner(r_grp)
                is_elected = (
                    r_grp["Disposition"].astype(str).str.strip().str.lower() == "elected"
                ).any()
                if w_pty != "Pending":
                    full_all.append(w_pty)
                    if is_elected:
                        full_called.append(w_pty)
            s_called = pd.Series(full_called)
            s_all = pd.Series(full_all)
            print(
                f"    Actual Full Chamber Called (GP)     -> DEM: {(s_called == 'DEM').sum():<3} | "
                f"REP: {(s_called == 'REP').sum():<3} | IND/OTH: {(s_called == 'IND/OTH').sum():<3} "
                f"(Total Called: {len(s_called)}/{gp_ch['race_id'].nunique()})"
            )
            print(
                f"    Actual Full Chamber + Leaders (GP)  -> DEM: {(s_all == 'DEM').sum():<3} | "
                f"REP: {(s_all == 'REP').sum():<3} | IND/OTH: {(s_all == 'IND/OTH').sum():<3}"
            )


    if not df_pred_house.empty and c24_m1 is not None:
        summarize_chamber(df_pred_house, cv_h_m1_24, cv_h_m1_mean, "U.S. HOUSE", "H")
    if not df_pred_senate.empty and c24_m3 is not None:
        summarize_chamber(df_pred_senate, cv_s_m3_24, cv_s_m3_mean, "U.S. SENATE", "S")

print("\n" + "=" * 75)
print("                                 COMPLETE                                  ")
print("=" * 75)