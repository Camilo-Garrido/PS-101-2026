# Impact of Campaign Spending in U.S. Congressional Elections (1998–2026)

Empirical replication and modern extension of Gary C. Jacobson’s congressional campaign finance regression models across U.S. House and Senate general elections from **1998 to 2026**.

---

## Project Structure

```text
PS-101-2026/
├── refresh_and_analyze_2026.py     # Main end-to-end ingestion, regression, forecasting, and plotting script
├── requirements.txt                # Exact Python package dependencies
├── README.md                       # Project documentation and setup instructions
│
├── house_and_senate_direct/        # FEC candidate summary bulk files (weblYY/weblYY.txt, 1998–2026)
├── committee_summaries/            # FEC party committee coordinated expenditure summaries (1998–2026)
├── independent_expenditures/       # FEC Super PAC / outside independent expenditure files (1998–2026)
├── election_results/               # Historical MIT Election Lab House/Senate returns (1976–2024) & 2026 Green Papers workbook (G-politicians.xls)
│
├── processed_cache/                # Cached 1998–2024 merged head-to-head and macro datasets for fast re-runs
├── output_figures/                 # Generated high-resolution figures (.png) and formatted regression/prediction tables (.csv)
└── obsolete/                       # Archived exploratory scripts superseded by refresh_and_analyze_2026.py
```

---

## Quickstart

1. **Create and activate a virtual environment** in the project root:
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis pipeline:**
   ```bash
   python refresh_and_analyze_2026.py
   ```
   By default, the script downloads the latest 2026 FEC bulk files and Green Papers election results, runs OLS and semilog regressions across 1998–2026, and writes all charts and regression tables to `output_figures/`.

---

## Configuration Flags

Top-level constants in `refresh_and_analyze_2026.py` control data refreshing and caching behavior:

- `REFRESH_2026_FEC_DATA` (`bool`): Downloads and validates the latest 2026 FEC candidate, committee, and independent expenditure files.
- `REFRESH_2026_VOTES_DATA` (`bool`): Downloads the latest 2026 Green Papers candidate and vote-count workbook (`G-politicians.xls`).
- `FORCE_RECALCULATE_HISTORICAL` (`bool`): Set to `False` to load pre-processed 1998–2024 datasets from `processed_cache/` instead of recomputing from raw files.
- `GENERAL_ELECTION_ONLY` (`bool`): Restricts disbursements and outside expenditures to general-election spending (`True` by default).