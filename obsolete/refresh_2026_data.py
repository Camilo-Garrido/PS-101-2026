import csv
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
FEC_BASE_URL = "https://www.fec.gov/files/bulk-downloads/2026"
DIRECT_SUMMARY_URL = f"{FEC_BASE_URL}/webl26.zip"
COMMITTEE_SUMMARY_URL = f"{FEC_BASE_URL}/committee_summary_2026.csv"
INDEPENDENT_EXPENDITURES_URL = (
    f"{FEC_BASE_URL}/independent_expenditure_2026.csv"
)

DIRECT_SUMMARY_PATH = (
    BASE_DIR / "house_and_senate_direct" / "webl26" / "webl26.txt"
)
COMMITTEE_SUMMARY_PATH = (
    BASE_DIR / "committee_summaries" / "committee_summary_2026.csv"
)
INDEPENDENT_EXPENDITURES_PATH = (
    BASE_DIR
    / "independent_expenditures"
    / "independent_expenditure_2026.csv"
)
ANALYSIS_PATH = BASE_DIR / "congressional_spending_analysis.py"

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


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url, headers={"User-Agent": "PS-101-2026 FEC data refresh"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output)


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
                "FEC committee summary is missing required columns: "
                + ", ".join(sorted(missing_fields))
            )
        if next(rows, None) is None:
            raise ValueError("FEC committee summary has no data rows")


def main() -> None:
    with tempfile.TemporaryDirectory(
        prefix=".fec-refresh-", dir=BASE_DIR
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        direct_archive = temporary_path / "webl26.zip"
        staged_direct_summary = temporary_path / "webl26.txt"
        staged_committee_summary = (
            temporary_path / "committee_summary_2026.csv"
        )
        staged_independent_expenditures = (
            temporary_path / "independent_expenditure_2026.csv"
        )

        print("Downloading 2026 House and Senate candidate summary...", flush=True)
        download(DIRECT_SUMMARY_URL, direct_archive)
        extract_direct_summary(direct_archive, staged_direct_summary)
        validate_direct_summary(staged_direct_summary)

        print("Downloading 2026 FEC committee summary...", flush=True)
        download(COMMITTEE_SUMMARY_URL, staged_committee_summary)
        validate_committee_summary(staged_committee_summary)

        print("Downloading 2026 independent expenditures...", flush=True)
        download(INDEPENDENT_EXPENDITURES_URL, staged_independent_expenditures)
        validate_independent_expenditures(staged_independent_expenditures)

        os.replace(staged_direct_summary, DIRECT_SUMMARY_PATH)
        os.replace(staged_committee_summary, COMMITTEE_SUMMARY_PATH)
        os.replace(
            staged_independent_expenditures, INDEPENDENT_EXPENDITURES_PATH
        )

    print(
        "Updated the 2026 candidate summary, committee summary, and "
        "independent expenditures.",
        flush=True,
    )
    print(
        "Note: the committee summary reports coordinated expenditure totals "
        "without candidate IDs, so it cannot supply candidate-level "
        "coordinated spending to the analysis.",
        flush=True,
    )
    print("Running the analysis...", flush=True)
    subprocess.run(
        [sys.executable, str(ANALYSIS_PATH)], cwd=BASE_DIR, check=True
    )


if __name__ == "__main__":
    main()
