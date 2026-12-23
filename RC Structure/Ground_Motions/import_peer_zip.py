"""
Import a PEER NGA-West2 time-series zip into the RC Structure ground-motion
catalog.

The importer expects a PEER search-result zip containing:
    - _SearchResults.csv
    - horizontal acceleration files (*.AT2)
    - optional velocity/displacement files (*.VT2, *.DT2)

It writes:
    Ground_Motions/raw/*.AT2
    Ground_Motions/processed/*_in_per_sec2.txt (unit conversion only)
    Ground_Motions/metadata/record_manifest.csv
    Ground_Motions/metadata/record_sets.csv
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile


GROUND_MOTION_DIR = Path(__file__).resolve().parent
PROJECT_DIR = GROUND_MOTION_DIR.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Loads.Ground_Motion import (  # noqa: E402
    read_peer_at2,
    significant_duration_5_95,
    write_acceleration_file,
)


SET_COLUMNS = ["set_name", "record_id", "split", "weight", "scale_factor", "notes"]

MANIFEST_COLUMNS = [
    "record_id",
    "source",
    "database",
    "event_name",
    "event_year",
    "station_name",
    "station_id",
    "component",
    "component_angle_deg",
    "tectonic_region",
    "magnitude",
    "mechanism",
    "rrup_km",
    "rjb_km",
    "rx_km",
    "vs30_m_per_s",
    "site_class",
    "dt_sec",
    "npts",
    "duration_sec",
    "raw_units",
    "processed_units",
    "pga_g",
    "pgv_cm_s",
    "arias_intensity",
    "significant_duration_5_95_sec",
    "scale_factor",
    "raw_file",
    "processed_file",
    "scaled_file",
    "download_url",
    "citation",
    "license_notes",
    "usable",
    "notes",
]


SEARCH_COLUMNS = {
    "result_id": 0,
    "record_sequence_number": 2,
    "scale_factor": 4,
    "duration_5_95": 7,
    "arias_intensity": 8,
    "event_name": 9,
    "event_year": 10,
    "station_name": 11,
    "magnitude": 12,
    "mechanism": 13,
    "rjb": 14,
    "rrup": 15,
    "vs30": 16,
    "horizontal_1": 19,
    "horizontal_2": 20,
    "vertical": 21,
}


def _clean(value):
    return str(value).strip().strip('"')


def _float_or_blank(value):
    value = _clean(value)
    if not value or value == "-":
        return ""
    try:
        return float(value)
    except ValueError:
        return ""


def _site_class(vs30):
    try:
        vs30 = float(vs30)
    except (TypeError, ValueError):
        return ""

    if vs30 >= 1500.0:
        return "A"
    if vs30 >= 760.0:
        return "B"
    if vs30 >= 360.0:
        return "C"
    if vs30 >= 180.0:
        return "D"
    return "E"


def _component_label(filename):
    stem = Path(filename).stem
    if "_" in stem:
        return stem.rsplit("_", 1)[-1]
    return stem


def _component_angle(filename):
    label = _component_label(filename)
    digits = ""
    for char in reversed(label):
        if not char.isdigit():
            break
        digits = char + digits
    if len(digits) == 3:
        return int(digits)
    return ""


def _read_peer_search_rows(zip_file):
    try:
        raw = zip_file.read("_SearchResults.csv")
    except KeyError as exc:
        raise FileNotFoundError("PEER zip is missing _SearchResults.csv") from exc

    text = raw.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    header_index = None

    for index, line in enumerate(lines):
        if line.startswith("Result ID,"):
            header_index = index
            break

    if header_index is None:
        raise ValueError("Could not locate PEER selected-record table header.")

    reader = csv.reader(lines[header_index:])
    next(reader)
    rows = [row for row in reader if row and row[0].strip().isdigit()]

    if not rows:
        raise ValueError("No selected-record rows found in PEER search report.")

    return rows, text


def _read_peer_series_from_zip(zip_file, filename):
    values = []
    raw = zip_file.read(filename)
    text = raw.decode("utf-8", errors="replace")
    data_started = False

    for line in text.splitlines():
        if "NPTS" in line.upper() and "DT" in line.upper():
            data_started = True
            continue
        if not data_started:
            continue
        for token in line.replace(",", " ").split():
            values.append(float(token))

    return values


def _pgv_cm_s(zip_file, velocity_filename):
    if not velocity_filename:
        return ""

    candidate = str(Path(velocity_filename).with_suffix(".VT2"))
    try:
        values = _read_peer_series_from_zip(zip_file, candidate)
    except KeyError:
        return ""

    if not values:
        return ""
    return max(abs(value) for value in values)


PEER_RESULT_RE = re.compile(r"PEER result_id=(\d+)")
RSN_RE = re.compile(r"RSN=(\d+)")


def _read_existing(path):
    """Existing CSV rows, or an empty list when the file is absent."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _existing_state(manifest_path, sets_path):
    """What is already in the catalog: RSNs held, and the highest result_id.

    result_id comes from the PEER search CSV, which numbers from 1 in every
    download. Merging a second zip without offsetting would collide with the
    ids already in use -- and result_id is the key the generation plans and
    every existing dataset root pair records by, so a collision silently
    repoints old plans at new records.
    """
    manifest = _read_existing(manifest_path)
    sets = _read_existing(sets_path)

    rsns, max_result_id = set(), 0
    for row in manifest:
        notes = row.get("notes") or ""
        match = PEER_RESULT_RE.search(notes)
        if match:
            max_result_id = max(max_result_id, int(match.group(1)))
        station = (row.get("station_id") or "").strip()
        if station.upper().startswith("RSN"):
            digits = station[3:].strip()
            if digits.isdigit():
                rsns.add(int(digits))
    for row in sets:
        match = RSN_RE.search(row.get("notes") or "")
        if match:
            rsns.add(int(match.group(1)))
    return manifest, sets, rsns, max_result_id


def _backup(path):
    """Copy a metadata CSV aside before rewriting it."""
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = path.with_name(f"{path.stem}.premerge_{stamp}{path.suffix}")
    shutil.copy2(path, target)
    return target


def _manifest_has_records(path):
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.reader(file)
        next(rows, None)  # Header
        return next(rows, None) is not None


def import_peer_zip(
    zip_path, overwrite=False, merge=False, set_name="peer_mle_all",
    dry_run=False,
):
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    metadata_dir = GROUND_MOTION_DIR / "metadata"
    manifest_path = metadata_dir / "record_manifest.csv"
    sets_path = metadata_dir / "record_sets.csv"

    if not (overwrite or merge) and _manifest_has_records(manifest_path):
        raise RuntimeError(
            f"{manifest_path} already contains records. Re-run with --merge to "
            "add these records to it, or --overwrite to replace it entirely."
        )
    if overwrite and merge:
        raise RuntimeError("--merge and --overwrite are mutually exclusive.")

    existing_manifest, existing_sets, held_rsns, result_id_offset = (
        _existing_state(manifest_path, sets_path) if merge else ([], [], set(), 0)
    )
    skipped_rsns = set()
    manifest_rows = []
    set_rows = []

    # Exercise the same trace conversion in a dry run, including error paths,
    # without creating any catalog directories or leaving temporary files.
    destination = tempfile.TemporaryDirectory() if dry_run else nullcontext(GROUND_MOTION_DIR)
    with destination as root, zipfile.ZipFile(zip_path) as zip_file:
        selected_rows, search_report = _read_peer_search_rows(zip_file)
        available = set(zip_file.namelist())
        root = Path(root)
        for folder in ("raw", "processed"):
            (root / folder).mkdir(parents=True, exist_ok=True)

        for selected in selected_rows:
            raw_result_id = _clean(selected[SEARCH_COLUMNS["result_id"]])
            rsn = _clean(selected[SEARCH_COLUMNS["record_sequence_number"]])

            # A record already in the catalog is skipped whole. Re-importing it
            # would duplicate the manifest row and, worse, give the same RSN two
            # different result_ids -- so the pair lookup could return either.
            if merge and rsn.isdigit() and int(rsn) in held_rsns:
                skipped_rsns.add(int(rsn))
                continue

            # PEER numbers result_id from 1 in every download. Offsetting past
            # the highest already in use keeps the ids unique, which matters
            # because result_id is what plans and dataset roots pair records by.
            result_id = (
                str(int(raw_result_id) + result_id_offset)
                if raw_result_id.isdigit() else raw_result_id
            )
            scale_factor = _float_or_blank(selected[SEARCH_COLUMNS["scale_factor"]])
            event_name = _clean(selected[SEARCH_COLUMNS["event_name"]])
            event_year = _clean(selected[SEARCH_COLUMNS["event_year"]])
            station_name = _clean(selected[SEARCH_COLUMNS["station_name"]])
            magnitude = _float_or_blank(selected[SEARCH_COLUMNS["magnitude"]])
            mechanism = _clean(selected[SEARCH_COLUMNS["mechanism"]])
            rjb = _float_or_blank(selected[SEARCH_COLUMNS["rjb"]])
            rrup = _float_or_blank(selected[SEARCH_COLUMNS["rrup"]])
            vs30 = _float_or_blank(selected[SEARCH_COLUMNS["vs30"]])
            arias_intensity = _float_or_blank(
                selected[SEARCH_COLUMNS["arias_intensity"]]
            )
            peer_duration = _float_or_blank(selected[SEARCH_COLUMNS["duration_5_95"]])
            vertical_file = _clean(selected[SEARCH_COLUMNS["vertical"]])

            for component_index, column in enumerate(
                (SEARCH_COLUMNS["horizontal_1"], SEARCH_COLUMNS["horizontal_2"]),
                start=1,
            ):
                filename = _clean(selected[column])
                if not filename or filename in (".", "..") or any(char in filename for char in "/\\:"):
                    raise ValueError(f"Expected a PEER component filename without a path: {filename!r}")
                if filename not in available:
                    raise FileNotFoundError(f"{filename} is listed but not in zip.")

                record_id = Path(filename).stem
                raw_file = f"raw/{filename}"
                processed_file = f"processed/{record_id}_in_per_sec2.txt"
                raw_path = root / raw_file

                with zip_file.open(filename) as src, raw_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

                record = read_peer_at2(
                    raw_path,
                    record_id=record_id,
                    scale_factor=scale_factor if scale_factor != "" else 1.0,
                )
                # The writer applies the record's factor. Keep it for the manifest
                # and its PGA, but let the loader scale either source exactly once.
                write_acceleration_file(
                    replace(record, scale_factor=1.0), root / processed_file, units="in/sec^2"
                )

                duration_5_95 = peer_duration
                if duration_5_95 == "" or not math.isfinite(float(duration_5_95)):
                    duration_5_95 = significant_duration_5_95(record)

                row = {
                    "record_id": record.record_id,
                    "source": "PEER",
                    "database": "NGA-West2",
                    "event_name": event_name,
                    "event_year": event_year,
                    "station_name": station_name,
                    "station_id": f"RSN{rsn}",
                    "component": _component_label(filename),
                    "component_angle_deg": _component_angle(filename),
                    "tectonic_region": "",
                    "magnitude": magnitude,
                    "mechanism": mechanism,
                    "rrup_km": rrup,
                    "rjb_km": rjb,
                    "rx_km": "",
                    "vs30_m_per_s": vs30,
                    "site_class": _site_class(vs30),
                    "dt_sec": record.dt_sec,
                    "npts": record.npts,
                    "duration_sec": record.duration_sec,
                    "raw_units": "g",
                    "processed_units": "in/sec^2",
                    "pga_g": record.pga_g,
                    "pgv_cm_s": _pgv_cm_s(zip_file, filename),
                    "arias_intensity": arias_intensity,
                    "significant_duration_5_95_sec": duration_5_95,
                    "scale_factor": record.scale_factor,
                    "raw_file": raw_file,
                    "processed_file": processed_file,
                    "scaled_file": "",
                    "download_url": "",
                    "citation": "PEER NGA-West2 ground motion database",
                    "license_notes": "User-provided PEER download; follow PEER terms of use.",
                    "usable": "True",
                    "notes": (
                        f"Imported from {zip_path.name}; PEER result_id={result_id}; "
                        f"horizontal_component={component_index}; vertical_file={vertical_file}"
                    ),
                }
                manifest_rows.append(row)
                set_rows.append(
                    {
                        "set_name": set_name,
                        "record_id": record.record_id,
                        "split": "all",
                        "weight": 1.0,
                        "scale_factor": record.scale_factor,
                        "notes": f"PEER result_id={result_id}; RSN={rsn}",
                    }
                )

    final_manifest = (existing_manifest + manifest_rows) if merge else manifest_rows
    final_sets = (existing_sets + set_rows) if merge else set_rows

    summary = {
        "zip_path": str(zip_path),
        "mode": "merge" if merge else ("overwrite" if overwrite else "fresh"),
        "new_horizontal_components": len(manifest_rows),
        "new_record_pairs": len(manifest_rows) // 2,
        "skipped_existing_rsns": sorted(skipped_rsns),
        "result_id_offset": result_id_offset,
        "set_name": set_name,
        "total_manifest_rows": len(final_manifest),
        "manifest_path": str(manifest_path),
        "record_sets_path": str(sets_path),
        "raw_dir": str(GROUND_MOTION_DIR / "raw"),
        "processed_dir": str(GROUND_MOTION_DIR / "processed"),
    }

    if dry_run:
        summary["dry_run"] = True
        summary["wrote_nothing"] = True
        return summary

    # Leave existing metadata intact until all traces have been read.
    metadata_dir.mkdir(parents=True, exist_ok=True)
    summary["manifest_backup"] = str(_backup(manifest_path) or "")
    summary["record_sets_backup"] = str(_backup(sets_path) or "")
    (metadata_dir / "_SearchResults.csv").write_text(search_report, encoding="utf-8")

    for path, columns, rows in (
        (manifest_path, MANIFEST_COLUMNS, final_manifest),
        (sets_path, SET_COLUMNS, final_sets),
    ):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "zip_path",
        nargs="?",
        default=str(Path.home() / "Downloads" / "MLEarthquakeRecords.zip"),
        help="Path to the PEER ground-motion zip.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the manifest and record-set CSVs entirely.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help=(
            "Add this zip's records to the existing catalog: skips any RSN "
            "already held, offsets PEER result_id past the highest in use, and "
            "leaves existing rows, record sets and usable flags untouched."
        ),
    )
    parser.add_argument(
        "--set-name",
        default="peer_mle_all",
        help="Record set the imported records are added to.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be imported without writing anything.",
    )
    args = parser.parse_args()

    summary = import_peer_zip(
        args.zip_path,
        overwrite=args.overwrite,
        merge=args.merge,
        set_name=args.set_name,
        dry_run=args.dry_run,
    )

    print("Imported PEER ground motions")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
