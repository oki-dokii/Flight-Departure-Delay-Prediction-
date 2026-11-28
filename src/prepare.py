"""Build the Phase A development parquet from monthly BTS files."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo, reset_tzpath

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

from src.download import RAW
from src.history import builder_identity, file_sha256, flight_ids
from src.splits import DEVELOPMENT_END, OBSERVED, START, TEST_END, TEST_START, TIME

OUTPUT = Path("data/processed")
REQUIRED = {"FlightDate", "Origin", "Tail_Number", "Cancelled", "Diverted",
            "CRSDepTime", "DepTime", "DepDelay", "CRSElapsedTime", "ActualElapsedTime"}
TEXT_COLUMNS = {
    "FlightDate", "Reporting_Airline", "IATA_CODE_Reporting_Airline", "Tail_Number",
    "Origin", "OriginCityName", "OriginState", "OriginStateName",
    "Dest", "DestCityName", "DestState", "DestStateName",
    "DepTimeBlk", "ArrTimeBlk", "CancellationCode",
    *(f"Div{i}{column}" for i in range(1, 6) for column in ("Airport", "TailNum")),
}

HISTORY_CONTEXT_NAME = "flights_history_context.parquet"
HISTORY_POLICY = (
    "clean_month: exact raw duplicates removed; cancelled/unknown excluded; "
    "diverted retained; known origin zone; valid HHMM and integer delay in "
    "[-1440,10080] minutes; pinned tzdata; ambiguous/nonexistent schedules and "
    "inconsistent departure clocks excluded; LATE = delay >= 15; "
    "membership by reconstructed scheduled UTC; labels observable at actual departure"
)


def load_airports(path):
    airports = pd.read_csv(path, usecols=["iata_code", "latitude_deg", "longitude_deg", "iso_country"])
    airports = airports.dropna().query("iso_country in ['US', 'PR', 'VI', 'GU', 'AS', 'MP']")
    # A duplicate IATA code is ambiguous even if both locations look plausible.
    return airports.drop_duplicates("iata_code", keep=False).set_index("iata_code")


def hhmm_minutes(values):
    """Convert valid BTS HHMM values to minutes; 2400 denotes next midnight."""
    number = pd.to_numeric(values, errors="coerce")
    hour, minute = number // 100, number % 100
    valid = (number % 1 == 0) & hour.between(0, 23) & minute.between(0, 59)
    valid |= number.eq(2400)
    return (hour * 60 + minute).where(valid)


def departure_times(frame, zones, scheduled_minutes, actual_minutes, delay):
    local_schedule = pd.to_datetime(frame["FlightDate"], errors="coerce", format="%Y-%m-%d")
    local_schedule += pd.to_timedelta(scheduled_minutes, unit="min")
    scheduled = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    actual = scheduled.copy()

    for zone, members in zones.groupby(zones).groups.items():
        tz = ZoneInfo(zone)
        wall_clock = local_schedule.loc[members]
        # Two possible UTC instants cannot be distinguished from the schedule alone.
        instant = wall_clock.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        observed = instant + pd.to_timedelta(delay.loc[members], unit="min")
        clock = observed.dt.tz_convert(tz).dt
        valid = (clock.hour * 60 + clock.minute).eq(actual_minutes.loc[members] % (24 * 60))
        scheduled.loc[members] = instant.where(valid)
        actual.loc[members] = observed.where(valid)
    return scheduled, actual


def clean_month(raw_frame, zones, *, start=START, end=DEVELOPMENT_END):
    counts = {"input": len(raw_frame)}
    columns = sorted(REQUIRED)
    frame = raw_frame[columns].copy()

    def keep(mask, step):
        nonlocal frame
        before = len(frame)
        if not mask.all():
            frame = frame.loc[mask]
        counts[step] = {"before": before, "after": len(frame)}

    keep(~raw_frame.duplicated(), "exact_duplicates")
    keep(frame["Cancelled"].eq(0), "cancelled_or_unknown")
    counts["diverted_retained_before_time_checks"] = int(frame["Diverted"].eq(1).sum())
    keep(frame["Origin"].map(zones).notna(), "unknown_origin_zone")

    scheduled_minutes = hhmm_minutes(frame["CRSDepTime"])
    actual_minutes = hhmm_minutes(frame["DepTime"])
    delay = pd.to_numeric(frame["DepDelay"], errors="coerce")
    keep(scheduled_minutes.notna() & actual_minutes.notna() & delay.mod(1).eq(0)
         & delay.between(-1440, 10080), "invalid_or_missing_departure_fields")
    scheduled, actual = departure_times(
        frame, frame["Origin"].map(zones), scheduled_minutes.loc[frame.index],
        actual_minutes.loc[frame.index], delay.loc[frame.index]
    )
    frame = frame.assign(**{TIME: scheduled, OBSERVED: actual})
    keep(scheduled.notna() & actual.notna(), "unresolved_or_inconsistent_departure_time")
    keep(frame[TIME].between(start, end, inclusive="left"), "outside_date_window")

    computed = (frame[OBSERVED] - frame[TIME]).dt.total_seconds() / 60
    if not computed.eq(frame["DepDelay"]).all():
        raise ValueError("Computed delay differs from BTS DepDelay")
    frame = frame.assign(LATE=computed.ge(15).astype("uint8"))
    frame["Tail_Number"] = frame["Tail_Number"].astype("string").str.strip().replace("", pd.NA)
    frame["tail_number_missing"] = frame["Tail_Number"].isna()
    scheduled_duration = pd.to_numeric(frame["CRSElapsedTime"], errors="coerce")
    scheduled_duration = scheduled_duration.where(scheduled_duration.between(1, 1440))
    frame["scheduled_arrival_utc"] = frame[TIME] + pd.to_timedelta(scheduled_duration, unit="min")
    # Diverted flights have no reliable arrival at the scheduled destination.
    duration = pd.to_numeric(frame["ActualElapsedTime"], errors="coerce")
    duration = duration.where(frame["Diverted"].eq(0) & duration.between(1, 1440))
    frame["actual_arrival_utc"] = frame[OBSERVED] + pd.to_timedelta(duration, unit="min")
    counts["missing_tail_retained"] = int(frame["tail_number_missing"].sum())
    counts["diverted_retained"] = int(frame["Diverted"].eq(1).sum())
    cleaned = raw_frame.loc[frame.index].copy()
    for name in [TIME, OBSERVED, "LATE", "Tail_Number", "tail_number_missing",
                 "scheduled_arrival_utc", "actual_arrival_utc"]:
        cleaned[name] = frame[name]
    return cleaned, counts


def prepare(raw, output, *, holdout=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Use the pinned tzdata version even on machines with an OS timezone database.
    reset_tzpath([])
    airports = load_airports(raw / "airports.csv")
    finder = TimezoneFinder()
    zones = {}
    output.mkdir(parents=True, exist_ok=True)
    target = output / ("flights_holdout.parquet" if holdout else "flights_development.parquet")
    targets = {"holdout" if holdout else "development": target}
    if holdout:
        targets["context"] = output / HISTORY_CONTEXT_NAME
    partials = {key: path.with_suffix(".part") for key, path in targets.items()}
    writers, schemas = {}, {}
    report = {}
    sources = {"airports.csv": file_sha256(raw / "airports.csv")} if holdout else {}
    context_rows = 0
    context_bounds = {name: [None, None] for name in (TIME, OBSERVED)}
    try:
        # October local schedules can spill into the UTC gap. Read all adjacent
        # archives, reconstruct timestamps once, then select by UTC, never month.
        for month in (range(10, 13) if holdout else range(1, 11)):
            archive = raw / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_{month}.zip"
            if holdout:
                sources[archive.name] = file_sha256(archive)
            with ZipFile(archive) as source:
                tables = [name for name in source.namelist() if name.lower().endswith(".csv")]
                if len(tables) != 1:
                    raise ValueError(f"Expected one CSV in {archive.name}")
                with source.open(tables[0]) as csv:
                    frame = pd.read_csv(csv, low_memory=False,
                                        dtype=dict.fromkeys(TEXT_COLUMNS, "string"),
                                        usecols=lambda name: not name.startswith("Unnamed:"))
            if not REQUIRED.issubset(frame):
                raise ValueError(f"Missing columns in {archive.name}: {REQUIRED - set(frame)}")
            prefix = f"2025-{month:02d}-"
            if not frame["FlightDate"].str.startswith(prefix, na=False).all():
                raise ValueError(f"Unexpected flight dates in {archive.name}")

            for origin in set(frame["Origin"].dropna()) - zones.keys():
                zones[origin] = None
                if origin in airports.index:
                    airport = airports.loc[origin]
                    zones[origin] = finder.timezone_at(lng=airport.longitude_deg, lat=airport.latitude_deg)

            cleaned, counts = clean_month(frame, zones, start=DEVELOPMENT_END if holdout else START,
                                          end=TEST_END if holdout else DEVELOPMENT_END)
            if holdout:
                # Preserve the existing arrival audit for targets only. G1 gap
                # context depends solely on the common departure cleaner.
                for dest, group in cleaned.loc[cleaned[TIME] >= TEST_START].groupby("Dest"):
                    airport = airports.loc[dest]
                    tz = ZoneInfo(finder.timezone_at(lng=airport.longitude_deg, lat=airport.latitude_deg))
                    for name, clock in [("scheduled_arrival_utc", "CRSArrTime"), ("actual_arrival_utc", "ArrTime")]:
                        local = group[name].dt.tz_convert(tz)
                        expected = hhmm_minutes(group[clock]) % 1440
                        bad = local.notna() & expected.notna() & (local.dt.hour * 60 + local.dt.minute != expected)
                        cleaned.loc[group.index[bad], name] = pd.NaT
            del frame
            cleaned.insert(0, "flight_id", pd.array(prefix + cleaned.index.astype(str), dtype="string"))
            flight_ids(cleaned, strict=True)
            cleaned.sort_values(TIME, kind="stable", inplace=True)
            partitions = {"development": cleaned}
            if holdout:
                partitions = {
                    "holdout": cleaned.loc[cleaned[TIME].between(TEST_START, TEST_END, inclusive="left")],
                    "context": cleaned.loc[cleaned[TIME].between(DEVELOPMENT_END, TEST_START, inclusive="left")],
                }
                context = partitions["context"]
                context_rows += len(context)
                for name in context_bounds:
                    if len(context):
                        lo, hi = context_bounds[name]
                        context_bounds[name] = [min(lo, context[name].min()) if lo is not None else context[name].min(),
                                                max(hi, context[name].max()) if hi is not None else context[name].max()]
            for key, rows in partitions.items():
                table = pa.Table.from_pandas(rows, preserve_index=False)
                if key not in writers:
                    schemas[key] = table.schema
                    writers[key] = pq.ParquetWriter(partials[key], table.schema,
                                                    compression="zstd", compression_level=6)
                writers[key].write_table(table.cast(schemas[key], safe=True))
            del table, cleaned, partitions
            report[prefix.rstrip("-")] = counts
            print(json.dumps({prefix.rstrip("-"): counts}), flush=True)

        for writer in writers.values():
            writer.close()
        writers.clear()
        for key, path in targets.items():
            os.replace(partials[key], path)
        report_name = "holdout_cleaning_counts.json" if holdout else "cleaning_counts.json"
        (output / report_name).write_text(json.dumps(report, indent=2) + "\n")
        if holdout:
            context_path = targets["context"]
            provenance = {
                "artifact_sha256": file_sha256(context_path), "rows": context_rows,
                "scheduled_start_inclusive": str(DEVELOPMENT_END),
                "scheduled_end_exclusive": str(TEST_START),
                "observed_bounds": {name: [str(v) if v is not None else None for v in bounds]
                                    for name, bounds in context_bounds.items()},
                "cleaning_policy": HISTORY_POLICY, "cleaning_counts": report,
                "flight_id_policy": "2025-MM-<zero-based original CSV row>; bound to archive SHA-256",
                "source_sha256": sources, "builder": builder_identity(),
                "dependencies": {name: version(name) for name in ("tzdata", "timezonefinder", "pandas")},
            }
            context_path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    finally:
        for writer in writers.values():
            writer.close()
        for partial in partials.values():
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--holdout", action="store_true",
                        help="Frozen final preparation only: reserved targets plus gap history context")
    options = parser.parse_args()
    prepare(options.raw, options.output, holdout=options.holdout)
