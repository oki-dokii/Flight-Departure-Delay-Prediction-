"""Legacy weather metadata helpers (Phase B, Decision D2).

The mixed-period downloader/loader is retired. New development weather uses
weather_v2 and build_weather_v2, with nullable states and explicit availability.
Replay old artifacts only under their recorded original revision.

Data Source & Licence:
- Source: Iowa Environmental Mesonet (IEM) ASOS/METAR Archive
- URL: https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py
- Licence: Public Domain / Open Data (Iowa State University Mesonet)
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
AIRPORTS_CSV = ROOT / "data/raw/airports.csv"
DEV_PARQUET = ROOT / "data/processed/flights_development_phase_b.parquet"
STATION_MAP_PATH = ROOT / "data/weather/station_map.csv"
WEATHER_PARQUET = ROOT / "data/processed/weather_asos_2025.parquet"
WEATHER_MANIFEST_PATH = ROOT / "data/weather/weather_manifest.json"

IEM_BASE_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_LICENCE = "Public Domain / Open Data (Iowa Environmental Mesonet, Iowa State University)"


def _iem_candidate_station(ident: str, iata: str) -> str:
    """Convert OurAirports ident/IATA into IEM ASOS station identifier.

    CONUS stations in IEM use 3-letter FAA/IATA IDs (e.g. 'JFK' instead of 'KJFK'),
    whereas non-CONUS stations (Alaska, Hawaii, territories) use 4-letter ICAO IDs
    such as 'PANC', 'PHNL', 'TJSJ'.
    """
    ident = str(ident).strip().upper()
    iata = str(iata).strip().upper()
    if len(ident) == 4 and ident.startswith("K"):
        return ident[1:]
    if len(ident) == 4 and ident[0] in {"P", "T"}:
        return ident
    return iata or ident


def build_station_map(
    origins: Iterable[str],
    airports_csv: Path = AIRPORTS_CSV,
    out_path: Path = STATION_MAP_PATH,
) -> pd.DataFrame:
    """Map BTS Origin IATA codes to IEM ASOS station IDs using airports.csv."""
    if not airports_csv.exists():
        raise FileNotFoundError(f"Missing airports metadata at {airports_csv}")

    airports = pd.read_csv(
        airports_csv,
        usecols=["ident", "iata_code", "name", "iso_country", "latitude_deg", "longitude_deg", "type"],
    )
    airports = airports[airports["iata_code"].notna()].copy()
    # Prefer large/medium airports if duplicate IATA codes exist
    type_rank = {"large_airport": 0, "medium_airport": 1, "small_airport": 2}
    airports["rank"] = airports["type"].map(type_rank).fillna(9)
    airports = airports.sort_values(["iata_code", "rank"]).drop_duplicates(subset=["iata_code"], keep="first")
    lookup = airports.set_index("iata_code")

    rows = []
    for origin in sorted(set(origins)):
        if origin in lookup.index:
            rec = lookup.loc[origin]
            station = _iem_candidate_station(rec["ident"], origin)
            rows.append({
                "origin_iata": origin,
                "station_id": station,
                "icao_ident": rec["ident"],
                "station_name": rec["name"],
                "latitude_deg": float(rec["latitude_deg"]),
                "longitude_deg": float(rec["longitude_deg"]),
                "mapped": True,
            })
        else:
            rows.append({
                "origin_iata": origin,
                "station_id": "",
                "icao_ident": "",
                "station_name": "",
                "latitude_deg": np.nan,
                "longitude_deg": np.nan,
                "mapped": False,
            })

    df_map = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_map.to_csv(out_path, index=False)
    return df_map


def _fetch_iem_batch(
    stations: List[str],
    year1: int = 2025,
    month1: int = 1,
    day1: int = 1,
    year2: int = 2025,
    month2: int = 10,
    day2: int = 31,
    retries: int = 3,
) -> pd.DataFrame:
    """Fetch ASOS observations for a batch of station IDs from IEM."""
    if pd.Timestamp(year=year2, month=month2, day=day2, tz="UTC") > pd.Timestamp("2025-10-31", tz="UTC"):
        raise ValueError("Reserved-period weather requests are forbidden in development")
    if pd.Timestamp(year=year1, month=month1, day=day1, tz="UTC") < pd.Timestamp("2024-12-31", tz="UTC"):
        raise ValueError("Unbounded weather context is forbidden")
    station_params = "&".join(f"station={s}" for s in stations)
    data_params = "&".join(f"data={d}" for d in ("tmpf", "sknt", "gust", "vsby", "p01i", "metar"))
    url = (
        f"{IEM_BASE_URL}?{station_params}&{data_params}"
        f"&year1={year1}&month1={month1}&day1={day1}"
        f"&year2={year2}&month2={month2}&day2={day2}"
        "&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no"
        "&missing=null&trace=T&direct=no&report_type=3&report_type=4"
    )

    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=90) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip() or "station,valid" not in raw:
                return pd.DataFrame()
            return pd.read_csv(
                io.StringIO(raw),
                keep_default_na=False,
                low_memory=False,
            )
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch IEM batch after {retries} attempts: {last_err}")


def download_asos_weather(
    station_map: pd.DataFrame,
    out_parquet: Path = WEATHER_PARQUET,
    manifest_path: Path = WEATHER_MANIFEST_PATH,
    batch_size: int = 25,
) -> pd.DataFrame:
    """Legacy writer retired: it cannot recover null/trace or receipt semantics."""
    raise RuntimeError("Legacy mixed-period weather download/normalization is retired. "
                       "Use src.weather_v2 with a separately bounded raw development artifact; "
                       "historical matrices remain reproducible at their original Git revisions.")


def load_weather_context(
    weather_parquet: Path = WEATHER_PARQUET,
    station_map_path: Path = STATION_MAP_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Refuse the legacy mixed-period payload before reading any observations."""
    raise RuntimeError("Mixed-period legacy weather loading is disabled. "
                       "Use weather_v2.load_development_raw and an explicit availability contract.")


def main():
    raise SystemExit("Use python -m src.build_weather_v2 --help for the versioned development-only path. "
                     "Legacy G2/G3 artifacts are preserved; no mixed-period observations were opened.")


if __name__ == "__main__":
    main()
