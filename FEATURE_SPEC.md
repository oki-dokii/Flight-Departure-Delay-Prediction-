# Feature Specification (Phase B)

**Author:** Person 3 (Feature Engineering Lead)  
**Revision:** `phase-b-v1` | **Data Release:** `phase-b-data-v1` (`flights_development_phase_b.parquet`)  
**Audience:** P1 (Protocol & Final Run), P2 (Column Audit & Report), P4 (Classical Models), P5 (Boosting Models)

---

## 1. Checkpoint Design and Justification

Predictions are made at discrete time cutoffs ($T$) defined relative to each flight's scheduled gate departure time in UTC ($\text{CRSDepTime}_\text{UTC}$):

$$\text{Cutoff}_T = \text{scheduled\_departure\_utc} - \Delta T$$

- **Strategic Dispatch Horizon ($T = 360\text{ min}$ / $6\text{h}$):** Models dispatch planning, long-range rotation expectations, and early-day weather regimes.
- **Tactical Gate Horizon ($T = 60\text{ min}$ / $1\text{h}$):** Models gate operations, recent surface weather reports, 3-hour origin departure congestion, and inbound aircraft arrival status.

All full-scale feature Parquets contain **all 5,749,041 `flight_id`s** from `flights_development_phase_b.parquet` (required by `src/final_run.py`). `src/splits.py` and `src/final_run.py` filter the 1 early-departed flight (`observed <= scheduled - 1h`) at train/evaluation time while keeping its record in `history_df`.

---

## 2. Feature Groups (`G0`–`G3`)

Each feature group is exported as paired 360m and 60m Parquets with its own manifest (`data/manifests/manifest_{G0,G1,G2,G3}.json`) conforming to P4's `FeatureSchema` and `read_manifest()` contracts:

| Group | Included Features | Count | Audit & Protocol Status |
|---|---|---|---|
| **G0** | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month`, `crs_elapsed_min`, `distance`, `carrier`, `origin`, `dest` | 10 | Schedule baseline |
| **G1** | **G0** + `origin_departures_3h`, `origin_late_rate_3h` | 12 | Primary benchmark |
| **G2** | **G1** + `wx_temp_c`, `wx_wind_speed_kt`, `wx_wind_gust_kt`, `wx_visibility_mi`, `wx_precip_1h_mm`, `weather_missing` | 18 | Exploratory weather ablation |
| **G3 v2** | **G2** + eight explicit chain-state indicators and three nullable numeric features (see contract below) | 29 | Exploratory; `g3-chain-v2` |

---

The hour, day of week and month come from scheduled UTC departure. UTC supplies one clock for both checkpoint joins and fold boundaries. It can put similar local departures in different hour bins across time zones. The [month-removal pilot](reports/p5_boosting.md#month-ablation-and-calibration-handoff) tests sensitivity to month on the pilot cohort. It does not evaluate local-time encodings.

## 3. Core Anti-Leakage & Protocol Rules

1. **The Checkpoint Rule:** No event timestamped $> \text{Cutoff}_T(i)$ may enter feature computation for flight $i$.
2. **Target Self-Exclusion:** Origin airport congestion counts and delay rates over $[\text{Cutoff}_T - 3\text{h}, \text{Cutoff}_T]$ exclude the target flight itself when present in `history_df`, even if it departed unusually early.
3. **Cancellation Exclusion Rationale:** BTS On-Time records do not timestamp *when* a cancellation decision was announced. Aggregating cancellations by scheduled departure time would leak post-cutoff cancellations, so cancellation rates are excluded.
4. **Legacy phase-b-v1 Weather Backward `asof` Join (Decision D2; superseded for new G2 builds by weather-v2 below):**
   - **Source:** Iowa Environmental Mesonet (IEM) ASOS/METAR hourly archive (`https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py`), Public Domain / Open Data.
   - **Join Rule:** `pd.merge_asof(..., direction="backward", allow_exact_matches=True)` matching `obs_time_utc <= Cutoff_T` per mapped origin station (`data/weather/station_map.csv`).
   - **Staleness Policy:** Observations older than **6 hours** relative to `Cutoff_T`, or unmapped stations, set `weather_missing = 1` (`uint8`) and leave numeric weather values as `NaN` (imputed fold-locally by downstream pipelines).
5. **Decision D1 Resolution (Tail-Chain Features):** BTS provides retrospective final aircraft tail assignments rather than live dispatch feeds. Tail-derived inbound features are omitted from the primary set (**G1**) and isolated in **G3** as a clearly labelled ablation under the operational-feed assumption, computed on P1's arrival-audited `flights_development_phase_b.parquet`.
6. **Positional Index Invariance & `FeatureSchema` Compliance:** `X.index.equals(df.index)` is strictly enforced; `indicator` columns are strictly binary `{0, 1}` with zero `NaN`s; `flight_id` is stored as the first physical column.

---

## 4. Assumptions for Person 2 (Audit & Limitations Handoff)

### Legacy Weather Availability Assumptions (Decision D2, original artifacts only)
1. **Retrospective Archive vs. Live METAR Feed:** Surface observations come from the Iowa Environmental Mesonet (IEM) ASOS/METAR archive (routine hourly METAR + SPECI reports, Public Domain / Open Data). The join uses observation time. Operator receipt time and revision history are unavailable, so weather remains exploratory at both checkpoints.
2. **Station Mapping & Coverage:** Origin IATA codes are mapped deterministically to ASOS/ICAO stations via OurAirports (`data/weather/station_map.csv`), covering **347 / 349** origins (`99.4%`). Unmapped origins or reports older than **6 hours** (`Cutoff_T - obs_time_utc > 6h`) are explicitly flagged with `weather_missing = 1` and `NaN` numeric values (imputed fold-locally).
3. **Legacy zero filling (not justified for new builds):** When a station files a valid METAR report with wind speed present but no gust field, `wx_wind_gust_kt` is set to `0.0` (meaning no gust reported); similarly, missing `p01i` on a valid report is set to `0.0 mm`.

### Tail-Chain Analysis Assumptions (Decision D1 Ablation — G3)
1. **Operational-Feed Assumption:** BTS On-Time records contain the **retrospective final** `Tail_Number` operated for each flight, not a timestamped live dispatch assignment snapshot. **G3** explicitly assumes that the aircraft rotation linking the target flight to its preceding scheduled leg was already known in airline operations systems at checkpoint $T$ ($6\text{h}$ or $1\text{h}$ prior to departure).
2. **Last-Minute Tail Swaps:** If an airline swapped aircraft within 6h/1h of departure, BTS records only the final airframe. Because live swap timestamps are absent from BTS, G3 measures the incremental value of rotation information under that assignment assumption. G1 supplies the primary result.
3. **Legacy phase-b-v1 behavior (superseded, not chain-v2):** G3 is built exclusively on P1's arrival-audited `flights_development_phase_b.parquet` (where 232 mismatched destination-local arrival clocks are masked to `null`). Prior-leg `actual_arrival_utc` and `LATE` are exposed **only** when `actual_arrival_utc <= Cutoff_T`; airborne, diverted, or masked-clock inbound legs trigger `inbound_not_landed_by_T = 1` with zeroed delay and `NaN` turnaround buffer.

## G3 chain-v2 correction

The current G3 implementation follows [the chain contract](reports/g3_chain_v2/contract.md). Its eight mutually exclusive indicators are `inbound_missing_no_tail`, `inbound_no_prior_record`, `inbound_ambiguous_order`, `inbound_broken_continuity`, `inbound_invalid_schedule`, `inbound_arrival_unobserved`, `inbound_invalid_observed_event` and `inbound_arrival_known`. The three numerics are `inbound_arrival_delay_min`, `turnaround_buffer_min` and nullable numeric `inbound_prior_late`.

Missing and post-checkpoint arrivals both mean unobserved, never confirmed not landed. No prior record means no predecessor in supplied history, not first flight of the day. Airport continuity and unambiguous schedules are required; valid overnight links survive. Missing schedule timestamps suppress arrival-derived values. There is no maximum-age cutoff; old connected legs remain possible and long turnaround support is reported in the development audit.

G0-G2 retain phase-b-v1 definitions. Historical G3 manifests and hashes retain phase-b-v1 identity and must not be interpreted with the new schema. New G3 builds write matrices and their checksum list into `data/processed/phase_b/g3-chain-v2/`, and manifests under `data/manifests/g3-chain-v2/`. The supplied template describes the schema only, not an existing matrix. The old G3 scores (including one-hour AP 0.542) belong to revision c9f5560; no corrected G3 ablation has been run. D1 operational availability remains pending.


## Exploratory G2 weather-v2 correction (2026-11-30)

New G2 builds use `src/weather_v2.py` and `src/build_weather_v2.py`, with specification `weather-v2-assumed-{0,15,30,60}m` or separately evidenced actual-receipt mode. The twelve G1 columns are copied unchanged. Five weather numerics plus `weather_missing`, five `<numeric>_missing` flags, `wx_precip_trace` and `wx_gust_not_reported` add thirteen predictors (25 total). Whole-report availability is distinct from per-variable completeness. G3 remains at its existing revision; no corrected G3 schema is introduced.

Explicit numeric zeros remain zeros; unknown precipitation/gust remain null. Trace has null numeric amount and an explicit indicator; no-gust raw wind groups indicate only nonreporting, never measured zero. The compatibility precipitation name denotes since-hourly-reset accumulation, not necessarily rolling one hour. Units, raw report state conventions and source URLs are detailed in [the versioned contract](reports/weather_v2/README.md).

Join only report versions with declared availability <= checkpoint, including equality. Actual mode requires documented receipt evidence. Otherwise availability is explicitly assumed observation time plus latency, postponed by vetted later issue/revision timestamps. These are not measured receipt times. Observation age <= six hours is independently inclusive. Identical duplicates coalesce; conflicting untimed versions and unknown-timing corrections are unavailable. Timed future revisions cannot affect earlier checkpoints.

The bounded raw loader refuses mixed/reserved-period inputs before normalization. Permitted context starts 2024-12-31 12:00 UTC; observations and targets stop before 2025-10-31 UTC. Context is history only. Null imputation remains downstream and training-fold-local. Outputs go to a new weather-v2 directory and never replace G2/G3 legacy artifacts. Current station identity candidates are not measured weather coverage or operational approval; PBI remains unavailable pending historical alias evidence. No corrected weather observations or predictive results exist locally yet. See `reports/weather_v2/development_audit.json` for measured mapping exposure and explicit nulls for unmeasured quantities.
