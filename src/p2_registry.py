"""Generate the reviewed derived registry without altering source audit coverage."""
import json
from pathlib import Path
import pandas as pd
from src.features import EXPERIMENTAL_TAIL_PREDICTORS
from src.splits import TIME, OBSERVED

WEATHER_MISSING = 'weather_missing'
WEATHER_REVIEW = 'reports/audits/p3_065c2a1'
WEATHER_FIELDS = (
    ('wx_temp_c', 'tmpf', 'degC', '(tmpf - 32) * 5/9'),
    ('wx_wind_speed_kt', 'sknt', 'knots', 'identity'),
    ('wx_wind_gust_kt', 'gust', 'knots', 'weather-v2: unknown gust stays null; raw no-gust-group is distinct, not measured zero'),
    ('wx_visibility_mi', 'vsby', 'statute miles', 'identity'),
    ('wx_precip_1h_mm', 'p01i', 'mm', 'weather-v2: observed inches *25.4; unknown and unquantified trace null; explicit trace indicator'),
)


def weather_registry():
    """Reviewed candidates, not availability approval or a source schema extension."""
    common = [TIME, 'Origin', 'station_map:origin_iata', 'station_map:station_id',
              'weather:station', 'weather:obs_time_utc', 'weather:available_at_utc',
              'weather:tmpf', 'weather:sknt', 'weather:vsby']
    rows = []
    for name, source, units, transformation in WEATHER_FIELDS + (
            (WEATHER_MISSING, '', 'binary 0/1',
             'unmapped, absent or observation age >6h; does not flag partial measurement nulls'),):
        sources = list(dict.fromkeys(common + ([f'weather:{source}'] if source else
                            [f'weather:{x[1]}' for x in WEATHER_FIELDS])))
        rows.append(dict(name=name, group='G2', source_columns=';'.join(sources),
            transformation=transformation, allowed_6h='conditional', allowed_1h='conditional',
            available_at='weather-v2: actual receipt evidence or explicitly assumed obs+lag <=T; observation age <=6h',
            assumption_id='A-SCHED;A-WEATHER', approval_status='pending',
            leak_risk='report receipt/revisions unknown; missingness and station identity require review',
            observation_time='IEM valid -> UTC obs_time_utc; not a receipt timestamp',
            station_mapping='weather-v2: reports/weather_v2/station_map.csv; current identity candidates, historical coverage unmeasured',
            lag='assumed 0/15/30/60 minutes unless documented receipt evidence; never infer receipt from observation time', units=units,
            licence='IEM public-domain terms verified 2026-11-25; https://mesonet.agron.iastate.edu/disclaimer.php',
            download_date='P3 receipt 2026-11-24T18:31:33.259597+00:00; underlying artifact not verified'))
    # Inventory the delivered name but never silently authorize both aliases.
    alias = dict(rows[-1], name='wx_weather_missing', approval_status='blocked_rename',
                 transformation='P3 delivered alias; rename to weather_missing and regenerate manifests/hashes',
                 allowed_6h='no', allowed_1h='no')
    from src.weather_v2 import FLAGS
    indicators=[dict(rows[-1],name=name,units='binary 0/1',
                     transformation='weather-v2: explicit per-variable null, trace, or raw no-gust-group state; see versioned contract') for name in FLAGS]
    return pd.DataFrame(rows + [alias] + indicators)


def weather_source_audit():
    names = ['weather:station', 'weather:obs_time_utc', 'weather:available_at_utc',
             'weather:issue_time_utc', 'weather:revision_time_utc', 'weather:metar',
             'station_map:origin_iata', 'station_map:station_id']
    names += [f'weather:{source}' for _, source, _, _ in WEATHER_FIELDS]
    return pd.DataFrame([dict(column=name, type='observed-by-T', allowed='conditional',
        allowed_6h='conditional', allowed_1h='conditional',
        justification='weather-v2 exploratory; actual receipt requires evidence; otherwise explicitly assumed obs+lag; issue/revision is not receipt; nullable/trace states; see reports/weather_v2/README.md')
        for name in names])


def build_registry():
    rows = []
    def add(name, group, sources, transform, assumption='', status='approved'):
        rows.append(dict(name=name, group=group, source_columns=';'.join(sources),
                         transformation=transform, allowed_6h='yes', allowed_1h='yes',
                         available_at='at or before scheduled departure minus checkpoint',
                         assumption_id=assumption, approval_status=status,
                         leak_risk='retrospective feed; enforce as-of and exclude target' if group != 'G0'
                         else 'schedule reconstruction requires A-SCHED',
                         observation_time='not applicable', station_mapping='not applicable',
                         lag='operational-feed assumption; not measured', units='see transformation',
                         licence='BTS source; see DATA_SOURCES.md', download_date='see data/download_manifest.json'))
    for name in ('hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month'):
        add(name, 'G0', [TIME], 'UTC calendar cyclic encoding; month integer', 'A-SCHED')
    for name, source, transform in (
            ('crs_elapsed_min', 'CRSElapsedTime', 'minutes; numeric coercion then fillna(0)'),
            ('distance', 'Distance', 'miles; numeric coercion then fillna(0)'),
            ('carrier', 'Reporting_Airline', 'category'), ('origin', 'Origin', 'category'),
            ('dest', 'Dest', 'category')):
        add(name, 'G0', [source], transform, 'A-SCHED')
    for name in ('origin_departures_3h', 'origin_late_rate_3h'):
        add(name, 'G1', [TIME, 'Origin', OBSERVED] + (['LATE'] if 'rate' in name else []),
            'other retained flights departed in inclusive [T-3h,T]; count or mean LATE',
            'A-SCHED;A-HISTORY')
    for feature in EXPERIMENTAL_TAIL_PREDICTORS:
        add(feature['name'], 'G3', [TIME, 'Tail_Number', 'tail_number_missing',
            'Origin', 'Dest', OBSERVED, 'scheduled_arrival_utc', 'actual_arrival_utc', 'LATE'],
            'g3-chain-v2: immediate unambiguous preceding schedule; airport continuity; censored arrivals <=T; explicit states; nullable numerics',
            'A-SCHED;D1', 'pending')
    return pd.concat([pd.DataFrame(rows), weather_registry()], ignore_index=True)


if __name__ == '__main__':
    build_registry().to_csv('FEATURE_REGISTRY.csv', index=False)
    weather_source_audit().to_csv('WEATHER_SOURCE_AUDIT.csv', index=False)
