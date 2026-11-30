"""Static mapping/development-flight exposure audit; no weather payloads or fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.history import file_sha256
from src.evaluate import revision
from src.splits import START,DEVELOPMENT_END,TIME,OBSERVED,utc_column
from src.weather import DEV_PARQUET


def run(catalog_path,output):
    output.mkdir(parents=True,exist_ok=True)
    catalog=json.loads(catalog_path.read_text());by_id={f['id']:f for f in catalog['features']}
    mapping=pd.read_csv('data/weather/station_map.csv');rows=[]
    for row in mapping.itertuples():
        ident='NSTU' if row.origin_iata=='PPG' else row.station_id
        feature=by_id.get('DJT' if row.origin_iata=='PBI' else ident);reason='catalog_identity_unresolved';distance=None
        if feature:
            lon,lat=feature['geometry']['coordinates'][:2]
            a,b=np.radians([row.latitude_deg,lat]);dlon=np.radians(lon-row.longitude_deg)
            h=np.sin((b-a)/2)**2+np.cos(a)*np.cos(b)*np.sin(dlon/2)**2
            distance=float(2*6371*np.arcsin(np.sqrt(np.clip(h,0,1))))
            reason='current_catalog_location_candidate' if distance<=5 else 'location_requires_review'
        candidate=ident
        if row.origin_iata=='PBI':
            candidate='DJT';reason='historical_alias_effective_date_unverified'
        usable=reason=='current_catalog_location_candidate'
        rows.append(dict(origin_iata=row.origin_iata,station_id=ident if usable else '',mapped=usable,
            candidate_station_id=candidate,mapping_reason=reason,distance_km=distance,
            airport_latitude=row.latitude_deg,airport_longitude=row.longitude_deg,
            station_latitude=feature['geometry']['coordinates'][1] if feature else None,
            station_longitude=feature['geometry']['coordinates'][0] if feature else None,
            archive_begin=feature['properties'].get('archive_begin') if feature else None,
            archive_end=feature['properties'].get('archive_end') if feature else None,
            historical_operational_coverage='unmeasured',mapping_revision='weather-v2-map-2026-11-30'))
    corrected=pd.DataFrame(rows);corrected.to_csv(output/'station_map.csv',index=False)
    selected=[f for f in catalog['features'] if f['id'] in set(mapping.station_id)|{'NSTU','DJT'}]
    (output/'catalog_subset.json').write_text(json.dumps(dict(type='FeatureCollection',features=selected),indent=2)+'\n')
    source=Path(DEV_PARQUET)
    expected=json.loads(Path('data/backup_200k/sampling.json').read_text())['source_sha256'][source.name]
    if file_sha256(source)!=expected:raise ValueError('Unexpected development metadata release')
    flights=pd.read_parquet(source,columns=[TIME,OBSERVED,'Origin'])
    if not utc_column(flights,TIME).between(START,DEVELOPMENT_END,inclusive='left').all():raise ValueError('Development targets only')
    flights=flights.loc[flights[OBSERVED]>flights[TIME]-pd.Timedelta(hours=1)].copy()
    flights['month']=flights[TIME].dt.strftime('%Y-%m')
    flights['candidate_mapped']=flights.Origin.map(corrected.set_index('origin_iata').mapped).fillna(False)
    exposures=[]
    for group in ('month','Origin'):
        for key,part in flights.groupby(group):
            exposures.append(dict(group=group,key=key,eligible_development_flights=len(part),
                mapping_candidate_flights=int(part.candidate_mapped.sum()),
                mapping_candidate_fraction=float(part.candidate_mapped.mean()),
                observed_weather_coverage=None,observation_age=None))
    pd.DataFrame(exposures).to_csv(output/'development_mapping_exposure.csv',index=False)
    counts=flights.Origin.value_counts();corrected['development_flights']=corrected.origin_iata.map(counts).fillna(0).astype(int)
    corrected.to_csv(output/'station_map.csv',index=False)
    raw_path=Path('data/weather/weather-v2/raw_development.parquet')
    legacy_path=Path('data/processed/weather_asos_2025.parquet')
    record=dict(revision=revision(),development_bounds=[str(START),str(DEVELOPMENT_END)],
        development_sha256=expected,eligible_development_flights=len(flights),mapped_candidate_flights=int(flights.candidate_mapped.sum()),
        candidate_mapping_fraction=float(flights.candidate_mapped.mean()),
        mapping_status_counts=corrected.mapping_reason.value_counts().to_dict(),
        catalog_url='https://mesonet.agron.iastate.edu/geojson/network/AZOS.geojson',catalog_sha256=file_sha256(catalog_path),
        catalog_snapshot_date='2026-11-30',station_map_sha256=file_sha256(output/'station_map.csv'),
        observed_weather_coverage=None,per_variable_missingness=None,observation_age_distributions=None,
        corrected_normalization_changed_counts=None,predictive_ablation_executed=False,latency_sensitivity_executed=False,
        prespecified_latency_minutes=[0,15,30,60],raw_development_input_exists=raw_path.exists(),legacy_mixed_artifact_exists=legacy_path.exists(),
        blocker='No raw bounded development weather artifact is available. Legacy normalized zeros cannot recover unknown/trace states or revision history. No corrected feature coverage, normalization deltas, or predictive latency comparison is measured.',
        mapping_caveat='Current catalog and archive-span metadata are identity clues, not evidence of continuous 2025 sensors, report coverage or operator receipt times. No nearest-station substitutions.',
        weather_payloads_opened=False,holdout_data_used=False)
    (output/'development_audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog-path',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    run(**vars(p.parse_args()))
