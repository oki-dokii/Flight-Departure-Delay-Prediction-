"""Audit chain-v2 states on explicitly development-only input; no model fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from src.inbound import inbound_features, STATES, REVISION
from src.splits import TIME, OBSERVED, START, DEVELOPMENT_END


def run(source, output):
    if output.exists():
        raise FileExistsError(output)
    # Refuse reserved input paths before parsing records.
    if any(s in str(source).lower() for s in ('holdout', 'final_inputs', 'final_once')):
        raise ValueError('Development input only')
    columns=['flight_id',TIME,OBSERVED,'Origin','Dest','Tail_Number','tail_number_missing',
             'scheduled_arrival_utc','actual_arrival_utc','LATE']
    frame=pd.read_parquet(source,columns=columns).set_index('flight_id',verify_integrity=True)
    if not frame[TIME].between(START,DEVELOPMENT_END,inclusive='left').all():
        raise ValueError('Not the frozen development period')
    output.mkdir(parents=True)
    counts=[];detail=[]
    # Bound memory without breaking rotations: all records of a tail share a bucket.
    buckets = pd.util.hash_pandas_object(frame.Tail_Number.fillna('__missing__'), index=False) % 32
    for cp in (360,60):
        totals = {state: 0 for state in STATES}
        long_turns = missing_labels = 0
        for bucket in range(32):
            part = frame.loc[buckets.eq(bucket)]
            if part.empty:
                continue
            x = inbound_features(part, part[TIME]-pd.Timedelta(minutes=cp))
            assert x[['inbound_'+state for state in STATES]].sum(axis=1).eq(1).all()
            for state in STATES:
                totals[state] += int(x['inbound_'+state].sum())
            known = x.inbound_arrival_known.eq(1)
            long_turns += int((x.turnaround_buffer_min > 1440).sum())
            missing_labels += int(x.loc[known, 'inbound_prior_late'].isna().sum())
        for state, n in totals.items():
            counts.append(dict(checkpoint_minutes=cp, state=state, n=n, fraction=n/len(frame)))
        detail.append(dict(checkpoint_minutes=cp, rows=len(frame), known=totals['arrival_known'],
                           known_turnaround_over_24h=long_turns,
                           missing_prior_label_among_known=missing_labels))
        print(cp, totals, flush=True)
    pd.DataFrame(counts).to_csv(output/'state_support.csv',index=False)
    pd.DataFrame(detail).to_csv(output/'coverage.csv',index=False)
    receipt=dict(revision=REVISION,rows=len(frame),source=str(source),
                 source_sha256=hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),
                 source_code_sha256={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
                                     for p in [Path('src/inbound.py'),Path('src/audit_inbound.py')]},
                 holdout_accessed=False,ablation_rerun=False)
    (output/'audit.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development',type=Path,default=Path('data/processed/flights_development_phase_b.parquet'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.development,a.output)
