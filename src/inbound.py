"""Exploratory G3 chain-v2, following reports/g3_chain_v2/contract.md."""
import numpy as np
import pandas as pd
from src.history import combine_history, flight_ids
from src.splits import TIME, OBSERVED

REVISION = 'g3-chain-v2'
STATES = ('missing_no_tail', 'no_prior_record', 'ambiguous_order', 'broken_continuity',
          'invalid_schedule', 'arrival_unobserved', 'invalid_observed_event', 'arrival_known')
PREDICTORS = ([{'name': 'inbound_' + s, 'role': 'indicator'} for s in STATES] +
              [{'name': n, 'role': 'numeric'} for n in
               ('inbound_arrival_delay_min', 'turnaround_buffer_min', 'inbound_prior_late')])


def project(frame):
    ids = flight_ids(frame, unique=False)
    if pd.api.types.infer_dtype(ids) == 'integer':
        ids = pd.Index(['__legacy_int_' + str(v) for v in ids])
    out = pd.DataFrame(index=ids.rename('flight_id'))
    for col in (TIME, OBSERVED, 'scheduled_arrival_utc', 'actual_arrival_utc'):
        out[col] = pd.to_datetime(frame[col].to_numpy(), utc=True) if col in frame else pd.NaT
    for col in ('Origin', 'Dest', 'Tail_Number'):
        out[col] = pd.array(frame[col].to_numpy(), dtype='string') if col in frame else pd.NA
        out[col] = out[col].astype('string').str.strip().replace('', pd.NA)
    missing = frame['tail_number_missing'].fillna(True).to_numpy() if 'tail_number_missing' in frame else np.zeros(len(frame), dtype=bool)
    out['Tail_Number'] = out.Tail_Number.mask(missing)
    out['LATE'] = pd.to_numeric(frame['LATE'], errors='coerce').to_numpy() if 'LATE' in frame else np.nan
    return out


def inbound_features(targets, cutoff, history=None):
    flight_ids(targets)
    target = project(targets)
    pool = target if history is None else combine_history(project(history), target, strict=False)
    if pool[TIME].isna().any():
        raise ValueError('Chain scheduled departures must be nonmissing UTC timestamps')
    valid = pool.loc[pool.Tail_Number.notna()].copy()
    valid['multiplicity'] = valid.groupby(['Tail_Number', TIME])[TIME].transform('size')
    # Collapse ties for lookup only; multiplicity makes any selected tie unavailable.
    right = valid.drop_duplicates(['Tail_Number', TIME]).reset_index().rename(
        columns={c: 'prev_' + c for c in valid.columns if c != 'Tail_Number'})
    right = right.rename(columns={'flight_id': 'prev_id'}).sort_values('prev_' + TIME)
    left = target.reset_index()[['flight_id', 'Tail_Number', TIME]]
    left['_pos'] = np.arange(len(left))
    left = left.loc[left.Tail_Number.notna()].sort_values(TIME)
    if len(left) and len(right):
        joined = pd.merge_asof(left, right, left_on=TIME, right_on='prev_' + TIME,
                               by='Tail_Number', direction='backward', allow_exact_matches=False)
        joined = joined.set_index('_pos').reindex(range(len(target)))
    else:
        joined = pd.DataFrame(index=range(len(target)), columns=right.columns)
    def prior(name):
        return joined['prev_' + name].reset_index(drop=True)
    t = target.reset_index(drop=True)
    when = pd.Series(cutoff.to_numpy(), index=t.index)
    previous_time = pd.to_datetime(prior(TIME), utc=True)
    sched_arr = pd.to_datetime(prior('scheduled_arrival_utc'), utc=True)
    arrival = pd.to_datetime(prior('actual_arrival_utc'), utc=True)
    dep = pd.to_datetime(prior(OBSERVED), utc=True)
    # Critically censor future events BEFORE any derived validity flag or value.
    arrival = arrival.where(arrival <= when)
    dep = dep.where(dep <= when)
    current_multi = target.index.map(valid.multiplicity).to_numpy()
    state = pd.Series('arrival_known', index=t.index)
    state.loc[arrival.isna()] = 'arrival_unobserved'
    state.loc[arrival.notna() & dep.notna() & (arrival < dep)] = 'invalid_observed_event'
    bad_schedule = sched_arr.isna() | (sched_arr <= previous_time) | (sched_arr > t[TIME])
    state.loc[bad_schedule] = 'invalid_schedule'
    connected = prior('Dest').eq(t.Origin).fillna(False) & t.Origin.notna()
    state.loc[~connected] = 'broken_continuity'
    state.loc[prior('multiplicity').gt(1).fillna(False) | (current_multi > 1)] = 'ambiguous_order'
    state.loc[previous_time.isna() & ~(current_multi > 1)] = 'no_prior_record'
    state.loc[t.Tail_Number.isna()] = 'missing_no_tail'
    known = state.eq('arrival_known')
    result = pd.DataFrame({'inbound_' + s: state.eq(s).astype('uint8') for s in STATES})
    result['inbound_arrival_delay_min'] = ((arrival - sched_arr).dt.total_seconds()/60).where(known).astype('float32')
    result['turnaround_buffer_min'] = ((t[TIME] - arrival).dt.total_seconds()/60).where(known).astype('float32')
    late = pd.to_numeric(prior('LATE'), errors='coerce')
    result['inbound_prior_late'] = late.where(known & dep.notna() & late.isin([0, 1])).astype('float32')
    result.index = targets.index
    return result
