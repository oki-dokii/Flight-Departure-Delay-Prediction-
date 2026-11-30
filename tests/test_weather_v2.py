"""Hand-calculated development-only weather-v2 contracts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.features import build_features
from src.splits import TIME,OBSERVED
from src.weather_v2 import normalize,features,load_development_raw,VALUES


def raw(times=('2025-07-01 12:00',),**columns):
    n=len(times)
    x=pd.DataFrame(dict(station=['A']*n,obs_time_utc=pd.to_datetime(times,utc=True),
                        tmpf=['68']*n,sknt=['10']*n,gust=['M']*n,vsby=['10']*n,p01i=['M']*n))
    for c,v in columns.items():x[c]=v
    return x


def target(times=('2025-07-01 19:00',),origins=None):
    t=pd.to_datetime(times,utc=True)
    return pd.DataFrame({TIME:t,OBSERVED:t+pd.Timedelta(minutes=20),'LATE':1,'Origin':origins or ['X']*len(t)},
                        index=pd.Index(['z','a'][:len(t)],name='flight_id'))


MAP=pd.DataFrame(dict(origin_iata=['X'],station_id=['A'],mapped=[True]))


class WeatherV2Tests(unittest.TestCase):
    def test_assumed_latency_with_timed_correction_and_invalid_actual_receipt(self):
        r=raw(['2025-07-01 12:00']*2,tmpf=['68','86'],metar=['METAR KAAA 011200Z 18010KT','METAR COR KAAA 011200Z 18010KT'])
        r['revision_time_utc']=pd.to_datetime([None,'2025-07-01 13:01'],utc=True)
        t=target();T=t[TIME]-pd.Timedelta(hours=6)
        w=normalize(r,mode='assumed',lag_minutes=0,evidence='synthetic publication log')
        x,_=features(t,T,w,MAP);self.assertEqual(x.wx_temp_c.iloc[0],20)
        r['available_at_utc']=pd.to_datetime(['2025-07-01 12:10','2025-07-01 12:59'],utc=True)
        w=normalize(r,mode='actual',evidence='synthetic')
        self.assertEqual(w.available_at_utc.isna().sum(),1) # receipt before revision is contradictory.

    def test_zero_unknown_and_trace_precipitation(self):
        w=normalize(raw(['2025-07-01 12:00','2025-07-01 13:00','2025-07-01 14:00'],p01i=['0','M','T']),mode='assumed',lag_minutes=0)
        self.assertEqual(w.precip_state.tolist(),['observed_zero','unknown','trace'])
        self.assertEqual(w.wx_precip_1h_mm.iloc[0],0)
        self.assertTrue(w.wx_precip_1h_mm.iloc[1:].isna().all())
        self.assertEqual(w.wx_precip_trace.tolist(),[0,0,1])
        numeric=normalize(raw(p01i=['0.1']),mode='assumed',lag_minutes=0)
        self.assertAlmostEqual(numeric.wx_precip_1h_mm.iloc[0],2.54,places=6)

    def test_numeric_trace_requires_declared_export_convention(self):
        x=raw(p01i=['0.0001'])
        self.assertEqual(normalize(x,mode='assumed',lag_minutes=0).wx_precip_trace.iloc[0],0)
        self.assertEqual(normalize(x,mode='assumed',lag_minutes=0,trace_token='0.0001').wx_precip_trace.iloc[0],1)
        unusable=normalize(raw(p01i=['0'],metar=['METAR KAAA 011200Z RMK PNO']),mode='assumed',lag_minutes=0)
        self.assertTrue(pd.isna(unusable.wx_precip_1h_mm.iloc[0]))

    def test_gust_unknown_with_or_without_wind_and_raw_absent_group(self):
        for speed in ('M','10'):
            w=normalize(raw(sknt=[speed]),mode='assumed',lag_minutes=0)
            self.assertTrue(pd.isna(w.wx_wind_gust_kt.iloc[0]));self.assertEqual(w.gust_state.iloc[0],'unknown')
        w=normalize(raw(metar=['METAR KAAA 011200Z 18010KT 10SM CLR 20/10 A3000']),mode='assumed',lag_minutes=0)
        self.assertEqual(w.gust_state.iloc[0],'not_reported');self.assertTrue(pd.isna(w.wx_wind_gust_kt.iloc[0]))

    def test_partial_report_remains_available_and_exposes_nulls(self):
        t=target();w=normalize(raw(),mode='assumed',lag_minutes=0)
        x,d=features(t,t[TIME]-pd.Timedelta(hours=6),w,MAP) # T=13:00, obs12:00.
        self.assertEqual(x.weather_missing.iloc[0],0)
        self.assertEqual(x.wx_temp_c.iloc[0],20)
        self.assertEqual(x.wx_wind_gust_kt_missing.iloc[0],1)
        self.assertEqual(x.wx_precip_1h_mm_missing.iloc[0],1)
        self.assertEqual(d.observation_age_minutes.iloc[0],60)

    def test_availability_after_checkpoint_and_exact_checkpoint(self):
        t=target();T=t[TIME]-pd.Timedelta(hours=6)
        for minutes,missing in ((60,0),(61,1)):
            w=normalize(raw(),mode='assumed',lag_minutes=minutes)
            x,d=features(t,T,w,MAP);self.assertEqual(x.weather_missing.iloc[0],missing)
        with self.assertRaisesRegex(ValueError,'evidence'):
            normalize(raw(),mode='actual')

    def test_staleness_uses_observation_age_not_receipt_age(self):
        t=target();T=t[TIME]-pd.Timedelta(hours=6)
        for time,missing in [('2025-07-01 07:00',0),('2025-07-01 06:59:59',1)]:
            w=normalize(raw([time]),mode='assumed',lag_minutes=60)
            x,d=features(t,T,w,MAP);self.assertEqual(x.weather_missing.iloc[0],missing)
            if missing:self.assertEqual(d.weather_reason.iloc[0],'stale')
        x,d=features(target(origins=['UNKNOWN']),T,w,MAP)
        self.assertEqual(d.weather_reason.iloc[0],'unmapped');self.assertTrue(x[VALUES].isna().all().all())

    def test_conflicting_unknown_revisions_and_identical_duplicates(self):
        a=raw();twice=pd.concat([a,a],ignore_index=True)
        self.assertEqual(len(normalize(twice,mode='assumed',lag_minutes=0)),1)
        twice.loc[1,'tmpf']='86'
        w=normalize(twice,mode='assumed',lag_minutes=0)
        x,d=features(target(),target()[TIME]-pd.Timedelta(hours=6),w,MAP)
        self.assertEqual(x.weather_missing.iloc[0],1)
        self.assertIn('conflicting',d.weather_reason.iloc[0])
        w=normalize(raw(metar=['METAR COR KAAA 011200Z 18010KT']),mode='assumed',lag_minutes=0)
        self.assertEqual(w.report_reason.iloc[0],'correction_timing_unknown')

    def test_actual_revisions_are_not_known_early_and_future_mutations_do_not_leak(self):
        r=raw(['2025-07-01 12:00']*2,tmpf=['68','86'])
        r['available_at_utc']=pd.to_datetime(['2025-07-01 12:10','2025-07-01 13:01'],utc=True)
        t=target();T=t[TIME]-pd.Timedelta(hours=6)
        w=normalize(r,mode='actual',evidence='synthetic verified receipt log')
        x,_=features(t,T,w,MAP);self.assertEqual(x.wx_temp_c.iloc[0],20)
        r.loc[1,'tmpf']='104';mut=normalize(r,mode='actual',evidence='synthetic verified receipt log')
        y,_=features(t,T,mut,MAP);pd.testing.assert_frame_equal(x,y)
        r.loc[1,'available_at_utc']=T.iloc[0]
        z,_=features(t,T,normalize(r,mode='actual',evidence='synthetic'),MAP)
        self.assertEqual(z.wx_temp_c.iloc[0],40)

    def test_old_revision_does_not_displace_a_newer_observation(self):
        r=raw(['2025-07-01 11:00','2025-07-01 12:00'],tmpf=['86','68'])
        r['available_at_utc']=pd.to_datetime(['2025-07-01 12:59','2025-07-01 12:01'],utc=True)
        x,_=features(target(),target()[TIME]-pd.Timedelta(hours=6),normalize(r,mode='actual',evidence='synthetic'),MAP)
        self.assertEqual(x.wx_temp_c.iloc[0],20)

    def test_order_pairing_and_g0_g1_unchanged(self):
        t=target(['2025-07-01 19:00','2025-07-01 18:30']);w=normalize(raw(),mode='assumed',lag_minutes=0)
        for delta in (pd.Timedelta(hours=6),pd.Timedelta(hours=1)):
            x,_=features(t,t[TIME]-delta,w,MAP);self.assertTrue(x.index.equals(t.index))
            for group in ('G0','G1'):
                baseline=build_features(t,delta,feature_group=group)
                corrected=build_features(t,delta,feature_group=group,weather_obs=w,station_map=MAP,weather_revision='weather-v2')
                pd.testing.assert_frame_equal(baseline,corrected)
            with self.assertRaisesRegex(ValueError,'pairing'):
                features(t,(t[TIME]-delta).iloc[::-1],w,MAP)

    def test_versioned_builder_grid_round_trip_and_input_preservation(self):
        from src.build_weather_v2 import run
        from src.features import AUDITED_PREDICTORS
        from src.history import file_sha256
        from src.run_classical import read_manifest,paired_metadata,checkpoint_features
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);t=target().assign(CRSElapsedTime=90,Distance=500,Reporting_Airline='AA',Dest='Y')
            t.to_parquet(d/'development.parquet')
            checkpoints=[];original={}
            for cp in (360,60):
                g1=build_features(t,pd.Timedelta(minutes=cp),feature_group='G1')
                path=d/f'g1_{cp}.parquet';g1.to_parquet(path)
                original[cp]=g1
                checkpoints.append(dict(offset_minutes=cp,path=str(path),source_release='synthetic'))
            manifest=d/'g1.json'
            manifest.write_text(json.dumps(dict(development=dict(path=str(d/'development.parquet'),release='synthetic'),
                feature_spec_revision='phase-b-v1',predictors=AUDITED_PREDICTORS,checkpoints=checkpoints)))
            r=raw();r.to_parquet(d/'raw.parquet',index=False)
            (d/'raw.json').write_text(json.dumps(dict(scope='raw_development_only',start_utc='2025-07-01T00:00:00Z',
                end_exclusive_utc='2025-07-02T00:00:00Z',sha256=file_sha256(d/'raw.parquet'))))
            MAP.to_csv(d/'mapping.csv',index=False)
            before={p.name:file_sha256(p) for p in d.iterdir()}
            run(d/'raw.parquet',d/'mapping.csv',manifest,d/'output')
            self.assertEqual(before,{name:file_sha256(d/name) for name in before})
            for lag in (0,15,30,60):
                entry=read_manifest(d/'output'/f'assumed-{lag}m'/'manifest_G2.json')
                meta=paired_metadata(entry)
                self.assertEqual(list(meta.index),['z'])
                for cp in entry.checkpoints:
                    x=checkpoint_features(cp,entry.schema,meta.index)
                    pd.testing.assert_frame_equal(x[original[cp.minutes].columns],original[cp.minutes],check_dtype=False)
                    self.assertEqual(len(x.columns),25)
                    # One report at 12:00; T=13:00 or18:00. Even lag60 is available,
                    # and the latter observation age is exactly six hours.
                    self.assertEqual(x.weather_missing.iloc[0],0)
                    self.assertEqual(x.wx_temp_c.iloc[0],20)
                    self.assertEqual(x.wx_precip_1h_mm_missing.iloc[0],1)
            with self.assertRaises(FileExistsError):
                run(d/'raw.parquet',d/'mapping.csv',manifest,d/'output')

    def test_empty_and_unsupported_reports(self):
        t=target();T=t[TIME]-pd.Timedelta(hours=6)
        for r in (raw().iloc[:0],raw(metar=['METAR KAAA NIL'])):
            w=normalize(r,mode='assumed',lag_minutes=0)
            x,_=features(t,T,w,MAP)
            self.assertEqual(x.weather_missing.iloc[0],1)
            self.assertTrue(x[VALUES].isna().all().all())

    def test_trace_only_report_audit_and_timezone_evidence(self):
        from src.weather_audit import weather_missingness
        r=raw(tmpf=['M'],sknt=['M'],vsby=['M'],p01i=['T'])
        t=target();T=t[TIME]-pd.Timedelta(hours=6)
        x,_=features(t,T,normalize(r,mode='assumed',lag_minutes=0),MAP)
        self.assertEqual(x.weather_missing.iloc[0],0)
        weather_missingness(x)  # Known trace is a valid report state, not a measured amount.
        r['available_at_utc']=['2025-07-01 12:10']
        with self.assertRaisesRegex(ValueError,'timezone-aware'):
            normalize(r,mode='actual',evidence='synthetic')

    def test_reserved_inputs_rejected_before_normalization_or_read(self):
        with self.assertRaisesRegex(ValueError,'reserved'):
            normalize(raw(['2025-11-01 12:00']),mode='assumed',lag_minutes=0)
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'mixed.parquet';p.with_suffix('.json').write_text(json.dumps(dict(scope='mixed_year',start_utc='2025-01-01Z',end_exclusive_utc='2026-01-03Z')))
            with patch('pandas.read_parquet',side_effect=AssertionError('opened payload')):
                with self.assertRaisesRegex(ValueError,'before reading'):
                    load_development_raw(p)


if __name__=='__main__':unittest.main()
