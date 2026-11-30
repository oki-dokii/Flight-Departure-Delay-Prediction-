import unittest
import numpy as np
import pandas as pd
from src.inbound import inbound_features, STATES
from src.features import build_features
from src.splits import TIME, OBSERVED


def flights():
    f = pd.DataFrame({TIME: pd.to_datetime(['2025-07-01 22:00Z','2025-07-02 02:00Z']),
        OBSERVED: pd.to_datetime(['2025-07-01 22:15Z','2025-07-02 02:15Z']),
        'scheduled_arrival_utc': pd.to_datetime(['2025-07-01 23:30Z','2025-07-02 04:00Z']),
        'actual_arrival_utc': pd.to_datetime(['2025-07-02 00:00Z','2025-07-02 04:15Z']),
        'Origin':['BOS','JFK'],'Dest':['JFK','ORD'],'Tail_Number':['N1','N1'],
        'tail_number_missing':[False,False],'LATE':[1,1]}, index=pd.Index(['prior','target'],name='flight_id'))
    return f


class InboundTests(unittest.TestCase):
    def get(self, f=None, history=None):
        f = flights() if f is None else f
        target = f.loc[['target']]
        return inbound_features(target, target[TIME]-pd.Timedelta(hours=1), f if history is None else history).iloc[0]

    def test_overnight_and_separate_target_and_column_ids(self):
        f=flights();x=self.get(f, f.loc[['prior']])
        self.assertEqual(x.inbound_arrival_known,1)
        self.assertEqual(x.inbound_arrival_delay_min,30)
        self.assertEqual(x.turnaround_buffer_min,120)
        self.assertEqual(x.inbound_prior_late,1)
        t=f.loc[['target']].reset_index();h=f.loc[['prior']].reset_index()
        pd.testing.assert_series_equal(self.get(),inbound_features(t,t[TIME]-pd.Timedelta(hours=1),h).iloc[0],check_names=False)

    def test_same_day_exact_cutoff_and_after_cutoff(self):
        f=flights();f.loc['prior','actual_arrival_utc']=pd.Timestamp('2025-07-02 01:00Z')
        self.assertEqual(self.get(f).inbound_arrival_known,1)
        f.loc['prior','actual_arrival_utc']+=pd.Timedelta(seconds=1)
        a=self.get(f);self.assertEqual(a.inbound_arrival_unobserved,1)
        f.loc['prior','actual_arrival_utc']=pd.Timestamp('2025-07-03',tz='UTC')
        pd.testing.assert_series_equal(a,self.get(f))
        f.loc['prior','actual_arrival_utc']=pd.NaT
        pd.testing.assert_series_equal(a,self.get(f))
        f[TIME]-=pd.Timedelta(hours=4);f['scheduled_arrival_utc']-=pd.Timedelta(hours=4);f['actual_arrival_utc']-=pd.Timedelta(hours=4);f[OBSERVED]-=pd.Timedelta(hours=4)
        f.loc['prior','actual_arrival_utc']=pd.Timestamp('2025-07-01 20:00Z')
        self.assertEqual(self.get(f).inbound_arrival_known,1)

    def test_disconnected_intervening_leg_is_not_skipped(self):
        f=flights();f.loc['prior','Dest']='LAX'
        old=f.loc[['prior']].copy();old.index=['older'];old[TIME]-=pd.Timedelta(days=1);old['Dest']='JFK'
        self.assertEqual(self.get(f,pd.concat([old,f])).inbound_broken_continuity,1)
        self.assertTrue(np.isnan(self.get(f).inbound_arrival_delay_min))

    def test_missing_states_and_invalid_clocks(self):
        f=flights();self.assertEqual(self.get(f,f.iloc[:0]).inbound_no_prior_record,1)
        f.loc['target','Tail_Number']=pd.NA;self.assertEqual(self.get(f).inbound_missing_no_tail,1)
        for col in ['scheduled_arrival_utc','actual_arrival_utc']:
            f=flights();f.loc['prior',col]=pd.NaT;x=self.get(f)
            self.assertEqual(x['inbound_invalid_schedule' if col.startswith('scheduled') else 'inbound_arrival_unobserved'],1)
            self.assertTrue(np.isnan(x.inbound_arrival_delay_min))
        f=flights();f.loc['prior','scheduled_arrival_utc']=f.loc['target',TIME]+pd.Timedelta(hours=1)
        self.assertEqual(self.get(f).inbound_invalid_schedule,1)
        f=flights();f.loc['prior','actual_arrival_utc']=f.loc['prior',OBSERVED]-pd.Timedelta(minutes=1)
        self.assertEqual(self.get(f).inbound_invalid_observed_event,1)
        f=flights();f.loc['prior','LATE']=np.nan;self.assertTrue(np.isnan(self.get(f).inbound_prior_late))

    def test_ties_duplicates_conflicts_and_shuffle(self):
        f=flights();tie=f.loc[['prior']].copy();tie.index=['tie']
        self.assertEqual(self.get(f,pd.concat([f,tie])).inbound_ambiguous_order,1)
        tie=f.loc[['target']].copy();tie.index=['tie']
        self.assertEqual(self.get(f,pd.concat([f,tie])).inbound_ambiguous_order,1)
        pd.testing.assert_series_equal(self.get(f),self.get(f,pd.concat([f,f])))
        bad=f.copy();bad.loc['prior','Dest']='LAX'
        with self.assertRaisesRegex(ValueError,'Conflicting'):self.get(f,pd.concat([f,bad]))
        a=inbound_features(f,f[TIME]-pd.Timedelta(hours=1),f)
        b=inbound_features(f.iloc[::-1],(f[TIME]-pd.Timedelta(hours=1)).iloc[::-1],f.iloc[::-1])
        pd.testing.assert_frame_equal(a,b.loc[a.index])
        self.assertTrue(a[['inbound_'+s for s in STATES]].sum(axis=1).eq(1).all())

    def test_g0_g2_identical_with_and_without_g3(self):
        f=flights()
        for cp in (60,360):
            for group in ('G0','G1','G2'):
                a=build_features(f,pd.Timedelta(minutes=cp),feature_group=group)
                b=build_features(f,pd.Timedelta(minutes=cp),feature_group='G3')
                pd.testing.assert_frame_equal(a,b[a.columns])

    def test_versioned_builder_keeps_legacy_manifest_and_checksums(self):
        import tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        from src import build_phase_b_features as builder
        f=flights().assign(CRSElapsedTime=120,Distance=300,Reporting_Airline='AA')
        # Builder expects development dates; shift fixture back into the development window.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'dev.parquet';f.reset_index().to_parquet(source,index=False)
            manifests=root/'manifests';manifests.mkdir()
            legacy=manifests/'manifest_G3.json';legacy.write_text('legacy manifest')
            checks=root/'feature_SHA256SUMS';checks.write_text('legacy checksums')
            with patch.multiple(builder,ROOT=root,OUT_DIR=root/'features',MANIFEST_DIR=manifests,SHA_PATH=checks), patch.object(builder,'load_weather_context',return_value=(pd.DataFrame(),pd.DataFrame())):
                builder.build_phase_b_groups(['G3'],source)
            m=json.loads((manifests/'g3-chain-v2/manifest_G3.json').read_text())
            self.assertEqual(m['feature_spec_revision'],'g3-chain-v2')
            self.assertEqual(len(m['predictors']),29)
            self.assertEqual(legacy.read_text(),'legacy manifest')
            self.assertEqual(checks.read_text(),'legacy checksums')
            for cp in m['checkpoints']:
                x=pd.read_parquet(root/cp['path'])
                self.assertEqual(x.flight_id.tolist(),f.index.tolist())

    def test_post_checkpoint_outcomes_do_not_change_target_features(self):
        f=flights();f.loc['prior','actual_arrival_utc']=pd.Timestamp('2025-07-02 01:30Z')
        expected=self.get(f)
        f.loc['prior','actual_arrival_utc']=pd.Timestamp('2025-07-03',tz='UTC')
        f.loc['prior',OBSERVED]=pd.Timestamp('2025-07-02 01:10Z')
        f.loc['prior','LATE']=0
        f.loc['target',OBSERVED]=pd.Timestamp('2025-07-03',tz='UTC')
        f.loc['target','actual_arrival_utc']=pd.NaT
        f.loc['target','LATE']=0
        pd.testing.assert_series_equal(expected,self.get(f))
