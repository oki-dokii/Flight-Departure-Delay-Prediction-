# Frozen split design

Use scheduled gate departure in UTC to assign flights to chronological periods. Dates below start at 00:00 UTC and intervals include the start and exclude the end. The cohort is limited to BTS local flight dates in 2025. All folds expand from 2025-01-01.

| Fold | Train end (exclusive) | Validation start | Validation end (exclusive) |
| --- | --- | --- | --- |
| 1 | 2025-06-30 | 2025-07-01 | 2025-08-01 |
| 2 | 2025-07-31 | 2025-08-01 | 2025-09-01 |
| 3 | 2025-08-31 | 2025-09-01 | 2025-10-01 |
| 4 | 2025-09-30 | 2025-10-01 | 2025-10-31 |

Each training fold requires both scheduled and actual departure to precede its training end, so labels used to fit a model are already observable. The 24-hour boundary buffer also precedes the proposed 6-hour and 1-hour checkpoints. Model preprocessing and encoders are fit on each fold's training rows. Feature builders must independently enforce event availability at each flight's checkpoint.

The development period ends 2025-10-31. The next 48 hours are excluded from training and evaluation target membership. The test period begins **2025-11-02** and ends 2026-01-02, which includes the UTC spillover of December 31 departures. Roughly two months gives a sustained forward test that covers late-year seasonal and holiday variation. The Phase A program only opens January through October archives. The gap covers November 1 local schedules that fall on October 31 UTC at western-Pacific origins (for example Guam), so the development parquet can be built without opening November. October local schedules can also spill into the gap. The final test row count is deferred until the one-time final run.

The gap separates training from evaluation; it does not hide observable operational events at prediction time. G1 history is the identity-checked union of development, gap context and holdout operational records, independently of which rows are eligible model targets. At checkpoint T, count only actual departures at the same origin in the closed interval **[T - 3h, T]**, including both endpoints and excluding the target flight by stable flight ID. Under the operational-feed assumption, a historical delay label is available when that flight actually departs, never merely because its scheduled departure has passed. Post-checkpoint events cannot contribute. A target scheduled November 2 at 00:00 UTC therefore needs November 1 departures in [15:00,18:00] at six hours and [20:00,23:00] at one hour.

Only frozen final preparation opens the reserved archives. `python -m src.prepare --holdout` uses the existing `clean_month` and `departure_times` rules on the October–December archives, reconstructs UTC timestamps, then partitions scheduled UTC into gap context [October 31, November 2) and holdout targets [November 2, January 2). Archive local dates do not determine either membership. It writes `flights_history_context.parquet` and a JSON provenance sidecar alongside `flights_holdout.parquet`. Stable IDs retain the existing archive-month/original-CSV-row identity and are bound to source archive hashes. Identical history copies coalesce; conflicting copies, missing IDs and duplicate target IDs fail validation. The context artifact itself must contain unique IDs.

The feature builder requires the explicit context input for holdout builds and writes features only for holdout targets, preserving their order at both checkpoints. History-only rows never enter encoders, imputers, scalers, model fitting, or validation/test metrics. G3 remains exploratory: its aircraft-chain pool continues to use development and holdout rows without the new gap context. See `FREEZE_AND_TEST_RUNBOOK.md` for the frozen preparation commands and provenance requirements.

`get_folds(frame)` returns positional index pairs for development rows in input order. For the final run only, prepare the holdout with the same cleaning rules, combine its metadata with development metadata, and call `get_test_split(frame)`. Final training labels must have been observable before the development end. Keep the held-out period out of EDA, feature selection, tuning and fitting.
