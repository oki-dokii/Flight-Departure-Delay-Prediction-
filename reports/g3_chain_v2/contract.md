# G3 chain v2 contract

G3 remains exploratory under D1: retrospective final tail assignment and the schedule rotation are assumed known at T. No live assignment or publication latency is established.

Use stable flight IDs. Coalesce identical copies; reject conflicting copies. Union target schedule records into history so separate targets work. Select the immediate preceding scheduled record for the same nonmissing tail, strictly before target scheduled departure. Never search past an intervening disconnected flight. Equal scheduled timestamps at either end are ambiguous, not ordered by row or ID.

A valid scheduled connection requires previous destination = target origin, nonmissing airports and schedule arrival, and previous scheduled departure < previous scheduled arrival <= target scheduled departure. Overnight connections remain eligible. There is no arbitrary maximum age: all available development history is searched; absence means no prior record in supplied history, not first flight ever. Stale multi-day links remain a limitation and are counted in the audit.

Expose an actual arrival only when timestamp <= T. Missing actual arrival and an arrival after T both map to arrival_unobserved; archive absence cannot prove the aircraft has not landed. Arrival-time mutations strictly after T, including replacement with null, cannot change features. Observable arrivals earlier than their actual departures are invalid. Arrival after target schedule is post-checkpoint and remains unobserved, not a future-derived invalidity flag.

Mutually exclusive states: missing_no_tail, no_prior_record, ambiguous_order, broken_continuity, invalid_schedule, arrival_unobserved, invalid_observed_event, arrival_known. Missing schedule clocks are invalid_schedule. Missing actual clocks are arrival_unobserved. Actual arrival delay and turnaround are null unless arrival_known. Prior LATE is numeric (nullable), exposed only for arrival_known with observable actual departure and a binary supplied label; missing labels never become zero. All status indicators are binary and nonmissing. Missing numeric values require fold-local imputation downstream.

G0-G2 definitions and values are unchanged. G3 uses a distinct g3-chain-v2 schema/revision and new output directories. Historical phase-b-v1 manifests, matrices, scores and frozen G1 artifacts remain untouched. The original G3 ablation is legacy evidence and is not performance evidence for this correction.
