# Exploratory aircraft chain correction

Branch: `codex/g3-chain-correction`. Implementation: `g3-chain-v2`.

The immediate preceding scheduled same-tail flight must have unambiguous ordering, airport continuity and a usable schedule. Targets may be supplied separately from history. Missing arrival and an event after the checkpoint both map to unobserved; unavailable numerics remain null. No daily reset discards valid overnight connections. See [contract](contract.md).

## Development audit

All 5,749,041 development rows are included as descriptive support (including the single row excluded from paired prediction eligibility). The arrival-masked Phase B source hash matches the released data. Tail-based buckets bound memory without splitting any rotation.

| Chain state | Six hours | One hour |
|---|---:|---:|
| ambiguous_order | 1,585 | 1,585 |
| arrival_known | 1,234,513 | 3,568,292 |
| arrival_unobserved | 4,344,662 | 2,010,883 |
| broken_continuity | 103,897 | 103,897 |
| invalid_observed_event | 0 | 0 |
| invalid_schedule | 58,343 | 58,343 |
| missing_no_tail | 0 | 0 |
| no_prior_record | 6,041 | 6,041 |

There are 79,719 known-arrival connections with turnaround above 24 hours at each checkpoint. No arbitrary maximum age was introduced; these links remain a limitation of incomplete operational history. Zero known-arrival rows have missing prior labels in this source.

Missing tails and invalid observable event sequences have zero support in this release; their behavior is verified by synthetic fixtures. No prior record does not establish a first flight of day or a first flight ever. Unknown arrival status does not prove not landed.

## Validation and preservation

- 96 tests passed, covering continuity, overnight/same-day connections, missing information, conflicting duplicates, schedule ties, separate targets, row order and checkpoint censoring.
- G0-G2 outputs match the frozen a165c27 implementation in six checkpoint/group fixture comparisons, including weather joins.
- 67 protected files, including frozen G1 configuration/evidence, final metric artifacts and original manifests, retain their pre-task hashes.
- Versioned-builder integration checks verify that old G3 manifests and primary checksum lists are preserved.
- The report PDF was rebuilt, numeric checks passed and all 23 rendered pages were visually inspected.

## Ablation status

**Not rerun.** Full G2 feature matrices and the underlying weather observation artifact are absent locally. The existing G3 AP 0.542 and other legacy rows remain results of revision c9f5560, not validated performance of chain-v2. The report and UI label them accordingly. No models were fit during this task; no reserved holdout records were opened and no final scoring was invoked.

New G3 exports use separate `g3-chain-v2` matrix, manifest and checksum directories. The schema template under `data/manifests/g3-chain-v2/` is explicitly unbuilt, not a claim of generated full matrices. Historical manifests remain readable only as their original definition. The ablation runner requires an explicit new output for corrected G3 and refuses existing result files before fitting.

Reproduce the descriptive audit from the repository root:

```sh
python -m src.audit_inbound --output reports/g3_chain_v2/new_development_audit
python -m unittest discover -s tests -v
```

D1 remains pending: retrospective final tail assignments do not establish checkpoint-time operational availability.
