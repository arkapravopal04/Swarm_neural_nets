# v2 data report

Generated 2026-12-10 09:15 from commit `6f5e639+dirty`, seed `v2`, prompt-builder hash `baa696390b18`, chat-template sha `a55ee1b1660128b7…`. Build time 1722 s.

## Totals

- train: **2220** rows, dev: **303**, locked: **1040** (sealed)
- longest prompt+response: 2604 tokens (set `max_length` above this)
- source: solver gold, runtime-rendered prompts, **templated** thoughts / verdicts / child results (the spec's ≥70% harvested context needs GPU colony runs — v2.1)

## Train class counts vs quota

| class | rows | quota |
|---|---:|---:|
| E1 | 260 | 260 |
| E2 | 220 | 220 |
| E3 | 220 | 220 |
| E4 | 140 | 140 |
| E5 | 50 | 50 |
| E6 | 130 | 130 |
| E7 | 60 | 60 |
| E8 | 60 | 60 |
| E9 | 80 | 80 |
| R4 | 120 | 120 |
| R1 | 150 | 150 |
| R2 | 140 | 140 |
| R3 | 120 | 120 |
| R5 | 40 | 40 |
| N2 | 60 | 60 |
| N1 | 100 | 100 |
| U1 | 150 | 150 |
| U2 | 90 | 90 |
| U3 | 30 | 30 |

## Warnings (quotas not met, families over 8% of a class)

- train: branch_opening is 10% of E1 (25/260)
- train: compliance_choice is 10% of E1 (25/260)
- train: conference_logistics is 10% of E1 (25/260)
- train: data_migration is 10% of E1 (25/260)
- train: event_terminal is 10% of E1 (25/260)
- train: lab_study is 10% of E1 (25/260)
- train: maintenance_plan is 9% of E1 (24/260)
- train: office_move is 9% of E1 (24/260)
- train: product_launch is 9% of E1 (24/260)
- train: staged_circuit is 9% of E1 (24/260)
- train: conference_logistics is 25% of E4 (35/140)
- train: event_terminal is 25% of E4 (35/140)
- train: maintenance_plan is 25% of E4 (35/140)
- train: office_move is 25% of E4 (35/140)
- train: branch_opening is 12% of E5 (6/50)
- train: conference_logistics is 12% of E5 (6/50)
- train: data_migration is 12% of E5 (6/50)
- train: event_terminal is 12% of E5 (6/50)
- train: lab_study is 12% of E5 (6/50)
- train: maintenance_plan is 10% of E5 (5/50)
- train: office_move is 10% of E5 (5/50)
- train: product_launch is 10% of E5 (5/50)
- train: staged_circuit is 10% of E5 (5/50)
- train: resistor_divider is 100% of E8 (60/60)
- train: branch_opening is 34% of N1 (34/100)
- train: office_move is 33% of N1 (33/100)
- train: product_launch is 33% of N1 (33/100)
- train: branch_opening is 50% of N2 (30/60)
- train: product_launch is 50% of N2 (30/60)
- train: conference_logistics is 33% of R1 (50/150)
- train: lab_study is 33% of R1 (50/150)
- train: maintenance_plan is 33% of R1 (50/150)
- train: data_migration is 34% of R2 (47/140)
- train: event_terminal is 34% of R2 (47/140)
- train: staged_circuit is 33% of R2 (46/140)
- train: branch_opening is 33% of R3 (40/120)
- train: office_move is 33% of R3 (40/120)
- train: product_launch is 33% of R3 (40/120)
- train: branch_opening is 12% of R5 (5/40)
- train: conference_logistics is 12% of R5 (5/40)
- train: data_migration is 12% of R5 (5/40)
- train: event_terminal is 12% of R5 (5/40)
- train: lab_study is 10% of R5 (4/40)
- train: maintenance_plan is 10% of R5 (4/40)
- train: office_move is 10% of R5 (4/40)
- train: product_launch is 10% of R5 (4/40)
- train: staged_circuit is 10% of R5 (4/40)
- train: branch_opening is 11% of U1 (17/150)
- train: conference_logistics is 11% of U1 (17/150)
- train: data_migration is 11% of U1 (17/150)
- train: event_terminal is 11% of U1 (17/150)
- train: lab_study is 11% of U1 (17/150)
- train: maintenance_plan is 11% of U1 (17/150)
- train: office_move is 11% of U1 (16/150)
- train: product_launch is 11% of U1 (16/150)
- train: staged_circuit is 11% of U1 (16/150)
- train: branch_opening is 13% of U2 (12/90)
- train: conference_logistics is 13% of U2 (12/90)
- train: data_migration is 12% of U2 (11/90)
- train: event_terminal is 12% of U2 (11/90)
- train: lab_study is 12% of U2 (11/90)
- train: maintenance_plan is 12% of U2 (11/90)
- train: office_move is 12% of U2 (11/90)
- train: product_launch is 12% of U2 (11/90)
- train: branch_opening is 13% of U3 (4/30)
- train: conference_logistics is 13% of U3 (4/30)
- train: data_migration is 13% of U3 (4/30)
- train: event_terminal is 10% of U3 (3/30)
- train: lab_study is 10% of U3 (3/30)
- train: maintenance_plan is 10% of U3 (3/30)
- train: office_move is 10% of U3 (3/30)
- train: product_launch is 10% of U3 (3/30)
- train: staged_circuit is 10% of U3 (3/30)
- locked: class E8 has 53 rows, quota 60
- locked: class R1 has 30 rows, quota 60
- locked: class R2 has 30 rows, quota 60
- locked: class R3 has 33 rows, quota 60
- locked: class N2 has 54 rows, quota 60

## Train rows per family

| family | rows |
|---|---:|
| beam_moment | 48 |
| branch_opening | 200 |
| compliance_choice | 39 |
| conference_logistics | 157 |
| data_migration | 140 |
| dice_until_sum | 45 |
| event_terminal | 152 |
| fuel_burn | 44 |
| grid_paths | 44 |
| inventory_replay | 44 |
| lab_study | 119 |
| ledger_replay | 44 |
| limiting_reagent | 44 |
| loan_payment | 44 |
| loop_count | 43 |
| maintenance_plan | 152 |
| makespan | 43 |
| markov_steps | 43 |
| office_move | 174 |
| pipe_flow | 43 |
| pipeline_hours | 43 |
| product_launch | 191 |
| resistor_divider | 117 |
| room_overlap | 41 |
| staged_circuit | 123 |
| thrust_accel | 43 |

## Locked class counts

| class | rows |
|---|---:|
| E1 | 60 |
| E2 | 60 |
| E3 | 60 |
| E4 | 60 |
| E5 | 60 |
| E6 | 60 |
| E7 | 60 |
| E8 | 53 |
| E9 | 60 |
| N1 | 60 |
| N2 | 54 |
| R1 | 30 |
| R2 | 30 |
| R3 | 33 |
| R4 | 60 |
| R5 | 60 |
| U1 | 60 |
| U2 | 60 |
| U3 | 60 |

## Generated / dropped per class (all splits)

| class | generated | dropped |
|---|---:|---:|
| E1 | 2790 | 0 |
| E2 | 864 | 0 |
| E3 | 864 | 0 |
| E4 | 692 | 0 |
| E5 | 821 | 0 |
| E6 | 1110 | 0 |
| E7 | 597 | 0 |
| E8 | 184 | 0 |
| E9 | 2258 | 0 |
| N1 | 594 | 0 |
| N2 | 376 | 0 |
| R1 | 267 | 0 |
| R2 | 257 | 0 |
| R3 | 297 | 0 |
| R4 | 597 | 0 |
| R5 | 821 | 0 |
| U1 | 1306 | 0 |
| U2 | 1478 | 100 |
| U3 | 1306 | 0 |

## Drop reasons

| reason | rows |
|---|---:|
| V1b batch changed: 0 spawned + 0 queued != 1 | 100 |
| V9 duplicate request (scenario skipped) | 39 |

## Contamination (V8)

Threshold 0.773, calibrated on 100 benchmark prompts: nearest other item median 0.559, p95 0.773, max 0.807 (threshold = p95, capped at 0.85). This is a proxy for spec §8(b)'s paraphrase calibration, which would need benchmark paraphrases; check (d), family signatures, is not implemented. Benchmark text was read only into the index, never printed.

| scenarios rejected | count |
|---|---:|
| V8 figure tuple equals a benchmark item's | 2 |

## Response diversity (distinct 4-gram ratio, spec §6.5 floor 0.3)

| class | ratio |
|---|---:|
| E1 | 0.53 |
| E2 | 0.27 |
| E3 | 0.34 |
| E4 | 0.27 |
| E5 | 0.41 |
| E6 | 0.31 |
| E7 | 0.45 |
| E8 | 0.20 |
| E9 | 0.58 |
| N1 | 0.12 |
| N2 | 0.07 |
| R1 | 0.05 |
| R2 | 0.06 |
| R3 | 0.05 |
| R4 | 0.51 |
| R5 | 0.34 |
| U1 | 0.50 |
| U2 | 0.57 |
| U3 | 0.58 |
