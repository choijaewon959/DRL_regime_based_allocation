# Experiment and presentation plan

## Research objective

Test whether a DQN, trained walk-forward on the same delayed signal as Shu, Yu and Mulvey's jump-model rule, can match or beat that rule's risk-adjusted return on the S&P 500 over 1990–2023 after costs. A negative or tied result is informative if the study shows what the agent learned and where its return difference from JM comes from.

## Build and evaluation stages

| Stage | Implementation and acceptance criterion |
| --- | --- |
| Data | Prepare the Bloomberg snapshots with `src.international_data`. The notebook checks the SPXT dates, Treasury accrual and excess returns before any model runs. |
| Signals | Replicate the paper's walk-forward JM: 3,000-session training windows, semiannual refits, monthly λ selection on eight years of past validation, one-day delay, 10 bp costs. Perturbing future returns must leave earlier signals unchanged. |
| Control | One environment, six inputs, five discrete actions, two action meanings. Replaying a policy must reproduce the JM backtest's accounting exactly. Action 2 of the JM-adjusted design must reproduce JM 0/1. |
| Training | A fresh network every January and July on the past eight years, 100,000 steps, target sync every 1,000 steps, five-times training cost. Fits are cached by data and code hash. |
| Selection | Choose designs on 1990–2006 only. Report 2007–2023 and 1990–2023 once. |
| Reporting | Seed-mean metrics by period, Sharpe range over five seeds, a bootstrap test against JM, departure from JM by regime, equity and allocation charts. Keep the notebook cleared in Git and outputs under `results/`. |

## Ten-minute talk

1. **Paper and replication (1.5 min).** The JM 0/1 rule, its walk-forward λ selection and our replication against the paper's Table 4.
2. **The MDP (2.5 min).** Timing, the six inputs, the two action meanings, the reward with its training-cost multiplier and the DQN update.
3. **Protocol (1 min).** Walk-forward refits, the 1990–2006 / 2007–2023 split and five fixed seeds.
4. **Results (3 min).** Both DQNs against JM and buy-and-hold by period, seed spread and the bootstrap test.
5. **What the agent learned (1.5 min).** How often each DQN departs from JM, and the return gap split into bull and bear days.
6. **Limits (0.5 min).** One market history, design choices made after research runs, and what would be needed to show a real edge.

[Formal model](MDP.md) · [Experiment protocol](METHODOLOGY.md)
