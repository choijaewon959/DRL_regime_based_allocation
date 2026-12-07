# Seed check: do the DQN results depend on the training seed?

A DQN starts from random network weights and explores with random actions. The seed is the number that fixes that randomness. The walk-forward DQN had been run with one seed. Here it is rerun with several seeds. Nothing else changes: same data, same code, same settings. This check was made on the original 20,000-step DQN, before the training fixes described in [the protocol](METHODOLOGY.md#chronological-split).

**In short:** the results move a lot from seed to seed, and the number we had was on the lucky side. With more seeds, the original DQN does not beat the 0/1 jump-model rule (JM).

## Original walk-forward DQN, 1990–2023

This was the DQN in section 5 of `notebooks/regime_allocation.ipynb`: 20,000 steps per fit, retrained every six months on the past eight years, with a 10 bp trading cost and a one-day delay. The notebook used seed 42.

| Strategy | Sharpe | Annual return | Volatility | Max drawdown | Traded per year | Return over T-bills before costs | Stock weight on JM bull / bear days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Buy and hold | 0.48 | 10.2% | 18.2% | −55.3% | 0 | 8.7% | 1.00 / 1.00 |
| JM 0/1 | 0.60 | 9.8% | 12.4% | −32.4% | 1.1× | 7.6% | 1.00 / 0.00 |
| DQN, seed 42 (the notebook's) | 0.55 | 9.4% | 12.9% | −38.8% | 7.9× | 7.9% | 0.72 / 0.67 |
| DQN, seed 0 | 0.43 | 8.4% | 15.6% | −54.0% | 10.2× | 7.6% | 0.71 / 0.77 |
| DQN, seed 1 | 0.38 | 6.9% | 12.7% | −35.7% | 8.0× | 5.6% | 0.55 / 0.64 |
| DQN, seed 2 | 0.41 | 8.1% | 15.5% | −44.2% | 6.5× | 7.0% | 0.75 / 0.68 |
| DQN, seed 3 | 0.41 | 8.0% | 15.4% | −45.1% | 5.1× | 6.8% | 0.75 / 0.84 |
| DQN, seed 4 | 0.45 | 8.3% | 14.3% | −38.4% | 7.0× | 7.1% | 0.79 / 0.69 |
| DQN, seed 5 | 0.49 | 8.5% | 12.7% | −33.2% | 6.5× | 6.9% | 0.68 / 0.60 |
| **DQN, mean of 7 seeds** | **0.44** | **8.2%** | **14.2%** | **−41.3%** | **7.3×** | **7.0%** | **0.71 / 0.70** |

"Traded per year" is how many times the portfolio's value is traded in a year. "Return over T-bills before costs" is the yearly average of the daily excess return before the 10 bp fee. The last column is the average stock weight on days when JM is in stocks and on days when JM is in T-bills.

What the table says:

- **Seed 42 is the best of the seven.** Rerunning it reproduces the notebook's row (Sharpe 0.55). The other six are between 0.38 and 0.49.
- **No seed beats JM** (0.60). Five of the seven are below buy and hold (0.48).
- **Before costs, the DQN is behind JM on average:** 7.0% a year against 7.6%. Only seed 42 is ahead (7.9%). So "the DQN matches JM before costs" is true for seed 42, not in general.
- **Heavy trading shows up in every seed:** 5 to 10 times the portfolio a year, against 1.1 for JM. That costs 0.5% to 1.0% a year.
- **The DQN barely uses the regime signal.** It holds about 70% stocks whether JM says bull or bear (0.71 against 0.70 on average). Three seeds hold more stocks on bear days than on bull days.

## Files

- [`seed_check/walk_forward_dqn_seeds.csv`](seed_check/walk_forward_dqn_seeds.csv): the first table with all its columns.

## How to rerun

The original DQN settings are no longer the code's defaults. Check out commit `80282fb`, where this check was made, and run:

```
uv run python -m src.walk_forward_dqn_seeds --seeds 42 0 1 2 3 4 5 --workers 4
```

It reuses the jump-model cache that the notebook writes to `.cache/walk_forward`, trains 68 networks per seed and writes `results/spxt_walk_forward/dqn_seeds/summary.csv`. With seven worker processes it took about eight minutes on a laptop.

## What this does not cover

- Seven seeds show the spread. They do not pin down a precise average.
- The current DQN designs are reported in the notebook and the README with five seeds each.
