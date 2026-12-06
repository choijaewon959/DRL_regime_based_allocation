# Seed check: do the DQN results depend on the training seed?

A DQN starts from random network weights and explores with random actions. The seed is the number that fixes that randomness. Both DQN studies in this repo had been run with one seed each. Here they are rerun with several seeds. Nothing else changes: same data, same code, same settings.

**In short:** the results move a lot from seed to seed, and the numbers we had were on the lucky side. With more seeds, neither DQN beats the 0/1 jump-model rule (JM) in the U.S.

## 1. Walk-forward DQN, 1990–2023

This is the DQN in section 5 of `notebooks/regime_allocation.ipynb`: retrained every six months on the past eight years, with a 10 bp trading cost and a one-day delay. The notebook uses seed 42.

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

## 2. Fixed-penalty DQN, test period 2019–2026

This is the three-market study run by `src.run_project` and shown in `notebooks/02_results.ipynb`: one DQN per market, trained once and then frozen for the test period. The stored run used seed 0. The table gives test-period Sharpe ratios with seeds 0 to 4.

| Market | Buy and hold | JM 0/1 | Fractional rule | DQN median (min to max) | Seeds above JM | DQN stock weight (JM) | DQN max drawdown (JM) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S&P 500 | 0.74 | 0.48 | 0.31 | 0.41 (0.20 to 0.58) | 1 of 5 | 18% (67%) | 14.5% (20.9%) |
| DAX | 0.62 | 0.08 | 0.02 | 0.25 (0.21 to 0.44) | 5 of 5 | 39% (68%) | 24.1% (33.1%) |
| Nikkei 225 | 0.84 | 0.49 | 0.32 | 0.47 (0.44 to 0.52) | 2 of 5 | 21% (30%) | 22.7% (15.0%) |

Stock weight and max drawdown are medians over the five seeds, with JM's value in brackets.

- **The chosen design changes with the seeds.** Validation picks the drawdown penalty κ. With seed 0 alone it picks κ = 3. With five seeds it picks κ = 1, which is what the table shows.
- **Seed 0 with κ = 3 reproduces the stored U.S. row** (Sharpe 0.10), so the rerun agrees with the earlier one where they overlap.
- **U.S.:** one seed in five beats JM and none beats buy and hold. The DQN's drawdown is smaller only because it holds little stock (18% on average). A fixed 18% stock position over the same period has a Sharpe of 0.73 and a 6.7% drawdown.
- **DAX:** all five seeds beat JM, but JM is close to zero there (0.08), the DQN had 382 training days, and its trading ranges from 2 to 41 times the portfolio a year.
- **Nikkei 225:** about the same as JM.
- **κ = 0 looks better than it is.** Without the drawdown penalty the U.S. DQN beats JM in all five seeds (median Sharpe 0.57). Validation did not choose that design, so reporting it would mean choosing on the test period. It also holds about 75% stocks through a bull market, and a fixed 75% position scores 0.73.

## Files

- [`seed_check/walk_forward_dqn_seeds.csv`](seed_check/walk_forward_dqn_seeds.csv): the first table with all its columns.
- [`seed_check/fixed_penalty_dqn_seeds.csv`](seed_check/fixed_penalty_dqn_seeds.csv): every strategy, design, seed and split of the second study, for the three markets.

## How to rerun

```
uv run python -m src.walk_forward_dqn_seeds --seeds 42 0 1 2 3 4 5 --workers 4
uv run --env-file .env python -m src.run_project --seeds 0 1 2 3 4 --workers 4
```

The first command reuses the jump-model cache that the notebook writes to `.cache/walk_forward`, trains 68 networks per seed and writes `results/spxt_walk_forward/dqn_seeds/summary.csv`. With seven worker processes it took about eight minutes on a laptop. The second command writes `results/seeds-0-1-2-3-4/`; the second CSV above joins its `evaluation/metrics.csv` with the two `international/<market>/metrics.csv` files. Its 40 training runs took about eleven minutes with seven workers.

## What this does not cover

- Seven and five seeds show the spread. They do not pin down a precise average.
- The gated variant (section 6 of the notebook) was not rerun.
- The slide step of `src.run_project` was not run. The training, evaluation and two-market stages were.
