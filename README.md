# Learning equity exposure on top of a jump-model regime signal

Can a DQN size S&P 500 exposure better than the binary jump-model rule (JM 0/1) of Shu, Yu and Mulvey after trading costs? The project replicates the paper's U.S. walk-forward study for 1990–2023, then trains two DQN designs on the same delayed signal, costs and Treasury income. [Shu, Yu and Mulvey (2024)](https://arxiv.org/html/2402.05272)

- **DQN** chooses a target equity weight: 0%, 25%, 50%, 75% or 100%.
- **JM-adjusted DQN** chooses a change to JM's weight: −50%, −25%, 0, +25% or +50%, clipped to 0–100%. Choosing 0 follows JM exactly.

## Reproduce the project

Install uv and use Python 3.12. From the project root:

```
uv sync --locked --python 3.12
uv run python -m src.international_data --markets us
uv run python -m src.walk_forward_dqn_seeds --seeds 0 1 2 3 4 --workers 8
uv run pytest -q
```

The second command checks the committed S&P 500 snapshot offline. To refresh it from a logged-in Bloomberg Terminal on Windows, copy `.env.template` to `.env`, set `USE_BBG=true` and add `--env-file .env` after `uv run`. [Tickers, fields and coverage](data/README.md)

The third command trains both DQN designs for five seeds: 680 networks, about 35 minutes with eight workers on a laptop. It fits the jump model first if `.cache/walk_forward` is empty, which takes longer than the DQN training. Finished fits are reused.

**Notebook.** [The final notebook](notebooks/regime_allocation.ipynb) loads the data, runs the walk-forward JM for 1-, 5- and 10-day delays, and then runs or reuses the DQN study. The committed copy has cleared outputs. To save an executed copy:

```
uv run jupyter nbconvert --to notebook --execute notebooks/regime_allocation.ipynb --ExecutePreprocessor.timeout=-1 --output-dir results/notebooks
```

## Results

S&P 500 with Treasury bills, one-day delay and 10 bp costs. DQN rows are means over seeds 0 to 4, with the lowest and highest seed in brackets. The paper reports JM 0/1 Sharpe 0.68 for 1990–2023 (Table 4). This replication's monthly λ grid gives 0.60.

| Sharpe          | 1990–2006 (design) | 2007–2023 (confirmation) | 1990–2023         |
| --------------- | ------------------ | ------------------------ | ----------------- |
| Buy and hold    | 0.47               | 0.50                     | 0.48              |
| JM 0/1          | 0.72               | 0.51                     | 0.60              |
| DQN             | 0.50 [0.43, 0.58]  | 0.58 [0.44, 0.67]        | 0.54 [0.43, 0.62] |
| JM-adjusted DQN | 0.66 [0.63, 0.71]  | 0.57 [0.50, 0.63]        | 0.61 [0.56, 0.63] |

| 1990–2023       | CAGR  | Volatility | Max drawdown | Traded per year | Mean equity weight |
| --------------- | ----- | ---------- | ------------ | --------------- | ------------------ |
| Buy and hold    | 10.2% | 18.2%      | −55.3%       | 0.0             | 100%               |
| JM 0/1          | 9.8%  | 12.4%      | −32.4%       | 1.1             | 73%                |
| DQN             | 10.3% | 15.4%      | −36.6%       | 1.7             | 83%                |
| JM-adjusted DQN | 10.3% | 13.0%      | −32.2%       | 1.6             | 79%                |

- **The JM-adjusted DQN has similar observed performance to JM over 1990–2023** (0.61 against 0.60), with maximum drawdowns of 32.2% and 32.4%. It trails JM on 1990–2006 and leads on 2007–2023. No difference from JM is statistically significant: the bootstrap p-values are approximately 0.28, 0.31 and 0.84 for the three periods. Failure to reject a difference does not establish equivalence.
- **The DQN improves on the original 20,000-step DQN** (0.54 against a seven-seed mean of 0.44) and trades 1.7 times a year instead of 7.3. It is still below JM over 1990–2023. [Original seed check](docs/SEED_CHECK.md)
- **Both are below the paper's 0.68.** The paper's own JM number is higher than this replication's, so the fair comparison is with JM on the same data, where the JM-adjusted DQN has a similar observed Sharpe.

This is an exploratory study. Earlier research runs exposed 2007–2023 results, so the period labelled "confirmation" is not an untouched holdout. The p-values do not adjust for the designs tried during research.

### What the agents learned

1990–2023, means over five seeds. A day counts as "away from JM" when the DQN holds a different weight from JM. The return gap is the DQN's net excess return minus JM's, after costs.

|                                     | DQN   | JM-adjusted DQN |
| ----------------------------------- | ----- | --------------- |
| Days away from JM                   | 36%   | 16%             |
| JM bull days away from JM           | 22%   | 3%              |
| JM bear days away from JM           | 75%   | 51%             |
| Mean weight on bull days (JM: 100%) | 88%   | 99%             |
| Mean weight on bear days (JM: 0%)   | 69%   | 23%             |
| Return gap vs JM per year           | +0.9% | +0.5%           |
| from bull days                      | −0.9% | −0.1%           |
| from bear days                      | +1.8% | +0.6%           |

**The edge over JM comes from not being fully in cash during bear signals, and most of it comes from one rebound.** The JM-adjusted DQN follows JM on 97% of bull days. On about half of bear days it keeps 25–50% in equity, and that is where its whole return gain over JM comes from. This partial exposure hedges against JM coming back late after a sharp rebound. March–July 2020 alone adds about 14% against JM. Smaller gains come in 2010, 2011 and 2015, and the long bear markets cost about 6% in 2000–2003, 2.5% in 2008–2009 and 1.5% in 2022. Without 2020, JM leads with a Sharpe of 0.70 against 0.67.

The DQN mostly ignores the bear signal: it holds 69% equity on bear days, which gains 1.8% a year there, but it gives back half of that by holding only 88% on bull days. The extra bear-day exposure also adds volatility, so the JM-adjusted DQN's 0.5% return gain becomes only a 0.01 Sharpe gain.

### What worked and what did not

- **The revised training setup improved the observed results.** Fits increased from 20,000 to 100,000 steps and target updates from every 10,000 to every 1,000 steps. Learning-start and exploration settings also changed. These changes give the network more opportunities to learn; they do not establish convergence.
- **The final agents use five times the trading cost during training and trade less.** The multiplier penalizes switching more strongly and was selected using 1990–2006 scores. With the revised training setup, the agents trade 1.6–1.7 times a year. The original-to-final comparison changes several settings, so its entire improvement cannot be attributed to the multiplier alone.
- **The JM-adjusted action design improved the observed result.** Zero adjustment means "follow JM"; this can still require a trade when JM switches regime. The network is trained from scratch, without JM pretraining. It has a narrower seed range than the direct-weight DQN (0.56–0.63 against 0.43–0.62) and a similar maximum drawdown to JM (32.2% against 32.4%).
- **Neither design adds a signal JM does not have.** Both see JM's own features and label. Most of the remaining gain is a choice of how much equity to hold in a bear regime, not better timing of regime changes.
- **The reward does not reward lower risk.** It pays return net of costs. JM's bear label mainly marks high volatility, not negative returns, so a return-seeking agent has a reason to stay invested in bear regimes. That raises return and volatility together.
- **Earlier research runs tried other ideas that did not pass the 1990–2006 test:** a continuous regime probability as an input, a mean–variance reward penalty, and macro, implied-volatility, rates and credit inputs. The extra inputs raised turnover and overfitting more than they added signal.

## Find a result

| Path                                               | Contents                                                           |
| -------------------------------------------------- | ------------------------------------------------------------------ |
| `results/spxt_walk_forward/dqn/summary.csv`        | Seed-mean metrics with the Sharpe range, by period                 |
| `results/spxt_walk_forward/dqn/metrics.csv`        | Every strategy, seed and period                                    |
| `results/spxt_walk_forward/dqn/deviation.csv`      | Days away from JM and the return gap by regime, per seed           |
| `results/spxt_walk_forward/dqn/significance.csv`   | Seed-mean Sharpe minus JM with bootstrap p-values                  |
| `results/spxt_walk_forward/dqn/<design>/seed_<k>/` | Daily backtests, refit audit, settings and the 68 trained networks |
| `results/notebooks/regime_allocation.ipynb`        | Executed notebook                                                  |

Git ignores `results/`.

## Project documents

- [Experiment protocol](docs/METHODOLOGY.md) covers the JM replication, signal timing, DQN walk-forward, the 1990–2006 / 2007–2023 split, seeds and the significance test.
- [MDP and DQN](docs/MDP.md) gives the state, both action meanings, the reward with its training-cost multiplier, the DQN update and a worked trade.
- [Bloomberg data dictionary](data/README.md) records the inputs, source fields, dates and parquet schema.
- [Project plan](docs/PLAN.md) gives the research objective, stages and talk outline.
- [Seed check](docs/SEED_CHECK.md) shows how far the original 20,000-step DQN moved across seven seeds.
