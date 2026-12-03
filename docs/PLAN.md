# Build plan: a DRL allocation agent on jump-model regimes

## Context

This is a deep reinforcement learning project. The paper (Shu, Yu and Mulvey 2024) supplies the problem, the three features and a regime signal. The work and the talk are about the agent: how the allocation problem is posed as an MDP, how the agent is trained, what it learns and whether that holds out of sample. The paper's pipeline is built once, as cheaply as possible, and then frozen as an input.

**Status, 2026-12-02.** Steps 0 to 6 are built. The Bloomberg snapshots for the U.S., Germany and Japan are committed. The U.S. pipeline runs end to end: data, features, online regimes, accounting, environment, training with validation-only selection, holdout evaluation, notebook and slide deck. `docs/METHODOLOGY.md` records the decisions this plan left open: the one-session execution delay, the drawdown-deepening penalty, weight drift and the actual splits. With Bloomberg history from 1989 the first online label is 2002-07-01, so the train split starts there. Results are produced locally from a chosen seed and are not committed. Granularity and PPO (items 4 and 5) are not built.

## Verdict

The outline is feasible in five days. I would change its weighting, not its sections.

| Section                           | Minutes | Content                                                  |
| --------------------------------- | ------- | -------------------------------------------------------- |
| 1. The paper                      | 1.5     | Data, three features, JM regimes, 0/1 rule. One slide.   |
| 2. What we uplift                 | 1.5     | The 0/1 rule becomes a learned policy. MDP on one slide. |
| 3. DRL implementation and results | 4       | Reward design, training curves, what the policy does.    |
| 4. Strategy comparison            | 2       | Table and equity curves against the baselines.           |
| 5. Further improvements           | 1       |                                                          |

Two facts shape the DRL work.

1. **The data is small for RL.** One market path, a few thousand daily steps, and about 30 regime shifts in 34 years (paper, figure 5). A DQN will fit noise if allowed to, and results will vary by seed. That is my judgment, not a measurement. So the project's credibility comes from the experimental design around the agent (seeds, validation-based stopping, ablations), and that design is also the most interesting DRL content for the talk.
2. **The paper predicts a modest headline.** Section 3.1 notes that gradual weights have performed about like 0/1 switching, and that a full switch "may be too extreme for practical trading". A realistic result is similar Sharpe with lower turnover or drawdown. The ablations below make the talk worth hearing whichever way the headline number falls.

## The MDP (answers your comment: yes, that is the design)

- **State.** The paper's three features (downside deviation, Sortino 20, Sortino 60), the online JM regime label, the current index weight and the current portfolio drawdown. The last two are there because the agent pays for turnover and is penalized for drawdown, so the problem is only Markov if it can see where it stands.
- **Action.** Index weight in {0, 25, 50, 75, 100}%. The rest earns the 3-month T-bill return.
- **Transition.** Market features and label move on their own. Weight and drawdown respond to the action. This split is what makes it a control problem and not a classifier.
- **Reward.** Weight × next-day excess return − 10 bps × |Δweight| − κ × drawdown term, scaled by 100.
- **Episodes.** Random start dates inside the training span, fixed length (about one or two years), so the agent sees many overlapping episodes from one path.
- **Benchmarks.** JM 0/1 (the paper's rule) is the main one, plus buy and hold and a hand-written fractional rule (trailing 10-day mean of the bull label snapped to the 25% grid). The fractional rule shows whether the agent learned more than smoothing.

## DRL experiments (the core of the project)

One runner, `run_experiment(config, seed)`, writes metrics and the weight path to `results/<name>/<seed>/`. Every experiment below is a row in a config table, run on 5 seeds. Model selection uses validation only. Test is read once at the end.

1. **Base agent.** SB3 `DQN`, MLP [64, 64], starting values lr 1e-4, buffer 50k, γ 0.99, about 200k steps, `EvalCallback` keeping the best validation checkpoint.
2. **Reward design.** κ = 0 against two positive values. This is the only tuned hyperparameter. Shows how the penalty trades return for drawdown.
3. **State ablation.** Features only, label only, features + label, full state. Answers whether the agent needs the JM label at all, and whether the portfolio state matters.
4. **Action granularity.** 2, 5 and 11 levels. The 2-level agent is a learned binary rule, which separates the gain from learning from the gain from fractional weights.
5. **Algorithm comparison.** PPO on the same environment. A one-line swap in SB3. QR-DQN from `sb3-contrib` is a stretch (it learns the return distribution, which suits a downside-risk objective).
6. **Training diagnostics.** Train and validation return curves per seed, the gap between them, seed dispersion of final metrics.
7. **Policy interpretation.** Chosen weight as a heatmap over downside deviation and Sortino, split by regime. Action histogram by regime. The weight path through the 2020 crash next to the 0/1 rule.

Items 1, 2, 3, 6 and 7 are the committed scope. Items 4 and 5 go in if day 4 allows. Runtime is a guess until the first run, a few minutes per seed on CPU.

## Build steps

**Step 0. Environment (done).** uv project on Python 3.12 with a committed `uv.lock`. `blpapi` comes from Bloomberg's own package index, configured in `pyproject.toml`. xbbg only returns data when it can reach a running Terminal session, so the pull runs on the Windows machine.

**Step 1. Bloomberg pull to parquet (primary source, code done, pull pending).** `src/bbg_collector.py` is a thin `xbbg.blp.bdh` wrapper run once. It writes `data/bloomberg/<index>_daily.parquet` plus a metadata JSON, reusing `prepare_daily_data` from `src/data_collector.py` so the schema matches the SPY path (`asset_return`, `cash_return`, `excess_return` by realization date). `load_daily(path)` is the only entry point downstream, so nobody needs a Terminal after the pull. Default tickers are `SPXT Index` (S&P 500 total return, daily history may start in 1988) and `USGG3M Index`, both to be checked on the Terminal. SPY stays as a fallback. `data/bloomberg/` is git-ignored because the data is licensed, so the parquet moves between machines by hand.

**Step 2. Paper pipeline, minimal.** `src/features.py` (three EWM features) and `src/regimes.py` (official `jumpmodels`, two states, 3,000-day window refit every six months, online inference, fixed λ = 50). No penalty cross-validation and no attempt to match the paper's table. One sanity look: bear shading should cover 2000 to 2002, 2008, 2020 and 2022. API names are confirmed against the installed package.

**Step 3. Backtester and baselines.** `src/backtest.py`. A weight series in, net returns and metrics out (return, vol, Sharpe, MDD, turnover, average exposure), with cost and one shared execution-delay setting.

**Step 4. Environment.** `src/env.py`, the MDP above. Features standardized with training-span statistics only.

**Step 5. Runner and training.** `src/train.py` with the config table and `run_experiment`.

**Step 6. Evaluation.** `src/evaluate.py` and `notebooks/02_results.ipynb`. Comparison table, equity curves, allocation plot, and the diagnostics and interpretation plots.

**Splits.** With history from 1988: regime labels from about 2000, train 2000 to 2014, validation 2015 to 2018, test 2019 to 2026. If the pull reaches 1970: labels from 1982, train 1982 to 2009, validation 2010 to 2016, test 2017 to 2026. SPY fallback: train 2005 to 2016, validation 2017 to 2019, test 2020 to 2026.

**Days.** Day 1: steps 0 to 3, pull included. Day 2: step 4, base agent training end to end. Day 3: reward and state experiments. Day 4: diagnostics, interpretation, granularity and PPO if time. Day 5: slides and buffer.

## Further improvements (section 5 material)

Continuous actions with PPO or SAC. Distributional or risk-sensitive objectives (QR-DQN, CVaR). Continuous jump-model probabilities in the state. Macro and cross-asset state features from Bloomberg (VIX, term spread). Block-bootstrap or simulated training paths. Walk-forward retraining. Multi-asset allocation across S&P 500, DAX and Nikkei. Learning the regime representation end to end instead of taking it from the JM.

## Risks

- **Look-ahead.** In-sample JM labels, full-sample scaling and same-day returns are the three ways to leak. Each has a test below.
- **Seed noise read as a result.** Report median and range across seeds, never the best seed.
- **Tuning on test.** Checkpoint choice and κ come from validation only.
- **Unpinned environment.** `spy_metadata.json` records pandas 3.1.2 while the Python uv finds today has 2.3.3. Step 0 fixes this.

## Verification

- `uv run pytest` passes, including the existing `tests/test_data_collector.py`.
- `uv run python -c "import xbbg, blpapi, jumpmodels, gymnasium, stable_baselines3"` succeeds.
- Truncation test: recomputing features, regimes and weights on data cut at date T leaves every value before T unchanged.
- Accounting identities: the env driven with constant action 100% reproduces buy-and-hold returns exactly, and driven by "follow the regime label" reproduces the JM 0/1 backtest exactly.
- `gymnasium.utils.env_checker.check_env` passes on the environment.
- The results notebook runs top to bottom from a clean checkout with fixed seeds.
