# Regime-Based Allocation with Deep Reinforcement Learning

## Objective
Extend Shu, Yu & Mulvey (2024), "Downside Risk Reduction Using Regime-Switching Signals: A Statistical Jump Model Approach."

Paper: https://arxiv.org/html/2402.05272

Replace binary equity/cash allocation with DQN-based fractional exposure. This is a five-day mini project. Prioritize simplicity and reproducibility.

## Research Paper Reference
- Read the research paper only once during initial project setup.
- Do not repeatedly access, download, or analyze the paper during implementation.
- Treat AGENTS.md as the primary source of truth.
- Document reasonable assumptions when implementation details are unclear.
- Only revisit the paper if explicitly requested by the user.

## Data
- Use `data/raw/spy_500_index.csv`: `DlyCalDt` and decimal daily total returns `DlyTotRet`.
- Training history starts in 1970; the evaluation covers 1990–2023.
- The supplied CRSP value-weighted S&P 500 universe returns proxy the paper's equity series.
- Use FRED `DTB3` daily 3-month Treasury bill rates throughout, including the 1970s. This is a discount-basis yield proxy for the paper's GFD data, with daily returns approximated as below.
- Forward-fill missing yields; never backfill.
- Asset return: `r_t = DlyTotRet_t` directly; do not percent-change the return column.
- Daily risk-free return: `rf_t = yield_(t-1) / 100 / 252`.
- Excess return: `x_t = r_t - rf_t`.
- `src/data_collector.py` collects only Treasury quotes into `data/raw/dtb3.csv`, with download provenance in `treasury_source.json`.
- `src/preprocessor.py` reads both local raw sources and writes `data/treasury/daily.csv` plus `sources.json`. Columns: `date`, `asset_return`, `treasury_yield_pct`, `lagged_treasury_yield_pct`, `cash_return`, `excess_return`.
- The supplied equity file stays unchanged; there is no equity downloader. Raw Treasury downloads are reused unless refreshed.

## Feature Engineering
Use three return-based features: ordinary downside deviation and two Sortino ratios.

Define:
- `EWM_h(v) = v.ewm(halflife=h, adjust=True).mean()`
- `DD_h = sqrt(EWM_h(min(x, 0)^2))`

Features:
1. Downside deviation: `DD_10` (column `downside_10`).
2. Short-term Sortino: `EWM_20(x) / DD_20` (column `sortino_20`).
3. Long-term Sortino: `EWM_60(x) / DD_60` (column `sortino_60`).

Initialize EWM features from past observations without an extra 252-session discard; remove undefined feature rows.
Use the square root for all three half-lives, including both Sortino denominators.
Do not log-transform the downside feature or either Sortino denominator. Zero downside produces undefined Sortino ratios; those rows are removed without adding an epsilon.
Do not introduce additional market features.

The downside and Sortino formulas follow the author's [feature engineering example](https://raw.githubusercontent.com/Yizhan-Oliver-Shu/jump-models/master/examples/nasdaq/feature.py). Keep the paper's three-feature subset above; the Nasdaq example uses nine features, adding EWM returns and log downside deviations at half-lives 5, 20 and 60.

## Statistical Jump Model (JM)
Use the author's existing Python library:

`pip install jumpmodels`

`from jumpmodels.jump import JumpModel`

Walk-forward procedure:
1. Use two discrete regimes and a rolling 3,000-trading-day training window.
2. Refit every six months (January and July).
3. Standardize all three features on the training window without outlier clipping. Freeze the scaler between refits. Keep source returns unchanged.
4. Use fixed seed 42 and monthly λ selection from `[0, 5, 15, 35, 70, 150]`, maximizing the past eight-year validation Sharpe after costs and the corresponding trading delay. This user-specified grid is fixed before evaluation and selected on past validation only; the paper’s exact CV grid is unpublished.
5. Label the regime with higher cumulative training excess returns as bull (0), and the other as bear (1).
6. Freeze model parameters and scaler between refits.
7. Perform daily inference using `predict_online()` on the trailing 3,000 feature observations. Retain only the latest predicted label.
8. Cache all out-of-sample regime signals.

Current experiment: pass `jump_penalty=lambda / 2` to `JumpModel`. The nominal λ grid stays `[0, 5, 15, 35, 70, 150]`, so the actual model penalties are `[0, 2.5, 7.5, 17.5, 35, 75]`. Selection records use nominal λ; refit audits also record `model_jump_penalty`. This is an experimental scaling, not a verified paper convention.

Replication assumptions: refit at the first January/July close, including that session; use fixed seed 42, EWM `adjust=True`, ordinary square-root downside deviation at half-life 10 and in both Sortino denominators, train-only standardization of all three features without outlier clipping. The paper does not disclose its exact CV grid, seed, semiannual calendar boundary or Treasury return-conversion implementation. Retain the documented lagged-yield approximation; do not claim exact numerical replication.

Initial validation is 1982–1989; out-of-sample testing is 1990–2023, with 408 monthly λ selections. Validation windows roll monthly throughout testing. Model parameters are refitted semiannually. Evaluate the paper’s 1-, 5- and 10-day execution delays using shifts of 2, 6 and 11, with matching validation delays for both the signal and λ. A close-t signal executes at close t+d and earns returns from t+d+1. Never use retrospectively decoded regimes as trading signals.

Run `notebooks/regime_allocation.ipynb` for data preparation, model fitting, regimes, delay comparisons and timing checks. Outputs remain in `data/results/`. To prepare data alone, run `python -m src.data_collector` followed by `python -m src.preprocessor` from the project root.

## DRL Environment
Use Gymnasium and Stable-Baselines3 DQN with a small MLP.

State:
- Three standardized JM features.
- Current online regime label.
- Current risky asset weight.
- Current portfolio drawdown.

Action space:
`[0.0, 0.25, 0.5, 0.75, 1.0]`

Remaining capital is allocated to cash.

Reward:
`net_portfolio_excess_return - 0.01 * drawdown^2`

Trading:
- Daily allocation decisions.
- Observe features at close t and execute at close t+1.
- New allocation earns the return dated t+2 (paper’s one-day execution delay).
- Initial portfolio establishment has zero cost and turnover. Subsequent risky-weight changes cost 10 bps per unit traded; a later Treasury-to-equity switch remains charged. Apply the same convention to validation and testing.
- Track actual portfolio wealth separately from reward.

## Planned DRL Experimental Setup
Chronological splits:
- Training: first valid JM signal through 2014.
- Validation: 2015–2018.
- Testing: 2019–2023.

Freeze DQN parameters before testing.
Continue scheduled JM refits using historical observations only.

Benchmarks:
1. Buy-and-hold SPY.
2. Original binary JM: bull=100%, bear=0%.
3. Fractional JM: bull=75%, bear=25%.
4. DQN fractional allocation.

Apply identical execution delays and transaction cost assumptions.

## Evaluation
Report:
- CAGR.
- Annualized volatility of daily net portfolio returns.
- Maximum drawdown from total portfolio wealth.
- Annualized Sharpe ratio using excess returns.
- Calmar ratio (annualized mean excess return divided by absolute maximum drawdown, following the paper).

Plot cumulative sums of daily excess returns, portfolio drawdowns and allocation history. Shade executed Treasury holding dates red. CAGR remains based on compounded total wealth. Omit the regime-at-close panel and GFC detail figure.

## Implementation Rules
- Avoid look-ahead bias and test-set tuning.
- Use identical evaluation dates across strategies.
- Keep code modular, concise, and reproducible.
- Use fixed random seeds.
- Use the user-supplied index returns and public Treasury rate data.
- Reuse cached data and regime signals.
- Do not implement existing libraries from scratch.
- Do not overengineer the project.
- Do not revisit the research paper during implementation.
