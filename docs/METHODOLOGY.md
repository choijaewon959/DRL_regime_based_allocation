# Walk-forward experiment protocol

The experiment asks whether a DQN can size S&P 500 exposure better than the binary jump-model rule (JM 0/1) of Shu, Yu and Mulvey after trading costs. It follows the paper's U.S. setting: a 1990–2023 out-of-sample period, a one-day trading delay, 10 bp one-way costs and Treasury bills as the alternative asset. [Original study](https://arxiv.org/html/2402.05272)

The study is U.S.-only. The paper also tests the DAX and Nikkei 225, but the committed Bloomberg histories for those indices start in 2002. The paper's method needs 20 years of history before its first test year: a 3,000-session training window and eight years of validation. The DAX and Nikkei snapshots stay in `data/bloomberg/` for data preparation and checks.

## Signals and execution

The equity input is Bloomberg SPXT, joined to Bloomberg SPX gross total returns before September 1989. Cash earns the previous session's three-month Treasury yield divided by 252. [Data dictionary](../data/README.md)

From daily log excess returns, compute the exponentially weighted downside deviation with a 10-session half-life and exponentially weighted Sortino ratios with 20- and 60-session half-lives. Every January and July, fit the official two-state `jumpmodels` estimator on 3,000 feature rows ending at that session's close, standardized on that window. Between refits, infer the current regime online. The state with the higher cumulative training excess return is the bull state. [Walk-forward code](../src/walk_forward.py)

At the start of each month, score every jump penalty λ in {0, 5, 15, 35, 70, 150} on the previous eight years of online signals. The validation score is the JM 0/1 strategy's Sharpe ratio after costs. The month uses the λ with the highest score. The paper does not publish its grid, so this grid is the project's choice.

A signal observed at close t is traded at close t+1 and first earns the return of session t+2. The DQN observes the same delayed signals as JM.

## Strategies

| Strategy        | Equity weight                                                                                     |
| --------------- | ------------------------------------------------------------------------------------------------- |
| Buy and hold    | 100% throughout.                                                                                  |
| JM 0/1          | 100% on a bull signal, 0% on a bear signal.                                                       |
| DQN             | The network's choice from 0%, 25%, 50%, 75% and 100%.                                             |
| JM-adjusted DQN | The JM weight plus the network's adjustment from −50%, −25%, 0, +25% and +50%, clipped to 0–100%. |

All strategies pay 10 bp per unit of weight traded, earn the Treasury return on the remainder and carry wealth across the whole period. Establishing the first position is free, as in the JM backtest. [MDP, reward and DQN update](MDP.md)

## DQN walk-forward

On each JM refit date, train a fresh network on the preceding eight years and use it for the next six months. The first network trains on 1982–1989 and the last on 2015–2023, 68 networks per run. A network first earns returns two sessions after its refit, the same delay as the JM signal. Features are standardized on each training window. Holdings, wealth and drawdown carry across refits, and a weight change at a refit pays costs.

Training labels come from the JM path that was actually traded. Before 1990 no monthly λ selection exists yet, so those training rows use the online labels of the λ selected at the refit. Each network trains for 100,000 steps on random 252-session episodes and is used as trained. No checkpoint is chosen on any later return.

## Chronological split

| Period    | Role                                                                         |
| --------- | ---------------------------------------------------------------------------- |
| 1990–2006 | Design. The training-cost multiplier and the action design were chosen here. |
| 2007–2023 | Confirmation. Reported, not used for any choice.                             |
| 1990–2023 | Comparison with the paper's Table 4.                                         |

Each period restarts wealth and drawdown at its first session. The DQN is trained in the same walk-forward way in every period; the split governs only which returns may inform a design choice.

Two choices were made on 1990–2006.

- **Training-cost multiplier.** The training reward charges five times the real cost per unit traded. Multipliers 1, 2, 3 and 5 were compared on 1990–2006, and 5 had the highest Sharpe and the lowest turnover.
- **Action design.** The JM-adjusted design had a higher 1990–2006 Sharpe than the weight design over three seeds.

The training setup also changed: fits increased from 20,000 to 100,000 steps, target-network updates increased from every 10,000 to every 1,000 steps, learning starts moved from 100 to 1,000 steps, and the exploration fraction increased from 0.1 to 0.25. Two target updates were a training limitation, not an implementation error. Comparing the original and final agents does not isolate the effect of the training-cost multiplier.

The research runs behind these choices also computed 2007–2023 results, so the confirmation period is not untouched. The choices themselves used 1990–2006 scores, but prior exposure prevents treating the later period as an independent confirmatory test. "Confirmation" below names the later reporting period; the overall study is exploratory.

## Seeds and statistics

Every design runs with seeds 0 to 4, fixed before the runs. Tables report the seed mean of each metric and the lowest and highest seed Sharpe. Charts show seed 0.

For each design and period, the test statistic is the seed-mean Sharpe minus JM's Sharpe. A circular block bootstrap with 63-session blocks and 2,000 draws resamples dates jointly for JM and every seed. The two-sided p-value is the share of centered draws at least as far from zero as the observed difference. [Study code](../src/walk_forward_dqn_seeds.py)

## Reading the results

Sharpe is the annualized mean daily net excess return divided by annualized standard deviation of daily net portfolio returns, with 252 sessions a year. The bootstrap uses this same convention and resamples cash returns jointly with strategy returns. Turnover measures changes in target equity weights per year; 1.0 means changes totaling one portfolio value. This accounting omits trades needed to offset weight drift while maintaining an unchanged fractional target. Read Sharpe together with volatility, drawdown and mean equity weight. Lower exposure alone reduces losses and gains.

To show what each DQN learned, the study reports how often its weight differs from JM's, separately on bull and bear days. It also splits the DQN's annual return gap against JM into the part earned on bull days and the part earned on bear days. The two parts sum to the whole gap.

Five seeds show how much training randomness moves a result. They do not make the 34 years of history more than one sample, and the bootstrap p-values do not correct for the number of designs tried during research.
