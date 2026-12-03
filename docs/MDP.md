# Learning fractional exposure from a regime signal

## Research question

Does a learned position size add value after paying to trade? Buy-and-hold measures the cost of leaving the market during rallies. The binary jump-model rule measures the value of following a persistent regime signal. The five-level smoothing rule buys the trailing ten-session average of bull labels, rounded to the nearest quarter. Comparing DQN with that last rule tests whether a learned policy does more than trade gradually. All four strategies can earn the domestic bill yield.

Shu, Yu and Mulvey run a binary allocation rule independently in the United States, Germany and Japan. This extension retains that country-by-country design, fixes the jump penalty at 50 and replaces the position-sizing decision with control over five exposures. The shorter Bloomberg histories, fixed penalty and additional DRL training split give this project a different evaluation period. [Original study, sections 2–4](https://arxiv.org/html/2402.05272)

## One transition, from observation to reward

Let \(r^e_{t+1}\) and \(r^f_{t+1}\) be the index and bill returns earned from close \(t\) to close \(t+1\). The default execution assumption allows one full session between a market signal and a trade. At close \(t\) the policy receives market indicators from close \(t-1\), the current portfolio drawdown, and the equity weight that has drifted since yesterday's rebalance. It chooses a target \(w_t\in\{0,0.25,0.5,0.75,1\}\). The first return affected by this decision is dated \(t+1\).

The market indicators summarize past excess returns. Downside deviation at half-life \(h\) is the square root of the exponentially weighted average of squared negative returns, with upside observations contributing zero. The implemented risk feature is the logarithm of the 10-session downside deviation. Each Sortino feature divides the exponentially weighted mean by downside deviation at the same half-life, 20 or 60 sessions. The first 120 observations provide warm-up. A two-state jump model uses 3,000 past feature rows at each semiannual refit. Its online state estimate uses only observations through the signal date. An allocation network uses a separate feature scaler fitted on its training split.

Write \(u_t\) for the pre-trade equity weight. One-way turnover is \(q_t=|w_t-u_t|\), with cost rate \(c=0.001\). Let \(g_{t+1}\) denote the gross portfolio return before fees:

$$
g_{t+1}=w_t r^e_{t+1}+(1-w_t)r^f_{t+1},\qquad
1+r^p_{t+1}=(1-cq_t)(1+g_{t+1}).
$$

Wealth compounds at the net return \(r^p\). The new pre-trade weight is \(u_{t+1}=w_t(1+r^e_{t+1})/(1+g_{t+1})\). Daily rebalancing can therefore generate turnover even when two consecutive target weights are equal. The execution model treats index exposure as divisible and charges a proportional fee on the change in exposure. It abstracts from taxes, bid–ask variation and market impact.

For example, start with $100 in cash, buy 25% equity, then observe +4% on equity and +0.1% on bills. The fee consumes $0.025, leaving $99.975 invested. Before the next trade wealth is $101.04973125. Net return is 1.04973125%, and net excess return is 0.94973125%. That distinction also matters at zero exposure, where a cash portfolio must earn exactly zero excess.

Let \(D_t=1-V_t/\max_{s\leq t}V_s\), including starting wealth in the peak. The training signal is

$$
R_{t+1}=100\big[r^p_{t+1}-r^f_{t+1}
-\kappa\max(D_{t+1}-D_t,0)\big].
$$

The positive-part term charges losses that increase drawdown. Recovering from an existing drawdown incurs no further penalty for that day. The reported equity curve compounds actual net returns. Subtracting the penalty from reported wealth would misstate what an investor earned. Portfolio state makes these accounting consequences observable. A handful of features cannot establish that the historical market itself is Markov.

## What the network learns

The network maps one observation to an estimated discounted value for each of the five exposures. For a transition \((s,a,R,s')\), the one-step DQN target is \(R+\gamma\max_{a'}Q_{\bar\theta}(s',a')\) for a continuing state. The target network is held fixed between updates. A Huber loss measures the difference between this target and \(Q_\theta(s,a)\). During training, epsilon-greedy exploration supplies alternative decisions and a replay buffer supplies minibatches. At evaluation, the policy takes the highest-valued action deterministically. A poor daily return can still be consistent with a good decision if its long-run expected value was favorable. [Stable-Baselines3 DQN](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html)

The fixed design uses two hidden layers of 64 units, a 50,000-transition buffer, learning rate \(10^{-4}\), discount 0.99 and 200,000 interaction steps per full run. Episodes begin in cash on a random training date and last 252 trading sessions. Episode truncation limits the sampling window. The economic problem continues beyond that artificial boundary. Overlapping windows let the policy explore different actions on the same history, but they do not create independent market paths.

## Selection and interpretation

1. Train the full-state policy separately for each prespecified drawdown penalty. Evaluate checkpoints on the chronological validation period using annualized **net excess Sharpe**, a common economic score across reward definitions.
2. Select the penalty with the highest median validation Sharpe across the requested seeds. A single-seed reproduction uses that seed's score. The feature-only, label-only and feature-plus-label experiments use the selected penalty; comparing them with full state tests which information changes the policy.
3. Freeze the choices before examining holdout results. Evaluate buy-and-hold, the binary rule, fractional smoothing and every learned policy on the same realized dates within each market. Interpret international results in local currencies. Differences also reflect market history and the smaller amount of locally available training data.
4. Read the equity and allocation plots together. A smaller drawdown accompanied by persistently low exposure may reflect less equity risk overall. Compare average exposure, turnover, annualized volatility, total return and excess Sharpe before attributing a result to timing skill. Sparse heatmap cells contain little evidence about the policy.

A fixed seed reproduces one optimization trajectory in a pinned environment. Across-seed dispersion measures sensitivity to initialization, exploration and replay sampling conditional on the observed history. It does not estimate uncertainty about future crashes. Three countries add evidence about portability, while their overlapping market cycles limit the independence of that evidence.
