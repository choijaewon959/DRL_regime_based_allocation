# Learning equity exposure from a regime signal

## Research question

Can a DQN size S&P 500 exposure better than the binary jump-model rule after paying to trade? JM 0/1 holds 100% equity on a bull signal and Treasury bills on a bear signal. The DQN sees the same delayed signal and can hold intermediate weights. Buy-and-hold measures what leaving the market costs during rallies. [Experiment protocol](METHODOLOGY.md)

## One transition, from observation to reward

Let $r^E_t$ and $r^T_t$ be the equity and Treasury returns realized on session $t$, and $x_t=r^E_t-r^T_t$ the excess return. The weight $w_t$ held on session $t$ is chosen from signals observed two sessions earlier, the paper's one-day trading delay.

The observation for session $t$ has six inputs:

1. Three standardized features: the 10-session downside deviation and the 20- and 60-session Sortino ratios, all observed at close $t-2$.
2. The JM bull indicator $b_t\in\{0,1\}$ observed with the same delay. JM 0/1 holds $b_t$.
3. The previous weight $w_{t-1}$.
4. The portfolio drawdown after session $t-1$.

Each network standardizes the features with the mean and standard deviation of its own eight-year training window.

The two designs map the same five discrete actions to a weight differently.

| Action                                                              | 0    | 1     | 2   | 3     | 4    |
| ------------------------------------------------------------------- | ---- | ----- | --- | ----- | ---- |
| DQN: target weight $w_t$                                            | 0    | 0.25  | 0.5 | 0.75  | 1    |
| JM-adjusted DQN: $w_t=\mathrm{clip}(b_t+\delta,0,1)$ with $\delta=$ | −0.5 | −0.25 | 0   | +0.25 | +0.5 |

On a bull day the JM-adjusted DQN can hold 50%, 75% or 100%; on a bear day, 0%, 25% or 50%. Action 2 reproduces JM 0/1 exactly.

The portfolio return after costs, with cost rate $c=0.001$ per unit traded, is

$$
r^p_t=r^T_t+w_t x_t-c\,|w_t-w_{t-1}|.
$$

This is the accounting of the JM backtest: the weight is reset to its target every session, costs are charged on the change in target, and establishing the first position is free. Maintaining a fractional target requires rebalancing after market moves; those drift-related trades are omitted by this approximation.

The training reward, in percent, is

$$
R_t=100\,\big[w_t x_t-m\,c\,|w_t-w_{t-1}|\big],\qquad m=5.
$$

The training-cost multiplier $m$ makes each trade five times as expensive while the network learns. The backtest still charges the real cost $c$. The original agent traded the portfolio about seven times a year; a larger $m$ penalizes switching more strongly relative to expected return. This changes the learning objective rather than guaranteeing a particular policy or turnover. $m$ was chosen using 1990–2006 scores, and other training settings also changed. [Chronological split](METHODOLOGY.md#chronological-split)

For example, the JM-adjusted DQN holds 0% on a bear day and moves to 25% the next day, when equity returns 1% and bills 0.01%. The portfolio earns $0.0001+0.25\times0.0099-0.001\times0.25=0.2325\%$. The training reward is $100\,[0.25\times0.0099-5\times0.001\times0.25]=0.1225$.

## What the network learns

The network maps an observation to an estimated discounted value for each action. For a transition $(s,a,R,s')$ the target is $R+\gamma(1-d)\max_{a'}Q_{\bar\theta}(s',a')$ with $\gamma=0.99$, where $d$ marks true termination and $Q_{\bar\theta}$ is a target network copied from the online network every 1,000 environment steps. A Huber loss fits $Q_\theta(s,a)$ to this target on minibatches of 32 drawn from a 50,000-transition replay buffer, with one gradient update every four environment steps. Learning starts after 1,000 steps. Exploration is epsilon-greedy, decaying linearly from 1 to 0.05 over the first 25,000 of 100,000 steps. The network has two hidden layers of 32 ReLU units and learning rate $10^{-4}$. This is vanilla DQN, not Double DQN. [Stable-Baselines3 DQN](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html)

Each training episode starts in cash on a random date of the eight-year window and lasts 252 sessions. The windows overlap, so the network sees the same history many times with different actions. They are not independent market paths.

An episode ending before the training data ends is a time-limit truncation, and Stable-Baselines3 retains the bootstrap term. Reaching the end of the available training data is a true termination. The six inputs are an approximate state representation: they are not proven sufficient to make financial returns Markov. The agent's actions affect its holdings, costs and wealth, while the historical market path remains exogenous.

The deployed policy takes the highest-valued action every session. A fresh network replaces it every January and July.

## Interpreting the learned policy

Compare the DQNs with JM on the same dates, costs and Treasury income. Read Sharpe together with exposure, because holding less equity lowers both losses and gains. For the JM-adjusted DQN, the share of days with a nonzero adjustment shows how far it moves from JM. The return gap split by JM's regime shows where its difference from JM comes from. [Reading the results](METHODOLOGY.md#reading-the-results)
