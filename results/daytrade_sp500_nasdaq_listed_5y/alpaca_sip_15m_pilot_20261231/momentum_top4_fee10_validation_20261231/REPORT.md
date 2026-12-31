# 15-minute momentum baseline: validation screen

This fixed, no-training baseline ranked eligible pilot symbols by the
environment's causal 78-bar intraday momentum feature and held the top four
equally weighted. The 252-session validation block used 0.75 gross exposure,
10 bp per side, and the simulator's next-bar execution; it did not add the
RL screen's extra one-bar signal delay. The later test block was not loaded.

The baseline returned **-68.84%**, with **-5.74 Sharpe**, **-68.84% maximum
drawdown**, and **1,089.5 annualized turnover**. A 5,000-replicate moving
five-session block bootstrap gave a 95% Sharpe interval of **[-8.48, -3.65]**,
zero bootstrap samples with Sharpe at least 1.5, and zero with positive
terminal return. These results reject this baseline on validation; they do not
support paper strategy orders.

At zero fees, the identical signal still returned **-7.33%** with **-0.29
Sharpe** and **-12.74% maximum drawdown**. That diagnostic isolates the weak
gross signal from the additional damage caused by trading costs; zero-cost
execution is not a realistic scenario. Its five-session block-bootstrap
Sharpe interval was **[-1.89, 1.23]**, the bootstrap probability of Sharpe at
least 1.5 was **1.0%**, and the probability of positive terminal return was
**31.4%**.

The daily return series, per-bar actions, full metrics, and bootstrap evidence
are saved next to this report. The metrics JSON records the input data hash,
symbol roster, validation dates, and exact protocol.
