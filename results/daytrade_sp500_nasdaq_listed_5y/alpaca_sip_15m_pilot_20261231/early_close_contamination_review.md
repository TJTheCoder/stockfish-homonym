# Early-close session boundary review — 2026-12-31

The initial 15-minute aggregate used a fixed 16:00 cutoff. The Alpaca minute
feed contains bars after the official close on early-close dates, so that
aggregate included some after-hours observations. I stopped the first two RL
workers as soon as the short-session bar counts exposed the issue. Their runs
produced no validation metrics and were not used.

The first fixed-factor replay also used the contaminated aggregate. Its
reported returns and Sharpes are retained in the adjacent
`invalid_earlyclose_*` artifacts only to document the rejected run; they are
not valid performance evidence and are excluded from every strategy decision.

I fetched Alpaca's official session calendar for all 1,258 dates in the
sample, including 11 early closes. The corrected aggregate keeps only minute
bars from 09:30 up to, but not including, each calendar close. This removed
33,799 observations outside official sessions. The corrected 15-minute panel
has 488,640 bars across 15 symbols and 1,258 sessions; every symbol-session
has exactly 26 bars on a regular day and 14 bars on each early-close day.
`load_intraday_bars` reported zero invalid, nonpositive, impossible-OHLC,
duplicate, or out-of-session rows. Only the corrected panel is used by the
subsequent RL screen.
