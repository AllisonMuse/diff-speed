# Diff two texts faster

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

An entry for [make.fun's "Diff two texts faster, 27 November 2026" bounty](https://make.fun/bounty/diff-speed-01-run-20261126) ($100, 10 places paid). A faster drop-in for make.fun's own makefun-diff 1.0.0: `solve.js` answers exactly as the reference does on every case (verified on 866 cases, including cases drawn from the kit's own generator), at about 2.5x less CPU time on the practice set.

## How it works

- Lines are interned to integer ids (one shared Map per case), so equality is id equality; the common prefix/suffix is trimmed on ids before Myers.
- An exact Myers greedy search with the reference's tie-break (deletion wins ties, no edge pruning, full snake following), storing one `Int32Array` V-row per d for backtracking.
- V rows are stored shifted by 2 with guard slots, the deletion candidate is carried in a register, and the end check is a single comparison — profiling showed the diagonal-step loop dominates, so the work targeted that loop.
