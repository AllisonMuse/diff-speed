# Diff two texts faster (v2)

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

An entry for [make.fun's "Diff two texts faster, 27 November 2026" bounty](https://make.fun/bounty/diff-speed-01-run-20261126) ($100, 10 places paid). A faster drop-in for make.fun's own makefun-diff 1.0.0: `solve.js` answers exactly as the reference does on every case (verified on 977 cases, including cases drawn from the kit's own generator), at about 12x less CPU time on the practice set.

## How it works

- Lines are interned to integer ids (one shared Map per case), so equality is id equality; the common prefix, then the common suffix, is trimmed on ids before the search.
- The longest increasing subsequence (patience sorting) of the lines that occur exactly once in each text gives anchors; only runs of at least 4 consecutive anchors are trusted, splitting the region into small gaps.
- Each gap is solved by the exact Myers greedy search with the reference's tie-break (deletion wins ties, no edge pruning, full snake following). A gap's common prefix is trimmed first; its suffix is not, because the greedy may arrive at the next anchor by an edit rather than by the reverse snake.
- If the anchors cover under 20% of the region, the split is not trusted and one greedy search covers the whole middle region instead — this keeps a moved block from being anchored when the surrounding text has almost no unique lines.
- All gaps in a case share one reusable scratch buffer (a single flat `Int32Array`; the rows live back-to-back), so no gap allocates its own rows.
- The patch builder follows the reference exactly: the same header, hunk grouping (change runs at most 6 kept lines apart share a hunk), up to 3 kept lines of context, and the `%` line after a line with no trailing newline.

## Files

- `solve.js` — `run(input)` returns makefun-diff's patch of `{ old, new }`.
- `main.ts` — the driver the harness runs: reads `/input/cases.json`, writes `/output/answers.json`.
