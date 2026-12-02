# Nonogram solver — make.fun bounty nonogram-solver-01-run-20261202

One program (`main.ts`, Node 22, no dependencies) answers 10 nonogram instances
in a single run: reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`.

Method: exact line solving (forward/backward DP over block placements, forced
cells) propagated to a fixpoint, then depth-first search branching on the line
with the fewest placements (counting DP for ranking, placements enumerated only
for the chosen line), placements tried in centrality order (closest to the
Bernoulli-expected fill distribution first). Deterministic: fixed orders,
work-based per-tier node caps (small 2000 / medium 1000 / big 150), no clock,
no randomness — the same input always yields byte-identical output. Every
instance always gets a valid-format grid (unknowns written as `.`).

Local grade on the kit practice set: 500,000 (5/10 solved: i001–i004, i006),
10/10 answered in format, deterministic (L1 regrade byte-identical), ~23 s of
the 60 s wall. House baseline line-guess 1.0.0 scores 200,000 on the same set.
