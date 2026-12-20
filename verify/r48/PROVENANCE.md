# verify/r48 (review 28)

- `r28_tail_original.py`: unmodified copy of `r28_tail.py` from an AI-generated referee-style critique
  of the 2026-12-13 draft (interval diagnostics for Corollary 5(a) and the y-speed containment of the
  causal diamonds at y > 0.68 r(p)). It reads `verify/r40/recheck_v10.log` from the 2026-12-13d snapshot zip,
  pinned by the zip's SHA-256.
- `r28_tail_local.py`: the same script with only the input changed: it reads `verify/r40/recheck_v10.log`
  of this code release directly, pinned by that file's SHA-256 (da80a198...). Run
  `python -I verify/r48/r28_tail_local.py`. Output `r28_tail_local.log`; identical to the original run on the zip
  (4 checks, 0 fails; y_test 0.77991, 0.68029, 0.77312, 0.80617, all > 0.68).
- `table_pairs_even.py`: `verify/r45/table_pairs.py` with the even lapse bump
  N = 1 + A[exp(-(r-1)^2/0.09) + exp(-(r+1)^2/0.09)] of Fig. 1 and Table III (r44-r47 used the single term,
  which is not smooth at the origin). Default: the eight lapse rows. Output `table_pairs_even.json/.log`:
  same selected pairs and the same values in all digits as `verify/r45/table_pairs.json`.
