"""Replay and recovery of accumulation trees, device-free.

`replay` evaluates a tree on samples in a `Model` whose input, arithmetic, storage and output dtypes are named
apart. `replay_exact` is the binary64 oracle that uses rational arithmetic. `recover` compares every unordered tree over
n leaves (n at most `MAX_LEAVES`) against observed outputs and reports a `RecoveryStatus` instead of a guess. `moments`
and `forecast_bound` give the empirical error over shared samples and the labeled model forecast. `decompose` splits an
observed error into the tree's rounding and the gap the observation leaves. `exact_moments` is the exact route: binary64
over positive integer samples, where every error is an exact integer, and any other input is refused by name.
"""
