# Pre-registration: fairness-aware Q-learning agent

Written 2026-11-21, before any code change or training for this experiment. Nothing below may be changed after training starts.

## Why

The queue-only agent (reward = −queued vehicles / 10) beats round-robin on average wait, but it leaves quiet roads on red for up to 2783 s. This experiment adds red-time information to the state and a fairness term to the reward.

## Design (fixed)

- **State:** the 4 queue bins per road (empty / 1–3 / 4–8 / 9+) as before, plus one **red-time flag per road** (0 if the road has been red for less than 150 s, 1 if 150 s or more), plus the current green road. That is 4⁴ × 2⁴ × 4 = **16,384 states**. Encoding: `((queue_code × 16) + flag_code) × 4 + green`.
- **Reward:** `−(total queued vehicles) / 10 − 2.0 × (number of roads red for 150 s or more)`, computed after the step, from the same quantities the next state shows.
- **Fairness threshold:** 150 s (5 consecutive red phases of 30 s). **Fairness weight:** 2.0 per flagged road per step.
- **Environment dynamics:** unchanged (arrival rates 3.0 / 1.0 / 2.5 / 1.0, up to 5 cleared per green, queue cap 20, 30 s phases).
- **Training:** unchanged hyperparameters: 2000 episodes × 200 steps, α = 0.1, γ = 0.95, ε from 1.0 decaying ×0.997 per episode to 0.01, Q initialised uniform in ±0.01, NumPy seed 0. **One training run.** No tuning and no second configuration. A later rerun of this exact configuration is allowed only to check reproducibility, and it must produce a byte-identical table.

## Evaluation (fixed)

The frozen harness `eval_frozen.py` (unchanged since it was written before the first redesign) runs 30 seeds × 200 steps with identical traffic per seed for every policy. Metrics: average wait of a served vehicle (Little's law), vehicles cleared, longest red time per seed.

## Pass criteria vs round-robin (all three required)

1. Lower average wait than round-robin in **at least 24 of 30** seeds.
2. Mean vehicles cleared **at least** round-robin's mean.
3. Mean (over seeds) of the per-seed longest red time **at most 180 s**.

## Outcome rule

- **Pass:** ship this agent (code and table) as the bundled `q_table.npy`.
- **Fail:** restore the original `q_table.npy` from git HEAD, restore the original reward with it (the state of this experiment is dropped too), ship that, and document this failed experiment.

## Result

(Filled in after the single training run. Everything above is unchanged.)

**FAILED all three criteria.** One training run, seed 0, 2000 episodes × 200 steps, about 20 s.

| Criterion | Required | Result | Pass? |
|---|---|---|---|
| Seeds with lower wait than round-robin | ≥ 24 / 30 | 8 / 30 | no |
| Mean vehicles cleared | ≥ 892.7 (round-robin) | 859.8 | no |
| Mean longest red time | ≤ 180 s | 654.0 s | no |

Full metrics: average wait 311.9 s (round-robin 302.3 s), average queue 44.7, 606.8 vehicles dropped at the queue cap (round-robin 573.2).

The training reward did not improve: the mean of the first 200 episodes was −1330.4 and of the last 200 was −1332.8. Only 2042 of the 16,384 states got non-trivial Q-values. With 16 times more states and the same 2000-episode budget, the agent did not learn a usable policy. Per the outcome rule, the original reward and the original `q_table.npy` (git blob `41d2a11`) were restored and shipped. More episodes or other weights were not tried, because that would be a second configuration.

Note on the harness: `eval_frozen.py` is the author's standalone evaluation script, kept outside this repository with its SHA-256 recorded before the first redesign. `evaluate()` in `src/QLearning.py` uses the same seeds, traffic and metrics, and reproduces its numbers exactly for every table reported here. So `python QLearning.py --demo-only` reproduces the shipped agent's row.
