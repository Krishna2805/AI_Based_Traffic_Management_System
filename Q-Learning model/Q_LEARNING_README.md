# Q-Learning Traffic Signal Optimization

## What is This?

This module implements a **Tabular Q-Learning** reinforcement learning (RL) agent that controls the signals of a simulated 4-way intersection. At each 30-second phase it decides which road gets green. The environment is synthetic (Poisson arrivals) and is not connected to the YOLO detection module or the Pygame simulation.

---

## How Q-Learning Works

Q-Learning is a **model-free** reinforcement learning algorithm. The agent interacts with an environment in discrete time steps:

1. **Observe** the current state `s` (queue levels and current green road).
2. **Choose** an action `a` (which road gets green).
3. **Receive** a reward `r` (see [Reward Function](#reward-function)).
4. **Observe** the new state `s'`.
5. **Update** the Q-table using the **Bellman equation**:

```
Q(s, a) ← Q(s, a) + α × [r + γ × max_a' Q(s', a') - Q(s, a)]
```

Where:
- `α` (learning rate) = how quickly the agent updates its beliefs (default: 0.1)
- `γ` (discount factor) = how much the agent values future rewards vs. immediate (default: 0.95)
- `ε` (exploration rate) = probability of taking a random action instead of the learned best (starts at 1.0, decays to 0.01)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     TRAINING LOOP                               │
│                                                                 │
│   ┌───────────────────┐        ┌──────────────────────┐         │
│   │  QLearningAgent   │        │  TrafficIntersection │         │
│   │                   │ action │  Env                 │         │
│   │  ┌─────────────┐  ├───────►│                      │         │
│   │  │  Q-Table     │  │        │  - 4 road queues     │         │
│   │  │  1024 × 4    │  │ state, │  - Vehicle arrivals  │         │
│   │  │              │  │ reward │    (Poisson dist.)   │         │
│   │  │  s → best a  │  │◄───────┤  - Up to 5 cleared   │         │
│   │  └─────────────┘  │        │    per green phase   │         │
│   │                   │        │  - Red-time tracking │         │
│   │  epsilon-greedy   │        └──────────────────────┘         │
│   │  action selection │                                         │
│   └───────────────────┘                                         │
│                                                                 │
│   Repeat for 2000 episodes × 200 steps each                    │
└─────────────────────────────────────────────────────────────────┘
```

### State Space (1,024 states)

The state encodes 5 features:

| Feature | Values | Description |
|---|---|---|
| Road 1 queue level | 0-3 | empty / low / medium / high |
| Road 2 queue level | 0-3 | empty / low / medium / high |
| Road 3 queue level | 0-3 | empty / low / medium / high |
| Road 4 queue level | 0-3 | empty / low / medium / high |
| Current green phase | 0-3 | Which road currently has green |

Queue levels are discretized from raw vehicle counts:
- **Empty (0)**: 0 vehicles
- **Low (1)**: 1-3 vehicles
- **Medium (2)**: 4-8 vehicles
- **High (3)**: 9+ vehicles

Total: `4 × 4 × 4 × 4 × 4 = 1,024` unique states.

### Action Space (4 actions)

| Action | Meaning |
|---|---|
| 0 | Give green to Road 1 |
| 1 | Give green to Road 2 |
| 2 | Give green to Road 3 |
| 3 | Give green to Road 4 |

### Reward Function

```
reward = -(total_red_time / 100) - (total_queue / 10) - switch_penalty - (starvation_penalty / 100) + clearing_bonus
```

- **Total red time**: Sum over roads of the seconds since each road last had green (+30 s per red phase, reset to 0 on green).
- **Total queue**: Sum of vehicles waiting across all roads.
- **Switch penalty**: 2 points when the green moves to a different road.
- **Starvation penalty**: `(red_time − 120) × 2` for every road red for more than 120 s.
- **Clearing bonus**: 0.5 per vehicle cleared, plus 2.0 if the chosen road's queue before clearing was at least every other road's queue after this step's arrivals. The two queues are compared at slightly different moments, a quirk kept so the reward matches the one the bundled table was trained with.

**Known flaw:** the red times drive most of the reward but are not part of the state, so the agent cannot see what it is penalized for. It still beats round-robin on vehicle wait and throughput (below), but it scores worse than round-robin on its own reward. Two redesigns were tried to fix this; neither was adopted (see [Design History](#design-history)).

### Environment Dynamics

Each time step simulates a 30-second green phase:

1. **Vehicle clearing**: Up to 5 vehicles are cleared from the road that receives green.
2. **Vehicle arrivals**: New vehicles arrive on each road following a Poisson distribution with different rates per road (simulating asymmetric traffic):
   - Road 1: λ = 3.0 (busy road)
   - Road 2: λ = 1.0 (quiet road)
   - Road 3: λ = 2.5 (moderately busy)
   - Road 4: λ = 1.0 (quiet road)

   Total demand (7.5 vehicles/step) exceeds capacity (5 vehicles/step), so queues grow under any policy.
3. **Queue cap**: Maximum 20 vehicles per road; arrivals beyond that are dropped.
4. **Red time**: Red roads accumulate 30 seconds per step; the green road resets to 0.

---

## Results (bundled `q_table.npy`)

`python QLearning.py --demo-only` evaluates the bundled table on 30 seeds × 200 steps. Each seed fixes the initial queues and the full arrival schedule, and all policies face the same traffic.

| Policy | Avg wait (s) | Vehicles cleared | Avg queue | Longest red (s) |
|---|---:|---:|---:|---:|
| **Q-learning** | **270.2** | 964.7 | **43.4** | 358.0 |
| Round-robin | 302.3 | 892.7 | 45.0 | 90.0 |
| Longest-queue-first | 424.6 | 999.6 | 70.7 | 811.0 |

- **Avg wait** is the average wait of a served vehicle, from Little's law: 30 s × average queue ÷ vehicles cleared per step.
- **Dropped vehicles:** arrivals beyond the 20-vehicle cap leave the model and are not part of the wait. Per run that is 501 vehicles for the agent, 573 for round-robin and 437 for longest-queue-first, so the wait is an estimate for this capped model, not a measurement of real traffic.
- **Longest red** is the longest time any road waited for green in a seed, averaged over the 30 seeds.
- **Q-learning vs round-robin:** the agent has an 11 % lower average wait and clears 8 % more vehicles. Both hold on all 30 of 30 seeds.
- **Q-learning vs longest-queue-first:** that baseline clears more vehicles (999.6 vs 964.7) at a much higher average wait. The agent does not beat it on both metrics.
- **Fairness cost:** the agent's longest red time averages 358 s, against 90 s for round-robin.

The evaluation metrics and the win rule (lower mean wait and no lower mean throughput) were fixed before any redesign was trained.

---

## Design History

All rows use the same 30-seed × 200-step evaluation.

| Agent | State / reward | Avg wait (s) | Cleared | Longest red (s) | Outcome |
|---|---|---:|---:|---:|---|
| Original (shipped) | 1,024 states / red-time + queue + shaping terms | 270.2 | 964.7 | 358.0 | Beats round-robin on wait and throughput; reward uses red times the state cannot see |
| Queue-only | 1,024 states / −queue ÷ 10 | 230.3 | 905.7 | 2783.0 | Lowest wait, but starves quiet roads (red for up to 46 min); not shipped |
| Fairness-aware ([pre-registered](PREREG.md)) | 16,384 states (+ red ≥ 150 s flag per road) / −queue ÷ 10 − 2 × flagged roads | 311.9 | 859.8 | 654.0 | Failed all three pre-registered criteria; did not learn in 2000 episodes |
| Round-robin (baseline) | — | 302.3 | 892.7 | 90.0 | — |

The fairness-aware run was pre-registered with fixed pass criteria (lower wait than round-robin in ≥ 24/30 seeds, mean cleared ≥ round-robin, mean longest red ≤ 180 s) and trained exactly once. It failed, so the original design was kept.

---

## How to Run

### Prerequisites

Only requires `numpy` (already in the project's `requirements.txt`):
```bash
pip install numpy
```

### Training and Evaluation (Default)

```bash
cd "Q-Learning model/src"
python QLearning.py
```

This will:
1. Train the agent for 2,000 episodes (200 steps each); about 20 seconds on a laptop CPU.
2. Print progress every 100 episodes.
3. Save the trained Q-table to `q_table_trained.npy`. The bundled `q_table.npy` is not touched.
4. Run the 30-seed evaluation against round-robin and longest-queue-first.

Training is seeded (`--seed`, default 0), so the same settings produce the same table. The bundled table predates seeding and cannot be regenerated exactly. A seed-0 retrain gives a similar result: avg wait 267.1 s, 960.9 cleared, longest red 428.0 s.

### Custom Training

```bash
# Train with more episodes
python QLearning.py --episodes 5000

# Show per-episode training details
python QLearning.py --verbose

# Custom steps per episode
python QLearning.py --episodes 3000 --steps 300

# Shorter evaluation runs (steps per seed)
python QLearning.py --eval-steps 100

# Replace the bundled table
python QLearning.py --out q_table.npy
```

Counts must be at least 1, the seed must be between 0 and 2³² − 1, and `--out` must name a file in an existing folder; anything else is rejected with a usage error before training starts.

### Demo Only (Load Saved Model)

```bash
python QLearning.py --demo-only
```

Loads the bundled `q_table.npy` and runs the evaluation without retraining.

### Full Help

```bash
python QLearning.py --help
```

---

## Understanding the Output

### Training Output

```
Episode   100/2000  |  Reward:  -1700.3  |  Avg Queue:  48.2  |  ε: 0.7405  |  Best:  -1523.4
```

| Field | Meaning |
|---|---|
| Episode | Current episode / total episodes |
| Reward | Total reward accumulated this episode (higher = better, always negative) |
| Avg Queue | Average number of queued vehicles (all roads) this episode |
| ε (epsilon) | Current exploration rate (1.0 = fully random, 0.01 = mostly learned policy) |
| Best | Best single-episode reward seen so far |

### Convergence Summary

```
Avg reward (first 200 eps):  -1813.3
Avg reward (last 200 eps):   -1245.4
Improvement:                 +31.3%
```

A positive improvement percentage means the agent's reward improved over its early, mostly random behavior.

### Q-Table Analysis

```
States visited (|Q| > 0.1):  737 / 1024
Preferred action distribution:
  Road 1:  280 states ( 27.3%)
  Road 2:  255 states ( 24.9%)
  Road 3:  276 states ( 27.0%)
  Road 4:  213 states ( 20.8%)
```

This shows which road the agent would give green in each state, counted over all 1,024 states, including states it rarely visits.

### Evaluation Comparison

The evaluation prints the results table above, plus one line for each baseline saying whether the agent beats it on both mean wait and mean throughput.

---

## File Structure

```
Q-Learning model/
├── Q_LEARNING_README.md    # This documentation
├── PREREG.md               # Pre-registration and result of the fairness-aware experiment
└── src/
    ├── QLearning.py        # Main module (environment + agent + training + evaluation)
    └── q_table.npy         # Bundled trained Q-table (original design)
```

