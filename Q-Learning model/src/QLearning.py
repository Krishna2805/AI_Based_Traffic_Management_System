"""
Q-Learning Traffic Signal Optimization
=======================================
A Tabular Q-Learning reinforcement learning agent that learns to control
traffic signals at a 4-way intersection to minimize the number of queued vehicles
(and therefore vehicle waiting time).

The agent observes discretized queue levels on each road and the current green
phase, then decides which road should receive the next green signal.

Usage:
    python QLearning.py                    # Train (writes q_table_trained.npy) and evaluate
    python QLearning.py --episodes 5000    # Custom episode count
    python QLearning.py --demo-only        # Load bundled q_table.npy, evaluate only
    python QLearning.py --verbose          # Show detailed training progress

Author: AI-Based Traffic Management System Project
"""

import numpy as np
import argparse
import os
import sys

# Fix Windows console encoding for Unicode output
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

NUM_ROADS = 4
QUEUE_BINS = 4          # Discretization levels: empty(0), low(1), medium(2), high(3)
QUEUE_BIN_EDGES = [0, 3, 8]  # Thresholds: 0=empty, 1-3=low, 4-8=medium, 9+=high

# Environment parameters
GREEN_DURATION = 30         # seconds per green phase
VEHICLES_CLEARED_PER_GREEN = 5  # max vehicles cleared during one green phase
MAX_QUEUE_SIZE = 20         # cap on vehicles queued per road
STARVATION_THRESHOLD = 120  # seconds before starvation penalty kicks in
SWITCH_PENALTY = 2          # penalty for switching to a different road

# Arrival rates (Poisson lambda per road per step) — highly asymmetric to simulate
# realistic traffic where some roads are much busier than others.
# Total avg arrivals (~7.5/step) slightly exceeds clearing rate (5/step),
# forcing the agent to learn prioritization rather than cycling blindly.
DEFAULT_ARRIVAL_RATES = [3.0, 1.0, 2.5, 1.0]  # Roads 0-3

# Q-Learning hyperparameters (defaults, overridable via CLI)
DEFAULT_EPISODES = 2000
DEFAULT_STEPS_PER_EPISODE = 200
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_DISCOUNT_FACTOR = 0.95
DEFAULT_EXPLORATION_START = 1.0
DEFAULT_EXPLORATION_MIN = 0.01
DEFAULT_EXPLORATION_DECAY = 0.997

# File paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
Q_TABLE_PATH = os.path.join(SCRIPT_DIR, "q_table.npy")                  # bundled table (--demo-only)
TRAINED_Q_TABLE_PATH = os.path.join(SCRIPT_DIR, "q_table_trained.npy")  # default training output


# ─────────────────────────────────────────────────────────────────────────────
# TRAFFIC INTERSECTION ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────

class TrafficIntersectionEnv:
    """
    Simulates a 4-way traffic intersection environment for RL training.

    State Space:
        (queue_level_road0, queue_level_road1, queue_level_road2, queue_level_road3, current_green)
        Each queue_level ∈ {0, 1, 2, 3} (empty/low/medium/high)
        current_green ∈ {0, 1, 2, 3} (which road has the green signal)
        Total states = 4^4 × 4 = 1,024

    Action Space:
        4 actions — give green to road 0, 1, 2, or 3.

    Reward (original design, kept with the bundled table):
        -(sum of per-road red times / 100) - (total queue / 10) - switch penalty
        - starvation penalty / 100 + clearing bonus.
        The red times are not part of the state; see Q_LEARNING_README.md
        ("Design history") for why the two redesigns tried were not adopted.
    """

    def __init__(self, arrival_rates=None):
        self.arrival_rates = arrival_rates or DEFAULT_ARRIVAL_RATES
        self.num_roads = NUM_ROADS
        self.reset()

    def reset(self):
        """Reset the environment to initial conditions."""
        # Vehicle queues: actual count of waiting vehicles per road
        self.queues = np.random.randint(0, 8, size=self.num_roads).astype(float)
        # Seconds since each road last had green
        self.waiting_times = np.zeros(self.num_roads)
        # Current green signal
        self.current_green = np.random.randint(0, self.num_roads)
        return self._get_state()

    def _discretize_queue(self, queue_size):
        """Convert raw vehicle count to a discrete bin index (0-3)."""
        queue_size = int(queue_size)
        if queue_size <= QUEUE_BIN_EDGES[0]:
            return 0  # empty
        elif queue_size <= QUEUE_BIN_EDGES[1]:
            return 1  # low
        elif queue_size <= QUEUE_BIN_EDGES[2]:
            return 2  # medium
        else:
            return 3  # high

    def _get_state(self):
        """Encode the current environment state as a single integer index."""
        # Encode as a single integer: b0 * 256 + b1 * 64 + b2 * 16 + b3 * 4 + green
        state = 0
        for q in self.queues:
            state = state * QUEUE_BINS + self._discretize_queue(q)
        return state * self.num_roads + self.current_green

    @staticmethod
    def state_space_size():
        """Total number of possible states."""
        return (QUEUE_BINS ** NUM_ROADS) * NUM_ROADS  # 4^4 * 4 = 1024

    @staticmethod
    def action_space_size():
        """Total number of possible actions."""
        return NUM_ROADS  # 4

    def step(self, action, arrivals=None):
        """
        Execute one time step in the environment.

        Args:
            action (int): Road index (0-3) to assign green signal.
            arrivals (array-like, optional): Pre-generated arrival counts per road.
                If None, arrivals are sampled from Poisson distribution.
                Used for fair evaluation comparisons.

        Returns:
            next_state (int): New state index after the step.
            reward (float): Reward received for this step.
            info (dict): Diagnostic information for logging.
        """
        # ── 1. Signal switching penalty ──
        switch_cost = SWITCH_PENALTY if action != self.current_green else 0
        self.current_green = action

        # ── 2. Clear vehicles from the green road ──
        pre_clear_queue = self.queues[action]
        cleared = min(self.queues[action], VEHICLES_CLEARED_PER_GREEN)
        self.queues[action] = max(0, self.queues[action] - cleared)

        # ── 3. New vehicle arrivals ──
        if arrivals is not None:
            # Use pre-generated arrivals for deterministic evaluation
            for i in range(self.num_roads):
                self.queues[i] = min(self.queues[i] + arrivals[i], MAX_QUEUE_SIZE)
        else:
            # Sample from Poisson distribution (used during training)
            for i in range(self.num_roads):
                arr = np.random.poisson(self.arrival_rates[i])
                self.queues[i] = min(self.queues[i] + arr, MAX_QUEUE_SIZE)

        # ── 4. Time since green: green road resets, red roads +30 s ──
        for i in range(self.num_roads):
            self.waiting_times[i] = 0 if i == action else self.waiting_times[i] + GREEN_DURATION

        # ── 5. Reward (original design) ──
        total_queue = np.sum(self.queues)
        starvation_penalty = np.sum(np.maximum(0, self.waiting_times - STARVATION_THRESHOLD) * 2)
        reward = (-(np.sum(self.waiting_times) / 100.0) - (total_queue / 10.0)
                  - switch_cost - starvation_penalty / 100.0)
        # Clearing bonus: 0.5 per vehicle cleared, +2 if the chosen road had the longest queue
        reward += cleared * 0.5
        if pre_clear_queue >= max(self.queues[j] for j in range(self.num_roads) if j != action):
            reward += 2.0

        next_state = self._get_state()

        info = {
            'queues': self.queues.copy(),
            'waiting_times': self.waiting_times.copy(),
            'cleared': cleared,
            'action': action,
            'total_queue': total_queue,
        }

        return next_state, reward, info


# ─────────────────────────────────────────────────────────────────────────────
# Q-LEARNING AGENT
# ─────────────────────────────────────────────────────────────────────────────

class QLearningAgent:
    """
    Tabular Q-Learning agent with epsilon-greedy exploration.

    The agent maintains a Q-table mapping (state, action) pairs to expected
    future rewards, and updates it using the Bellman equation:

        Q(s, a) ← Q(s, a) + α × [r + γ × max_a' Q(s', a') - Q(s, a)]
    """

    def __init__(self, state_size, action_size, learning_rate=DEFAULT_LEARNING_RATE,
                 discount_factor=DEFAULT_DISCOUNT_FACTOR,
                 exploration_rate=DEFAULT_EXPLORATION_START,
                 exploration_min=DEFAULT_EXPLORATION_MIN,
                 exploration_decay=DEFAULT_EXPLORATION_DECAY):
        self.state_size = state_size
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_min = exploration_min
        self.epsilon_decay = exploration_decay

        # Initialize Q-table with small random values to break ties
        self.q_table = np.random.uniform(low=-0.01, high=0.01,
                                          size=(state_size, action_size))

    def choose_action(self, state):
        """Select action using epsilon-greedy policy."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(0, self.action_size)  # Explore
        else:
            return np.argmax(self.q_table[state])  # Exploit

    def learn(self, state, action, reward, next_state):
        """Update Q-table using the Bellman equation."""
        best_next = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error

    def decay_exploration(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path=TRAINED_Q_TABLE_PATH):
        """Save trained Q-table to disk."""
        np.save(path, self.q_table)
        print(f"  Q-table saved to: {path}")

    def load(self, path=Q_TABLE_PATH):
        """Load a pre-trained Q-table from disk."""
        if not os.path.exists(path):
            print(f"  Error: No saved Q-table found at {path}")
            return False
        self.q_table = np.load(path)
        self.epsilon = 0.0  # No exploration when using saved model
        print(f"  Q-table loaded from: {path}")
        return True


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train(episodes=DEFAULT_EPISODES, steps_per_episode=DEFAULT_STEPS_PER_EPISODE,
          verbose=False, out_path=TRAINED_Q_TABLE_PATH, seed=0):
    """
    Train the Q-Learning agent on the traffic intersection environment.

    Args:
        episodes: Number of training episodes.
        steps_per_episode: Steps per episode.
        verbose: If True, print per-episode details.
        out_path: Where to save the trained Q-table.
        seed: NumPy random seed (same seed -> same Q-table).

    Returns:
        agent: The trained QLearningAgent.
        reward_history: List of total rewards per episode.
    """
    np.random.seed(seed)
    env = TrafficIntersectionEnv()
    agent = QLearningAgent(
        state_size=TrafficIntersectionEnv.state_space_size(),
        action_size=TrafficIntersectionEnv.action_space_size(),
    )

    reward_history = []
    best_reward = float('-inf')

    print("=" * 65)
    print("  Q-LEARNING TRAFFIC SIGNAL OPTIMIZATION — TRAINING")
    print("=" * 65)
    print(f"  Episodes:        {episodes}")
    print(f"  Steps/Episode:   {steps_per_episode}")
    print(f"  State Space:     {agent.state_size} states")
    print(f"  Action Space:    {agent.action_size} actions")
    print(f"  Learning Rate:   {agent.lr}")
    print(f"  Discount Factor: {agent.gamma}")
    print(f"  Exploration:     {agent.epsilon:.2f} → {agent.epsilon_min}")
    print("=" * 65)
    print()

    log_interval = max(1, episodes // 20)  # Print ~20 progress lines

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        total_queue = 0

        for step in range(steps_per_episode):
            action = agent.choose_action(state)
            next_state, reward, info = env.step(action)
            agent.learn(state, action, reward, next_state)
            state = next_state
            total_reward += reward
            total_queue += info['total_queue']

        agent.decay_exploration()
        avg_queue = total_queue / steps_per_episode
        reward_history.append(total_reward)

        if total_reward > best_reward:
            best_reward = total_reward

        if verbose or (episode + 1) % log_interval == 0 or episode == 0:
            print(f"  Episode {episode+1:>5}/{episodes}  |  "
                  f"Reward: {total_reward:>8.1f}  |  "
                  f"Avg Queue: {avg_queue:>5.1f}  |  "
                  f"ε: {agent.epsilon:.4f}  |  "
                  f"Best: {best_reward:>8.1f}")

    print()
    print("  Training complete!")
    print(f"  Final exploration rate: {agent.epsilon:.4f}")
    print(f"  Best episode reward:   {best_reward:.1f}")

    # Show convergence: compare first 10% vs last 10%
    window = max(1, episodes // 10)
    early_avg = np.mean(reward_history[:window])
    late_avg = np.mean(reward_history[-window:])
    improvement = ((late_avg - early_avg) / abs(early_avg)) * 100 if early_avg != 0 else 0
    print(f"  Avg reward (first {window} eps):  {early_avg:.1f}")
    print(f"  Avg reward (last {window} eps):   {late_avg:.1f}")
    print(f"  Improvement:                 {improvement:+.1f}%")
    print()

    agent.save(out_path)
    return agent, reward_history


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def run_policy(policy, initial_queues, initial_green, schedule):
    """Run one policy on a fixed arrival schedule.

    Returns (avg_wait_s, vehicles_cleared, avg_queue, max_red_s), where avg_wait_s
    is the average wait of a served vehicle by Little's law: queue length divided by
    service rate, times the 30 s phase length.
    """
    env = TrafficIntersectionEnv()
    env.queues, env.current_green = initial_queues.copy(), initial_green
    env.waiting_times = np.zeros(NUM_ROADS)
    cleared = queue_sum = max_red = 0.0
    for t, arrivals in enumerate(schedule):
        _, _, info = env.step(policy(t, env), arrivals=arrivals)
        cleared += info['cleared']
        queue_sum += info['total_queue']
        max_red = max(max_red, info['waiting_times'].max())
    steps = len(schedule)
    avg_queue = queue_sum / steps
    avg_wait = GREEN_DURATION * avg_queue / (cleared / steps) if cleared else float('inf')
    return avg_wait, cleared, avg_queue, max_red


def evaluate(agent, num_steps=200, num_seeds=30):
    """
    Compare the greedy agent with round-robin and longest-queue-first baselines.

    Seed s (0..num_seeds-1) fixes the initial queues, initial green and the full
    arrival schedule, and every policy faces exactly that traffic.
    """
    print()
    print("=" * 65)
    print(f"  EVALUATION — {num_seeds} seeds x {num_steps} steps, identical traffic per seed")
    print("=" * 65)

    policies = {
        'Q-learning': lambda t, env: int(np.argmax(agent.q_table[env._get_state()])),
        'Round-robin': lambda t, env: t % NUM_ROADS,
        'Longest-queue-first': lambda t, env: int(np.argmax(env.queues)),
    }
    results = {name: [] for name in policies}
    for seed in range(num_seeds):
        np.random.seed(seed)
        initial_queues = np.random.randint(0, 8, size=NUM_ROADS).astype(float)
        initial_green = np.random.randint(0, NUM_ROADS)
        schedule = [[np.random.poisson(DEFAULT_ARRIVAL_RATES[i]) for i in range(NUM_ROADS)]
                    for _ in range(num_steps)]
        for name, policy in policies.items():
            results[name].append(run_policy(policy, initial_queues, initial_green, schedule))

    print()
    print(f"  {'Policy':<20} {'Avg wait (s)':>12} {'Cleared':>9} {'Avg queue':>10} {'Max red (s)':>12}")
    for name, rows in results.items():
        m = np.mean(rows, axis=0)
        print(f"  {name:<20} {m[0]:>12.1f} {m[1]:>9.1f} {m[2]:>10.1f} {m[3]:>12.1f}")

    rl = np.array(results['Q-learning'])
    for base in ('Round-robin', 'Longest-queue-first'):
        b = np.array(results[base])
        wins = int(np.sum((rl[:, 0] < b[:, 0]) & (rl[:, 1] >= b[:, 1])))
        better = rl[:, 0].mean() < b[:, 0].mean() and rl[:, 1].mean() >= b[:, 1].mean()
        verdict = "[OK] agent beats" if better else "[!!] agent does NOT beat"
        print(f"\n  {verdict} {base} on mean wait and throughput "
              f"(lower wait and >= cleared in {wins}/{num_seeds} seeds)")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Q-TABLE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def analyze_q_table(agent):
    """Print a summary analysis of the learned Q-table."""
    print("  +-------------------------------------------------------------+")
    print("  |                  Q-TABLE ANALYSIS                          |")
    print("  +-------------------------------------------------------------+")

    q = agent.q_table

    # How many states have been meaningfully visited (non-trivial Q-values)
    visited_mask = np.any(np.abs(q) > 0.1, axis=1)
    visited_count = np.sum(visited_mask)
    print(f"  States visited (|Q| > 0.1):  {visited_count} / {agent.state_size}")

    # Action distribution: how often each action is preferred
    preferred_actions = np.argmax(q, axis=1)
    print(f"  Preferred action distribution:")
    for a in range(agent.action_size):
        count = np.sum(preferred_actions == a)
        pct = count / agent.state_size * 100
        bar = '#' * int(pct / 2)
        print(f"    Road {a+1}: {count:>4} states ({pct:5.1f}%)  {bar}")

    # Average Q-values per action
    print(f"  Average Q-value per action:")
    for a in range(agent.action_size):
        avg_q = np.mean(q[:, a])
        print(f"    Road {a+1}: {avg_q:>+8.3f}")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return n


def seed_int(value):
    n = int(value)
    if not 0 <= n < 2**32:
        raise argparse.ArgumentTypeError(f"must be between 0 and 2**32 - 1, got {value}")
    return n


def npy_path(value):
    """Reject a bad --out before training starts, not after."""
    path = value if value.endswith('.npy') else value + '.npy'  # np.save adds the extension anyway
    name = os.path.basename(path)
    if not os.path.basename(value).strip('.') or os.path.isdir(path):
        raise argparse.ArgumentTypeError(f"must name a file, got {value!r}")
    if os.name == 'nt' and any(c in '<>:"|?*' or ord(c) < 32 for c in name):
        raise argparse.ArgumentTypeError(f"invalid filename: {value!r}")
    if not os.path.isdir(os.path.dirname(os.path.abspath(path))):
        raise argparse.ArgumentTypeError(f"folder does not exist: {value}")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Q-Learning Traffic Signal Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python QLearning.py                    Train with defaults (2000 episodes) -> q_table_trained.npy
  python QLearning.py --out q_table.npy  Train and replace the bundled table
  python QLearning.py --episodes 5000    Train with custom episode count
  python QLearning.py --demo-only        Load bundled q_table.npy, evaluate only
  python QLearning.py --verbose          Show per-episode training details
        """
    )
    parser.add_argument('--episodes', type=positive_int, default=DEFAULT_EPISODES,
                        help=f'Number of training episodes (default: {DEFAULT_EPISODES})')
    parser.add_argument('--steps', type=positive_int, default=DEFAULT_STEPS_PER_EPISODE,
                        help=f'Steps per episode (default: {DEFAULT_STEPS_PER_EPISODE})')
    parser.add_argument('--demo-only', action='store_true',
                        help='Skip training, load the bundled q_table.npy and evaluate')
    parser.add_argument('--verbose', action='store_true',
                        help='Show detailed per-episode training output')
    parser.add_argument('--eval-steps', type=positive_int, default=200,
                        help='Steps per evaluation seed (default: 200)')
    parser.add_argument('--seed', type=seed_int, default=0,
                        help='Training random seed (default: 0)')
    parser.add_argument('--out', type=npy_path, default=TRAINED_Q_TABLE_PATH,
                        help='Where training saves the Q-table (default: q_table_trained.npy next to this script)')

    args = parser.parse_args()

    print()
    print("  +===============================================================+")
    print("  |     AI-BASED TRAFFIC MANAGEMENT SYSTEM                       |")
    print("  |     Q-Learning Signal Optimization Module                    |")
    print("  +===============================================================+")
    print()

    if args.demo_only:
        # Load and evaluate only
        agent = QLearningAgent(
            state_size=TrafficIntersectionEnv.state_space_size(),
            action_size=TrafficIntersectionEnv.action_space_size(),
        )
        if not agent.load():
            print("  Cannot run demo without a saved Q-table. Train first:")
            print("    python QLearning.py --out q_table.npy")
            sys.exit(1)
    else:
        # Train and evaluate
        agent, _ = train(
            episodes=args.episodes,
            steps_per_episode=args.steps,
            verbose=args.verbose,
            out_path=args.out,
            seed=args.seed,
        )
    analyze_q_table(agent)
    evaluate(agent, num_steps=args.eval_steps)


if __name__ == "__main__":
    main()
