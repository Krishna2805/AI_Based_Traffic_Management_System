import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    "raw_queue,expected_bin",
    [
        (-1, 0),
        (0, 0),
        (1, 1),
        (3, 1),
        (3.9, 1),
        (4, 2),
        (8, 2),
        (9, 3),
        (20, 3),
    ],
)
def test_discretize_queue_boundaries(load_qlearning, raw_queue, expected_bin):
    ql = load_qlearning()
    env = ql.TrafficIntersectionEnv()
    assert env._discretize_queue(raw_queue) == expected_bin


@pytest.mark.parametrize(
    "queues,green,expected_state",
    [
        ([0.0, 0.0, 0.0, 0.0], 0, 0),
        # bins [1, 2, 3, 0], green=2 -> ((1*4 + 2)*4 + 3)*4 + 0 = 108 -> 108*4 + 2 = 434
        ([1.0, 4.0, 9.0, 0.0], 2, 434),
        # bins [3, 0, 1, 2], green=3 -> ((3*4 + 0)*4 + 1)*4 + 2 = 198 -> 198*4 + 3 = 795
        ([12.0, 0.0, 3.0, 8.0], 3, 795),
        # max bins [3, 3, 3, 3], green=3 -> 255*4 + 3 = 1023
        ([20.0, 15.0, 10.0, 9.0], 3, 1023),
    ],
)
def test_state_encoding_exact(load_qlearning, queues, green, expected_state):
    ql = load_qlearning()
    env = ql.TrafficIntersectionEnv()
    env.queues = np.array(queues, dtype=float)
    env.current_green = green
    assert env._get_state() == expected_state
    assert ql.TrafficIntersectionEnv.state_space_size() == 1024
    assert ql.TrafficIntersectionEnv.action_space_size() == 4


def test_env_reset_clears_waiting_times_and_returns_valid_state(load_qlearning):
    ql = load_qlearning()
    np.random.seed(123)
    env = ql.TrafficIntersectionEnv()
    env.waiting_times = np.array([30.0, 90.0, 150.0, 60.0])
    env.queues = np.array([20.0, 20.0, 20.0, 20.0])

    state = env.reset()

    assert np.array_equal(env.waiting_times, np.zeros(4))
    assert np.all((env.queues >= 0) & (env.queues <= 7))
    assert 0 <= env.current_green < 4
    assert state == env._get_state()


def test_env_step_exact_switch_clear_cap_starvation_and_bonus(load_qlearning):
    ql = load_qlearning()
    env = ql.TrafficIntersectionEnv()

    # Case A: switch 1 -> 0 (+2 penalty), clear 5 of 7, no starvation (max red 120),
    # pre_clear_queue (7) >= max(4, 5, 1) -> +2.0 bonus.
    env.queues = np.array([7.0, 2.0, 4.0, 1.0])
    env.waiting_times = np.array([60.0, 30.0, 90.0, 0.0])
    env.current_green = 1

    next_state, reward, info = env.step(0, arrivals=[1, 2, 1, 0])

    # queues: [7-5+1, 2+2, 4+1, 1+0] = [3, 4, 5, 1], total = 13
    # waiting_times: [0, 60, 120, 30], sum = 210, starvation = 0
    # reward = -210/100 - 13/10 - 2 - 0 + 5*0.5 + 2.0 = -0.9
    # bins [1, 2, 2, 1], green=0 -> (((1*4+2)*4+2)*4+1)*4 + 0 = 420
    assert np.array_equal(env.queues, np.array([3.0, 4.0, 5.0, 1.0]))
    assert np.array_equal(env.waiting_times, np.array([0.0, 60.0, 120.0, 30.0]))
    assert env.current_green == 0
    assert next_state == 420
    assert reward == pytest.approx(-0.9)
    assert info["cleared"] == 5.0
    assert info["total_queue"] == 13.0
    assert info["action"] == 0

    # Mutating info arrays must not alias internal env state
    info["queues"][0] = 999.0
    info["waiting_times"][1] = 999.0
    assert env.queues[0] == 3.0
    assert env.waiting_times[1] == 60.0


def test_env_step_same_green_queue_cap_and_starvation_penalty(load_qlearning):
    ql = load_qlearning()
    env = ql.TrafficIntersectionEnv()

    # Case B: keep green=0 (no switch penalty), partial clear (3 < 5),
    # road 1 hits MAX_QUEUE_SIZE=20 and starvation (150 - 120)*2 = 60,
    # pre_clear_queue (3) < max(20, 3, 1) -> no +2.0 bonus.
    env.queues = np.array([3.0, 18.0, 2.0, 0.0])
    env.waiting_times = np.array([0.0, 120.0, 90.0, 30.0])
    env.current_green = 0

    next_state, reward, info = env.step(0, arrivals=[2, 5, 1, 1])

    # queues: [0+2, min(23,20), 3, 1] = [2, 20, 3, 1], total = 26
    # waiting_times: [0, 150, 120, 60], sum = 330, starvation = 60
    # reward = -3.3 - 2.6 - 0 - 0.6 + 3*0.5 + 0 = -5.0
    # bins [1, 3, 1, 1], green=0 -> (((1*4+3)*4+1)*4+1)*4 + 0 = 468
    assert np.array_equal(env.queues, np.array([2.0, 20.0, 3.0, 1.0]))
    assert np.array_equal(env.waiting_times, np.array([0.0, 150.0, 120.0, 60.0]))
    assert next_state == 468
    assert reward == pytest.approx(-5.0)
    assert info["cleared"] == 3.0


def test_env_step_longest_queue_bonus_compares_pre_clear_to_other_post_arrival(load_qlearning):
    ql = load_qlearning()
    env = ql.TrafficIntersectionEnv()
    # Road 0 starts as longest (5 vs 4), but road 1 grows to 6 after arrivals.
    # Documented quirk: pre_clear_queue (5) < post_arrival other max (6), so no +2.0 bonus.
    env.queues = np.array([5.0, 4.0, 1.0, 1.0])
    env.waiting_times = np.array([0.0, 0.0, 0.0, 0.0])
    env.current_green = 0

    _, reward, _ = env.step(0, arrivals=[0, 2, 0, 0])

    # queues = [0, 6, 1, 1] (total 8), waiting_times = [0, 30, 30, 30] (sum 90)
    # reward = -0.9 - 0.8 - 0 - 0 + 5*0.5 + 0 = 0.8
    assert reward == pytest.approx(0.8)


def test_env_step_poisson_arrivals_when_arrivals_none(load_qlearning):
    ql = load_qlearning()
    np.random.seed(7)
    env = ql.TrafficIntersectionEnv(arrival_rates=[0.0, 0.0, 8.0, 0.0])
    env.queues = np.array([2.0, 1.0, 0.0, 3.0])
    env.waiting_times = np.zeros(4)
    env.current_green = 0

    _, _, info = env.step(0, arrivals=None)

    assert env.queues[0] == 0.0
    assert env.queues[1] == 1.0
    assert env.queues[2] > 0.0
    assert env.queues[3] == 3.0
    assert info["cleared"] == 2.0


def test_agent_bellman_update_action_selection_decay_and_persistence(load_qlearning, tmp_path):
    ql = load_qlearning()
    np.random.seed(0)
    agent = ql.QLearningAgent(
        state_size=6,
        action_size=4,
        learning_rate=0.25,
        discount_factor=0.8,
        exploration_rate=0.5,
        exploration_min=0.35,
        exploration_decay=0.8,
    )
    assert agent.q_table.shape == (6, 4)
    assert np.all((agent.q_table >= -0.01) & (agent.q_table <= 0.01))

    agent.q_table[:] = 0.0
    agent.q_table[2] = np.array([-5.0, -1.2, -3.4, -8.0])
    agent.q_table[4] = np.array([1.0, 5.0, -3.0, 2.0])
    agent.q_table[2, 0] = 2.0

    # Bellman update on (s=2, a=0, r=-1.5, s'=4):
    # target = -1.5 + 0.8 * 5.0 = 2.5; new Q = 2.0 + 0.25 * (2.5 - 2.0) = 2.125
    before_copy = agent.q_table.copy()
    agent.learn(state=2, action=0, reward=-1.5, next_state=4)
    assert agent.q_table[2, 0] == pytest.approx(2.125)
    # Only (2, 0) may change
    agent.q_table[2, 0] = before_copy[2, 0]
    assert np.array_equal(agent.q_table, before_copy)

    # Greedy action when epsilon == 0
    agent.q_table[2] = np.array([-5.0, -1.2, -3.4, -8.0])
    agent.epsilon = 0.0
    assert agent.choose_action(2) == 1

    # Pure exploration when epsilon == 1.0 picks non-argmax actions too
    agent.epsilon = 1.0
    np.random.seed(1)
    picks = {agent.choose_action(2) for _ in range(40)}
    assert picks == {0, 1, 2, 3}

    # Decay and floor clamping
    agent.epsilon = 0.5
    agent.decay_exploration()
    assert agent.epsilon == pytest.approx(0.4)
    agent.decay_exploration()
    assert agent.epsilon == pytest.approx(0.35)

    # Save & load round-trip; missing file returns False without clobbering
    out_file = tmp_path / "weights.npy"
    agent.save(str(out_file))
    restored = ql.QLearningAgent(state_size=6, action_size=4, exploration_rate=0.7)
    assert restored.load(str(tmp_path / "does_not_exist.npy")) is False
    assert restored.epsilon == pytest.approx(0.7)

    assert restored.load(str(out_file)) is True
    assert restored.epsilon == 0.0
    assert np.array_equal(restored.q_table, agent.q_table)


def test_run_policy_exact_hand_calculation_and_zero_cleared(load_qlearning):
    ql = load_qlearning()
    initial_queues = np.array([6.0, 1.0, 0.0, 0.0])
    schedule = [
        [1, 0, 0, 0],
        [0, 2, 0, 0],
    ]
    actions = [0, 1]

    # Step 0 (a=0): clears 5 -> q=[2,1,0,0] (sum=3), wait=[0,30,30,30], max_red=30
    # Step 1 (a=1): clears 1 -> q=[2,2,0,0] (sum=4), wait=[30,0,60,60], max_red=60
    # cleared=6, avg_queue=3.5, avg_wait = 30 * 3.5 / (6 / 2) = 35.0
    avg_wait, cleared, avg_queue, max_red = ql.run_policy(
        lambda t, env: actions[t],
        initial_queues,
        initial_green=0,
        schedule=schedule,
    )

    assert np.array_equal(initial_queues, np.array([6.0, 1.0, 0.0, 0.0]))
    assert avg_wait == pytest.approx(35.0)
    assert cleared == pytest.approx(6.0)
    assert avg_queue == pytest.approx(3.5)
    assert max_red == pytest.approx(60.0)

    # Zero cleared -> avg_wait is inf
    zero_wait, zero_cleared, zero_q, _ = ql.run_policy(
        lambda t, env: 2,
        np.array([5.0, 0.0, 0.0, 0.0]),
        initial_green=0,
        schedule=[[0, 0, 0, 0]],
    )
    assert zero_cleared == 0.0
    assert zero_q == pytest.approx(5.0)
    assert zero_wait == float("inf")


def test_train_is_seeded_deterministic_and_saves_q_table(load_qlearning, tmp_path):
    ql = load_qlearning()
    p1 = tmp_path / "run1.npy"
    p2 = tmp_path / "run2.npy"
    p3 = tmp_path / "run3.npy"

    a1, hist1 = ql.train(episodes=4, steps_per_episode=6, verbose=True, out_path=str(p1), seed=7)
    a2, hist2 = ql.train(episodes=4, steps_per_episode=6, verbose=False, out_path=str(p2), seed=7)
    a3, hist3 = ql.train(episodes=4, steps_per_episode=6, verbose=False, out_path=str(p3), seed=8)

    assert len(hist1) == 4
    assert hist1 == hist2
    assert np.array_equal(a1.q_table, a2.q_table)
    assert np.array_equal(np.load(p1), a1.q_table)
    assert a1.q_table.shape == (1024, 4)
    assert not np.array_equal(a1.q_table, a3.q_table)
    assert hist1 != hist3


def test_bundled_q_table_evaluation_matches_readme_metrics(load_qlearning, capsys):
    ql = load_qlearning()
    agent = ql.QLearningAgent(state_size=1024, action_size=4)
    assert agent.load(ql.Q_TABLE_PATH) is True
    assert agent.q_table.shape == (1024, 4)

    ql.analyze_q_table(agent)
    ql.evaluate(agent, num_steps=200, num_seeds=30)
    out = capsys.readouterr().out

    assert "States visited (|Q| > 0.1):  737 / 1024" in out
    assert "Q-learning                  270.2     964.7       43.4        358.0" in out
    assert "Round-robin                 302.3     892.7       45.0         90.0" in out
    assert "Longest-queue-first         424.6     999.6       70.7        811.0" in out
    assert "[OK] agent beats Round-robin" in out
    assert "[!!] agent does NOT beat Longest-queue-first" in out


def test_cli_validators_and_main_entrypoint(load_qlearning, monkeypatch, tmp_path):
    ql = load_qlearning()

    assert ql.positive_int("1") == 1
    for bad in ("0", "-5", "abc"):
        with pytest.raises((argparse.ArgumentTypeError, ValueError)):
            ql.positive_int(bad)

    assert ql.seed_int("0") == 0
    assert ql.seed_int(str(2**32 - 1)) == 2**32 - 1
    for bad in ("-1", str(2**32)):
        with pytest.raises(argparse.ArgumentTypeError):
            ql.seed_int(bad)

    valid_out = ql.npy_path(str(tmp_path / "custom_table"))
    assert valid_out == str(tmp_path / "custom_table") + ".npy"

    for bad_out in (
        str(tmp_path) + os.sep,
        str(tmp_path / "missing_dir" / "out.npy"),
        ".",
        str(tmp_path / "bad?name.npy"),
    ):
        with pytest.raises(argparse.ArgumentTypeError):
            ql.npy_path(bad_out)

    # --demo-only exits 1 if Q_TABLE_PATH does not exist
    real_exists = os.path.exists
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda p: False if os.path.normpath(p) == os.path.normpath(ql.Q_TABLE_PATH) else real_exists(p),
    )
    monkeypatch.setattr(sys, "argv", ["QLearning.py", "--demo-only"])
    with pytest.raises(SystemExit) as exc:
        ql.main()
    assert exc.value.code == 1
    monkeypatch.undo()

    # End-to-end main() short training + eval writes --out file
    cli_out = tmp_path / "cli_trained.npy"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "QLearning.py",
            "--episodes",
            "2",
            "--steps",
            "3",
            "--eval-steps",
            "4",
            "--seed",
            "1",
            "--out",
            str(cli_out),
        ],
    )
    ql.main()
    assert cli_out.exists()
    assert np.load(cli_out).shape == (1024, 4)
