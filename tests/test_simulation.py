import random
from pathlib import Path

import pygame
import pytest

from conftest import reset_simulation_state


class StopLoop(Exception):
    pass


@pytest.fixture
def sim(load_simulation):
    env = load_simulation()
    reset_simulation_state(env.mod)
    return env.mod


def test_vehicle_counter_and_priorities_ignore_crossed_and_use_exact_weights(sim):
    # right: 2 uncrossed bikes (2*1) + 1 crossed bike (0) + 1 uncrossed truck (1*4) = 6
    b1 = sim.Vehicle(0, "bike", "right", 0)
    b2 = sim.Vehicle(0, "bike", "right", 0)
    b_crossed = sim.Vehicle(0, "bike", "right", 0)
    b_crossed.crossed = 1
    t1 = sim.Vehicle(1, "truck", "right", 0)

    # down: 3 uncrossed cars (3*2) + 2 uncrossed rickshaws (2*2) = 10
    for _ in range(3):
        sim.Vehicle(1, "car", "down", 0)
    for _ in range(2):
        sim.Vehicle(2, "rickshaw", "down", 0)

    # left: 1 uncrossed bus (1*3) + 1 crossed truck (0) = 3
    sim.Vehicle(1, "bus", "left", 0)
    t_crossed = sim.Vehicle(2, "truck", "left", 0)
    t_crossed.crossed = 1

    # up: 2 crossed cars (0) = 0
    for _ in range(2):
        c_crossed = sim.Vehicle(1, "car", "up", 0)
        c_crossed.crossed = 1

    counter = sim.VehicleCounter()
    assert counter.getBikeCount("right") == 2
    assert counter.getTruckCount("right") == 1
    assert counter.getCarCount("down") == 3
    assert counter.getRickshawCount("down") == 2
    assert counter.getBusCount("left") == 1
    assert counter.getTruckCount("left") == 0
    assert counter.getCarCount("up") == 0

    assert sim.TrafficSignal.updatePriorities() == {
        "right": 6,
        "down": 10,
        "left": 3,
        "up": 0,
    }
    assert b1.index == 0 and b2.index == 1 and t1.index == 0


@pytest.mark.parametrize(
    "direction,axis,sign",
    [
        ("right", "x", -1),
        ("left", "x", 1),
        ("down", "y", -1),
        ("up", "y", 1),
    ],
)
def test_vehicle_setup_position_queues_behind_uncrossed_and_resets_after_crossed(
    sim, direction, axis, sign
):
    first = sim.Vehicle(1, "car", direction, 0)
    second = sim.Vehicle(1, "truck", direction, 0)

    fw, fh = first.currentImage.get_rect().size
    sw, sh = second.currentImage.get_rect().size
    if direction == "right":
        assert second.x == first.x - sw - sim.gap
    elif direction == "left":
        assert second.x == first.x + fw + sim.gap
    elif direction == "down":
        assert second.y == first.y - sh - sim.gap
    else:
        assert second.y == first.y + fh + sim.gap

    # A vehicle spawned behind a crossed vehicle starts at lane origin, not behind it
    second.crossed = 1
    third = sim.Vehicle(1, "bus", direction, 0)
    assert third.x == sim.x[direction][1]
    assert third.y == sim.y[direction][1]
    assert len(sim.simulation) == 3


@pytest.mark.parametrize("direction", ["right", "left", "down", "up"])
def test_get_leading_vehicle_distance_directions_overlap_and_turned(sim, direction):
    lead = sim.Vehicle(1, "car", direction, 0)
    follow = sim.Vehicle(1, "bus", direction, 0)

    assert lead.get_leading_vehicle_distance() == float("inf")

    lw, lh = lead.currentImage.get_rect().size
    fw, fh = follow.currentImage.get_rect().size
    if direction == "right":
        lead.x = 200
        follow.x = 200 - fw - 17
    elif direction == "left":
        lead.x = 1000
        follow.x = 1000 + lw + 17
    elif direction == "down":
        lead.y = 150
        follow.y = 150 - fh - 17
    else:
        lead.y = 650
        follow.y = 650 + lh + 17

    assert follow.get_leading_vehicle_distance() == 17

    # Overlap clamps to 0
    follow.x, follow.y = lead.x, lead.y
    assert follow.get_leading_vehicle_distance() == 0

    # Turned leading vehicle returns inf
    lead.turned = 1
    assert follow.get_leading_vehicle_distance() == float("inf")


def test_vehicle_move_red_light_slowdown_stop_yellow_and_car_following(sim):
    # Right-moving car (speed=2): stopline is 590
    car = sim.Vehicle(1, "car", "right", 0)
    w = car.currentImage.get_rect().width

    # 1) Red signal (currentGreen=1 != 0), distance = 25 -> speed = 2 * (25/50) = 1.0
    sim.currentGreen = 1
    sim.currentYellow = 0
    car.x = sim.stopLines["right"] - w - 25
    car.move()
    assert car.x == pytest.approx(sim.stopLines["right"] - w - 24.0)

    # 2) Distance < 5 (e.g. 3) on red -> stops completely
    car.x = sim.stopLines["right"] - w - 3
    car.move()
    assert car.x == sim.stopLines["right"] - w - 3

    # 3) Yellow signal on own green (currentGreen=0, currentYellow=1) -> also stops at < 5
    sim.currentGreen = 0
    sim.currentYellow = 1
    car.move()
    assert car.x == sim.stopLines["right"] - w - 3

    # 4) Green signal, no yellow -> moves at full speed and crosses on the step after x + w > 590
    sim.currentYellow = 0
    car.move()
    assert car.x == sim.stopLines["right"] - w - 1
    assert car.crossed == 0
    car.move()
    assert car.x == sim.stopLines["right"] - w + 1
    assert car.crossed == 0
    car.move()
    assert car.crossed == 1
    assert car.x == sim.stopLines["right"] - w + 3

    # 5) Once crossed == 1, red signal does not stop the car
    sim.currentGreen = 2
    prev_x = car.x
    car.move()
    assert car.x == prev_x + car.speed

    # 6) Car-following on green: follower behind uncrossed leader at distance 17.5 (< 35)
    sim.currentGreen = 0
    leader = sim.Vehicle(2, "car", "right", 0)
    follower = sim.Vehicle(2, "car", "right", 0)
    leader.x = 300
    fw = follower.currentImage.get_rect().width
    follower.x = 300 - fw - 17.5
    follower.move()
    assert follower.x == pytest.approx(300 - fw - 17.5 + 2.0 * (17.5 / 35.0))

    # Distance < 5 -> follower stops
    follower.x = 300 - fw - 3
    follower.move()
    assert follower.x == 300 - fw - 3


@pytest.mark.xfail(
    strict=True,
    reason="BUG-1: Vehicle.move() checks `0 < distance_to_stopline`, so at distance == 0 on red it runs the stop line",
)
def test_vehicle_at_exact_stopline_stops_on_red(sim):
    car = sim.Vehicle(1, "car", "right", 0)
    w = car.currentImage.get_rect().width
    car.x = sim.stopLines["right"] - w  # distance_to_stopline == 0, crossed == 0
    sim.currentGreen = 1
    sim.currentYellow = 0

    car.move()

    assert car.x == sim.stopLines["right"] - w


@pytest.mark.parametrize(
    "direction,green_idx,axis,sign",
    [
        ("right", 0, "x", 1),
        ("down", 1, "y", 1),
        ("left", 2, "x", -1),
        ("up", 3, "y", -1),
    ],
)
def test_vehicle_move_straight_crossing_and_red_stop_all_directions(
    sim, direction, green_idx, axis, sign
):
    v = sim.Vehicle(1, "car", direction, will_turn=0)
    w, h = v.currentImage.get_rect().size
    stopline = sim.stopLines[direction]

    # Position 3 px before stopline on red -> must stop
    sim.currentGreen = (green_idx + 1) % 4
    sim.currentYellow = 0
    if direction == "right":
        v.x = stopline - w - 3
    elif direction == "down":
        v.y = stopline - h - 3
    elif direction == "left":
        v.x = stopline + 3
    else:
        v.y = stopline + 3
    pos_before = (v.x, v.y)
    v.move()
    assert (v.x, v.y) == pos_before
    assert v.crossed == 0

    # Own signal, but yellow -> must stop as well
    sim.currentGreen = green_idx
    sim.currentYellow = 1
    v.move()
    assert (v.x, v.y) == pos_before
    sim.currentYellow = 0

    # Turn green -> advances at full speed across stopline and sets crossed=1 on following move
    sim.currentGreen = green_idx
    v.move()
    v.move()
    v.move()
    assert v.crossed == 1
    expected_pos = (pos_before[0] + 3 * v.speed * sign, pos_before[1]) if axis == "x" else (pos_before[0], pos_before[1] + 3 * v.speed * sign)
    assert (v.x, v.y) == pytest.approx(expected_pos)


@pytest.mark.parametrize(
    "direction,dx_turn,dy_turn,post_axis,post_delta",
    [
        ("right", 2, 1.8, "y", 1),
        ("down", -2.5, 2, "x", -1),
        ("left", -1.8, -2.5, "y", -1),
        ("up", 1, -1, "x", 1),
    ],
)
def test_vehicle_turning_sequence_all_directions(
    sim, direction, dx_turn, dy_turn, post_axis, post_delta
):
    sim.currentGreen = {"right": 0, "down": 1, "left": 2, "up": 3}[direction]
    sim.currentYellow = 0
    v = sim.Vehicle(2, "car", direction, will_turn=1)
    w, h = v.currentImage.get_rect().size

    # Just past stopline (crossed=1) but strictly before mid -> moves straight without rotating
    v.crossed = 1
    if direction == "right":
        v.x = sim.mid["right"]["x"] - w - 1
    elif direction == "down":
        v.y = sim.mid["down"]["y"] - h - 1
    elif direction == "left":
        v.x = sim.mid["left"]["x"] + 1
    else:
        v.y = sim.mid["up"]["y"] + 1

    v.move()
    assert v.rotateAngle == 0
    assert v.turned == 0

    # Now at/past mid threshold so next 30 moves rotate 3 deg/step -> turned = 1 on step 30
    if direction == "right":
        v.x = sim.mid["right"]["x"]
    elif direction == "down":
        v.y = sim.mid["down"]["y"]
    elif direction == "left":
        v.x = sim.mid["left"]["x"] - 1
    else:
        v.y = sim.mid["up"]["y"] - 1

    start_x, start_y = v.x, v.y
    for step in range(1, 31):
        v.move()
        assert v.rotateAngle == step * 3

    assert v.turned == 1
    assert v.x == pytest.approx(start_x + 30 * dx_turn)
    assert v.y == pytest.approx(start_y + 30 * dy_turn)

    # Step 31 moves along the perpendicular post-turn axis at v.speed
    pre_x, pre_y = v.x, v.y
    v.move()
    if post_axis == "x":
        assert v.x == pytest.approx(pre_x + post_delta * v.speed)
        assert v.y == pytest.approx(pre_y)
    else:
        assert v.y == pytest.approx(pre_y + post_delta * v.speed)
        assert v.x == pytest.approx(pre_x)


def test_update_values_increments_active_green_and_red_counters(sim):
    for _ in range(sim.noOfSignals):
        sim.signals.append(sim.TrafficSignal())

    sim.currentGreen = 2
    for idx, (g, r) in enumerate([(5, 10), (0, 20), (3, 99), (0, 40)]):
        sim.signals[idx].totalGreenTime = g
        sim.signals[idx].totalRedTime = r

    sim.updateValues()

    assert [(s.totalGreenTime, s.totalRedTime) for s in sim.signals] == [
        (5, 11),
        (0, 21),
        (4, 0),
        (0, 41),
    ]


def test_set_time_switches_on_higher_priority_after_min_green(sim, monkeypatch):
    for _ in range(sim.noOfSignals):
        sim.signals.append(sim.TrafficSignal())

    sim.currentGreen = 0
    sim.currentYellow = 0
    sim.signals[0].totalGreenTime = 10  # >= min_green_time (10)
    # Signal 0 priority = 2 (1 car), Signal 2 priority = 4 (1 truck)
    sim.Vehicle(1, "car", "right", 0)
    sim.Vehicle(1, "truck", "left", 0)

    sleeps = []
    yellow_during_sleep = []

    def fake_sleep(secs):
        sleeps.append(secs)
        yellow_during_sleep.append(sim.currentYellow)
        if len(sleeps) >= 2:
            raise StopLoop

    monkeypatch.setattr(sim.time, "sleep", fake_sleep)
    with pytest.raises(StopLoop):
        sim.setTime()

    assert sleeps == [5, 1]
    assert yellow_during_sleep == [1, 0]
    assert sim.currentGreen == 2
    assert sim.currentYellow == 0
    assert sim.signals[0].totalGreenTime == 0
    assert sim.signals[2].totalGreenTime == 1
    assert sim.signals[2].totalRedTime == 0
    assert [s.priority for s in sim.signals] == [2, 0, 4, 0]


def test_set_time_does_not_switch_before_min_green_or_on_priority_tie(sim, monkeypatch):
    for _ in range(sim.noOfSignals):
        sim.signals.append(sim.TrafficSignal())

    # Before min_green_time (9 < 10), even with higher priority on signal 1
    sim.currentGreen = 0
    sim.signals[0].totalGreenTime = 9
    sim.Vehicle(1, "truck", "down", 0)

    sleeps = []

    def fake_sleep(secs):
        sleeps.append(secs)
        raise StopLoop

    monkeypatch.setattr(sim.time, "sleep", fake_sleep)
    with pytest.raises(StopLoop):
        sim.setTime()

    assert sleeps == [1]
    assert sim.currentGreen == 0

    # Priority tie (2 == 2): currentGreen=1 ('down') ties with earlier key 'right',
    # so max_priority_direction ('right') != 'down', yet must NOT switch because 2 is not > 2
    reset_simulation_state(sim)
    for _ in range(sim.noOfSignals):
        sim.signals.append(sim.TrafficSignal())
    sim.currentGreen = 1
    sim.signals[1].totalGreenTime = 15
    sim.Vehicle(1, "car", "right", 0)
    sim.Vehicle(1, "car", "down", 0)
    sleeps.clear()

    with pytest.raises(StopLoop):
        sim.setTime()

    assert sleeps == [1]
    assert sim.currentGreen == 1


def test_set_time_forces_green_when_red_time_reaches_50(sim, monkeypatch):
    for _ in range(sim.noOfSignals):
        sim.signals.append(sim.TrafficSignal())

    sim.currentGreen = 0
    sim.signals[0].totalGreenTime = 2  # < min_green_time
    sim.signals[3].totalRedTime = 50  # triggers starvation guard
    sim.Vehicle(1, "truck", "right", 0)  # current green still has highest priority

    sleeps = []
    yellow_states = []

    def fake_sleep(secs):
        sleeps.append(secs)
        yellow_states.append((sim.currentGreen, sim.currentYellow))
        if len(sleeps) >= 2:
            raise StopLoop

    monkeypatch.setattr(sim.time, "sleep", fake_sleep)
    with pytest.raises(StopLoop):
        sim.setTime()

    assert sleeps == [5, 15]
    assert yellow_states == [(0, 1), (3, 0)]
    assert sim.currentGreen == 3
    assert sim.signals[0].totalGreenTime == 0
    assert sim.signals[3].totalRedTime == 0
    assert sim.signals[3].totalGreenTime == 1


def test_generate_vehicles_lane_and_turn_rules(sim, monkeypatch):
    # Case 1: bike (vehicle_type=4) always goes to lane 0, will_turn=0
    seq1 = iter([4, 2])  # vehicle_type=4, direction=2 ('left')
    monkeypatch.setattr(random, "randint", lambda a, b: next(seq1))
    sleeps = []
    monkeypatch.setattr(sim.time, "sleep", lambda s: (sleeps.append(s), (_ for _ in ()).throw(StopLoop()))[1])

    with pytest.raises(StopLoop):
        sim.generateVehicles()

    assert sleeps == [1.2]
    assert len(sim.vehicles["left"][0]) == 1
    v_bike = sim.vehicles["left"][0][0]
    assert v_bike.vehicleClass == "bike"
    assert v_bike.lane == 0
    assert v_bike.willTurn == 0

    # Case 2: car (0) in lane 2 (randint(0,1)+1 -> 1+1=2), temp=2 (<=2 -> willTurn=1), direction=3 ('up')
    reset_simulation_state(sim)
    seq2 = iter([0, 1, 2, 3])
    monkeypatch.setattr(random, "randint", lambda a, b: next(seq2))
    with pytest.raises(StopLoop):
        sim.generateVehicles()

    v_car = sim.vehicles["up"][2][0]
    assert v_car.vehicleClass == "car"
    assert v_car.lane == 2
    assert v_car.willTurn == 1


def test_simulation_time_posts_quit_at_sim_time(sim, monkeypatch):
    sim.timeElapsed = sim.simTime - 1
    posted = []
    sleeps = []

    def fake_post(ev):
        posted.append(ev)
        raise StopLoop

    monkeypatch.setattr(pygame.event, "post", fake_post)
    monkeypatch.setattr(sim.time, "sleep", lambda s: sleeps.append(s))

    with pytest.raises(StopLoop):
        sim.simulationTime()

    assert sleeps == [1]
    assert sim.timeElapsed == sim.simTime
    assert len(posted) == 1
    assert posted[0].type == pygame.QUIT


def test_main_render_loop_kills_offscreen_crossed_vehicles_and_exits_on_quit(load_simulation, monkeypatch):
    # First load cleanly to inspect Main on 1 active frame + QUIT frame
    # We'll preload a vehicle? Easier: load_simulation with 1 empty frame + QUIT frame,
    # then run Main() directly after populating vehicles and signals!
    env = load_simulation(event_batches=[[pygame.event.Event(pygame.QUIT)]])
    mod = env.mod
    assert isinstance(env.exited_with, SystemExit)
    assert len(env.started_threads) == 3
    assert [t.name for t in env.started_threads] == ["simulationTime", "timing", "generateVehicles"]
    assert all(t.started and t.daemon for t in env.started_threads)

    reset_simulation_state(mod)
    in_bounds = mod.Vehicle(1, "car", "right", 0)
    offscreen = mod.Vehicle(1, "car", "right", 0)
    offscreen.crossed = 1
    offscreen.x = 1700  # > screenWidth (1400) + 200

    batches = iter([[], [pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches))

    with pytest.raises(SystemExit):
        mod.Main()

    assert offscreen not in mod.simulation
    assert in_bounds in mod.simulation
    assert in_bounds.x == in_bounds.speed
