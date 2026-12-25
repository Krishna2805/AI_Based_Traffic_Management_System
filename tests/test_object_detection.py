from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_PATH = REPO_ROOT / "Object Detection" / "src" / "main.py"
TRAFFICSIGNAL_PATH = REPO_ROOT / "Object Detection" / "src" / "trafficsignal.py"


def _write_dummy_image(path: Path, height=40, width=60, color=(10, 20, 30)):
    img = np.full((height, width, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    return path


def test_count_objects_filters_non_targets_and_keeps_all_keys(load_object_detection):
    env = load_object_detection(file_choices=["", "", "", ""])
    m = env.main

    counts = m.CountObInImg(
        ["car", "person", "car", "bus", "bicycle", "truck", "truck", "truck", "motorcycle", "traffic light"]
    )
    assert counts == {"car": 2, "motorcycle": 1, "bus": 1, "truck": 3}

    empty_counts = m.CountObInImg(["person", "bicycle"])
    assert empty_counts == {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}


def test_calculate_total_priority_weights_and_unknown_keys(load_object_detection):
    env = load_object_detection(file_choices=["", "", "", ""])
    m = env.main

    # 3*4 (truck) + 2*3 (bus) + 5*2 (car) + 1*1 (motorcycle) + 10*0 (bicycle) = 29
    score = m.CalculateTotalPriority(
        {"truck": 3, "bus": 2, "car": 5, "motorcycle": 1, "bicycle": 10}
    )
    assert score == 29
    assert m.CalculateTotalPriority({"truck": 0, "bus": 0, "car": 0, "motorcycle": 0}) == 0


def test_object_detc_maps_coco_ids_draws_boxes_and_handles_empty(load_object_detection):
    # COCO class IDs in classes.txt: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
    fake_rows = np.array(
        [
            [10.0, 20.0, 50.0, 60.0, 0.91, 2.0],   # car
            [70.0, 15.0, 110.0, 95.0, 0.88, 0.0],  # person
            [120.0, 30.0, 220.0, 140.0, 0.95, 7.0],  # truck
            [250.0, 40.0, 340.0, 130.0, 0.85, 5.0],  # bus
            [360.0, 50.0, 400.0, 100.0, 0.77, 1.0],  # bicycle
            [410.0, 60.0, 450.0, 110.0, 0.82, 3.0],  # motorcycle
        ]
    )
    env = load_object_detection(
        file_choices=["", "", "", ""],
        yolo_predict=lambda feed: fake_rows,
    )
    m = env.main

    feed = np.zeros((300, 500, 3), dtype=np.uint8)
    detected = m.object_detc(feed)
    assert detected == ["car", "person", "truck", "bus", "bicycle", "motorcycle"]
    # cv2.rectangle drew magenta (255, 0, 255) on the first bounding box border
    assert tuple(int(c) for c in feed[20, 10]) == (255, 0, 255)
    assert tuple(int(c) for c in feed[60, 50]) == (255, 0, 255)

    # Empty detections
    env_empty = load_object_detection(
        file_choices=["", "", "", ""],
        yolo_predict=lambda feed: np.empty((0, 6)),
    )
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    assert env_empty.main.object_detc(blank) == []
    assert np.all(blank == 0)


def test_main_import_processes_lanes_preserves_lane_numbers_on_skip_and_handles_bad_file(
    load_object_detection, tmp_path
):
    img1 = _write_dummy_image(tmp_path / "lane1.png", color=(40, 0, 0))
    img3 = _write_dummy_image(tmp_path / "lane3.png", color=(0, 40, 0))
    bad_img = tmp_path / "missing.png"

    # Distinguish calls by call index:
    # Lane 1 -> 1 car (2) + 1 bus (3) = 5
    # Lane 2 -> "" (cancelled, skipped without shifting lane 3!)
    # Lane 3 -> 2 trucks (8) + 1 motorcycle (1) + 1 person (0) = 9
    # Lane 4 -> missing file (cv2.imread returns None -> skipped)
    detections_per_call = iter(
        [
            np.array([[10, 10, 40, 40, 0.9, 2], [50, 10, 90, 60, 0.8, 5]], dtype=float),
            np.array(
                [
                    [10, 10, 60, 60, 0.9, 7],
                    [70, 10, 120, 60, 0.9, 7],
                    [130, 10, 150, 40, 0.8, 3],
                    [160, 10, 180, 40, 0.7, 0],
                ],
                dtype=float,
            ),
        ]
    )

    env = load_object_detection(
        file_choices=[str(img1), "", str(img3), str(bad_img)],
        yolo_predict=lambda feed: next(detections_per_call),
        # Wait loop: first waitKey(1) after Image 1, waitKey(1) after Image 3,
        # then 0 (not 'q') while windows visible, then ord('q') to exit loop.
        wait_keys=[1, 1, 0, ord("q"), 0],
        window_visible=[1.0] * 10,
        time_values=[100.0, 101.0, 102.0, 103.0, 115.0],
    )
    m = env.main

    assert env.yolo_calls == [str(MAIN_PATH.parent / "yolov8m.pt")]
    assert len(env.tk_state["dialog_calls"]) == 4
    assert env.tk_state["roots"][0].withdrawn is True
    assert env.tk_state["roots"][0].destroyed is True

    # Resized to (width=1020, height=500) -> numpy shape (500, 1020, 3)
    assert len(env.predict_calls) == 2
    assert all(arr.shape == (500, 1020, 3) for arr in env.predict_calls)

    # Lane numbers stay 1 and 3 (not 1 and 2!)
    assert m.total_priorities_per_image == {1: 5, 3: 9}
    assert [title for title, _ in env.cv_state["imshow"]] == ["Image 1", "Image 3"]
    assert env.cv_state["waitKey"] == [1, 1, 100, 100]
    assert env.cv_state["destroyAllWindows"] == 1


def test_main_wait_loop_exits_when_all_windows_closed_or_deadline_expires(
    load_object_detection, tmp_path
):
    img1 = _write_dummy_image(tmp_path / "lane1.png")

    # Case 1: all windows closed (getWindowProperty returns 0.0 < 1)
    env_closed = load_object_detection(
        file_choices=[str(img1), "", "", ""],
        yolo_predict=lambda feed: np.empty((0, 6)),
        wait_keys=[1, 0, 0],  # initial imshow waitKey(1), then loop waitKey(100) != 'q'
        window_visible=[0.0],
    )
    assert env_closed.main.total_priorities_per_image == {1: 0}
    assert env_closed.cv_state["destroyAllWindows"] == 1
    assert len(env_closed.cv_state["getWindowProperty"]) == 1

    # Case 2: deadline expires (time_values: deadline=100+10=110, check=115 >= 110 -> loop exits immediately)
    env_timeout = load_object_detection(
        file_choices=[str(img1), "", "", ""],
        yolo_predict=lambda feed: np.empty((0, 6)),
        wait_keys=[1, 0],
        time_values=[100.0, 115.0],
    )
    assert env_timeout.cv_state["destroyAllWindows"] == 1
    assert env_timeout.cv_state["getWindowProperty"] == []


@pytest.mark.parametrize(
    "priority,expected_green",
    [
        (0, 10),
        (1, 15),
        (9, 15),
        (10, 20),
        (19, 20),
        (20, 25),
        (29, 25),
        (30, 30),
        (70, 30),
    ],
)
def test_trafficsignal_calculate_green_time_boundaries(load_object_detection, tmp_path, priority, expected_green):
    img1 = _write_dummy_image(tmp_path / "lane1.png")
    env = load_object_detection(
        file_choices=[str(img1), "", "", ""],
        yolo_predict=lambda feed: np.empty((0, 6)),
        trafficsignal_path=TRAFFICSIGNAL_PATH,
    )
    assert env.trafficsignal.calculate_green_time(priority) == expected_green


def test_trafficsignal_exits_when_no_images_selected(load_object_detection):
    with pytest.raises(SystemExit):
        load_object_detection(
            file_choices=["", "", "", ""],
            trafficsignal_path=TRAFFICSIGNAL_PATH,
        )


def test_trafficsignal_gui_layout_labels_and_close_bindings(load_object_detection, tmp_path):
    img1 = _write_dummy_image(tmp_path / "l1.png")
    img2 = _write_dummy_image(tmp_path / "l2.png")
    img3 = _write_dummy_image(tmp_path / "l3.png")
    img4 = _write_dummy_image(tmp_path / "l4.png")

    # Documented README example: priorities 0, 6, 21, 40 -> green times 10, 15, 25, 30
    # Wait: also test skipped lane layout by skipping lane 2 in another check or testing all 4 here:
    # 0 -> empty; 6 -> 3 cars; 21 -> 7 buses; 40 -> 10 trucks
    calls = iter(
        [
            np.empty((0, 6)),
            np.array([[0, 0, 10, 10, 0.9, 2]] * 3, dtype=float),
            np.array([[0, 0, 10, 10, 0.9, 5]] * 7, dtype=float),
            np.array([[0, 0, 10, 10, 0.9, 7]] * 10, dtype=float),
        ]
    )
    env = load_object_detection(
        file_choices=[str(img1), str(img2), str(img3), str(img4)],
        yolo_predict=lambda feed: next(calls),
        wait_keys=[1, 1, 1, 1, ord("q")],
        trafficsignal_path=TRAFFICSIGNAL_PATH,
    )

    assert env.main.total_priorities_per_image == {1: 0, 2: 6, 3: 21, 4: 40}

    # roots[0] was main's hidden Tk(), roots[1] is trafficsignal's GUI Tk()
    gui_root = env.tk_state["roots"][1]
    assert gui_root.title_text == "Green Signal Times for Each Lane"
    assert gui_root.geometry_text == "500x500"
    assert gui_root.focused is True
    assert gui_root.mainloop_called is True
    assert "<KeyPress-q>" in gui_root.bindings
    assert len(gui_root.after_calls) == 1
    assert gui_root.after_calls[0][0] == int(env.main.DISPLAY_SECONDS * 1000)

    # Triggering 'q' binding destroys the GUI window
    gui_root.bindings["<KeyPress-q>"](None)
    assert gui_root.destroyed is True

    # Verify exact 2x2 grid placement and exact text for each lane
    frames = env.tk_state["frames"]
    labels = env.tk_state["labels"]
    assert [(f.grid_calls[0]["row"], f.grid_calls[0]["column"]) for f in frames] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert [lbl.kwargs["text"] for lbl in labels] == [
        "Lane 1\nPriority: 0\n Green Time: 10 seconds",
        "Lane 2\nPriority: 6\n Green Time: 15 seconds",
        "Lane 3\nPriority: 21\n Green Time: 25 seconds",
        "Lane 4\nPriority: 40\n Green Time: 30 seconds",
    ]


def test_trafficsignal_sparse_lane_grid_coordinates(load_object_detection, tmp_path):
    img1 = _write_dummy_image(tmp_path / "l1.png")
    img3 = _write_dummy_image(tmp_path / "l3.png")
    calls = iter(
        [
            np.empty((0, 6)),
            np.array([[0, 0, 10, 10, 0.9, 7]] * 5, dtype=float),  # 5 trucks -> priority 20 -> 25s
        ]
    )
    env = load_object_detection(
        file_choices=[str(img1), "", str(img3), ""],
        yolo_predict=lambda feed: next(calls),
        wait_keys=[1, 1, ord("q")],
        trafficsignal_path=TRAFFICSIGNAL_PATH,
    )
    frames = env.tk_state["frames"]
    labels = env.tk_state["labels"]
    assert [(f.grid_calls[0]["row"], f.grid_calls[0]["column"]) for f in frames] == [(0, 0), (1, 0)]
    assert [lbl.kwargs["text"] for lbl in labels] == [
        "Lane 1\nPriority: 0\n Green Time: 10 seconds",
        "Lane 3\nPriority: 20\n Green Time: 25 seconds",
    ]
