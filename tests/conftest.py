import importlib.util
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import pygame
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
QLEARNING_PATH = REPO_ROOT / "Q-Learning model" / "src" / "QLearning.py"
MAIN_PATH = REPO_ROOT / "Object Detection" / "src" / "main.py"
TRAFFICSIGNAL_PATH = REPO_ROOT / "Object Detection" / "src" / "trafficsignal.py"
FINAL_PATH = REPO_ROOT / "Simulation" / "final.py"


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def load_qlearning():
    def _loader(path: Path = QLEARNING_PATH):
        sys.modules.pop("QLearning", None)
        return load_module_from_path("QLearning", path)

    yield _loader
    sys.modules.pop("QLearning", None)


def _make_fake_tkinter(file_choices):
    choices_iter = iter(file_choices)
    tk_state = {
        "roots": [],
        "frames": [],
        "labels": [],
        "dialog_calls": [],
    }

    class FakeWidget:
        def __init__(self, master=None, **kwargs):
            self.master = master
            self.kwargs = kwargs
            self.grid_calls = []
            self.pack_calls = []

        def grid(self, **kwargs):
            self.grid_calls.append(kwargs)

        def pack(self, **kwargs):
            self.pack_calls.append(kwargs)

    class FakeFrame(FakeWidget):
        def __init__(self, master=None, **kwargs):
            super().__init__(master, **kwargs)
            tk_state["frames"].append(self)

    class FakeLabel(FakeWidget):
        def __init__(self, master=None, **kwargs):
            super().__init__(master, **kwargs)
            tk_state["labels"].append(self)

    class FakeTk:
        def __init__(self):
            self.withdrawn = False
            self.destroyed = False
            self.title_text = None
            self.geometry_text = None
            self.bindings = {}
            self.after_calls = []
            self.focused = False
            self.mainloop_called = False
            self.row_configs = []
            self.col_configs = []
            tk_state["roots"].append(self)

        def withdraw(self):
            self.withdrawn = True

        def destroy(self):
            self.destroyed = True

        def title(self, text):
            self.title_text = text

        def geometry(self, spec):
            self.geometry_text = spec

        def grid_rowconfigure(self, idx, **kwargs):
            self.row_configs.append((idx, kwargs))

        def grid_columnconfigure(self, idx, **kwargs):
            self.col_configs.append((idx, kwargs))

        def bind(self, seq, func):
            self.bindings[seq] = func

        def after(self, ms, func):
            self.after_calls.append((ms, func))

        def focus_force(self):
            self.focused = True

        def mainloop(self):
            self.mainloop_called = True

    def askopenfilename(**kwargs):
        tk_state["dialog_calls"].append(kwargs)
        return next(choices_iter, "")

    tk_mod = ModuleType("tkinter")
    tk_mod.Tk = FakeTk
    tk_mod.Frame = FakeFrame
    tk_mod.Label = FakeLabel
    fd_mod = ModuleType("tkinter.filedialog")
    fd_mod.askopenfilename = askopenfilename
    tk_mod.filedialog = fd_mod
    return tk_mod, fd_mod, tk_state


@pytest.fixture
def load_object_detection(monkeypatch):
    def _loader(
        *,
        file_choices=(),
        yolo_predict=None,
        wait_keys=None,
        window_visible=None,
        time_values=None,
        main_path: Path = MAIN_PATH,
        trafficsignal_path: Path | None = None,
    ):
        yolo_calls = []
        predict_calls = []

        class FakeTensor:
            def __init__(self, arr):
                self._arr = arr

            def cpu(self):
                return self._arr

        class FakeModel:
            def __init__(self, model_path):
                yolo_calls.append(model_path)

            def predict(self, feed):
                predict_calls.append(feed.copy())
                rows = yolo_predict(feed) if yolo_predict else []
                return [SimpleNamespace(boxes=SimpleNamespace(data=FakeTensor(rows)))]

        ultralytics_mod = ModuleType("ultralytics")
        ultralytics_mod.YOLO = FakeModel

        tk_mod, fd_mod, tk_state = _make_fake_tkinter(file_choices)

        monkeypatch.setitem(sys.modules, "ultralytics", ultralytics_mod)
        monkeypatch.setitem(sys.modules, "tkinter", tk_mod)
        monkeypatch.setitem(sys.modules, "tkinter.filedialog", fd_mod)

        cv_state = {
            "imshow": [],
            "waitKey": [],
            "getWindowProperty": [],
            "destroyAllWindows": 0,
        }
        wait_iter = iter(wait_keys if wait_keys is not None else [ord("q")])
        vis_iter = iter(window_visible if window_visible is not None else [1.0] * 100)

        def fake_imshow(title, img):
            cv_state["imshow"].append((title, img.copy()))

        def fake_waitKey(delay=0):
            cv_state["waitKey"].append(delay)
            return next(wait_iter, ord("q"))

        def fake_getWindowProperty(title, prop):
            cv_state["getWindowProperty"].append((title, prop))
            return next(vis_iter, 0.0)

        def fake_destroyAllWindows():
            cv_state["destroyAllWindows"] += 1

        monkeypatch.setattr(cv2, "imshow", fake_imshow)
        monkeypatch.setattr(cv2, "waitKey", fake_waitKey)
        monkeypatch.setattr(cv2, "getWindowProperty", fake_getWindowProperty)
        monkeypatch.setattr(cv2, "destroyAllWindows", fake_destroyAllWindows)

        real_time = time.time
        if time_values is not None:
            t_iter = iter(time_values)

            def fake_time():
                return next(t_iter, real_time())

            monkeypatch.setattr(time, "time", fake_time)

        try:
            sys.modules.pop("main", None)
            sys.modules.pop("trafficsignal", None)
            main_mod = load_module_from_path("main", main_path)
            ts_mod = None
            if trafficsignal_path is not None:
                ts_mod = load_module_from_path("trafficsignal", trafficsignal_path)
        finally:
            if time_values is not None:
                monkeypatch.setattr(time, "time", real_time)

        return SimpleNamespace(
            main=main_mod,
            trafficsignal=ts_mod,
            yolo_calls=yolo_calls,
            predict_calls=predict_calls,
            tk_state=tk_state,
            cv_state=cv_state,
        )

    yield _loader
    sys.modules.pop("trafficsignal", None)
    sys.modules.pop("main", None)


def reset_simulation_state(mod):
    mod.vehicles = {
        "right": {0: [], 1: [], 2: []},
        "down": {0: [], 1: [], 2: []},
        "left": {0: [], 1: [], 2: []},
        "up": {0: [], 1: [], 2: []},
    }
    mod.signals.clear()
    mod.simulation.empty()
    mod.currentGreen = 0
    mod.currentYellow = 0
    mod.timeElapsed = 0


@pytest.fixture
def load_simulation(monkeypatch):
    def _loader(final_path: Path = FINAL_PATH, event_batches=None):
        monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
        monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

        batches = list(event_batches) if event_batches is not None else [[pygame.event.Event(pygame.QUIT)]]
        batch_iter = iter(batches)
        started_threads = []

        class FakeThread:
            def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, daemon=None):
                self.target = target
                self.name = name
                self.args = args
                self.kwargs = kwargs or {}
                self.daemon = daemon
                self.started = False
                started_threads.append(self)

            def start(self):
                self.started = True

        import threading

        monkeypatch.setattr(threading, "Thread", FakeThread)
        monkeypatch.setattr(
            pygame.event,
            "get",
            lambda: next(batch_iter, [pygame.event.Event(pygame.QUIT)]),
        )

        sys.modules.pop("final", None)
        spec = importlib.util.spec_from_file_location("final", str(final_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["final"] = mod
        exited_with = None
        try:
            spec.loader.exec_module(mod)
        except SystemExit as exc:
            exited_with = exc

        return SimpleNamespace(
            mod=mod,
            exited_with=exited_with,
            started_threads=started_threads,
        )

    yield _loader
    sys.modules.pop("final", None)
