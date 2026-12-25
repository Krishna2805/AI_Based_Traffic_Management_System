# AI-Based Traffic Management System

Three standalone modules for traffic signal control at a 4-way intersection: YOLOv8 vehicle detection that maps lane photos to green durations, a tabular Q-learning agent that schedules phases in a synthetic intersection, and a Pygame intersection simulation with a priority-based controller. The modules do not exchange data; each runs independently.

## Modules

- **YOLOv8 Object Detection (`Object Detection/src/`)**: Counts `car`, `motorcycle`, `bus`, and `truck` in up to 4 lane photos, scores each lane (`truck: 4`, `bus: 3`, `car: 2`, `motorcycle: 1`), and maps the score to a 10–30 s green time.
- **Q-Learning Signal Optimization (`Q-Learning model/src/`)**: Tabular Q-learning over 1,024 states with Poisson arrivals. On a 30-seed evaluation it cuts average vehicle wait by 11 % vs. round-robin (270.2 s vs. 302.3 s) and clears 8 % more vehicles (964.7 vs. 892.7), at the cost of higher max red time (358 s vs. 90 s). See [Q_LEARNING_README.md](Q-Learning%20model/Q_LEARNING_README.md).
- **2D Intersection Simulation (`Simulation/`)**: Pygame simulation with car-following, turning, priority-based green switching (min 10 s green, 5 s yellow), and a forced-green starvation guard when a red counter reaches 50 (the counter pauses during yellow and forced-green phases, so actual waits can be longer). Adapted from an open-source simulation; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Project Structure

```
AI_Based_Traffic_Management_System/
├── README.md
├── requirements.txt
├── requirements-dev.txt                # requirements.txt + pytest
├── THIRD_PARTY_NOTICES.md              # Simulation & sample-image attributions and licenses
├── LICENSES/                           # Third-party license texts
├── Object Detection/
│   ├── set1/                           # 6 sample lane photos (Wikimedia Commons)
│   └── src/
│       ├── classes.txt                 # COCO class labels
│       ├── main.py                     # Vehicle detection, counting & priority scoring
│       └── trafficsignal.py            # Tkinter 2x2 GUI showing green time per lane
├── Q-Learning model/
│   ├── Q_LEARNING_README.md            # RL formulation, results, design history & CLI
│   ├── PREREG.md                       # Pre-registered fairness experiment and result
│   └── src/
│       ├── QLearning.py                # Environment, agent, training & evaluation CLI
│       └── q_table.npy                 # Bundled pre-trained Q-table (1024x4)
├── Simulation/
│   ├── final.py                        # Pygame 2D intersection simulation
│   └── images/                         # Vehicle sprites & signal graphics
└── tests/                              # pytest suite
```

## Setup

### Prerequisites
- **Python 3.11 or 3.12** (tested on 3.11.9 and 3.12.13, Windows). Python 3.13 is not supported: on 3.13.12 the detection module crashes after inference (`OPENSSL_Uplink ... no OPENSSL_Applink`); the Q-learning module and simulation run there.
- On Linux, install `python3-tk` from your system package manager for Tkinter.
- Internet access on the first detection run to download `yolov8m.pt` (~50 MB).

### Installation

```bash
git clone https://github.com/Krishna2805/AI_Based_Traffic_Management_System.git
cd AI_Based_Traffic_Management_System
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, the PyPI `torch` wheel is CPU-only. For GPU support, install the CUDA builds of the `torch` and `torchvision` versions pinned in `requirements.txt` from <https://pytorch.org> before running `pip install -r requirements.txt`.

### Model Weights, Q-Table & Data
- **YOLOv8 weights (`yolov8m.pt`)**: Downloaded automatically to `Object Detection/src/yolov8m.pt` on the first run of `main.py` or `trafficsignal.py` (no training or fine-tuning is done here). To pre-fetch from the repo root, or download [yolov8m.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m.pt) manually into `Object Detection/src/`:
  ```bash
  python -c "from ultralytics import YOLO; YOLO('Object Detection/src/yolov8m.pt')"
  ```
- **Q-table (`q_table.npy`)**: Bundled at `Q-Learning model/src/q_table.npy` for `--demo-only`. Retraining takes ~20 s on CPU and is seeded.
- **Data**: No dataset download is required. Sample photos are in `Object Detection/set1/`; Q-learning and the simulation generate synthetic traffic.

Quick check after installing:
```bash
cd "Q-Learning model/src"
python QLearning.py --demo-only
```

## Running the Modules

### 1. Object Detection & Priority Scoring (`main.py`)
Prompts for up to 4 lane images (e.g. from `Object Detection/set1/`), draws detections, prints counts and priority scores, and keeps image windows open for 10 s (press `q` or close them to finish sooner; Cancel skips a lane without shifting later lane numbers).

```bash
cd "Object Detection/src"
python main.py
```

### 2. Signal Timing GUI (`trafficsignal.py`)
Runs `main.py`, then opens a Tkinter window with the priority and green time per processed lane (closes after 10 s or on `q`; edit `DISPLAY_SECONDS` in `main.py` to change the timeout).

```bash
cd "Object Detection/src"
python trafficsignal.py
```

With `lane1_empty_road.jpg`, `lane2_light_traffic.jpg`, `lane3_city_buses.jpg`, and `lane4_heavy_mixed.jpg`, priorities are `0, 6, 21, 40` → green times `10, 15, 25, 30` s (`extra_bus_truck_junction.jpg`: `40`, `extra_highway_jam.jpg`: `70`).

### 3. Q-Learning Signal Optimization (`QLearning.py`)
Trains for 2,000 episodes (saving to `q_table_trained.npy` by default) and evaluates against round-robin and longest-queue-first across 30 seeds:

```bash
cd "Q-Learning model/src"
python QLearning.py
```

Common flags (run `python QLearning.py --help` for all options):
```bash
python QLearning.py --demo-only          # Evaluate bundled q_table.npy without training
python QLearning.py --episodes 5000      # Custom episode count
python QLearning.py --verbose            # Print every training episode
python QLearning.py --out q_table.npy    # Overwrite the bundled table
```

**Design history** (30 seeds × 200 steps):

| Agent | Avg wait (s) | Cleared | Longest red (s) | Status |
|---|---:|---:|---:|---|
| Original reward (red time + queue + shaping) | 270.2 | 964.7 | 358.0 | **Shipped** |
| Queue-only reward | 230.3 | 905.7 | 2783.0 | Rejected (starves quiet roads) |
| Fairness-aware, 16,384 states ([pre-registered](Q-Learning%20model/PREREG.md)) | 311.9 | 859.8 | 654.0 | Rejected (failed all pass criteria) |
| Round-robin baseline | 302.3 | 892.7 | 90.0 | — |

### 4. 2D Intersection Simulation (`final.py`)
Opens a 1400×800 Pygame window capped at 60 FPS. Close the window to stop (auto-closes after 6,000 s).

```bash
cd Simulation
python final.py
```

## Tests

Run without a display, camera, or model download (YOLO, windows, and dialogs are replaced by fakes):

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

## Priority & Timing Rules

- **Vehicle weights**: `truck: 4`, `bus: 3`, `car: 2`, `motorcycle / bike: 1` (simulation also includes `rickshaw: 2`).
- **Green time mapping** (`trafficsignal.py`): `0` → `10s`, `< 10` → `15s`, `< 20` → `20s`, `< 30` → `25s`, `≥ 30` → `30s`.

## Third-Party Credits

- **Sample images (`Object Detection/set1/`)** and **Pygame simulation (`Simulation/final.py`, `Simulation/images/`)**: See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `LICENSES/` for full sources, authors, and Apache-2.0 / MIT / CC licenses.
