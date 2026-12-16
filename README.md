# Intelligent AI-Based Traffic Management System

Three independent modules for adaptive signal control at a 4-way intersection: YOLOv8 vehicle detection that turns lane images into green-signal durations, a tabular Q-learning agent that picks which road gets green, and a Pygame intersection simulation with a priority-based signal controller. The modules do not exchange data; each one runs on its own. The architecture and design notes are in [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

---

## 🌟 Key Features

- **YOLOv8 Object Detection**: Detects and counts vehicle types (`car`, `motorcycle`, `bus`, `truck`) in intersection lane images.
- **Priority-Based Green Times**: Scores each lane with vehicle weights (`truck: 4`, `bus: 3`, `car: 2`, `motorcycle: 1`) and maps the score to a green duration of 10–30 s.
- **Reinforcement Learning (Q-Learning)**: Tabular Q-learning over 1,024 states, trained on a synthetic intersection with Poisson arrivals. On a 30-seed evaluation it cuts average vehicle wait by 11 % versus fixed round-robin (270.2 s vs 302.3 s) and clears 8 % more vehicles (964.7 vs 892.7). The cost is fairness: its longest red time averages 358 s, against 90 s for round-robin. Details and the design history are in [Q_LEARNING_README.md](Q-Learning%20model/Q_LEARNING_README.md).
- **Pygame 2D Intersection Simulation**: Vehicles spawn on four approaches, follow each other, stop at red, and some turn. A controller gives green to the approach with the highest waiting-vehicle priority and schedules a forced green when an approach's red counter reaches 50. The counter pauses during yellow and forced-green phases, so actual waits can be longer. Adapted from an open-source simulation; see [Credits](#-credits).

---

## 📂 Project Structure

```
AI_Based_Traffic_Management_System/
├── README.md                           # Project quickstart & setup guide
├── PROJECT_CONTEXT.md                  # Architecture, data flow and design notes
├── requirements.txt                    # Pinned Python dependencies
├── THIRD_PARTY_NOTICES.md              # Attribution for adapted code and images
├── LICENSES/                           # Third-party license texts
├── Object Detection/
│   ├── set1/                           # Sample lane images (Wikimedia Commons, see set1/CREDITS.md)
│   └── src/
│       ├── classes.txt                 # COCO class labels
│       ├── main.py                     # Object detection, vehicle counting & priority scoring
│       └── trafficsignal.py            # Tkinter GUI showing the green time per lane
├── Q-Learning model/
│   ├── Q_LEARNING_README.md            # RL design, results, design history and CLI
│   ├── PREREG.md                       # Pre-registered fairness experiment and its result
│   └── src/
│       ├── QLearning.py                # RL environment, tabular agent, training & evaluation
│       └── q_table.npy                 # Bundled trained Q-table
└── Simulation/
    ├── final.py                        # Pygame 2D intersection simulation
    └── images/                         # Vehicle sprites & signal graphics
```

---

## ⚙️ Prerequisites & Setup

### 1. Prerequisites
- **Python 3.11 or 3.12** (tested on 3.11.9 and 3.12.13, Windows). Python 3.13 is not supported: on 3.13.12 the detection module crashes after inference (`OPENSSL_Uplink ... no OPENSSL_Applink`); the Q-learning module and the simulation do run there.
- On Linux, Tkinter comes from the system package (`python3-tk`); it is not installed by pip.
- An internet connection on the first run of the detection module, to download `yolov8m.pt` (about 50 MB).

### 2. Installation

Clone the repository and install required Python packages:

```bash
git clone https://github.com/Krishna2805/AI_Based_Traffic_Management_System.git
cd AI_Based_Traffic_Management_System
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, the `torch` wheel from PyPI is CPU-only. To use a GPU there, install the CUDA builds of the `torch` and `torchvision` versions pinned in `requirements.txt` (see <https://pytorch.org>) before running the last command.

### 3. Model Weights, Q-Table & Data
- **YOLOv8 Medium (`yolov8m.pt`)**: The first run of `main.py` or `trafficsignal.py` downloads the COCO-pretrained weights to `Object Detection/src/yolov8m.pt`; later runs reuse that file. The project does not train or fine-tune YOLO. To fetch the weights beforehand, run this from the repository root, or download [yolov8m.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m.pt) in a browser and put it in that folder:

  ```bash
  python -c "from ultralytics import YOLO; YOLO('Object Detection/src/yolov8m.pt')"
  ```
- **Pre-Trained Q-Table (`q_table.npy`)**: A trained 1,024-state Q-table is bundled at `Q-Learning model/src/q_table.npy`, so you can run the evaluation without training. To retrain it, see [Module 3](#module-3-q-learning-signal-optimization-reinforcement-learning). Training takes about 20 seconds on a laptop CPU and is seeded, so it is reproducible.
- **Data**: There is no dataset to download. The sample lane images are in `Object Detection/set1/`, and the Q-learning environment and the simulation generate their own traffic.

**Quick check after installing:**
```bash
cd "Q-Learning model/src"
python QLearning.py --demo-only
```

---

## 🚀 How to Run the Modules

### Module 1: Object Detection & Priority Calculation
Asks for up to 4 lane images, detects vehicles, prints the counts and a priority score per lane, and shows each annotated image.

```bash
cd "Object Detection/src"
python main.py
```
*Note: A file dialog opens 4 times; pick lane images (for example from `Object Detection/set1/`) or press Cancel to skip one (the other images keep their lane numbers). The image windows close after 10 seconds; press `q` in one of them, or close them all, to finish sooner.*

---

### Module 2: Traffic Signal Timing GUI
Runs Module 1 first, then opens a Tkinter window with the priority and green time for each processed image. The window closes after 10 seconds, or sooner when you press `q` in it. To change the 10 seconds, edit `DISPLAY_SECONDS` in `main.py`.

```bash
cd "Object Detection/src"
python trafficsignal.py
```

With the sample images `lane1_empty_road.jpg`, `lane2_light_traffic.jpg`, `lane3_city_buses.jpg` and `lane4_heavy_mixed.jpg`, the window shows priorities 0, 6, 21 and 40, which give green times of 10, 15, 25 and 30 seconds. The two `extra_*.jpg` images score 40 (`extra_bus_truck_junction.jpg`) and 70 (`extra_highway_jam.jpg`).

---

### Module 3: Q-Learning Signal Optimization (Reinforcement Learning)
Trains a tabular Q-learning agent for 2,000 episodes, then compares it with round-robin and longest-queue-first baselines on 30 seeds.

```bash
cd "Q-Learning model/src"
python QLearning.py
```

**CLI Options:**
```bash
python QLearning.py --episodes 5000     # Train for 5,000 episodes
python QLearning.py --demo-only          # Evaluate the bundled q_table.npy without training
python QLearning.py --verbose            # Print every training episode
python QLearning.py --out q_table.npy    # Train and replace the bundled table
```

All options are listed by `python QLearning.py --help`. By default, training saves to `q_table_trained.npy` and leaves the bundled `q_table.npy` unchanged.

**Design history** (30 seeds × 200 steps, same traffic for every policy):

| Agent | Avg wait (s) | Vehicles cleared | Longest red (s) | Status |
|---|---:|---:|---:|---|
| Original reward (red time + queue + shaping) | 270.2 | 964.7 | 358.0 | **Shipped** |
| Queue-only reward | 230.3 | 905.7 | 2783.0 | Rejected: starves quiet roads |
| Fairness-aware, 16,384 states ([pre-registered](Q-Learning%20model/PREREG.md)) | 311.9 | 859.8 | 654.0 | Rejected: failed all pass criteria |
| Round-robin baseline | 302.3 | 892.7 | 90.0 | — |

---

### Module 4: 2D Traffic Intersection Simulation
Opens a 1400×800 Pygame window, capped at 60 FPS. Vehicles arrive on all four approaches, and each signal shows its current priority score (`P:`) and its number of waiting vehicles. Close the window to stop; otherwise it closes by itself after 6,000 seconds.

```bash
cd Simulation
python final.py
```

---

## 📊 System Architecture & Priorities

- **Vehicle Priority Weightings** (detection module and simulation):
  - `Truck`: Weight 4
  - `Bus`: Weight 3
  - `Car`: Weight 2
  - `Motorcycle / Bike`: Weight 1
  - The simulation also has auto-rickshaws (weight 2).

- **Green Time Mapping Rule** (detection module):
  - Priority = `0` → Green Time = `10s` (Minimum duration)
  - Priority `< 10` → Green Time = `15s`
  - Priority `< 20` → Green Time = `20s`
  - Priority `< 30` → Green Time = `25s`
  - Priority `≥ 30` → Green Time = `30s` (Maximum allocated duration)

---

## 🙏 Credits

### Sample images (`Object Detection/set1/`)

From Wikimedia Commons, resized to 1024 px wide and re-saved without metadata. Details are in [set1/CREDITS.md](Object%20Detection/set1/CREDITS.md).

| File | Source (Commons file page) | Author | Licence |
|---|---|---|---|
| `lane1_empty_road.jpg` | [Empty road, Phatthalung, Thailand](https://commons.wikimedia.org/wiki/File:Empty_road,_Phatthalung,_Thailand.jpg) | Vyacheslav Argenberg | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
| `lane2_light_traffic.jpg` | [Küsnacht ZH Seestrasse mit Unterführung Postweg Bahnhof](https://commons.wikimedia.org/wiki/File:K%C3%BCsnacht_ZH_Seestrasse_mit_Unterf%C3%BChrung_Postweg_Bahnhof.jpg) | Saxifraga mutata | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `lane3_city_buses.jpg` | [Traffic Jam - Esplanade - SN Banerjee Road - Kolkata](https://commons.wikimedia.org/wiki/File:Traffic_Jam_-_Esplanade_-_SN_Banerjee_Road_-_Kolkata_2016-06-23_5136.JPG) | Biswarup Ganguly | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `lane4_heavy_mixed.jpg` | [Traffic Congestion - Mathura Road - New Delhi](https://commons.wikimedia.org/wiki/File:Traffic_Congestion_-_Mathura_Road_-_New_Delhi_2014-05-13_2739.JPG) | Biswarup Ganguly | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `extra_bus_truck_junction.jpg` | [Traffic Jam - Ultadanga Main Road - Kolkata](https://commons.wikimedia.org/wiki/File:Traffic_Jam_-_Ultadanga_Main_Road_-_Ultadanga_Junction_-_Kolkata_20170506112749.jpg) | Biswarup Ganguly | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `extra_highway_jam.jpg` | [Cars in traffic in Auckland, New Zealand](https://commons.wikimedia.org/wiki/File:Cars_in_traffic_in_Auckland,_New_Zealand_-_copyright-free_photo_released_to_public_domain.jpg) | Kiwiev | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

### Simulation

`Simulation/final.py` and several images in `Simulation/images/` are adapted from [Adaptive-Traffic-Signal-Timer](https://github.com/mihir-m-gandhi/Adaptive-Traffic-Signal-Timer) (Apache License 2.0) and [Basic-Traffic-Intersection-Simulation](https://github.com/mihir-m-gandhi/Basic-Traffic-Intersection-Simulation) (MIT License), both by Mihir Gandhi. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for what was taken and the license texts.
