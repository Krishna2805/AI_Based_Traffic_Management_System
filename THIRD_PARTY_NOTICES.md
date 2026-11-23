# Third-Party Notices

The Pygame simulation in `Simulation/` is adapted from projects by Mihir Gandhi.

## Adaptive-Traffic-Signal-Timer (Apache License 2.0)

Source: <https://github.com/mihir-m-gandhi/Adaptive-Traffic-Signal-Timer>, file `Code/YOLO/darkflow/simulation.py` and folder `Code/YOLO/darkflow/images/`.
Copyright 2020 Mihir Gandhi. Licensed under the Apache License, Version 2.0; the full text is in [`LICENSES/Apache-2.0-Adaptive-Traffic-Signal-Timer.txt`](LICENSES/Apache-2.0-Adaptive-Traffic-Signal-Timer.txt).

- `Simulation/final.py` is a modified version of that `simulation.py`. Its global configuration (signal defaults, lane start coordinates, signal, timer and count positions, stop lines, turn midpoints) and the `Vehicle` sprite structure come from it. The vehicle-following logic, priority-based signal controller and starvation guard were changed in this project.
- These images are copied unchanged from `Code/YOLO/darkflow/images/`: `Simulation/images/mod_int.png`, `intersection.jpg`, `car1.png`, `car2.jpg`, and `rickshaw.png` in `down/`, `left/`, `right/` and `up/`.

## Basic-Traffic-Intersection-Simulation (MIT License)

Source: <https://github.com/mihir-m-gandhi/Basic-Traffic-Intersection-Simulation>. The same lane and signal coordinates appear there, and its `images/intersection.png` is byte-identical to `Simulation/images/mod_int.png`.

```
MIT License

Copyright (c) 2021 Mihir Gandhi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
