# Third-Party Notices

The Pygame simulation in `Simulation/` is adapted from projects by Mihir Gandhi.

## Adaptive-Traffic-Signal-Timer (Apache License 2.0)

Source: <https://github.com/mihir-m-gandhi/Adaptive-Traffic-Signal-Timer>, file `Code/YOLO/darkflow/simulation.py` and folder `Code/YOLO/darkflow/images/`.
Copyright 2020 Mihir Gandhi. Licensed under the Apache License, Version 2.0; the full text is in [`LICENSES/Apache-2.0-Adaptive-Traffic-Signal-Timer.txt`](LICENSES/Apache-2.0-Adaptive-Traffic-Signal-Timer.txt).

- `Simulation/final.py` is a modified version of that `simulation.py`. Its global configuration (signal defaults, lane start coordinates, signal, timer and count positions, stop lines, turn midpoints) and the `Vehicle` sprite structure come from it. The vehicle-following logic, priority-based signal controller and starvation guard were changed in this project.
- These images are copied unchanged from `Code/YOLO/darkflow/images/`: `Simulation/images/mod_int.png`, and `rickshaw.png` in `down/`, `left/`, `right/` and `up/`.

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

## Sample Images (`Object Detection/set1/`)

Every sample image below comes from [Wikimedia Commons](https://commons.wikimedia.org/) (license checked 2026-11-22). Each was downloaded as a 1280 px thumbnail, resized to 1024 px wide, and re-saved as JPEG (quality 85) without embedded metadata.

| File | Commons file page | Author | License | Original → saved |
|---|---|---|---|---|
| `lane1_empty_road.jpg` | [Empty road, Phatthalung, Thailand.jpg](https://commons.wikimedia.org/wiki/File:Empty_road,_Phatthalung,_Thailand.jpg) | Vyacheslav Argenberg | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | 3072×2048 → 1024×682 |
| `lane2_light_traffic.jpg` | [Küsnacht ZH Seestrasse mit Unterführung Postweg Bahnhof.jpg](https://commons.wikimedia.org/wiki/File:K%C3%BCsnacht_ZH_Seestrasse_mit_Unterf%C3%BChrung_Postweg_Bahnhof.jpg) | Saxifraga mutata | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | 5184×3888 → 1024×768 |
| `lane3_city_buses.jpg` | [Traffic Jam - Esplanade - SN Banerjee Road - Kolkata 2016-06-23 5136.JPG](https://commons.wikimedia.org/wiki/File:Traffic_Jam_-_Esplanade_-_SN_Banerjee_Road_-_Kolkata_2016-06-23_5136.JPG) | Biswarup Ganguly | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) | 4288×2848 → 1024×680 |
| `lane4_heavy_mixed.jpg` | [Traffic Congestion - Mathura Road - New Delhi 2014-05-13 2739.JPG](https://commons.wikimedia.org/wiki/File:Traffic_Congestion_-_Mathura_Road_-_New_Delhi_2014-05-13_2739.JPG) | Biswarup Ganguly | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) | 6016×4000 → 1024×681 |
| `extra_bus_truck_junction.jpg` | [Traffic Jam - Ultadanga Main Road - Ultadanga Junction - Kolkata 20170506112749.jpg](https://commons.wikimedia.org/wiki/File:Traffic_Jam_-_Ultadanga_Main_Road_-_Ultadanga_Junction_-_Kolkata_20170506112749.jpg) | Biswarup Ganguly | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) | 3264×1840 → 1024×578 |
| `extra_highway_jam.jpg` | [Cars in traffic in Auckland, New Zealand - copyright-free photo released to public domain.jpg](https://commons.wikimedia.org/wiki/File:Cars_in_traffic_in_Auckland,_New_Zealand_-_copyright-free_photo_released_to_public_domain.jpg) | Kiwiev | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | 5184×3456 → 1024×682 |
