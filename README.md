# PDN fault margins

## 1. Choosing one reinforcement under single-branch outages

Add one M4 spur and a via stack to M7, offset 2.4 µm from an existing stack. At each pin, compare the two voltage drops under the same outage and current vector. With independent current limits, turn on exactly the positive sensitivity terms to maximize the increase. The margin is the largest series resistance that keeps every increase within 10 µV.

In AES window 1184, adding the path at u023 with 105 Ω lowers the chip peak by 3.220 µV while increasing the monitored pin's drop by 10.581 µV. The [four resistance settings](results/aes.csv) use a Kron reduction retaining both pins and the local edit ports.

| Layout | Sites | Cases | Intact pick → worst Ω | Outage-aware pick → worst Ω | Reversed pairs |
|---|---:|---:|---|---|---:|
| JPEG | 66 | 50,754 | u065 → 40.83 | u065 → 40.83 | 30 |
| tinyRocket | 46 | 27,922 | u007 → ∞ | u007 → ∞ | 55 |
| SweRV | 153 | 270,045 | u000 → 409.36 | u015 → ∞ | 200 |
| TPU | 66 | 53,526 | u000 → 722.84 | u011 → ∞ | 22 |
| **Total** | **331** | **402,247** | | | **307** |

Rank sites by their minimum margin over the intact grid and all powered single M2–M3 or M5–M6 stack outages. Break ties in site order. Of [402,247 cases](results/selection.csv), 220,495 have finite margins, 181,476 pass with the added stack open (∞), and 276 lose supply on the original grid. A reversal requires both orderings to exceed the combined resistance tolerances of the two sites.

## 2. Paired batches of 32 faults and M1 sign grouping

Both solvers reuse sparse factors and multi-right-hand-side fault responses. The paired solver forms the Woodbury difference at the edit ports, processes 32 outages at a time and stops when load witnesses and analytical bounds certify the interval. The M1 kernel aggregates all-positive regions, skips all-negative regions and visits individual pins only for mixed signs.

| Layout | Independent + M1 (s) | Paired + M1 (s) | Time saved |
|---|---:|---:|---:|
| JPEG | 56.57 | 29.42 | 48.00% |
| tinyRocket | 25.17 | 19.31 | 23.29% |
| SweRV | 277.31 | 163.67 | 40.98% |
| TPU | 31.20 | 21.03 | 32.59% |
| **Total** | **390.25** | **233.43** | **40.185%** |

[Timings](results/timing.csv) sum the per-layout medians of three cold runs per method, from placed design through extraction and output, on a Core Ultra 9 275HX. The 36 runs include an independent per-pin control. All classifications agreed and every finite interval contained its reference root. Maximum absolute residuals at finite witness points were 2.17 × 10⁻¹² µV for the independent controls and 9.59 × 10⁻¹² µV for the paired method. On pre-extracted inputs, switching the paired solver from per-pin to M1 reduced total solve time from 197.46 to 171.54 s (13.1%).

## Run

Use Python 3.13, a C++17 compiler (MSVC on Windows or GCC on Linux) and Docker with Linux containers. The benchmark builds the Nangate45 layouts from a pinned OpenROAD Flow Scripts image on first use.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 cvxopt==1.3.3 threadpoolctl==3.6.0 psutil==7.2.2
python scripts/aes.py
python scripts/benchmark.py
python scripts/benchmark.py --ablation
```

For one end-to-end pass use `python scripts/benchmark.py --chips tinyrocket --reps 1`. Add `--exact` to recompute every powered root after timing. Placed inputs live in `layouts/`. Each new `runs/` directory contains site margins, picks, pair counts, timings and per-case outputs.

## MIT License

Copyright (c) 2026 Duan-AH

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
