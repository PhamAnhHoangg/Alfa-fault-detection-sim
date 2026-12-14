# alfa-fault-detection-sim

[![checks](https://github.com/PhamAnhHoangg/alfa-fault-detection-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/PhamAnhHoangg/alfa-fault-detection-sim/actions/workflows/ci.yml)

A flight replay for the fault detector of [alfa-fault-detection](https://github.com/PhamAnhHoangg/alfa-fault-detection). It plays a **real** recorded ALFA flight second by second, as if the plane were flying now, and the random forest decides every second whether there is a fault. Each ML evaluation pitfall from the main project is replayed next to the honest detector, so you can watch how one mistake makes the same flight look better than it is.

Only real data is used. The flights come from the ALFA dataset by Carnegie Mellon University: real flights of a small fixed-wing UAV (Carbon Z T-28) with engine and control-surface faults injected on purpose ([doi 10.1184/R1/12707963](https://doi.org/10.1184/R1/12707963)). The per-second table is downloaded from Hugging Face ([Alanbros12/alfa-per-second-table](https://huggingface.co/datasets/Alanbros12/alfa-per-second-table)) on the first run. No number is made up.

![Honest detector above, the same flight with the leaky command columns below](docs/pitfalls/step03_leak.gif)

*Top: the honest detector. Bottom: the same forest with the 9 command columns added (step 3). Red band: the real fault from the ALFA label. Red ticks: alarms.*

## Simulated flight tests

Flight tests of the detector in the Gazebo Harmonic flight simulator, with its rc_cessna fixed-wing plane: the engine is cut in mid-air and the live dashboard raises the alarm. These flights are simulated, not real, so none of their numbers are used in the results below.

![Simulated flight test: chase camera and live dashboard side by side, engine cut at 25.4 s, alarm at 28 s](docs/sim_flight_tests/demo_side_by_side.gif)

*Chase camera on the left, live alarm dashboard on the right. Engine cut at 25.4 s, alarm at 28 s. [MP4 version](docs/sim_flight_tests/demo_side_by_side.mp4).*

![Simulated flight test: dashboard replay, engine cut at 25 s, alarm 2.6 s later](docs/sim_flight_tests/demo_dashboard.gif)

*Dashboard replay of a simulated flight test. The simulator scripts are in the git history (commit 1782095).*

## The 10 pitfalls, replayed

The steps and their order follow `pitfalls/pitfalls.py` in alfa-fault-detection. Every replay uses the same forest and the same alarm rule (probability at least 0.5 for 3 seconds in a row) and changes one thing.

### Steps on one flight

Flight `2018-09-11-11-56-30_engine_failure` (a locked test flight), 115 seconds, 22 fault seconds. Counts from `results/2018-09-11-11-56-30_engine_failure__steps.csv`.

| Step | Pitfall | What changes | TP | FP | FN | TN | Accuracy | F1 | Replay |
|---|---|---|---|---|---|---|---|---|---|
| | honest | trained on other flights, 21 sensor features | 10 | 0 | 12 | 93 | 89.6 % | 0.62 | |
| 1 | scored on its own training data | this flight is also in the training data | 20 | 0 | 2 | 93 | 98.3 % | 0.95 | [GIF](docs/pitfalls/step01_insample.gif) |
| 2 | shuffled row split | rows shuffled into folds, so this flight's own seconds are in training | 11 | 0 | 11 | 93 | 90.4 % | 0.67 | [GIF](docs/pitfalls/step02_rowsplit.gif) |
| 3 | leaky command columns | the 9 command columns are added; they change when the fault is injected | 20 | 0 | 2 | 93 | 98.3 % | 0.95 | [GIF](docs/pitfalls/step03_leak.gif) |
| 4 | features from the future | every feature replaced by its value 5 s later (last 5 s dropped: 110 seconds, 17 fault seconds) | 10 | 0 | 7 | 93 | 93.6 % | 0.74 | [GIF](docs/pitfalls/step04_future.gif) |
| 5 | clock shortcut | the flight clock t is added; faults always start late in a flight | 14 | 0 | 8 | 93 | 93.0 % | 0.78 | [GIF](docs/pitfalls/step05_clock.gif) |
| 9 | threshold tuned on this flight | the threshold that gives the best F1 on this flight is picked: 0.25 | 22 | 5 | 0 | 88 | 95.7 % | 0.90 | [GIF](docs/pitfalls/step09_peek.gif) |

Every pitfall gives a higher F1 than the honest 0.62. Step 9 catches every fault second, but only because the threshold was chosen after looking at this flight, and it also raises 5 false alarms before the fault.

### Step 6 replayed: the accuracy trap

`python replay.py --accuracy-trap` streams all 37 development flights second by second and counts the same forest answers twice. Top: all 3279 real seconds (508 faults, 15.5 %). Bottom: the same 508 fault seconds plus 508 normal seconds drawn at random (seed 0), so half are faults.

![Accuracy trap replay: with the real class imbalance above, balanced below](docs/pitfalls/step06_accuracy_trap.gif)

| | Seconds | TP | FP | FN | TN | Always "normal" | Forest accuracy | Recall |
|---|---|---|---|---|---|---|---|---|
| with the trap (real share) | 3279 | 194 | 16 | 314 | 2755 | 84.5 % | 89.9 % | 38.2 % |
| without the trap (balanced) | 1016 | 194 | 1 | 314 | 507 | 50.0 % | 69.0 % | 38.2 % |

The forest and its answers on the fault seconds do not change, so recall stays 38.2 %. Only the number of normal seconds changes, and accuracy falls from 89.9 % to 69.0 %. The high accuracy came from the many normal seconds, not from finding faults. Running values per second: `results/accuracy_trap__with.csv` and `results/accuracy_trap__without.csv`.

### Steps on all flights

Steps 6, 7, 8 and 10 only show up over many flights. `python replay.py --summary` replays all 37 development flights (3279 seconds, 508 fault seconds), each one predicted by a forest trained on the other session folds. Counts from `results/summary_steps_6_7_8_10.csv`.

![Steps 6, 7, 8 and 10 over all development flights](docs/pitfalls/summary_steps_6_7_8_10.png)

| Step | Pitfall | Result |
|---|---|---|
| 6 | accuracy trap | always saying "normal" scores 84.5 % accuracy and catches nothing. The forest scores 89.9 % (TP 194, FP 16, FN 314, TN 2755) but catches only 38.2 % of fault seconds |
| 7 | unrepresentative test data | F1 per fault type: engine 0.74, elevator 0.14, aileron 0.07, rudder 0.03. The average hides that only engine faults are found |
| 8 | fold noise | F1 per session fold: 0.41, 0.78, 0.47, 0.35, 0.52. One split alone could report 0.35 or 0.78 |
| 10 | calibration | Brier score 0.085 (0.131 when always predicting the base rate). When the forest says 30 to 40 %, only 17 % of those seconds are faults; when it says 70 to 80 %, all 33 are |

Formulas: accuracy = (TP + TN) / seconds, recall = TP / (TP + FN), F1 = 2TP / (2TP + FP + FN), Brier = mean((p - y)^2).

## Run it

```
pip install -r requirements.txt
python replay.py --list                                         # the 46 flights
python replay.py                                                # honest replay, one line per second
python replay.py --pitfall leak --video                         # honest above, leak below, as mp4
python replay.py --flight <name from --list> --pitfall clock    # any flight, any pitfall
python replay.py --summary                                      # steps 6, 7, 8, 10
python replay.py --accuracy-trap                                # step 6 as a replay video
python replay.py --all-videos                                   # every one-flight step, GIFs in docs/pitfalls
```

`--pitfall` is one of `none`, `insample`, `rowsplit`, `leak`, `future`, `clock`, `peek`. Videos need ffmpeg.

How the forest is trained: `RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=5, random_state=0)`, the model of alfa-fault-detection. For a development flight it is trained on the other four session folds; for a test flight on all development flights. At most 30 seconds after each fault are kept, as in the main project. With these settings the summary reproduces the main project's numbers exactly.

## Repository

| Path | What it is |
|---|---|
| `replay.py` | the replay: download, train, play, count, video, summary |
| `results/` | the replays of one engine flight (CSV and mp4 per pitfall) and the summary CSV |
| `docs/pitfalls/` | one GIF per one-flight step, the accuracy trap replay and the summary chart |
| `docs/sim_flight_tests/` | the simulated flight test videos |
| `tools/` | MCP servers used during development (screen recorder, robotics) |

The results in this repo use real flight data only. The simulated flight tests are shown separately above.

## License

MIT, see `LICENSE`. The ALFA data is CC BY 4.0 by Keipour, Mousaei and Scherer.
