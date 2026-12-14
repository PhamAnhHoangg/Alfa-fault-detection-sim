# alfa-fault-detection-sim

[![checks](https://github.com/PhamAnhHoangg/alfa-fault-detection-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/PhamAnhHoangg/alfa-fault-detection-sim/actions/workflows/ci.yml)

A flight replay for the fault detector of [alfa-fault-detection](https://github.com/PhamAnhHoangg/alfa-fault-detection). It plays a **real** recorded ALFA flight second by second, as if the plane were flying now, and the random forest decides every second whether there is a fault. You watch the fault probability, the alarm and the running counts (TP, FP, FN, TN) while the flight plays.

Only real data is used. The flights come from the ALFA dataset by Carnegie Mellon University: real flights of a small fixed-wing UAV (Carbon Z T-28) with engine and control-surface faults injected on purpose ([doi 10.1184/R1/12707963](https://doi.org/10.1184/R1/12707963)). The per-second table is downloaded from Hugging Face ([Alanbros12/alfa-per-second-table](https://huggingface.co/datasets/Alanbros12/alfa-per-second-table)) on the first run. Nothing is simulated by a physics engine and no number is made up.

| Honest detector | Same flight with the command columns leaked in |
|---|---|
| ![honest replay](docs/replay_none.gif) | ![leak replay](docs/replay_leak.gif) |

## What the replay shows

Each replay changes one thing and keeps the rest the same: same forest, same flight, same alarm rule (probability at least 0.5 for 3 seconds in a row). Flight `2018-09-11-11-56-30_engine_failure`, 115 seconds, 22 fault seconds:

| Pitfall | What changes | TP | FP | FN | TN | Accuracy | Recall | First alarm |
|---|---|---|---|---|---|---|---|---|
| none (honest) | trained on other flights, 21 sensor features | 10 | 0 | 12 | 93 | 89.6 % | 45.5 % | 11.5 s |
| insample | this flight is also in the training data | 20 | 0 | 2 | 93 | 98.3 % | 90.9 % | 1.5 s |
| leak | the 9 command columns are added; they change when the fault is injected | 20 | 0 | 2 | 93 | 98.3 % | 90.9 % | 1.5 s |
| clock | the flight clock t is added; faults always start late in a flight | 14 | 0 | 8 | 93 | 93.0 % | 63.6 % | 4.5 s |

Every pitfall makes the same flight look better than it is. The honest row also shows the accuracy trap: 89.6 % accuracy while more than half of the fault seconds are missed, because 93 of the 115 seconds are normal.

Formulas: accuracy = (TP + TN) / seconds, recall = TP / (TP + FN). The counts come from `results/<flight>__<pitfall>.csv`, one row per second with the ALFA label, the probability and the alarm.

## Run it

```
pip install -r requirements.txt
python replay.py --list                                        # the 46 flights
python replay.py --flight 2018-09-11-11-56-30_engine_failure   # honest replay, one line per second
python replay.py --flight 2018-09-11-11-56-30_engine_failure --pitfall leak --video
```

`--pitfall` is one of `none`, `insample`, `leak`, `clock`. `--video` writes an mp4 next to the CSV (needs ffmpeg).

How the forest is trained: `RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=5, random_state=0)`, the model of alfa-fault-detection. For a development flight it is trained on the other four development folds; for a test flight on all development flights. At most 30 seconds after each fault are kept, as in the main project.

## Repository

| Path | What it is |
|---|---|
| `replay.py` | the replay: download, train, play, count, video |
| `results/` | example replays of one engine flight (CSV and mp4) |
| `docs/` | the two GIFs above |
| `tools/` | MCP servers used during development (screen recorder, robotics) |

Earlier versions of this repo ran the detector on flights from the PX4 flight simulator. That part was removed so the project uses real flight data only; it is still in the git history.

## License

MIT, see `LICENSE`. The ALFA data is CC BY 4.0 by Keipour, Mousaei and Scherer.
