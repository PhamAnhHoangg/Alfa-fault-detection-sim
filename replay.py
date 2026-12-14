"""Replay a real ALFA flight second by second through the fault detector.

Every number comes from the real ALFA flights (CMU, doi 10.1184/R1/12707963), via the per-second
table on Hugging Face (Alanbros12/alfa-per-second-table). Nothing is simulated or made up: the
"simulation" is a replay of recorded data, one second at a time, as if the plane were flying now.

    python replay.py --list
    python replay.py --flight 2018-09-11-11-56-30_engine_failure
    python replay.py --flight 2018-09-11-11-56-30_engine_failure --pitfall leak --video

Pitfalls you can switch on (same forest, one thing changed):
    none      honest: trained on other flights, 21 sensor features
    insample  the replayed flight is also in the training data
    leak      the 9 command columns (rc_out, cause_*) are added: they change when the fault is injected
    clock     the flight clock t is added as a feature
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
HF = "https://huggingface.co/datasets/Alanbros12/alfa-per-second-table/resolve/main/"
CAP = 30          # keep at most 30 s after the fault starts, as in alfa-fault-detection
THRESHOLD = 0.5   # fault probability that counts as "fault" for one second
PERSIST = 3       # alarm only after 3 such seconds in a row


def load():
    DATA.mkdir(exist_ok=True)
    for name in ("table.csv", "split.csv"):
        if not (DATA / name).exists():
            print(f"downloading {name} from Hugging Face")
            urllib.request.urlretrieve(HF + name, DATA / name)
    table = pd.read_csv(DATA / "table.csv")
    split = pd.read_csv(DATA / "split.csv")[["flight", "role"]]
    d = table.merge(split, on="flight").sort_values(["flight", "t"]).reset_index(drop=True)
    return d[~(d["t_rel_fault"] > CAP)].reset_index(drop=True)


def features(d, pitfall):
    allf = [c for c in d.columns if "__" in c]
    sensors = [c for c in allf if not c.startswith(("cause_", "rc_out"))]   # the 21 sensor features
    return {"leak": allf, "clock": sensors + ["t"]}.get(pitfall, sensors)


def train_rows(d, flight, pitfall):
    role = d.loc[d.flight == flight, "role"].iloc[0]
    dev = d["role"] != "test"
    if pitfall == "insample":
        return dev | (d.flight == flight)
    return dev & (d["role"] != role) if role != "test" else dev     # never train on the replayed flight's fold


def replay(d, flight, pitfall):
    feats = features(d, pitfall)
    tr = train_rows(d, flight, pitfall)
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   min_samples_leaf=5, n_jobs=-1, random_state=0)
    model.fit(d.loc[tr, feats], d.loc[tr, "label"])
    f = d[d.flight == flight].reset_index(drop=True)
    f["proba"] = model.predict_proba(f[feats])[:, 1]
    raw = (f["proba"] >= THRESHOLD).astype(int)
    f["alarm"] = raw.rolling(PERSIST, min_periods=PERSIST).min().fillna(0).astype(bool)
    return f[["flight", "t", "t_rel_fault", "label", "proba", "alarm"]]


def counts(f):
    y, a = f["label"] == 1, f["alarm"]
    return dict(tp=int((a & y).sum()), fp=int((a & ~y).sum()), fn=int((~a & y).sum()), tn=int((~a & ~y).sum()))


def report(f, pitfall):
    c = counts(f); n = len(f)
    acc = (c["tp"] + c["tn"]) / n
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else float("nan")
    first = f.loc[f["alarm"] & (f["label"] == 1), "t_rel_fault"]
    print(f"\n{f.flight.iloc[0]}   pitfall: {pitfall}")
    print(f"{n} seconds, {c['tp'] + c['fn']} fault seconds (label from ALFA)")
    print(f"TP {c['tp']}  FP {c['fp']}  FN {c['fn']}  TN {c['tn']}")
    print(f"accuracy = ({c['tp']} + {c['tn']}) / {n} = {acc:.1%}")
    print(f"recall   = {c['tp']} / {c['tp'] + c['fn']} = {rec:.1%}" if c["tp"] + c["fn"] else "recall   = no fault in this flight")
    if len(first):
        print(f"first alarm {first.iloc[0]:.1f} s after the fault started")


def video(f, pitfall, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=110)
    fault = f.loc[f.label == 1, "t"]
    writer = FFMpegWriter(fps=8)
    with writer.saving(fig, str(out), dpi=110):
        for i in range(1, len(f) + 1):
            s = f.iloc[:i]
            ax.clear()
            if len(fault):
                ax.axvspan(fault.min(), f.t.max(), color="#F5B7B1", alpha=0.4, label="real fault (ALFA label)")
            ax.plot(s.t, s.proba, color="#2C3E50", lw=2, label="fault probability")
            ax.axhline(THRESHOLD, color="grey", ls="--", lw=1)
            al = s[s.alarm]
            ax.scatter(al.t, [1.03] * len(al), color="#C0392B", marker="|", s=120, label="alarm")
            c = counts(s)
            ax.set_xlim(f.t.min(), f.t.max()); ax.set_ylim(0, 1.08)
            ax.set_xlabel("flight time t (s)"); ax.set_ylabel("probability")
            ax.set_title(f"{f.flight.iloc[0]}   pitfall: {pitfall}   t = {s.t.iloc[-1]:.0f} s\n"
                         f"TP {c['tp']}  FP {c['fp']}  FN {c['fn']}  TN {c['tn']}", fontsize=10)
            ax.legend(loc="upper left", fontsize=8)
            writer.grab_frame()
    plt.close(fig)
    print(f"video: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flight", default="2018-09-11-11-56-30_engine_failure")
    ap.add_argument("--pitfall", default="none", choices=["none", "insample", "leak", "clock"])
    ap.add_argument("--list", action="store_true", help="list the 46 flights and stop")
    ap.add_argument("--video", action="store_true", help="also write an mp4 of the replay (needs ffmpeg)")
    ap.add_argument("--quiet", action="store_true", help="do not print every second")
    a = ap.parse_args()

    d = load()
    if a.list:
        print(d.groupby("flight").agg(role=("role", "first"), fault=("fault_type", "first"),
                                      seconds=("t", "size"), fault_seconds=("label", "sum")).to_string())
        return
    if a.flight not in set(d.flight):
        raise SystemExit(f"unknown flight {a.flight}; see --list")

    f = replay(d, a.flight, a.pitfall)
    if not a.quiet:
        print(" t     t_fault  label  proba  alarm")
        for r in f.itertuples():
            print(f"{r.t:>4.0f}  {r.t_rel_fault:>7.1f}  {r.label:>5}  {r.proba:.2f}   {'ALARM' if r.alarm else ''}")
    report(f, a.pitfall)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{a.flight}__{a.pitfall}"
    f.to_csv(out.with_suffix(".csv"), index=False)
    if a.video:
        video(f, a.pitfall, out.with_suffix(".mp4"))


if __name__ == "__main__":
    main()
