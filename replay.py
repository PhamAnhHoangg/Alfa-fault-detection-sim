"""Replay real ALFA flights through the fault detector, one ML pitfall at a time.

Every number comes from the real ALFA flights (CMU, doi 10.1184/R1/12707963), via the per-second
table on Hugging Face (Alanbros12/alfa-per-second-table). Nothing is simulated or made up: the
"simulation" is a replay of recorded data, one second at a time, as if the plane were flying now.

The 10 steps follow alfa-fault-detection (pitfalls/pitfalls.py), in the same order. Steps on one flight
change one thing and replay it next to the honest detector; steps 6, 7, 8 and 10 need all flights.

    python replay.py --list
    python replay.py --flight 2018-09-11-11-56-30_engine_failure                     # honest replay
    python replay.py --flight 2018-09-11-11-56-30_engine_failure --pitfall leak --video
    python replay.py --summary                                                        # steps 6, 7, 8, 10
    python replay.py --accuracy-trap                                                  # step 6 as a replay video
    python replay.py --all-videos                                                     # docs/pitfalls/*.gif

One-flight pitfalls (same forest, same flight, one thing changed):
    1 insample  the replayed flight is also in the training data
    2 rowsplit  rows are shuffled into folds, so neighbouring seconds of this flight are in training
    3 leak      the 9 command columns (rc_out, cause_*) are added; they change when the fault is injected
    4 future    every feature is replaced by its own value 5 s later
    5 clock     the flight clock t is added as a feature
    9 peek      the alarm threshold is tuned on the replayed flight itself
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
DATA, RESULTS, DOCS = HERE / "data", HERE / "results", HERE / "docs" / "pitfalls"
HF = "https://huggingface.co/datasets/Alanbros12/alfa-per-second-table/resolve/main/"
CAP = 30          # keep at most 30 s after the fault starts, as in alfa-fault-detection
THRESHOLD = 0.5   # fault probability that counts as "fault" for one second
PERSIST = 3       # alarm only after 3 such seconds in a row
FLIGHT = "2018-09-11-11-56-30_engine_failure"
STEP = {"insample": 1, "rowsplit": 2, "leak": 3, "future": 4, "clock": 5, "peek": 9}
NAME = {"none": "honest", "insample": "scored on its own training data", "rowsplit": "shuffled row split",
        "leak": "leaky command columns", "future": "features from 5 s in the future", "clock": "clock shortcut",
        "peek": "threshold tuned on this flight"}


def rf(seed=0):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                  min_samples_leaf=5, n_jobs=-1, random_state=seed)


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


def features(d, pitfall="none"):
    allf = [c for c in d.columns if "__" in c]
    sensors = [c for c in allf if not c.startswith(("cause_", "rc_out"))]   # the 21 sensor features
    return {"leak": allf, "clock": sensors + ["t"]}.get(pitfall, sensors)


def alarms(f, proba, thr):
    raw = pd.Series((proba >= thr).astype(int), index=f.index)
    return raw.groupby(f["flight"]).transform(lambda x: x.rolling(PERSIST, min_periods=PERSIST).min()).fillna(0).astype(bool)


def counts(y, a):
    y, a = np.asarray(y) == 1, np.asarray(a, bool)
    return dict(tp=int((a & y).sum()), fp=int((a & ~y).sum()), fn=int((~a & y).sum()), tn=int((~a & ~y).sum()))


def f1(c):
    return 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]) if c["tp"] + c["fp"] + c["fn"] else float("nan")


def replay(d, flight, pitfall="none"):
    """Probabilities and alarms for one flight, with at most one pitfall switched on."""
    feats = features(d, pitfall)
    if pitfall == "future":                                   # feature(t) := feature(t + 5) in the same flight
        d = d.copy()
        d[feats] = d.groupby("flight")[feats].shift(-5)
        d = d.dropna(subset=feats).reset_index(drop=True)
    me = (d.flight == flight).to_numpy()
    dev = (d.role != "test").to_numpy()
    role = d.loc[me, "role"].iloc[0]
    f = d[me].copy()
    if pitfall == "rowsplit":                                 # shuffled rows: this flight's own seconds land in training
        pool = np.where(dev | me)[0]
        f["proba"] = np.nan
        for tr, te in KFold(5, shuffle=True, random_state=0).split(pool):
            m = rf().fit(d.iloc[pool[tr]][feats], d.iloc[pool[tr]]["label"])
            mine = pool[te][me[pool[te]]]
            if len(mine):
                f.loc[mine, "proba"] = m.predict_proba(d.iloc[mine][feats])[:, 1]
    else:
        tr = dev | me if pitfall == "insample" else (dev & (d.role != role).to_numpy() if role != "test" else dev)
        f["proba"] = rf().fit(d.loc[tr, feats], d.loc[tr, "label"]).predict_proba(f[feats])[:, 1]
    thr = THRESHOLD
    if pitfall == "peek" and f.label.any():                   # best threshold on the flight being scored
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
        thr = max(grid, key=lambda t: (f1(counts(f.label, alarms(f, f.proba.to_numpy(), t))), -abs(t - 0.5)))
    f["alarm"] = alarms(f, f.proba.to_numpy(), thr)
    f["threshold"] = thr
    return f[["flight", "t", "t_rel_fault", "label", "proba", "alarm", "threshold"]].reset_index(drop=True)


def report(f, pitfall):
    c = counts(f.label, f.alarm); n = len(f)
    faults = c["tp"] + c["fn"]
    first = f.loc[f.alarm & (f.label == 1), "t_rel_fault"]
    step = f"step {STEP[pitfall]}, " if pitfall in STEP else ""
    print(f"\n{f.flight.iloc[0]}   {step}{NAME[pitfall]}   threshold {f.threshold.iloc[0]:.2f}")
    print(f"{n} seconds, {faults} fault seconds (label from ALFA)")
    print(f"TP {c['tp']}  FP {c['fp']}  FN {c['fn']}  TN {c['tn']}")
    print(f"accuracy = ({c['tp']} + {c['tn']}) / {n} = {(c['tp'] + c['tn']) / n:.1%}")
    if faults:
        print(f"recall   = {c['tp']} / {faults} = {c['tp'] / faults:.1%}   F1 = {f1(c):.2f}")
    if len(first):
        print(f"first alarm {first.iloc[0]:.1f} s after the fault started")
    return c


# ---------- steps 6, 7, 8, 10: need every development flight
def out_of_fold(d):
    """Every development second, predicted by a forest trained on the other session folds."""
    dev = d[d.role != "test"].reset_index(drop=True)
    feats = features(dev)
    proba = np.full(len(dev), np.nan)
    for k in sorted(dev.role.unique()):                       # leave one session fold out, as in the main repo
        te = (dev.role == k).to_numpy()
        proba[te] = rf().fit(dev.loc[~te, feats], dev.loc[~te, "label"]).predict_proba(dev.loc[te, feats])[:, 1]
    dev["proba"], dev["alarm"] = proba, alarms(dev, proba, THRESHOLD)
    return dev


def summary(d):
    dev = out_of_fold(d)
    proba = dev.proba.to_numpy()
    y = dev.label.to_numpy() == 1
    c = counts(y, dev.alarm); n = len(dev)
    rows = [dict(step=6, check="always says normal", accuracy=(c["fp"] + c["tn"]) / n, recall=0.0, f1=0.0, seconds=n),
            dict(step=6, check="forest", accuracy=(c["tp"] + c["tn"]) / n, recall=c["tp"] / y.sum(), f1=f1(c), seconds=n, **c)]
    for ft in ["engine", "elevator", "aileron", "rudder"]:
        m = dev.fault_type.isin([ft, "none"]).to_numpy()
        cc = counts(y[m], dev.alarm[m])
        rows.append(dict(step=7, check=ft, f1=f1(cc), recall=cc["tp"] / max(cc["tp"] + cc["fn"], 1),
                         flights=dev[dev.fault_type == ft].flight.nunique(), seconds=int(m.sum()), **cc))
    for k in sorted(dev.role.unique()):
        m = (dev.role == k).to_numpy()
        cc = counts(y[m], dev.alarm[m])
        rows.append(dict(step=8, check=k, f1=f1(cc), fault_share=y[m].mean(), seconds=int(m.sum()), **cc))
    brier, base = float(np.mean((proba - y) ** 2)), float(np.mean((y.mean() - y) ** 2))
    rows.append(dict(step=10, check="Brier forest", value=brier))
    rows.append(dict(step=10, check="Brier always base rate", value=base))
    bins = pd.cut(proba, np.linspace(0, 1, 11), include_lowest=True)
    rel = pd.DataFrame({"p": proba, "y": y}).groupby(bins, observed=True).agg(mean_p=("p", "mean"), fault_share=("y", "mean"), n=("y", "size"))
    for b, r in rel.iterrows():
        rows.append(dict(step=10, check=f"bin {b}", mean_p=r.mean_p, fault_share=r.fault_share, seconds=int(r.n)))
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "summary_steps_6_7_8_10.csv", index=False)

    print(f"{n} development seconds from {dev.flight.nunique()} real ALFA flights, {int(y.sum())} fault seconds\n")
    print(f"step 6  accuracy trap: always normal {(c['fp'] + c['tn']) / n:.1%} accuracy, recall 0 %")
    print(f"        forest TP {c['tp']} FP {c['fp']} FN {c['fn']} TN {c['tn']}: accuracy {(c['tp'] + c['tn']) / n:.1%}, recall {c['tp'] / y.sum():.1%}")
    print("step 7  F1 per fault type: " + ", ".join(f"{r['check']} {r['f1']:.2f}" for r in rows if r["step"] == 7))
    print("step 8  F1 per fold:       " + ", ".join(f"{r['check']} {r['f1']:.2f}" for r in rows if r["step"] == 8))
    print(f"step 10 Brier {brier:.3f} (always the base rate: {base:.3f})")
    print(rel.round(2).to_string())
    chart(out)


def chart(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    s6 = out[out.step == 6]
    x = np.arange(2)
    ax[0].bar(x - 0.2, 100 * s6.accuracy, 0.4, color="#7F8C8D", label="accuracy")
    ax[0].bar(x + 0.2, 100 * s6.recall, 0.4, color="#C0392B", label="faults caught (recall)")
    ax[0].set_xticks(x, ["always normal", "forest"]); ax[0].set_ylim(0, 105); ax[0].legend(fontsize=8)
    ax[0].set_title("Step 6  accuracy trap (%)")
    s7 = out[out.step == 7]
    ax[1].bar(s7.check, s7.f1, color="#2C3E50"); ax[1].set_ylim(0, 1); ax[1].set_title("Step 7  F1 per fault type")
    s8 = out[out.step == 8]
    ax[2].bar(s8.check, s8.f1, color="#2C3E50"); ax[2].set_ylim(0, 1); ax[2].set_title("Step 8  F1 per fold")
    b = out[(out.step == 10) & out.check.str.startswith("bin")]
    ax[3].plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="perfectly calibrated")
    ax[3].plot(b.mean_p, b.fault_share, "o-", color="#C0392B", label="forest")
    ax[3].set_xlabel("predicted probability"); ax[3].set_ylabel("real fault share"); ax[3].legend(fontsize=8)
    ax[3].set_title("Step 10  calibration")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.005, "Real ALFA development flights, results/summary_steps_6_7_8_10.csv", ha="center", fontsize=8, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    DOCS.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOCS / "summary_steps_6_7_8_10.png", dpi=120)
    plt.close(fig)


# ---------- step 6 as a replay: the same answers counted with and without the class imbalance
def accuracy_trap(d, frames=240):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    dev = out_of_fold(d)
    balanced = pd.concat([dev[dev.label == 1], dev[dev.label == 0].sample(n=int((dev.label == 1).sum()), random_state=0)])
    balanced = balanced.sort_index()                          # keep flight order, as in a replay
    cases = [("WITH the accuracy trap: all real seconds", dev), ("WITHOUT the trap: same faults + as many normal seconds", balanced)]
    runs = []
    for title, s in cases:
        y, a = (s.label == 1).to_numpy(), s.alarm.to_numpy(bool)
        n = np.arange(1, len(s) + 1)
        tp, tn = np.cumsum(a & y), np.cumsum(~a & ~y)
        r = pd.DataFrame(dict(seconds=n, flight=s.flight.to_numpy(), label=y.astype(int), alarm=a,
                              forest_accuracy=(tp + tn) / n, always_normal_accuracy=np.cumsum(~y) / n,
                              recall=tp / np.maximum(np.cumsum(y), 1),
                              tp=tp, fp=np.cumsum(a & ~y), fn=np.cumsum(~a & y), tn=tn))
        r.to_csv(RESULTS / f"accuracy_trap__{'with' if s is dev else 'without'}.csv", index=False)
        runs.append((title, r))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), dpi=100)
    out = RESULTS / "accuracy_trap.mp4"
    writer = FFMpegWriter(fps=24)
    with writer.saving(fig, str(out), dpi=100):
        for i in list(np.linspace(0.004, 1, frames)) + [1.0] * 48:   # hold the last frame for 2 s
            for ax, (title, r) in zip(axes, runs):
                k = max(int(i * len(r)), 1)
                s = r.iloc[:k]; last = s.iloc[-1]
                ax.clear()
                ax.plot(s.seconds, 100 * s.forest_accuracy, color="#2C3E50", lw=2, label=f"forest accuracy {100 * last.forest_accuracy:.1f} %")
                ax.plot(s.seconds, 100 * s.always_normal_accuracy, color="#95A5A6", lw=2, ls="--", label=f"always 'normal' accuracy {100 * last.always_normal_accuracy:.1f} %")
                ax.plot(s.seconds, 100 * s.recall, color="#C0392B", lw=2, label=f"faults caught (recall) {100 * last.recall:.1f} %")
                ax.set_xlim(0, len(r)); ax.set_ylim(0, 105); ax.set_ylabel("%")
                ax.set_title(f"{title}\n{int(last.seconds)} of {len(r)} seconds, {int(last.tp + last.fn)} faults so far   "
                             f"TP {int(last.tp)}  FP {int(last.fp)}  FN {int(last.fn)}  TN {int(last.tn)}", fontsize=10)
                ax.legend(loc="lower left", fontsize=8)
                ax.spines[["top", "right"]].set_visible(False)
            axes[-1].set_xlabel("seconds replayed (37 real ALFA development flights, one after another)")
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)
    DOCS.mkdir(parents=True, exist_ok=True)
    gif(out, DOCS / "step06_accuracy_trap.gif")
    for title, r in runs:
        e = r.iloc[-1]
        print(f"{title}: {len(r)} seconds, TP {e.tp} FP {e.fp} FN {e.fn} TN {e.tn}, "
              f"forest accuracy {e.forest_accuracy:.1%}, always normal {e.always_normal_accuracy:.1%}, recall {e.recall:.1%}")
    print(f"video: {out}")


# ---------- videos: honest replay above, pitfall replay below
def video(flights, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    t = sorted(set().union(*[set(f.t) for f, _ in flights]))
    fig, axes = plt.subplots(len(flights), 1, figsize=(10, 3.2 * len(flights)), dpi=100, squeeze=False)
    writer = FFMpegWriter(fps=8)
    with writer.saving(fig, str(out), dpi=100):
        for now in t:
            for ax, (f, pitfall) in zip(axes[:, 0], flights):
                s = f[f.t <= now]
                ax.clear()
                fault = f.loc[f.label == 1, "t"]
                if len(fault):
                    ax.axvspan(fault.min(), max(t), color="#F5B7B1", alpha=0.4, label="real fault (ALFA label)")
                ax.plot(s.t, s.proba, color="#2C3E50", lw=2, label="fault probability")
                ax.axhline(f.threshold.iloc[0], color="grey", ls="--", lw=1)
                al = s[s.alarm]
                ax.scatter(al.t, [1.03] * len(al), color="#C0392B", marker="|", s=120, label="alarm")
                c = counts(s.label, s.alarm)
                ax.set_xlim(min(t), max(t)); ax.set_ylim(0, 1.08); ax.set_ylabel("probability")
                step = f"Step {STEP[pitfall]}: " if pitfall in STEP else ""
                ax.set_title(f"{step}{NAME[pitfall]}   t = {now:.0f} s   TP {c['tp']}  FP {c['fp']}  FN {c['fn']}  TN {c['tn']}", fontsize=10)
                ax.legend(loc="upper left", fontsize=7)
            axes[-1, 0].set_xlabel(f"flight time t (s)   {flights[0][0].flight.iloc[0]}")
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)


def gif(mp4, out):
    import subprocess
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf",
                    "fps=8,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flight", default=FLIGHT)
    ap.add_argument("--pitfall", default="none", choices=list(NAME))
    ap.add_argument("--list", action="store_true", help="list the 46 flights and stop")
    ap.add_argument("--summary", action="store_true", help="steps 6, 7, 8 and 10 over all development flights")
    ap.add_argument("--accuracy-trap", action="store_true", help="step 6 as a replay: with and without the class imbalance")
    ap.add_argument("--video", action="store_true", help="mp4 of the honest replay above the pitfall replay (needs ffmpeg)")
    ap.add_argument("--all-videos", action="store_true", help="one GIF per one-flight pitfall in docs/pitfalls")
    ap.add_argument("--quiet", action="store_true", help="do not print every second")
    a = ap.parse_args()

    d = load()
    if a.list:
        print(d.groupby("flight").agg(role=("role", "first"), fault=("fault_type", "first"),
                                      seconds=("t", "size"), fault_seconds=("label", "sum")).to_string())
        return
    if a.summary:
        return summary(d)
    if a.accuracy_trap:
        RESULTS.mkdir(exist_ok=True)
        return accuracy_trap(d)
    if a.flight not in set(d.flight):
        raise SystemExit(f"unknown flight {a.flight}; see --list")
    RESULTS.mkdir(exist_ok=True)
    honest = replay(d, a.flight)
    pits = ["none"] + list(STEP) if a.all_videos else [a.pitfall]
    rows = []
    for p in pits:
        f = honest if p == "none" else replay(d, a.flight, p)
        if not a.quiet and not a.all_videos:
            print(" t     t_fault  label  proba  alarm")
            for r in f.itertuples():
                print(f"{r.t:>4.0f}  {r.t_rel_fault:>7.1f}  {r.label:>5}  {r.proba:.2f}   {'ALARM' if r.alarm else ''}")
        c = report(f, p)
        rows.append(dict(step=STEP.get(p, 0), pitfall=p, threshold=f.threshold.iloc[0], seconds=len(f), **c,
                         accuracy=(c["tp"] + c["tn"]) / len(f), f1=f1(c)))
        out = RESULTS / f"{a.flight}__{p}"
        f.to_csv(out.with_suffix(".csv"), index=False)
        if a.video or a.all_videos:
            pair = [(f, p)] if p == "none" else [(honest, "none"), (f, p)]
            video(pair, out.with_suffix(".mp4"))
            if a.all_videos and p in STEP:
                DOCS.mkdir(parents=True, exist_ok=True)
                gif(out.with_suffix(".mp4"), DOCS / f"step{STEP[p]:02d}_{p}.gif")
    if a.all_videos:
        pd.DataFrame(rows).to_csv(RESULTS / f"{a.flight}__steps.csv", index=False)


if __name__ == "__main__":
    main()
