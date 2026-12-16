# -*- coding: utf-8 -*-
"""
RNE condensate survival curves from tracks.

Reads every track CSV in FOLDER (columns TRACK_N, X, Y, FRAME,
and t if present). Writes one CSV into the
same folder

Method
    - Tracks shorter than 3 frames are not used.
  - Tracks still present in the last frame of the movie are removed.
  - Survival = Kaplan-Meier estimate; S = 1 at 3 frames.


Requires numpy and pandas.
"""

import os
import glob
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
FOLDER = r"E:\Corrections_Nature_Commun\Foci_Lifespan_Analysis\CCCP"   # folder with the track CSV files
FRAME_TIME_S = 30                    # only used for files with no t column
# ------------------------------------------------------------------

MIN_FRAMES = 3


def km_curve(L, ended, n_frames):
    """Kaplan-Meier: value at length x = fraction of tracks lasting >= x frames."""
    S, out = 1.0, []
    for x in range(MIN_FRAMES, n_frames + 1):
        out.append(S)
        at_risk = (L >= x).sum()
        ends = ((L == x) & ended).sum()
        if at_risk > 0 and ends > 0:
            S *= 1 - ends / at_risk
    return pd.Series(out, index=range(MIN_FRAMES, n_frames + 1))


# find the track files (any CSV with TRACK_N, X, Y, FRAME columns)
files = []
for f in sorted(glob.glob(os.path.join(FOLDER, "*.csv"))):
    cols = pd.read_csv(f, nrows=0).columns
    if {"TRACK_N", "X", "Y", "FRAME"}.issubset(cols):
        files.append(f)
if not files:
    raise SystemExit(f"No track files (with TRACK_N, X, Y, FRAME columns) in {FOLDER}")

names = [os.path.splitext(os.path.basename(f))[0] for f in files]

# analyze each file
D, KM, TL, DT = {}, {}, {}, {}
for name, f in zip(names, files):
    d = pd.read_csv(f)
    last = d.FRAME.max()
    if "t" in d.columns and (d.FRAME > 0).any():
        dt = float(np.median((d.t / d.FRAME)[d.FRAME > 0]))
        source = "from the t column"
    else:
        dt = float(FRAME_TIME_S)
        source = "no t column, FRAME_TIME_S used"
    g = d.groupby("TRACK_N").FRAME
    length = g.max() - g.min() + 1
    censored = g.max() == last
    use = length >= MIN_FRAMES
    L = length[use].values
    ended = ~censored[use].values
    D[name], KM[name], TL[name], DT[name] = d, km_curve(L, ended, last + 1), length, dt
    print(f"{name}: {last + 1} frames, {dt:.3f} s per frame ({source}), "
          f"{len(length)} tracks, {use.sum()} used, {(~ended).sum()} censored")

# survival columns
frames = range(MIN_FRAMES, max(len(KM[n]) for n in names) + MIN_FRAMES)
mean_dt = round(np.mean([round(DT[n], 3) for n in names]), 3)
top = pd.DataFrame({"length_frames": list(frames)})
top["time_s"] = (top.length_frames * mean_dt).round(2)
raw = pd.DataFrame({n: KM[n].reindex(frames).values for n in names})
for n in names:
    top[f"S_{n}"] = raw[n].round(5)
full = raw.notna().all(axis=1)
sd = raw.std(axis=1, ddof=1)
top["S_mean"] = raw.mean(axis=1).where(full).round(5)
top["S_SD"] = sd.where(full).round(5)
top["S_SEM"] = (sd / np.sqrt(len(names))).where(full).round(5)

# track columns
blocks = [top]
for n in names:
    d = D[n].sort_values(["TRACK_N", "FRAME"]).reset_index(drop=True)
    t = d.t if "t" in d.columns else d.FRAME * DT[n]
    tl = d.TRACK_N.map(TL[n])
    b = pd.DataFrame({f"{n}_TRACK_N": d.TRACK_N, f"{n}_FRAME": d.FRAME,
                      f"{n}_t_s": t.round(3), f"{n}_X": d.X.round(4),
                      f"{n}_Y": d.Y.round(4), f"{n}_track_length_frames": tl,
                      f"{n}_used_in_survival": np.where(tl >= MIN_FRAMES, "yes", "no")})
    blocks += [pd.DataFrame({"": [""] * len(b)}), b]

# output name: shared start of the file names + each file's own ending
prefix = os.path.commonprefix(names)
cut = max(prefix.rfind("_"), prefix.rfind("-"))
prefix = prefix[:cut + 1] if cut >= 0 else ""
out_name = prefix + "_".join(n[len(prefix):] for n in names) if len(names) > 1 else names[0]
out = os.path.join(FOLDER, out_name + "_survival_and_tracks.csv")
pd.concat(blocks, axis=1).to_csv(out, index=False)
print("\nWritten:", out)
