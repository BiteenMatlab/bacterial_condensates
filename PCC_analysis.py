# -*- coding: utf-8 -*-
"""
Whole-cell Pearson correlation (PCC) between two fluorescence channels,
per cell, using images and cell masks




Writes one file into FOLDER, named after the folder: <folder>_PCC.csv


Requires numpy, pandas, tifffile.
"""

import os
import glob
import numpy as np
import pandas as pd
import tifffile

# ------------------------------------------------------------------
FOLDER = r"E:\Corrections_Nature_Commun\PCC_analysis\tmRNA\tmRNA_PCC"   # folder with the images and masks
# ------------------------------------------------------------------


def load(path):
    a = tifffile.imread(path).astype(float)
    if a.ndim == 3:                  # stack: average the frames
        a = a.mean(axis=0)
    return a


def field_of(mask_path):
    b = os.path.basename(mask_path)
    return b[:-len("_cell_masks.tif")] if b.endswith("_cell_masks.tif") else b[:-len("_masks.tif")]


mask_files = sorted(glob.glob(os.path.join(FOLDER, "*_masks.tif")))
if not mask_files:
    raise SystemExit(f"No *_masks.tif or *_cell_masks.tif files in {FOLDER}")
fields = [field_of(m) for m in mask_files]

columns = {}
for field, mf in zip(fields, mask_files):
    # the two channel images: <field>_*.tif, not a mask, not another field's file
    others = [f for f in fields if f != field and f.startswith(field + "_")]
    chans = sorted(f for f in glob.glob(os.path.join(FOLDER, field + "_*.tif"))
                   if not f.endswith("_masks.tif")
                   and not any(os.path.basename(f).startswith(o + "_") for o in others))
    if len(chans) != 2:
        raise SystemExit(f"{field}: expected 2 channel images next to the mask, found "
                         f"{[os.path.basename(c) for c in chans]}")
    A, B = load(chans[0]), load(chans[1])
    lab = tifffile.imread(mf)
    if lab.shape != A.shape or lab.shape != B.shape:
        raise SystemExit(f"{field}: mask and images are not the same size")
    ids = np.unique(lab)
    ids = ids[ids > 0]
    pcc = [round(np.corrcoef(A[lab == i], B[lab == i])[0, 1], 4) for i in ids]
    columns[field] = pd.Series(pcc)
    v = columns[field]
    ch = [os.path.basename(c)[len(field) + 1:-4] for c in chans]
    print(f"{field}: {len(v)} cells ({ch[0]} vs {ch[1]}), "
          f"PCC mean {v.mean():.3f} +/- {v.std():.3f} SD, median {v.median():.3f}")

name = os.path.basename(os.path.normpath(FOLDER))
out = os.path.join(FOLDER, f"{name}_PCC.csv")
pd.DataFrame(columns).to_csv(out, index=False)
print("\nWritten:", out)
