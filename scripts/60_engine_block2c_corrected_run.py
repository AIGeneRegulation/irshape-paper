#!/usr/bin/env python3
"""Engine Block 2c (SLURM CPU, LOCAL FILES ONLY, NO NETWORK) -- decouple
`retention_confidence` from `shape_bias_flag`.

Does NOT recompute `uniformity` (or anything upstream of it -- no bigwig
reads, no adapter, no re-fetch). Reuses results/engine_block2b_corrected.tsv
verbatim and recomputes ONLY `retention_confidence`, via the fixed formula
in irshape/block2.py (the `shape_bias_flag` hard-zero removed -- see
irshape/block2.py's Block 2c docstring addendum and SCHEMA.md's Block 2c
addendum). Every other column (including `shape_bias_flag` itself,
`uniformity`, `IRratio_corrected`, the retired `ipa_flag`/`ipa_confidence`,
`ipa_candidate`) is copied through unchanged.

NOTE: boolean columns round-trip through the TSV as literal "True"/"False"
strings -- `.astype("boolean")` on that object dtype is a known pandas
footgun (non-empty strings are truthy, so "False" can silently become
True). Every boolean-declared column is explicitly remapped via BOOL_MAP
right after reading, before any boolean logic or the final schema cast.

Writes results/engine_block2c_corrected.tsv: schema-conformant, 2 rows/intron.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from irshape import schema as schema_mod  # noqa: E402
from irshape.block2 import RETENTION_UNIFORMITY_FLOOR  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
BOOL_MAP = {"True": True, "False": False, True: True, False: False}
BOOL_COLS = [name for name, dtype in schema_mod.COLUMN_DTYPES.items() if dtype == "boolean"]

table = pd.read_csv(f"{RES}/engine_block2b_corrected.tsv", sep="\t")
print(f"read {len(table)} rows from engine_block2b_corrected.tsv", flush=True)

for c in BOOL_COLS:
    table[c] = table[c].map(BOOL_MAP).astype("boolean")

old_rc = table["retention_confidence"].copy()

fittable = table["shape_fittable"] == True  # noqa: E712
unif = table["uniformity"]
new_rc = pd.Series(np.nan, index=table.index, dtype="float64")
eligible = (fittable == True) & unif.notna()  # noqa: E712
new_rc.loc[eligible] = np.clip(
    (unif.loc[eligible] - RETENTION_UNIFORMITY_FLOOR) / (1.0 - RETENTION_UNIFORMITY_FLOOR),
    0.0, 1.0,
)
table["retention_confidence"] = new_rc

for name, dtype in schema_mod.COLUMN_DTYPES.items():
    table[name] = table[name].astype(dtype)
table = table[schema_mod.COLUMN_NAMES]

out_path = f"{RES}/engine_block2c_corrected.tsv"
table.to_csv(out_path, sep="\t", index=False)
print(f"wrote {len(table)} rows -> {out_path}", flush=True)

problems = schema_mod.validate(table)
print("contract violations:", problems if problems else "NONE", flush=True)

bias_flag = table["shape_bias_flag"] == True  # noqa: E712
diff = (old_rc - table["retention_confidence"]).abs()
n_changed = int((diff.fillna(0) > 1e-9).sum())
n_changed_biasflagged = int(((bias_flag == True) & (diff.fillna(0) > 1e-9)).sum())  # noqa: E712
n_changed_not_biasflagged = n_changed - n_changed_biasflagged
print(f"retention_confidence changed rows: {n_changed} "
      f"(bias_flag=True: {n_changed_biasflagged}, bias_flag=False: {n_changed_not_biasflagged}, "
      f"expected: all changes confined to bias_flag=True rows)", flush=True)

# ---- verify every other column is byte-identical to Block 2b's table ----
old_table = pd.read_csv(f"{RES}/engine_block2b_corrected.tsv", sep="\t")
for c in BOOL_COLS:
    old_table[c] = old_table[c].map(BOOL_MAP).astype("boolean")
for name, dtype in schema_mod.COLUMN_DTYPES.items():
    old_table[name] = old_table[name].astype(dtype)
old_table = old_table[schema_mod.COLUMN_NAMES]

other_cols = [c for c in schema_mod.COLUMN_NAMES if c != "retention_confidence"]
n_other_changed = 0
for c in other_cols:
    if table[c].dtype.kind in "fc":
        d = (table[c].astype(float) - old_table[c].astype(float)).abs()
        n_other_changed += int((d.fillna(0) > 1e-9).sum())
    else:
        mismatch = (table[c] != old_table[c]) & ~(table[c].isna() & old_table[c].isna())
        n_other_changed += int(mismatch.fillna(True).sum())
print(f"non-retention_confidence columns changed (summed across columns): {n_other_changed} "
      f"(expected 0)", flush=True)
