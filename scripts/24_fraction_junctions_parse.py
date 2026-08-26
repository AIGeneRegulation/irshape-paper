#!/usr/bin/env python3
"""STEP 3-redo 3C, junctions (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

Replaces the snaptron REST-loop approach (which is NOT login-node-safe --
see CLAUDE.md's "Network: file-fetch vs API-loop" section) with recount3's
own per-study flat files, already downloaded via plain wget on login:
  data/raw/a549_fraction/srp013565_junctions.ID.gz  (sample rail_id list)
  data/raw/a549_fraction/srp013565_junctions.RR.gz  (junction coordinates)
  data/raw/a549_fraction/srp013565_junctions.MM.gz  (sparse junction x
                                                       sample count matrix,
                                                       MatrixMarket format)
All parsing happens here, once, entirely offline.

Writes data/raw/a549_fraction/junctions_genomewide.tsv in the same format
script 21 (fraction compute) already expects: intron\tjnc_<rail>...,
defaulting to 0 for introns/rails with no recorded junction.
"""
import os, sys, gzip
sys.path.insert(0, os.path.dirname(__file__))
import irlib
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"

RAILS = irlib.A549["cytosol"]["rail"] + irlib.A549["nucleus"]["rail"]
print(f"target rails: {RAILS}", flush=True)

# -----------------------------------------------------------------------
# ID.gz: rail_id -> 1-based MM column index
# -----------------------------------------------------------------------
rail_to_col = {}
with gzip.open(f"{RAWDIR}/srp013565_junctions.ID.gz", "rt") as fh:
    fh.readline()  # header "rail_id"
    for i, line in enumerate(fh, start=1):
        rail_to_col[line.strip()] = i
target_cols = {rail_to_col[r] for r in RAILS if r in rail_to_col}
col_to_rail = {rail_to_col[r]: r for r in RAILS if r in rail_to_col}
print(f"resolved {len(target_cols)}/{len(RAILS)} rails to MM columns: {col_to_rail}", flush=True)
assert len(target_cols) == len(RAILS), "missing rail(s) in ID.gz"

# -----------------------------------------------------------------------
# intron universe -> (chrom,start,end) lookup
# -----------------------------------------------------------------------
universe_lookup = {}   # (chrom,start,end) -> intron_id
all_iids = []
with open(f"{RES}/intron_universe.tsv") as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        iid = f[ci["intron_id"]]
        key = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]))
        universe_lookup[key] = iid
        all_iids.append(iid)
print(f"universe: {len(all_iids)} introns", flush=True)

# -----------------------------------------------------------------------
# RR.gz: single pass, 1-based row index -> intron_id for matches
# -----------------------------------------------------------------------
row_to_iid = {}
with gzip.open(f"{RAWDIR}/srp013565_junctions.RR.gz", "rt") as fh:
    fh.readline()  # header
    row = 0
    for line in fh:
        row += 1
        f = line.rstrip("\n").split("\t")
        key = (f[0], int(f[1]), int(f[2]))
        iid = universe_lookup.get(key)
        if iid is not None:
            row_to_iid[row] = iid
        if row % 3_000_000 == 0:
            print(f"  RR.gz: {row} rows scanned, {len(row_to_iid)} matched so far", flush=True)
print(f"RR.gz done: {row} total junctions, {len(row_to_iid)} matched to the universe", flush=True)
target_rows = set(row_to_iid)

# -----------------------------------------------------------------------
# MM.gz: MatrixMarket sparse matrix, chunked pandas parse, filter by column
# first (2212 cols total, only 4 wanted -> ~99.8% of rows dropped early),
# then by row membership in target_rows.
# -----------------------------------------------------------------------
counts = {}   # (row,col) -> value, only for matches
CHUNK = 20_000_000
n_lines = 0
with gzip.open(f"{RAWDIR}/srp013565_junctions.MM.gz", "rt") as fh:
    fh.readline(); fh.readline()
    dims = fh.readline().split()
    n_rows_mat, n_cols_mat, n_nnz = int(dims[0]), int(dims[1]), int(dims[2])
    print(f"MM.gz dims: {n_rows_mat} rows x {n_cols_mat} cols, {n_nnz} nonzeros", flush=True)

    reader = pd.read_csv(fh, sep="\t", header=None, names=["row", "col", "val"],
                          dtype={"row": "int32", "col": "int32", "val": "int64"},
                          chunksize=CHUNK)
    for chunk in reader:
        n_lines += len(chunk)
        sub = chunk[chunk["col"].isin(target_cols)]
        if not sub.empty:
            sub = sub[sub["row"].isin(target_rows)]
            for r, c, v in sub.itertuples(index=False):
                counts[(r, c)] = counts.get((r, c), 0) + int(v)
        print(f"  MM.gz: {n_lines}/{n_nnz} entries scanned, {len(counts)} matches so far",
              flush=True)

print(f"MM.gz done: {n_lines} entries scanned, {len(counts)} (row,col) matches", flush=True)

# -----------------------------------------------------------------------
# write output in the format script 21 expects
# -----------------------------------------------------------------------
OUT_PATH = f"{RAWDIR}/junctions_genomewide.tsv"
row_lookup = {}   # intron_id -> row (only for matched introns)
for row, iid in row_to_iid.items():
    row_lookup[iid] = row

with open(OUT_PATH, "w") as o:
    o.write("intron\t" + "\t".join("jnc_" + r for r in RAILS) + "\n")
    for iid in all_iids:
        row = row_lookup.get(iid)
        vals = []
        for r in RAILS:
            col = rail_to_col[r]
            vals.append(str(counts.get((row, col), 0)) if row is not None else "0")
        o.write(iid + "\t" + "\t".join(vals) + "\n")
print(f"wrote {len(all_iids)} intron rows -> {OUT_PATH}", flush=True)
