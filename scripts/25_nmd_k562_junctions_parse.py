#!/usr/bin/env python3
"""NMD label upgrade, part 1 (SLURM CPU, LOCAL FILES ONLY, NO NETWORK).

UPF1/UPF2 shRNA-KD RNA-seq in K562 (ENCODE, Graveley lab) both fall under
recount3-SRA study SRP013565 -- the SAME study already used for the A549
fraction data (data/raw/a549_fraction/srp013565_junctions.{ID,RR,MM}.gz).
Those flat files already cover ALL 2213 rail_ids in the study, including our
8 new UPF1/UPF2 KD+ctrl rail_ids, so no new download is needed -- just parse
the existing local files for a different rail subset (same approach as
script 24, applied to data/external/nmd_k562/sample_groups.tsv's rails
instead of the 4 A549 fraction rails).

Writes data/raw/nmd_k562/junctions_genomewide.tsv in the format scripts
21/18/26 expect: intron\tjnc_<rail>..., defaulting to 0 where absent.
"""
import os, sys, gzip
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
SRC = f"{ROOT}/data/raw/a549_fraction"          # already-downloaded SRP013565 flat files
OUTDIR = f"{ROOT}/data/raw/nmd_k562"
GRPTSV = f"{ROOT}/data/external/nmd_k562/sample_groups.tsv"
os.makedirs(OUTDIR, exist_ok=True)

RAILS = []
with open(GRPTSV) as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        RAILS.append(f[ci["rail_id"]])
print(f"target rails: {RAILS}", flush=True)

# -----------------------------------------------------------------------
# ID.gz: rail_id -> 1-based MM column index
# -----------------------------------------------------------------------
rail_to_col = {}
with gzip.open(f"{SRC}/srp013565_junctions.ID.gz", "rt") as fh:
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
universe_lookup = {}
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
with gzip.open(f"{SRC}/srp013565_junctions.RR.gz", "rt") as fh:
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
# first (2213 cols total, only 8 wanted), then by row membership.
# -----------------------------------------------------------------------
counts = {}
CHUNK = 20_000_000
n_lines = 0
with gzip.open(f"{SRC}/srp013565_junctions.MM.gz", "rt") as fh:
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
# write output in the format script 26 expects
# -----------------------------------------------------------------------
OUT_PATH = f"{OUTDIR}/junctions_genomewide.tsv"
row_lookup = {iid: row for row, iid in row_to_iid.items()}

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
