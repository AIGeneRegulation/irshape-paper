#!/usr/bin/env python3
"""Knockdown-reproducibility probe, junction step (SLURM CPU, LOCAL FLAT
FILES ONLY, NO NETWORK) -- per-SINGLE-REPLICATE counterpart of
scripts/66_stage0_junctions_flatparse.py.

scripts/66 pools each arm's 2 rail_ids into ONE mean-over-replicates
junction file (via pool_junction_counts(per_rail, iid, rails)) before the
irshape engine ever runs, which is why no per-replicate IRratio_corrected
exists anywhere in results/stage0_probe/. This script re-parses the SAME
srp013565_junctions.{ID,RR,MM}.gz flat files in ONE scan (return_per_rail=
True, identical to script 66) but writes one junctions_<label>.tsv PER
SINGLE rail_id instead of pooling -- pool_junction_counts(per_rail, iid,
[single_rail]) is just that rail's own count (mean over an n=1 subset).

14 output files (5 factors x 2 KD reps = 10, shared ctrl_splicing pair = 2,
UPF1-specific ctrl_upf1 pair = 2), per data/external/stage0_probe/
sample_groups.tsv.

Writes:
  data/processed/kd_replicate/junctions_<label>.tsv
  (label = <arm>_rep<rep>, e.g. srsf1_kd_rep1, ctrl_splicing_rep2)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from irshape.adapters.recount3_adapter import parse_recount3_junction_flatfiles, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed/kd_replicate"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"   # local SRP013565 flat files (same as script 66)
GRPTSV = f"{ROOT}/data/external/stage0_probe/sample_groups.tsv"
os.makedirs(PROC, exist_ok=True)

FACTOR_TO_ARM = {
    "SRSF1": "srsf1_kd", "PCBP1": "pcbp1_kd", "TIA1": "tia1_kd", "U2AF2": "u2af2_kd",
    "ctrl_splicing": "ctrl_splicing", "UPF1": "upf1_kd", "ctrl_upf1": "ctrl_upf1",
}

# rail_id -> label (arm_repN), and the full rail list for the single MM.gz scan
rail_to_label = {}
all_rails = []
with open(GRPTSV) as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        rail, factor, rep = f[ci["rail_id"]], f[ci["factor"]], f[ci["rep"]]
        arm = FACTOR_TO_ARM[factor]
        label = f"{arm}_rep{rep}"
        rail_to_label[rail] = label
        all_rails.append(rail)
print("rail -> label: " + ", ".join(f"{r}={l}" for r, l in rail_to_label.items()), flush=True)
assert len(all_rails) == 14, f"expected 14 rails, got {len(all_rails)}"

introns = {}
with open(f"{RES}/intron_universe.tsv") as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        introns[f[ci["intron_id"]]] = (f[ci["chrom"]], int(f[ci["start"]]), int(f[ci["end"]]))
print(f"genome-wide intron universe: {len(introns)}", flush=True)


def progress(msg):
    print(msg, flush=True)


per_rail = parse_recount3_junction_flatfiles(
    id_gz=f"{RAWDIR}/srp013565_junctions.ID.gz",
    rr_gz=f"{RAWDIR}/srp013565_junctions.RR.gz",
    mm_gz=f"{RAWDIR}/srp013565_junctions.MM.gz",
    introns=introns, rails=all_rails, progress=progress, return_per_rail=True,
)

for rail, label in rail_to_label.items():
    out_path = f"{PROC}/junctions_{label}.tsv"
    with open(out_path, "w") as o:
        o.write("intron_id\tsplice_left\tsplice_right\tsplice_exact\n")
        for iid in introns:
            jc = pool_junction_counts(per_rail, iid, [rail])
            o.write(f"{iid}\t{jc.splice_left}\t{jc.splice_right}\t{jc.splice_exact}\n")
    print(f"wrote {len(introns)} rows -> {out_path} (rail={rail})", flush=True)
