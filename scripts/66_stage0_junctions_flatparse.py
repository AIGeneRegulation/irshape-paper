#!/usr/bin/env python3
"""Stage 0 perturbation probe, step 1 (SLURM CPU, LOCAL FLAT FILES ONLY, NO
NETWORK) -- parse recount3's own SRP013565 junction flat files (already local
at data/raw/a549_fraction/srp013565_junctions.{ID,RR,MM}.gz -- confirmed to
also cover the SRSF1/PCBP1/TIA1/U2AF2 K562 shRNA-KD series and their shared
ENCSR129RWD control, plus UPF1/ENCSR174OYC, all Graveley-lab ENCODE
submissions under the same SRA study) for the GENOME-WIDE intron universe
(results/intron_universe.tsv, ~190k introns), across all 14 target rails, in
ONE MM.gz scan (return_per_rail=True), then writes 7 per-arm junction TSVs
(intron_id, splice_left, splice_right, splice_exact -- irshape's recount3
--junctions input contract) for the 7 pooled-replicate arms (4 splicing-
factor KDs + their shared control + UPF1 KD + its own control).

Never the snaptron REST API in a loop (CLAUDE.md "Network: file-fetch vs
API-loop" -- this is exactly the flat-file route it mandates).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from irshape.adapters.recount3_adapter import parse_recount3_junction_flatfiles, pool_junction_counts  # noqa: E402

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed/stage0_probe"
RAWDIR = f"{ROOT}/data/raw/a549_fraction"   # local SRP013565 flat files already here
GRPTSV = f"{ROOT}/data/external/stage0_probe/sample_groups.tsv"
os.makedirs(PROC, exist_ok=True)

ARMS = {
    "srsf1_kd": ("SRSF1", "kd"), "pcbp1_kd": ("PCBP1", "kd"),
    "tia1_kd": ("TIA1", "kd"), "u2af2_kd": ("U2AF2", "kd"),
    "ctrl_splicing": ("ctrl_splicing", "ctrl"),
    "upf1_kd": ("UPF1", "kd"), "ctrl_upf1": ("ctrl_upf1", "ctrl"),
}

rails_by_arm = {arm: [] for arm in ARMS}
all_rails = []
with open(GRPTSV) as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        rail, factor, role = f[ci["rail_id"]], f[ci["factor"]], f[ci["role"]]
        arm = {"SRSF1": "srsf1_kd", "PCBP1": "pcbp1_kd", "TIA1": "tia1_kd",
               "U2AF2": "u2af2_kd", "ctrl_splicing": "ctrl_splicing",
               "UPF1": "upf1_kd", "ctrl_upf1": "ctrl_upf1"}[factor]
        rails_by_arm[arm].append(rail)
        all_rails.append(rail)
print("rails by arm: " + ", ".join(f"{a}={v}" for a, v in rails_by_arm.items()), flush=True)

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

for arm, rails in rails_by_arm.items():
    out_path = f"{PROC}/junctions_{arm}.tsv"
    with open(out_path, "w") as o:
        o.write("intron_id\tsplice_left\tsplice_right\tsplice_exact\n")
        for iid in introns:
            jc = pool_junction_counts(per_rail, iid, rails)
            o.write(f"{iid}\t{jc.splice_left}\t{jc.splice_right}\t{jc.splice_exact}\n")
    print(f"wrote {len(introns)} rows -> {out_path} (rails={rails})", flush=True)
