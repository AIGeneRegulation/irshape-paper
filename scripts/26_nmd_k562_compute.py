#!/usr/bin/env python3
"""NMD label upgrade, part 2 (SLURM CPU, NO NETWORK) -- per-perturbation IR
effects, K562, UPF1 shRNA-KD and UPF2 shRNA-KD vs their own matched ENCODE
NT-shRNA controls (ENCSR174OYC for UPF1, ENCSR438MDN for UPF2 -- resolved
from ENCODE's possible_controls field, not assumed).

Reuses the universe-wide masked/flank BEDs (no per-script re-masking) and
the 8 LOCAL K562 bigwigs in data/raw/nmd_k562/ (2 KD + 2 ctrl reps x 2 genes).

High-confidence filter (mandatory, carried forward): per arm (kd, ctrl),
informative_reads = mean masked-intron coverage + mean junction depth >= 20,
AND mean flanking-exon coverage >= 10. Required in BOTH kd and ctrl of a
given perturbation for that intron to be reported for that perturbation.

No significance testing here (n=2 vs n=2 has no usable p-value resolution --
same discreteness problem documented in script 18, worse at n=2). Just
per-intron descriptive delta + Cliff's delta effect size; the consistency
label (script 27) is where the two perturbations' agreement substitutes for
a formal test.

Writes results/nmd_upf1_k562.tsv and results/nmd_upf2_k562.tsv:
  intron_id, gene, IR_ctrl, IR_kd, delta, effect_size (Cliff's delta), n_kd, n_ctrl
"""
import os, sys, statistics, subprocess
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
import irlib

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RAWDIR = f"{ROOT}/data/raw/nmd_k562"
RES = f"{ROOT}/results"
PROC = f"{ROOT}/data/processed"
GRPTSV = f"{ROOT}/data/external/nmd_k562/sample_groups.tsv"
MEGADEPTH = os.environ.get("MEGADEPTH_BIN",
    os.environ.get("MEGADEPTH_BIN", "megadepth"))

INFORM_MIN = 20
FLANK_MIN = 10

# -----------------------------------------------------------------------
# groups
# -----------------------------------------------------------------------
groups = defaultdict(list)
with open(GRPTSV) as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        groups[f[ci["group"]]].append((f[ci["srr"]], f[ci["rail_id"]]))
print("groups: " + ", ".join(f"{g}={len(v)}" for g, v in groups.items()), flush=True)

ARMS = {"UPF1": ("upf1_kd", "upf1_ctrl"), "UPF2": ("upf2_kd", "upf2_ctrl")}

# -----------------------------------------------------------------------
# universe + junctions
# -----------------------------------------------------------------------
introns = []
with open(f"{RES}/intron_universe.tsv") as fh:
    ci = {n: i for i, n in enumerate(fh.readline().rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        introns.append((f[ci["intron_id"]], f[ci["gene"]]))
print(f"universe: {len(introns)} introns", flush=True)

jnc = {}
with open(f"{RAWDIR}/junctions_genomewide.tsv") as fh:
    hdr = fh.readline().rstrip("\n").split("\t")
    rails_hdr = [h[4:] for h in hdr[1:]]
    for line in fh:
        f = line.rstrip("\n").split("\t")
        jnc[f[0]] = {r: float(v) for r, v in zip(rails_hdr, f[1:])}

# -----------------------------------------------------------------------
# reuse universe-wide masked/flank BEDs
# -----------------------------------------------------------------------
def load_bed_groups(path, prefix):
    out = defaultdict(list)
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            chrom, bs, be, name = f[0], int(f[1]), int(f[2]), f[3]
            if not name.startswith(prefix):
                continue
            iid = name[len(prefix):]
            out[iid].append((chrom, bs, be, be - bs))
    return out

print("loading universe masked/flank BEDs...", flush=True)
sub_of = load_bed_groups(f"{PROC}/universe_masked.bed", "I|")
flank_of = load_bed_groups(f"{PROC}/universe_flank.bed", "F|")
print(f"  {len(sub_of)} introns with masked sub-intervals, "
      f"{len(flank_of)} with flank exons", flush=True)

# -----------------------------------------------------------------------
# megadepth over each of the 8 LOCAL bigwigs
# -----------------------------------------------------------------------
def run_megadepth_named(bw, bed):
    cmd = [MEGADEPTH, bw, "--annotation", bed, "--op", "mean"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, timeout=1800)
    vals = {}
    for line in res.stdout.splitlines():
        f = line.split("\t")
        if len(f) >= 4:
            try:
                vals[(f[0], int(f[1]), int(f[2]))] = float(f[3])
            except ValueError:
                pass
    return vals

all_srrs = sorted({srr for v in groups.values() for srr, rail in v})
print(f"running megadepth for {len(all_srrs)} bigwigs x 2 BEDs (intron+flank)...",
      flush=True)
cov_i, cov_f = {}, {}
for srr in all_srrs:
    bw = f"{RAWDIR}/{srr}.bw"
    cov_i[srr] = run_megadepth_named(bw, f"{PROC}/universe_masked.bed")
    cov_f[srr] = run_megadepth_named(bw, f"{PROC}/universe_flank.bed")
    print(f"  {srr}: {len(cov_i[srr])} intron intervals, {len(cov_f[srr])} flank intervals",
          flush=True)

# -----------------------------------------------------------------------
# per-replicate IRratio + flank coverage
# -----------------------------------------------------------------------
def rep_ir_flank(iid, srr, rail):
    num = den = 0.0
    for (chrom, bs, be, ln) in sub_of.get(iid, []):
        c = cov_i[srr].get((chrom, bs, be))
        if c is not None:
            num += c * ln; den += ln
    if den == 0:
        return None
    cov = num / den
    j = jnc.get(iid, {}).get(rail, 0.0)
    ir = cov / (cov + j) if (cov + j) > 0 else 0.0
    fnum = fden = 0.0
    for (chrom, bs, be, ln) in flank_of.get(iid, []):
        c = cov_f[srr].get((chrom, bs, be))
        if c is not None:
            fnum += c * ln; fden += ln
    flank = (fnum / fden) if fden > 0 else 0.0
    return ir, flank, cov + j

def cliffs_delta(x, y):
    nx, ny = len(x), len(y)
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (nx * ny) if nx and ny else float("nan")

for gene_name, (kd_key, ctrl_key) in ARMS.items():
    records = []
    for (iid, gene) in introns:
        per_arm = {}
        ok = True
        for arm_key in (kd_key, ctrl_key):
            irs, flanks, informs = [], [], []
            for (srr, rail) in groups[arm_key]:
                r = rep_ir_flank(iid, srr, rail)
                if r is None:
                    continue
                ir, flank, inform = r
                irs.append(ir); flanks.append(flank); informs.append(inform)
            if not irs:
                ok = False
                break
            if statistics.mean(informs) < INFORM_MIN or statistics.mean(flanks) < FLANK_MIN:
                ok = False
                break
            per_arm[arm_key] = irs
        if not ok:
            continue
        ir_ctrl = statistics.mean(per_arm[ctrl_key])
        ir_kd = statistics.mean(per_arm[kd_key])
        delta = ir_kd - ir_ctrl
        eff = cliffs_delta(per_arm[kd_key], per_arm[ctrl_key])
        records.append([iid, gene, ir_ctrl, ir_kd, delta, eff,
                         len(per_arm[kd_key]), len(per_arm[ctrl_key])])

    print(f"{gene_name}: introns passing high-conf filter in kd+ctrl: "
          f"{len(records)}/{len(introns)}", flush=True)

    out_path = f"{RES}/nmd_{gene_name.lower()}_k562.tsv"
    with open(out_path, "w") as o:
        o.write("intron_id\tgene\tIR_ctrl\tIR_kd\tdelta\teffect_size\tn_kd\tn_ctrl\n")
        for (iid, gene, ir_ctrl, ir_kd, delta, eff, n_kd, n_ctrl) in records:
            o.write(f"{iid}\t{gene}\t{ir_ctrl:.4f}\t{ir_kd:.4f}\t{delta:+.4f}\t"
                    f"{eff:+.3f}\t{n_kd}\t{n_ctrl}\n")
    print(f"wrote {len(records)} rows -> {out_path}", flush=True)
    n_up_full_sep = sum(1 for r in records if r[4] > 0 and r[5] == 1.0)
    print(f"{gene_name}: full-separation (Cliff's delta=+1.0) up-introns: "
          f"{n_up_full_sep}/{len(records)}", flush=True)
