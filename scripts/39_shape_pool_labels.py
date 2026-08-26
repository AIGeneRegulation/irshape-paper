#!/usr/bin/env python3
"""SHAPE reanalysis Part A, merge step (SLURM, pure parse/reduce over local TSVs).

Loads the per-line classification (script 33 for A549, script 38 for HEYA8/Hct116),
applies the SAME confidence rule used throughout (MIN_INFORMATIVE=15, DOMINANCE_FRAC=0.7)
independently per line, then pools: an intron is in the pooled RETENTION (resp. IPA) set
if it is RETENTION- (resp. IPA-) confident in >=1 line. If a locus is RETENTION-confident
in one line and IPA-confident in another, it's flagged CONFLICT rather than silently
picked. cross_line_consistent = the winning class is confident in >=2 lines independently
-- the highest-confidence subset, since shape (Part 2) already replicated near-exactly
across lines, making cross-line agreement a real corroboration, not just more samples.

Output: results/shape_longread_labels_pooled.tsv
  intron_id, gene, chrom, start, end, strand,
  cls_A549, tot_A549, cls_HEYA8, tot_HEYA8, cls_Hct116, tot_Hct116,
  n_lines_present, n_lines_retention, n_lines_ipa, pooled_cls, cross_line_consistent
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

ROOT = os.environ.get("IR_NMD_FATE_ROOT", ".")
RES = f"{ROOT}/results"
MIN_INFORMATIVE = 15
DOMINANCE_FRAC = 0.7
LINES = ["A549", "HEYA8", "Hct116"]

def load(cell):
    path = f"{RES}/shape_longread_labels_{cell}.tsv"
    out = {}
    with open(path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        ci = {n: i for i, n in enumerate(hdr)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            iid = f[ci["intron_id"]]
            ns, nie, nsp = int(f[ci["n_spanning"]]), int(f[ci["n_internal_end"]]), int(f[ci["n_spliced"]])
            tot = ns + nie + nsp
            if tot < MIN_INFORMATIVE:
                cls = "NO_LR_EVIDENCE"
            elif ns / tot >= DOMINANCE_FRAC:
                cls = "RETENTION"
            elif nie / tot >= DOMINANCE_FRAC:
                cls = "IPA"
            elif nsp / tot >= DOMINANCE_FRAC:
                cls = "SPLICED_DOM"
            else:
                cls = "MIXED"
            out[iid] = dict(gene=f[ci["gene"]], chrom=f[ci["chrom"]], start=int(f[ci["start"]]),
                             end=int(f[ci["end"]]), strand=f[ci["strand"]], cls=cls, tot=tot)
    print(f"{cell}: {len(out)} intron rows loaded", flush=True)
    return out

per_line = {c: load(c) for c in LINES}

print("\nper-line confident-class counts:")
for c in LINES:
    d = per_line[c]
    from collections import Counter
    cnt = Counter(v["cls"] for v in d.values())
    print(f"  {c:8s} n_rows={len(d):7d}  RETENTION={cnt['RETENTION']:5d}  IPA={cnt['IPA']:6d}  "
          f"MIXED={cnt['MIXED']:5d}  SPLICED_DOM={cnt['SPLICED_DOM']:7d}  "
          f"NO_LR_EVIDENCE={cnt['NO_LR_EVIDENCE']:7d}")

all_iids = set()
for c in LINES:
    all_iids |= set(per_line[c].keys())
print(f"\nunion of intron_ids seen in any line: {len(all_iids)}", flush=True)

out = open(f"{RES}/shape_longread_labels_pooled.tsv", "w")
out.write("intron_id\tgene\tchrom\tstart\tend\tstrand\t"
          "cls_A549\ttot_A549\tcls_HEYA8\ttot_HEYA8\tcls_Hct116\ttot_Hct116\t"
          "n_lines_present\tn_lines_retention\tn_lines_ipa\tpooled_cls\tcross_line_consistent\n")

n_ret_pool = n_ipa_pool = n_conflict = n_consistent = 0
n_consistent_ret = n_consistent_ipa = 0
for iid in sorted(all_iids):
    row_by_line = {c: per_line[c].get(iid) for c in LINES}
    meta = next(v for v in row_by_line.values() if v is not None)
    n_present = sum(1 for v in row_by_line.values() if v is not None)
    n_ret = sum(1 for v in row_by_line.values() if v and v["cls"] == "RETENTION")
    n_ipa = sum(1 for v in row_by_line.values() if v and v["cls"] == "IPA")
    if n_ret > 0 and n_ipa > 0:
        pooled_cls = "CONFLICT"
        n_conflict += 1
    elif n_ret > 0:
        pooled_cls = "RETENTION"
        n_ret_pool += 1
    elif n_ipa > 0:
        pooled_cls = "IPA"
        n_ipa_pool += 1
    else:
        pooled_cls = "OTHER"
    consistent = (pooled_cls == "RETENTION" and n_ret >= 2) or (pooled_cls == "IPA" and n_ipa >= 2)
    if consistent:
        n_consistent += 1
        if pooled_cls == "RETENTION":
            n_consistent_ret += 1
        else:
            n_consistent_ipa += 1
    def fmt(v):
        return (v["cls"], v["tot"]) if v else ("NO_DATA", 0)
    cA, tA = fmt(row_by_line["A549"]); cH, tH = fmt(row_by_line["HEYA8"]); cC, tC = fmt(row_by_line["Hct116"])
    out.write(f"{iid}\t{meta['gene']}\t{meta['chrom']}\t{meta['start']}\t{meta['end']}\t{meta['strand']}\t"
              f"{cA}\t{tA}\t{cH}\t{tH}\t{cC}\t{tC}\t{n_present}\t{n_ret}\t{n_ipa}\t"
              f"{pooled_cls}\t{consistent}\n")
out.close()

print(f"\npooled RETENTION (>=1 line): {n_ret_pool}")
print(f"pooled IPA (>=1 line):       {n_ipa_pool}")
print(f"CONFLICT (RETENTION in one line, IPA in another): {n_conflict}")
print(f"cross_line_consistent (winning class confident in >=2 lines): {n_consistent} "
      f"(RETENTION={n_consistent_ret}, IPA={n_consistent_ipa})")
print("done: wrote results/shape_longread_labels_pooled.tsv", flush=True)
