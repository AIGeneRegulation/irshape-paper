#!/usr/bin/env python3
"""IR-coupled-NMD recon via snaptron REST (login-node only, pure HTTP).

Demonstrates:
  - one GTEx tissue junction query returning counts
  - junction-only IR proxy for CLK1 intron 4 (well-documented retained/detained,
    NMD-sensitive intron; SR-kinase autoregulation) across a few GTEx samples.

CLK1 MANE ENST00000321356.9, chr2, minus strand (coords from local gencode.v44):
  intron 4 (tx exon4<->exon5): chr2:200859747-200860124  (spliced junction)
  flank intron 3 (constitutive): 200860216-200861237
  flank intron 5 (constitutive): 200858090-200859679
"""
import urllib.request, sys

INTRON4   = (200859747, 200860124)   # focal retained intron's spliced junction
FLANK_UP  = (200860216, 200861237)   # intron 3
FLANK_DN  = (200858090, 200859679)   # intron 5
REGION    = "chr2:200858000-200861300"

def snaptron(compilation, region):
    url = f"https://snaptron.cs.jhu.edu/{compilation}/snaptron?regions={region}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()

def parse(text):
    """Return list of dicts for junction rows; parse samples field -> {rail:count}."""
    rows = []
    header = None
    for line in text.splitlines():
        f = line.split("\t")
        if line.startswith("DataSource") or (f and f[0] == "DataSource:Type"):
            header = f; continue
        if not header or f[0] != "snaptron":
            # snaptron rows begin with "snaptron" in col0 for some builds; detect by numeric snaptron_id
            pass
        if len(f) < 14:
            continue
        if not f[1].isdigit():
            continue
        d = dict(zip(header, f)) if header else None
        # robust positional fallback (gtex schema):
        chrom, start, end = f[2], int(f[3]), int(f[4])
        samples_field = f[11] if (header and "samples" in header[11]) else None
        # find samples field: it's the long comma field containing ':'
        samp = {}
        for col in f:
            if col.startswith(",") and ":" in col:
                for tok in col.strip(",").split(","):
                    if ":" in tok:
                        rid, cnt = tok.split(":")[:2]
                        try: samp[rid] = int(cnt)
                        except: pass
                break
        rows.append({"start": start, "end": end, "samples": samp, "n": len(samp)})
    return rows

def find(rows, coord):
    for r in rows:
        if (r["start"], r["end"]) == coord:
            return r
    return None

print("=== GTEx junction query :", REGION, "===")
txt = snaptron("gtex", REGION)
rows = parse(txt)
print(f"junctions returned: {len(rows)}")

j4   = find(rows, INTRON4)
jup  = find(rows, FLANK_UP)
jdn  = find(rows, FLANK_DN)
for name, j, coord in [("CLK1 intron4 spliced-junction", j4, INTRON4),
                       ("flank intron3", jup, FLANK_UP),
                       ("flank intron5", jdn, FLANK_DN)]:
    if j:
        tot = sum(j["samples"].values())
        print(f"  {name} {coord}: present in {j['n']} GTEx samples, total reads={tot}")
    else:
        print(f"  {name} {coord}: NOT FOUND as exact junction")

if not (j4 and jup and jdn):
    print("missing a junction; cannot compute proxy"); sys.exit(0)

# pick 5 samples that have the focal junction AND both flanks
shared = [r for r in j4["samples"] if r in jup["samples"] and r in jdn["samples"]]
# rank by flank depth (well-expressed samples) for a sane demo
shared.sort(key=lambda r: jup["samples"][r] + jdn["samples"][r], reverse=True)
pick = shared[:5]
print(f"\nsamples with all 3 junctions: {len(shared)}; showing top-5 by flank depth")
print("\n=== junction-only IR proxy (CLK1 intron 4) ===")
print(f"{'rail_id':>8} {'J_intron4':>9} {'flank_up':>8} {'flank_dn':>8} {'splice_compl':>12} {'IR_proxy':>9}")
for r in pick:
    j = j4["samples"].get(r, 0)
    fu, fd = jup["samples"][r], jdn["samples"][r]
    flank = (fu + fd) / 2.0
    compl = j / flank if flank else float("nan")
    ir = max(0.0, 1 - compl)
    print(f"{r:>8} {j:>9} {fu:>8} {fd:>8} {compl:>12.3f} {ir:>9.3f}")
print("\nNote: junction-only proxy = 1 - J_intron4 / mean(flanking constitutive junctions).")
print("True IRFinder-style ratio needs intron-BODY coverage (numerator) -> megadepth on bigWig.")
