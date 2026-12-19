# ekstrak_error.py  -> python ekstrak_error.py results/error_analysis_samples.csv T2
import sys, jiwer, pandas as pd
from common import normalize_text

d = pd.read_csv(sys.argv[1]); model = sys.argv[2]
ev = []
for i, r in d.iterrows():
    ref = normalize_text(r.reference)
    hyp = normalize_text(str(r[f"hyp_{model}"]))
    out = jiwer.process_words(ref, hyp)
    rw, hw = out.references[0], out.hypotheses[0]
    cur = None
    for a in out.alignments[0]:
        if a.type == "equal":          # kata benar -> tutup kesalahan yang sedang dikumpulkan
            if cur: ev.append(cur); cur = None
            continue
        if cur is None:                # mulai kesalahan baru
            cur = dict(kalimat=i, rs=a.ref_start_idx, hs=a.hyp_start_idx, kata_salah=0)
        cur["re"], cur["he"] = a.ref_end_idx, a.hyp_end_idx
        cur["kata_salah"] += max(a.ref_end_idx - a.ref_start_idx, a.hyp_end_idx - a.hyp_start_idx)
    if cur: ev.append(cur)
    for e in ev:
        if e["kalimat"] == i and "ref" not in e:
            e["ref"] = " ".join(rw[e["rs"]:e["re"]]); e["hyp"] = " ".join(hw[e["hs"]:e["he"]])

pd.DataFrame(ev)[["kalimat", "ref", "hyp", "kata_salah"]].to_csv(f"events_{model}.csv", index=False)
print(len(ev), "kesalahan")