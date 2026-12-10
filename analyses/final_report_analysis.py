"""Recompute every number in the final report from saved schedules and Ghent references.

Usage (from the repository root):  python analyses/final_report_analysis.py . [--json out.json]
Needs REPO_ROOT/results/<run>/projects/<id>/schedule.json and the (Git-ignored) split package in
REPO_ROOT/data/raw/collected-input/07_test-train.  No model is called.
"""
import argparse, itertools, json, random, statistics, sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("repo", type=Path); ap.add_argument("--json", type=Path)
A = ap.parse_args()
sys.path.insert(0, str(A.repo))
from src.generation.ghent import normalize_record, reference_record
from src.generation.schema import project_input

R = A.repo / "results"
D = A.repo / "data/raw/collected-input/07_test-train"
TWINS = {f"ghent_{x}" for x in ("C2016-21", "C2016-41", "C2014-05", "C2016-14", "C2015-04")}

def read(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def load_ref(p):
    r = read(p)
    if "record_type" in r:
        normalize_record(r); r = reference_record(r)
    return r

REF = {}
for p in (D / "validation/references").glob("*.json"):
    r = load_ref(p); REF[r["project_id"]] = r
IDS = sorted(REF); assert len(IDS) == 23, len(IDS)
GROUP, VIS = {}, {}
for p in (D / "validation/inputs").glob("*.json"):
    raw = read(p); x = raw["data"]; pid_ = project_input(raw)["project_id"]; VIS[pid_] = x
    GROUP[pid_] = {a["id"]: a["group"] for a in x["activities"]}

def typed(s): return {(e["predecessor"], e["successor"], e["type"]) for e in s["dependencies"]}
def pairs(s): return {(e["predecessor"], e["successor"]) for e in s["dependencies"]}
def undirected(s): return {frozenset(p) for p in pairs(s)}
def prf(tp, np_, nr):
    p = tp / np_ if np_ else 0.0; r = tp / nr if nr else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def load_run(name):
    base = R / name
    rows = {r["project_id"]: r for r in read(base / "project-results.json")}
    sch = {}
    for pid, row in rows.items():
        if row["status"] != "completed": continue
        direct = base / "projects" / pid / "schedule.json"
        if not direct.is_file(): direct = base.parent / "projects" / pid / "schedule.json"
        if base.name == "rescored" and not direct.is_file(): direct = base.parent / "projects" / pid / "schedule.json"
        if direct.is_file(): sch[pid] = read(direct)
    return rows, sch

def score(name, ids=IDS):
    rows, sch = load_run(name)
    done = [i for i in ids if rows.get(i, {}).get("status") == "completed"]
    f1 = {i: (rows[i].get("dependency_f1") or 0.0) if i in done else 0.0 for i in ids}
    tp = sum(f1[i] * ((rows[i].get("predicted_dependencies") or 0) + (rows[i].get("reference_dependencies") or 0)) / 2 for i in done)
    npred = sum(rows[i].get("predicted_dependencies") or 0 for i in done)
    nref = sum(rows[i].get("reference_dependencies") or 0 for i in done)
    p, r, mf = prf(tp, npred, nref)
    allref = sum(len(typed(REF[i])) for i in ids)
    out = {"completed": len(done), "attempted": sum(i in rows for i in ids), "macro_f1": sum(f1.values()) / len(ids),
           "micro_p": p, "micro_r": r, "micro_f1": mf, "e2e_f1": prf(tp, npred, allref)[2], "pred": npred, "ref": nref,
           "empty": sum(1 for i in done if not rows[i].get("predicted_dependencies") and rows[i].get("reference_dependencies")),
           "cyclic": sum(bool(rows[i].get("has_directed_cycle")) for i in done),
           "calls": sum(x.get("llm_calls") or (1 if x.get("input_tokens") else 0) for x in rows.values()),
           "in_tok": sum(x.get("input_tokens") or 0 for x in rows.values()),
           "out_tok": sum(x.get("output_tokens") or 0 for x in rows.values()),
           "hours": sum(x.get("generation_latency_seconds") or 0 for x in rows.values()) / 3600,
           "errors": {i: (rows[i].get("error") or "")[:100] for i in rows if rows[i]["status"] != "completed"}}
    # activity-level metrics need schedules
    err, cov_n, cov_d = [], 0, 0
    for i in done:
        if i not in sch: continue
        pd = {a["id"]: a["duration_days"] for a in sch[i]["activities"]}
        for a in REF[i]["activities"]:
            if a["duration_days"] is None: continue
            cov_d += 1
            if pd.get(a["id"]) is not None:
                cov_n += 1; err.append((pd[a["id"]] - a["duration_days"], a["duration_days"], i))
    if err:
        out.update(dur_mae=sum(abs(e[0]) for e in err) / len(err), dur_medae=statistics.median(abs(e[0]) for e in err),
                   dur_bias=sum(e[0] for e in err) / len(err), dur_cov=cov_n / cov_d, dur_n=len(err))
    return out, rows, sch, f1

RUN = {
 "a": "a_single-gemma-validation-s42", "b1": "b1_rag_bm25-gemma-validation-s42", "b1r": "b1_rag_bm25-gemma-validation-s42/rescored",
 "b2": "b2_rag_fewshot-gemma-validation-s42", "b3": "b3_rag_both-gemma-validation-s42", "b3r": "b3_rag_both-gemma-validation-s42/rescored",
 "b4": "b4_rag_hybrid-gemma-validation-s42",
 "c1": "c1_multiagent_sequential-gemma-validation-s42", "c2": "c2_multiagent_orchestrator-gemma-validation-s42",
 "c3": "c3_multiagent_hierarchical-gemma-validation-s42", "d1": "d1_rag_sequential-gemma-validation-s42",
 "d2": "d2_rag_orchestrator-gemma-validation-s42", "d3": "d3_rag_hierarchical-gemma-validation-s42",
 "e4": "e4_single_validated_repair-gemma-validation-s42", "e5": "e5_single_validated_repair_soft-gemma-validation-s42", "e6": "e6_rag_fewshot_validated_repair-gemma-validation-s42"}
_B = {"a":"a_single","b1":"b1_rag_bm25","b2":"b2_rag_fewshot","b3":"b3_rag_both","b4":"b4_rag_hybrid","c1":"c1_multiagent_sequential",
 "c2":"c2_multiagent_orchestrator","c3":"c3_multiagent_hierarchical","d1":"d1_rag_sequential","d2":"d2_rag_orchestrator","d3":"d3_rag_hierarchical",
 "e4":"e4_single_validated_repair","e5":"e5_single_validated_repair_soft","e6":"e6_rag_fewshot_validated_repair"}
SEEDS = {k: [f"{v}-gemma-validation-s{s}" for s in (42, 43, 44)] for k, v in _B.items()}
SEEDS["qwen"] = [f"a_single-qwen-validation-s{s}" for s in (42, 43, 44)]
SEEDS["gptoss"] = [f"a_single-gpt-oss-validation-s{s}" for s in (42, 43, 44)]

def boot(deltas, n=10000):
    rng = random.Random(0)
    m = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(n))
    return sum(deltas) / len(deltas), m[int(.025 * n)], m[int(.975 * n) - 1]

OUT = {"runs": {}, "paired": {}, "seeds": {}}
S = {}
for k, n in RUN.items():
    S[k] = score(n); OUT["runs"][k] = S[k][0]
    no = [i for i in IDS if i not in TWINS]
    OUT["runs"][k]["macro_f1_notwins"] = sum(S[k][3][i] for i in no) / len(no)
    OUT["runs"][k]["macro_f1_twins"] = sum(S[k][3][i] for i in TWINS) / len(TWINS)

def paired(x, y, ids):
    d = [S[x][3][i] - S[y][3][i] for i in ids]
    m, lo, hi = boot(d)
    return {"delta": m, "lo": lo, "hi": hi, "n": len(d), "wins": sum(v > 1e-9 for v in d), "losses": sum(v < -1e-9 for v in d)}
no = [i for i in IDS if i not in TWINS]
for x, y in [(k, "a") for k in RUN if k != "a"] + [("d1", "c1"), ("d2", "c2"), ("d3", "c3"), ("d2", "b2"), ("e5", "e4")]:
    OUT["paired"][f"{x}-{y}"] = {"all": paired(x, y, IDS), "notwins": paired(x, y, no)}

for k, names in SEEDS.items():
    runs = [score(n) for n in names]
    per = [x[0] for x in runs]
    jac = []; cvs = []; stable = {0: 0, 1: 0, 2: 0, 3: 0}; nper = 0
    for i in IDS:
        sc = [x[2][i] for x in runs if i in x[2]]
        if len(sc) >= 2:
            vals = []
            for u, v in itertools.combinations(sc, 2):
                a, b = typed(u), typed(v)
                vals.append(len(a & b) / len(a | b) if a | b else 1.0)
            jac.append(sum(vals) / len(vals))
        if len(sc) == 3:
            nper += 1
            for e in typed(REF[i]): stable[sum(e in typed(s) for s in sc)] += 1
    OUT["seeds"][k] = {"per_seed": per, "macro_mean": statistics.mean(p["macro_f1"] for p in per),
        "macro_sd": statistics.stdev(p["macro_f1"] for p in per), "jaccard": statistics.mean(jac), "jac_n": len(jac),
        "recovered_by_k": stable, "n3": nper,
        "completed": sum(p["completed"] for p in per), "macro_notwins_mean": statistics.mean(
            sum(x[3][i] for i in no) / len(no) for x in runs)}

# ---- error anatomy on a matched set (completed in every config listed) ----
def anatomy(keys, ids):
    res = {}
    for k in keys:
        sch = S[k][2]
        c = dict(pred=0, ref=0, exact=0, wrongtype=0, reversed=0, unmatched_pred=0, miss=0, miss_iso=0,
                 nonfs_ref=0, nonfs_hit=0, nonfs_pred=0, lag_pred=0, lag_ref=0, und_tp=0, dir_tp=0,
                 w_ref=0, w_tp=0, w_pred=0, x_ref=0, x_tp=0, x_pred=0, act=0, iso_pred=0, iso_ref=0)
        durbins = {}
        for i in ids:
            P, G = sch[i], REF[i]
            tp_, tg = typed(P), typed(G); pp, pg = pairs(P), pairs(G)
            c["pred"] += len(tp_); c["ref"] += len(tg); c["exact"] += len(tp_ & tg)
            c["dir_tp"] += len(pp & pg); c["und_tp"] += len(undirected(P) & undirected(G))
            for e in tp_ - tg:
                if (e[0], e[1]) in pg: c["wrongtype"] += 1
                elif (e[1], e[0]) in pg: c["reversed"] += 1
                else:
                    # unmatched: no directed path in either direction in the reference
                    adj = {}
                    for u, v in pg: adj.setdefault(u, []).append(v)
                    def reach(s, t):
                        st, seen = [s], set()
                        while st:
                            n = st.pop()
                            for m in adj.get(n, []):
                                if m == t: return True
                                if m not in seen: seen.add(m); st.append(m)
                        return False
                    if not reach(e[0], e[1]) and not reach(e[1], e[0]): c["unmatched_pred"] += 1
            linked = {x for p_ in pp for x in p_}; glinked = {x for p_ in pg for x in p_}
            acts = [a["id"] for a in G["activities"]]
            c["act"] += len(acts); c["iso_pred"] += sum(a not in linked for a in acts); c["iso_ref"] += sum(a not in glinked for a in acts)
            for e in tg - tp_:
                c["miss"] += 1
                if e[0] not in linked or e[1] not in linked: c["miss_iso"] += 1
            c["nonfs_ref"] += sum(e[2] != "FS" for e in tg); c["nonfs_hit"] += sum(e[2] != "FS" for e in tg & tp_)
            c["nonfs_pred"] += sum(e[2] != "FS" for e in tp_)
            c["lag_pred"] += sum(abs(e["lag_days"]) > 0 for e in P["dependencies"]); c["lag_ref"] += sum(abs(e["lag_days"]) > 0 for e in G["dependencies"])
            g = GROUP[i]
            for e in tg:
                key = "w" if g.get(e[0]) == g.get(e[1]) else "x"; c[key + "_ref"] += 1; c[key + "_tp"] += e in tp_
            for e in tp_:
                key = "w" if g.get(e[0]) == g.get(e[1]) else "x"; c[key + "_pred"] += 1
            pd = {a["id"]: a["duration_days"] for a in P["activities"]}
            for a in G["activities"]:
                d, q = a["duration_days"], pd.get(a["id"])
                if d is None or q is None: continue
                b = "0" if d == 0 else "(0,1]" if d <= 1 else "(1,5]" if d <= 5 else "(5,10]" if d <= 10 else "(10,20]" if d <= 20 else "(20,50]" if d <= 50 else ">50"
                durbins.setdefault(b, []).append(q - d)
        c["dur"] = {b: dict(n=len(v), median=statistics.median(v), q1=statistics.quantiles(v, n=4)[0], q3=statistics.quantiles(v, n=4)[2],
                            mae=sum(map(abs, v)) / len(v)) for b, v in durbins.items()}
        res[k] = c
    return res

for label, keys in {"core": ["a", "b2", "c2", "d2"], "all": ["a", "b2", "b4", "c2", "c3", "d2", "d3", "e4"]}.items():
    m = [i for i in IDS if all(i in S[k][2] for k in keys)]
    OUT[f"matched_{label}"] = {"ids": m, "n": len(m), "twins": len(set(m) & TWINS), "anatomy": anatomy(keys, m),
        "anatomy_notwins": anatomy(keys, [i for i in m if i not in TWINS])}

# ---- how much does the LLM add over copying the retrieved schedules? (no-LLM control) ----
chunks = [json.loads(l) for l in (D / "retrieval/history_chunks_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
OUT["chunk_keys"] = sorted(chunks[0].keys())
OUT["n_chunks"] = len(chunks)
trainref = {}
for p in (D / "train/references").glob("*.json"):
    r = load_ref(p); trainref[r["project_id"]] = r
names = {}
for p in (D / "train/inputs").glob("*.json"):
    raw = read(p); x = raw["data"]; names[project_input(raw)["project_id"]] = {a["id"]: a["name"] for a in x["activities"]}
norm = lambda s: " ".join(s.lower().split())
from src.retrieval.corpus import load_corpus
from src.retrieval.retriever import build_retriever
FEW = build_retriever({"method": "fewshot", "fewshot_n": 2}, load_corpus(str(D)))
VISIBLE = {}
for p in (D / "validation/inputs").glob("*.json"):
    v_ = project_input(read(p)); VISIBLE[v_["project_id"]] = v_
copy = {}; UNION = {}
for i in IDS:
    donors = [h.passage.project_id for h in FEW.retrieve(VISIBLE[i])]
    seen_by_llm = [e["project_id"] for e in read(R / RUN["b2"] / "projects" / i / "evidence.json")]
    assert not seen_by_llm or seen_by_llm == donors, (i, seen_by_llm, donors)
    x = VIS[i]
    here = {}
    for a in x["activities"]: here.setdefault(norm(a["name"]), []).append(a["id"])
    def transfer(donor):
        ref, nm = trainref[donor], names[donor]
        # one-to-one: k-th occurrence of a name in the donor maps to k-th occurrence in the target
        seen, mapping = {}, {}
        for aid in sorted(nm):
            key = norm(nm[aid]); k = seen.get(key, 0); seen[key] = k + 1
            if k < len(here.get(key, [])): mapping[aid] = sorted(here[key])[k]
        return {(mapping[u], mapping[v], t) for u, v, t in typed(ref) if u in mapping and v in mapping}, len(mapping) / len(x["activities"])
    first, share = transfer(donors[0])
    union = set(first)
    for d_ in donors[1:]: union |= transfer(d_)[0]
    UNION[i] = union
    g = typed(REF[i])
    llm = typed(S["b2"][2][i]) if i in S["b2"][2] else set()
    base = typed(S["a"][2][i]) if i in S["a"][2] else None
    copy[i] = {"donors": donors, "name_share": share, "top1_f1": prf(len(first & g), len(first), len(g))[2], "top1_tp": len(first & g), "top1_n": len(first),
               "union_f1": prf(len(union & g), len(union), len(g))[2], "union_tp": len(union & g), "union_n": len(union), "gold": len(g),
               "b2_f1": S["b2"][3][i], "a_f1": S["a"][3][i],
               "b2_tp": len(llm & g), "b2_tp_in_union": len(llm & g & union), "b2_pred": len(llm), "b2_pred_in_union": len(llm & union)}
def agg(ids):
    z = {}
    for k in ("top1", "union"):
        p, r, f = prf(sum(copy[i][k + "_tp"] for i in ids), sum(copy[i][k + "_n"] for i in ids), sum(copy[i]["gold"] for i in ids))
        z[k] = {"macro_f1": statistics.mean(copy[i][k + "_f1"] for i in ids), "micro_p": p, "micro_r": r, "micro_f1": f}
    for k in ("b2_f1", "a_f1", "name_share"): z[k] = statistics.mean(copy[i][k] for i in ids)
    z["b2_tp_in_union_share"] = sum(copy[i]["b2_tp_in_union"] for i in ids) / max(1, sum(copy[i]["b2_tp"] for i in ids))
    z["b2_pred_in_union_share"] = sum(copy[i]["b2_pred_in_union"] for i in ids) / max(1, sum(copy[i]["b2_pred"] for i in ids))
    for k in ("top1", "union"):
        m, lo, hi = boot([copy[i]["b2_f1"] - copy[i][k + "_f1"] for i in ids]); z["b2_minus_" + k] = (m, lo, hi)
        m, lo, hi = boot([copy[i][k + "_f1"] - copy[i]["a_f1"] for i in ids]); z[k + "_minus_a"] = (m, lo, hi)
    return z
OUT["copy"] = {"all": agg(IDS), "notwins": agg(no), "twins": agg(sorted(TWINS)), "per_project": copy}

# ---- validation behaviour ----
val = {}
for k in ("e4", "e5", "e6"):
    for n in SEEDS[k]:
        tot = dict(projects=0, init_hard=0, fin_hard=0, init_soft=0, fin_soft=0, rounds=0, with_hard=0, with_soft=0, format=0, kinds={}, fkinds={})
        for p in (R / n / "projects").glob("*/validation.json"):
            v = read(p); tot["projects"] += 1; tot["rounds"] += v["rounds"]
            for a_, b_ in (("init", "initial"), ("fin", "final")):
                tot[a_ + "_hard"] += v[b_]["hard"]; tot[a_ + "_soft"] += v[b_]["soft"]
            tot["with_hard"] += v["initial"]["hard"] > 0; tot["with_soft"] += v["initial"]["soft"] > 0
            for x_ in v["initial"]["kinds"]: tot["kinds"][x_] = tot["kinds"].get(x_, 0) + 1
            for x_ in v["final"]["kinds"]: tot["fkinds"][x_] = tot["fkinds"].get(x_, 0) + 1
        for p in (R / n / "projects").glob("*/run.json"):
            tot["format"] += any("format repair" in s for s in read(p).get("notes", []))
        val[n] = tot
OUT["validation"] = val
txt = json.dumps(OUT, indent=1, default=str)
if A.json: A.json.write_text(txt, encoding="utf-8")
else: print(txt)

# ---- sensitivity: broader near-duplicate screen, strict parsing, matched durations ----
sens = {}
tnames = {p: [norm(n) for n in d.values()] for p, d in names.items()}
overlap = {}
from collections import Counter
for i in IDS:
    mine = Counter(norm(a["name"]) for a in VIS[i]["activities"])
    overlap[i] = max((sum((mine & Counter(t)).values()) / sum(mine.values()), p) for p, t in tnames.items())
sens["name_overlap"] = overlap
for thr in (0.5, 0.25, 0.1):
    keep = [i for i in IDS if overlap[i][0] < thr]
    z = {"n": len(keep), "excluded": [i for i in IDS if i not in keep]}
    for k in RUN: z[k] = statistics.mean(S[k][3][i] for i in keep)
    for x, y in [("b2","a"),("b3","a"),("b4","a"),("d1","a"),("d2","a"),("d3","a"),("c3","a"),("c2","a"),("d2","b2")]: z[f"{x}-{y}"] = paired(x, y, keep)
    for k in ("top1",): z["copy_" + k] = statistics.mean(copy[i][k + "_f1"] for i in keep)
    sens[f"lt{thr}"] = z
strict = {}
for k, n in RUN.items():
    base = R / n
    rep = [p.parent.name for p in (base / "projects").glob("*/run.json") if any("garbled key" in s or "format repair" in s for s in read(p).get("notes", []))]
    if rep:
        f = dict(S[k][3]); 
        for i in rep: f[i] = 0.0
        d = [f[i] - S["a"][3][i] for i in IDS]; dn = [f[i] - S["a"][3][i] for i in no]
        strict[k] = {"repaired": rep, "macro": statistics.mean(f.values()), "macro_notwins": statistics.mean(f[i] for i in no), "vs_a": boot(d), "vs_a_notwins": boot(dn)}
sens["strict"] = strict
def dur_on(names_, ids):
    err = []; n_ref = 0
    for n in names_:
        _, _, sch = score(n)[:3]
        for i in ids:
            pd = {a["id"]: a["duration_days"] for a in sch[i]["activities"]}
            for a in REF[i]["activities"]:
                if a["duration_days"] is None: continue
                n_ref += 1
                if pd.get(a["id"]) is not None: err.append(pd[a["id"]] - a["duration_days"])
    return {"mae": sum(map(abs, err)) / len(err), "cov": len(err) / n_ref, "n": len(err)}
allnames = SEEDS["a"] + SEEDS["qwen"]
common = [i for i in IDS if all(i in score(n)[2] for n in allnames)]
sens["model_matched"] = {"n": len(common), "gemma": dur_on(SEEDS["a"], common), "qwen": dur_on(SEEDS["qwen"], common),
  **{k + "_f1": statistics.mean(statistics.mean(score(n)[3][i] for i in common) for n in SEEDS[k2]) for k, k2 in (("gemma","a"),("qwen","qwen"))}}
mc = OUT["matched_core"]["ids"]
sens["dur_core"] = {k: dur_on([RUN[k]], mc) for k in ("a","b2","c2","d2")}
d_ = {}
for x in ("b2","c2","d2"):
    per = []
    for i in mc:
        def m(k):
            pd = {a["id"]: a["duration_days"] for a in S[k][2][i]["activities"]}
            e = [abs(pd[a["id"]] - a["duration_days"]) for a in REF[i]["activities"] if a["duration_days"] is not None and pd.get(a["id"]) is not None]
            return sum(e) / len(e) if e else None
        u, v = m(x), m("a")
        if u is not None and v is not None: per.append(u - v)
    d_[x] = boot(per)
sens["dur_paired_vs_a"] = d_
# per-config isolated shares on each config's own completed set (to compare with the slide numbers)
sens["own_set"] = {k: anatomy([k], [i for i in IDS if i in S[k][2]])[k] for k in ("a","b2","c2","d2")}
# repeat-run: persistent false positives
pf = {}
for k, ns in SEEDS.items():
    rs = [score(n) for n in ns]; tot = allthree = 0
    for i in IDS:
        sc = [x[2][i] for x in rs if i in x[2]]
        if len(sc) == 3:
            wrong = [typed(s) - typed(REF[i]) for s in sc]
            u = set().union(*wrong); tot += len(u); allthree += len(wrong[0] & wrong[1] & wrong[2])
    pf[k] = allthree / tot if tot else None
sens["persistent_fp"] = pf
OUT["sens"] = sens
txt = json.dumps(OUT, indent=1, default=str)
if A.json: A.json.write_text(txt, encoding="utf-8")

# ---- constant-duration baseline and three-seed paired intervals ----
extra = {}
train_d = [a["duration_days"] for r in trainref.values() for a in r["activities"] if a["duration_days"] is not None]
med = statistics.median(train_d)
def const(ids):
    e = [abs(med - a["duration_days"]) for i in ids for a in REF[i]["activities"] if a["duration_days"] is not None]
    return {"mae": sum(e) / len(e), "n": len(e)}
extra["train_median_days"] = med; extra["train_durations"] = len(train_d)
extra["const_core"] = const(mc); extra["const_all"] = const(IDS); extra["const_model_matched"] = const(common)
three = {}
for k in ("a", "c3", "e4", "e5"):
    rs = [score(n)[3] for n in SEEDS[k]]
    three[k] = {i: statistics.mean(r[i] for r in rs) for i in IDS}
for k in ("c3", "e4", "e5"):
    extra[f"3seed_{k}-a"] = boot([three[k][i] - three["a"][i] for i in IDS])
extra["gain_from_neardup"] = {k: 1 - (len([i for i in IDS if overlap[i][0] < .5]) * sens["lt0.5"][f"{k}-a"]["delta"]) / (23 * OUT["paired"][f"{k}-a"]["all"]["delta"]) for k in ("b2", "d2", "b4", "b3", "d1", "d3")}
OUT["extra"] = extra
if A.json: A.json.write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")

# ---- resource names and anatomy with all near-duplicates (>=50% name overlap) removed ----
res = {}
nd = set(sens["lt0.5"]["excluded"])
rn = lambda R_: {x["name"] if isinstance(x, dict) else x for x in R_}
for label, ids in (("matched", mc), ("matched_nodup", [i for i in mc if i not in nd])):
    res[label] = {"n": len(ids), "anatomy": anatomy(["a", "b2", "c2", "d2"], ids), "resource": {}, "dur": {k: dur_on([RUN[k]], ids) for k in ("a","b2","c2","d2")}, "const": const(ids)}
    for k in ("a", "b2", "c2", "d2"):
        ok = tot = 0
        for i in ids:
            s = {a["id"]: a for a in S[k][2][i]["activities"]}
            for a in REF[i]["activities"]:
                if a["resources"]:
                    p = s.get(a["id"], {}).get("resources"); tot += 1; ok += p is not None and rn(p) == rn(a["resources"])
        res[label]["resource"][k] = (ok, tot)
OUT["resources"] = res
if A.json: A.json.write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")

# ---- every configuration vs (a) with all near-duplicates removed, as run and under strict parsing ----
keep = [i for i in IDS if i not in nd]
OUT["nodup_all"] = {}
for k in RUN:
    z = {"macro": statistics.mean(S[k][3][i] for i in keep), "vs_a": boot([S[k][3][i] - S["a"][3][i] for i in keep])}
    if k in strict:
        f = {i: 0.0 if i in strict[k]["repaired"] else S[k][3][i] for i in IDS}
        z["strict_macro"] = statistics.mean(f[i] for i in keep); z["strict_vs_a"] = boot([f[i] - S["a"][3][i] for i in keep])
    OUT["nodup_all"][k] = z
if A.json: A.json.write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")

# ---- three seeds: each variant against (a) of the same seed, all near-duplicates removed, as run and strict ----
def strict_scores(name):
    sc = score(name)[3]
    rep = {p.parent.name for p in (R / name / "projects").glob("*/run.json")
           if any("garbled key" in s or "format repair" in s for s in read(p).get("notes", []))}
    return {i: 0.0 if i in rep else sc[i] for i in IDS}, sorted(rep)
ms = {}
for k in SEEDS:
    if k in ("a", "qwen", "gptoss"): continue
    z = {"per_seed": []}
    for j, n in enumerate(SEEDS[k]):
        base_, x = score(SEEDS["a"][j])[3], score(n)[3]; xs, rep = strict_scores(n)
        z["per_seed"].append({"run": n, "macro_nodup": statistics.mean(x[i] for i in keep), "repaired": rep,
            "vs_a_nodup": boot([x[i] - base_[i] for i in keep]), "strict_vs_a_nodup": boot([xs[i] - base_[i] for i in keep])})
    mean_gain = lambda ids: [statistics.mean(score(SEEDS[k][j])[3][i] - score(SEEDS["a"][j])[3][i] for j in range(3)) for i in ids]
    z["three_seed_vs_a_all"] = boot(mean_gain(IDS)); z["three_seed_vs_a_nodup"] = boot(mean_gain(keep))
    ms[k] = z
OUT["multiseed_nodup"] = ms
if A.json: A.json.write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")

# ---- three-seed tables: every number in Tables 2-3, Figure 2 and the related text ----
F = {n: score(n) for names_ in SEEDS.values() for n in names_}
f1s = lambda k: [F[n][3] for n in SEEDS[k]]
A3 = f1s("a")
def gain3(k, ids, base=A3, f=None):
    xs = f or f1s(k)
    return [statistics.mean(xs[j][i] - base[j][i] for j in range(3)) for i in ids]
ND = sorted(nd)
ts = {"rows": {}}
for k in SEEDS:
    per = OUT["seeds"][k]["per_seed"]
    ts["rows"][k] = {"done": sum(p["completed"] for p in per), "tok_k": statistics.mean((p["in_tok"] + p["out_tok"]) / 1000 for p in per),
        "f1": statistics.mean(p["macro_f1"] for p in per), "sd": statistics.stdev(p["macro_f1"] for p in per), "jac": OUT["seeds"][k]["jaccard"],
        "f1_nodup": statistics.mean(statistics.mean(x[i] for i in keep) for x in f1s(k)),
        "f1_dup": statistics.mean(statistics.mean(x[i] for i in ND) for x in f1s(k)),
        "vs_a_all": boot(gain3(k, IDS)), "vs_a_nodup": boot(gain3(k, keep))}
# strict scoring (repaired or re-asked projects count as failures)
ts["strict"] = {}
for k in ("b1", "b2", "b3", "b4", "e4", "e5", "e6"):
    st = [strict_scores(n)[0] for n in SEEDS[k]]
    ts["strict"][k] = {"f1": statistics.mean(statistics.mean(x.values()) for x in st),
        "f1_nodup": statistics.mean(statistics.mean(x[i] for i in keep) for x in st), "vs_a_nodup": boot(gain3(k, keep, f=st)),
        "repaired": [len(strict_scores(n)[1]) for n in SEEDS[k]]}
# near-duplicate share of the total gain, d2 vs b2, token ratios
for k in ("b2", "d2", "e6"):
    g = gain3(k, IDS); ts["rows"][k]["dup_share_of_gain"] = sum(g[IDS.index(i)] for i in ND) / sum(g)
ts["d2_vs_b2"] = {"all": boot(gain3("d2", IDS, base=f1s("b2"))), "nodup": boot(gain3("d2", keep, base=f1s("b2")))}
tok = {k: ts["rows"][k]["tok_k"] for k in ts["rows"]}
ts["tok_ratio"] = {"d2/b2": tok["d2"] / tok["b2"], **{f"{k}/a": tok[k] / tok["a"] for k in ("c1", "c2", "c3")},
                   **{f"{k}/{b}": tok[k] / tok[b] for k, b in (("d1", "b2"), ("d3", "b2"))}}
# copy control against three-seed means
cp = {i: copy[i]["top1_f1"] for i in IDS}
m3 = lambda k: {i: statistics.mean(x[i] for x in f1s(k)) for i in IDS}
B2, D2, Am = m3("b2"), m3("d2"), m3("a")
ts["copy"] = {grp: {"a": statistics.mean(Am[i] for i in ids), "copy": statistics.mean(cp[i] for i in ids),
                    "b2": statistics.mean(B2[i] for i in ids), "d2": statistics.mean(D2[i] for i in ids),
                    "b2_minus_copy": boot([B2[i] - cp[i] for i in ids])} for grp, ids in (("dup", ND), ("others", keep))}
for grp, ids in (("dup", ND), ("others", keep)):
    tp = inu = 0
    for n in SEEDS["b2"]:
        sch = F[n][2]
        for i in ids:
            if i in sch:
                hit = typed(sch[i]) & typed(REF[i]); tp += len(hit); inu += len(hit & UNION[i])
    ts["copy"][grp]["b2_correct_copyable"] = inu / tp
ts["screens"] = {}
for thr in (0.25, 0.1):
    ids = [i for i in IDS if overlap[i][0] < thr]
    ts["screens"][thr] = {"n": len(ids), **{k: boot(gain3(k, ids)) for k in ("b2", "d2")}}
ts["fig2"] = [(round(100 * overlap[i][0]), round(B2[i] - Am[i], 3), round(cp[i] - Am[i], 3)) for i in IDS]
OUT["three_seed"] = ts
if A.json: A.json.write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")

