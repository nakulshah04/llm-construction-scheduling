"""Non-LLM heuristic baselines on the validation split, scored with the official scorer.

Both heuristics only use the training references (the same history the retrieval configs may use) and the
validation inputs; no model is called.

  H1 name-pair prior: link two activities when, across training projects where both names occur, they are linked
     in at least half of them (and at least twice); use the most frequent relation type.
  H2 nearest-project copy (close to the copy control of analyses/final_report_analysis.py): find the training project with the most similar activity-name set (Jaccard) and copy its
     links between activities with the same normalized names.
  H3 typical-order chain: learn each word's typical position in a project (earliest start / makespan in the training
     references), sort the activities of each WBS group by that position and chain them with FS links (H3b also
     chains the groups in typical order). This is the classic "standard sequence" rule a planner would start from.
  Durations: median training duration of the same normalized name (H2 first uses the nearest project),
     falling back to the training median.

Usage: python scripts/heuristic_baselines.py --data-root ~/Downloads/collected-input/07_test-train
Writes analyses/results/heuristics/per_project.csv and prints a summary next to the LLM configs.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.checks import find_cycle  # noqa: E402
from src.evaluation.metrics import evaluate  # noqa: E402
from src.evaluation.temporal import earliest_schedule  # noqa: E402
from src.experiments.runner import load_projects  # noqa: E402
from src.generation.ghent import reference_record  # noqa: E402
from src.generation.schema import project_input  # noqa: E402

TWINS = {"ghent_C2016-21", "ghent_C2016-41", "ghent_C2014-05", "ghent_C2016-14", "ghent_C2015-04"}
NEAR_DUP = 0.5  # same screen as analyses/final_report_analysis.py: one training project covers >= 50% of the names


def norm(name):
    name = re.sub(r"[^a-z ]+", " ", name.lower())
    return re.sub(r"\s+", " ", name).strip()


STOP = {"and", "the", "for", "with", "from", "of", "on", "in", "to", "at", "by", "phase", "work", "works", "floor"}


def tokens(name):
    return [w for w in name.split() if len(w) >= 3 and w not in STOP]


def load(data_root, split):
    out = []
    for item in load_projects(data_root, split):
        visible = project_input(item["record"])
        ref = reference_record(json.load(open(item["reference_path"])))
        out.append((visible, ref))
    return out


def schedule(visible, durations, edges):
    """Official schedule shape; drop edges that would close a cycle, keep the first of duplicate pairs."""
    kept, seen = [], set()
    for p, s, t in edges:
        if p == s or (p, s) in seen:
            continue
        if find_cycle([{"predecessor": a, "successor": b} for a, b, _ in kept] + [{"predecessor": p, "successor": s}]):
            continue
        seen.add((p, s))
        kept.append((p, s, t))
    return {"project_id": visible["project_id"],
            "activities": [{"id": a["id"], "name": a["name"], "duration_days": durations[a["id"]], "resources": None}
                           for a in visible["activities"]],
            "dependencies": [{"predecessor": p, "successor": s, "type": t, "lag_days": 0.0} for p, s, t in kept]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=str(ROOT / "analyses/results/heuristics"))
    args = ap.parse_args()
    data_root = Path(args.data_root).expanduser()
    train, val = load(data_root, "train"), load(data_root, "validation")

    # training statistics
    pair_types, cooc = defaultdict(Counter), Counter()
    name_durs = defaultdict(list)
    all_durs = []
    train_sets = []
    for visible, ref in train:
        names = {a["id"]: norm(a["name"]) for a in visible["activities"]}
        present = set(names.values())
        for a, b in permutations(sorted(present), 2):
            cooc[(a, b)] += 1
        linked = set()
        for e in ref["dependencies"]:
            key = (names[e["predecessor"]], names[e["successor"]])
            if key not in linked:
                pair_types[key][e["type"]] += 1
                linked.add(key)
        for a in ref["activities"]:
            if a["duration_days"] is not None:
                name_durs[names[a["id"]]].append(a["duration_days"])
                all_durs.append(a["duration_days"])
        train_sets.append((present, names, ref))
    global_median = statistics.median(all_durs)

    # H3: typical position of each word in a project (earliest start / makespan from the reference CPM)
    tok_pos, tok_dur = defaultdict(list), defaultdict(list)
    for visible, ref in train:
        t = earliest_schedule(ref)
        names = {a["id"]: norm(a["name"]) for a in visible["activities"]}
        for a in ref["activities"]:
            for w in tokens(names[a["id"]]):
                if t.get("status") == "ok" and t["makespan_days"]:
                    tok_pos[w].append(t["earliest_start_days"][a["id"]] / t["makespan_days"])
                if a["duration_days"] is not None:
                    tok_dur[w].append(a["duration_days"])
    tok_pos = {w: statistics.median(v) for w, v in tok_pos.items() if len(v) >= 3}
    tok_dur = {w: statistics.median(v) for w, v in tok_dur.items() if len(v) >= 3}

    def name_overlap(visible):
        mine = Counter(" ".join(a["name"].lower().split()) for a in visible["activities"])
        return max(sum((mine & Counter(" ".join(a["name"].lower().split()) for a in v["activities"])).values())
                   / sum(mine.values()) for v, _ in train)

    rows = []
    for visible, ref in val:
        pid = visible["project_id"]
        overlap = name_overlap(visible)
        names = {a["id"]: norm(a["name"]) for a in visible["activities"]}
        ids_by_name = defaultdict(list)
        for i, n in names.items():
            ids_by_name[n].append(i)
        base_dur = {i: statistics.median(name_durs[n]) if name_durs.get(n) else global_median for i, n in names.items()}

        # H1 name-pair prior
        h1 = []
        for (i, ni), (j, nj) in permutations(names.items(), 2):
            types = pair_types.get((ni, nj))
            if types and cooc[(ni, nj)] and sum(types.values()) >= 2 and sum(types.values()) / cooc[(ni, nj)] >= 0.5:
                h1.append((i, j, types.most_common(1)[0][0]))
        s1 = schedule(visible, base_dur, h1)

        # H2 nearest training project copy
        present = set(names.values())
        best = max(train_sets, key=lambda t: len(present & t[0]) / len(present | t[0]))
        b_present, b_names, b_ref = best
        b_ids_by_name = defaultdict(list)
        for i, n in b_names.items():
            b_ids_by_name[n].append(i)
        b_index = {i: (n, b_ids_by_name[n].index(i)) for i, n in b_names.items()}

        def target(train_id):
            n, k = b_index[train_id]
            lst = ids_by_name.get(n, [])
            return lst[min(k, len(lst) - 1)] if lst else None

        h2 = [(target(e["predecessor"]), target(e["successor"]), e["type"]) for e in b_ref["dependencies"]]
        h2 = [(p, s, t) for p, s, t in h2 if p and s]
        b_dur = defaultdict(list)
        for a in b_ref["activities"]:
            if a["duration_days"] is not None:
                b_dur[b_names[a["id"]]].append(a["duration_days"])
        dur2 = {i: statistics.median(b_dur[n]) if b_dur.get(n) else base_dur[i] for i, n in names.items()}
        s2 = schedule(visible, dur2, h2)

        # H3 typical-order chain: sort each WBS group by the typical position of its words, chain with FS links
        def position(n):
            v = [tok_pos[w] for w in tokens(n) if w in tok_pos]
            return statistics.mean(v) if v else 0.5
        def duration(i, n):
            if name_durs.get(n):
                return statistics.median(name_durs[n])
            v = [tok_dur[w] for w in tokens(n) if w in tok_dur]
            return statistics.median(v) if v else global_median
        pos = {i: position(n) for i, n in names.items()}
        dur3 = {i: duration(i, n) for i, n in names.items()}
        groups = defaultdict(list)
        for act in visible["activities"]:
            groups[act.get("wbs")].append(act["id"])
        chains = {g: sorted(ids, key=lambda i: pos[i]) for g, ids in groups.items()}
        h3 = [(c[k], c[k + 1], "FS") for c in chains.values() for k in range(len(c) - 1)]
        s3 = schedule(visible, dur3, h3)
        order = sorted(chains, key=lambda g: statistics.mean(pos[i] for i in chains[g]))
        h3b = h3 + [(chains[g1][-1], chains[g2][0], "FS") for g1, g2 in zip(order, order[1:])]
        s3b = schedule(visible, dur3, h3b)

        for label, sched in (("H1 name-pair prior", s1), ("H2 nearest-project copy", s2),
                             ("H3 typical-order chain (within WBS)", s3), ("H3b typical-order chain + groups", s3b)):
            m = evaluate(sched, ref)
            te = m["typed_edges_ignoring_lag"]
            # downstream: schedule the network with CPM, as for the LLM runs (scripts/makespan_analysis.py)
            r_cpm, p_cpm = earliest_schedule(ref), earliest_schedule(sched)
            true_d = {a["id"]: a["duration_days"] for a in ref["activities"]}
            l_cpm = earliest_schedule({**sched, "activities": [{**a, "duration_days": true_d[a["id"]]} for a in sched["activities"]]})
            def err(t):
                return (abs(t["makespan_days"] - r_cpm["makespan_days"]) / r_cpm["makespan_days"]
                        if t.get("status") == "ok" and r_cpm.get("status") == "ok" and r_cpm["makespan_days"] else None)
            crit = None
            if p_cpm.get("status") == "ok" and r_cpm.get("status") == "ok":
                pc, rc = set(p_cpm["critical_activity_ids"]), set(r_cpm["critical_activity_ids"])
                crit = 2 * len(pc & rc) / (len(pc) + len(rc)) if pc or rc else None
            rows.append({"heuristic": label, "project_id": pid, "twin": pid in TWINS, "name_overlap": round(overlap, 3), "near_duplicate": overlap >= NEAR_DUP,
                         "predicted_edges": len(sched["dependencies"]), "reference_edges": len(ref["dependencies"]),
                         "precision": te["precision"], "recall": te["recall"], "f1": te["f1"],
                         "duration_mae_days": m["duration_mae_days"],
                         "makespan_error": err(p_cpm), "makespan_error_true_durations": err(l_cpm), "critical_f1": crit,
                         "nearest_train_project": best[2]["project_id"] if label.startswith("H2") else ""})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_project.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for label in dict.fromkeys(r["heuristic"] for r in rows):
        sub = [r for r in rows if r["heuristic"] == label]
        nd = [r for r in sub if r["near_duplicate"]]
        nt = [r for r in sub if not r["near_duplicate"]]
        print(f"{label}: macro F1 {statistics.mean(r['f1'] for r in sub):.3f}, "
              f"near-duplicates ({len(nd)}) {statistics.mean(r['f1'] for r in nd):.3f}, "
              f"others ({len(nt)}) {statistics.mean(r['f1'] for r in nt):.3f}, "
              f"P {statistics.mean(r['precision'] for r in sub):.3f}, R {statistics.mean(r['recall'] for r in sub):.3f}, "
              f"edges {sum(r['predicted_edges'] for r in sub)}/{sum(r['reference_edges'] for r in sub)}, "
              f"duration MAE {statistics.mean(r['duration_mae_days'] for r in sub if r['duration_mae_days'] is not None):.2f} d, "
              f"makespan err {100 * statistics.median(r['makespan_error'] for r in sub if r['makespan_error'] is not None):.0f}%, "
              f"true-dur err {100 * statistics.median(r['makespan_error_true_durations'] for r in sub if r['makespan_error_true_durations'] is not None):.0f}%, "
              f"critical F1 {statistics.mean(r['critical_f1'] for r in sub if r['critical_f1'] is not None):.2f}")


if __name__ == "__main__":
    main()
