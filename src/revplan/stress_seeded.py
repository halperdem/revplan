"""Greedy-seeded GA on the stressed residual stocks of Section 8.5 (python -m revplan.stress_seeded).

Design (fixed before the runs):

Instances  The stressed instances of extra.composition_limits, regenerated with the same random streams:
           cases (25 models, Q = 130) and (35 models, Q = 150); families "shared_scarcity" (stock of every
           component used by at least half of the candidates multiplied by an independent U(0, 1) factor) and
           "lognormal_all" (every component's stock multiplied by a lognormal factor, sigma = 1); the first 10
           instances of each family, i.e. those on which the unseeded GA was run: 2 x 2 x 10 = 40 instances.
Method     Greedy-seeded GA (heuristics.ga with seed_x = greedy plan) with the parameters of the article
           (population 100, crossover 0.8, mutation 0.05 per gene, two elites, at most 2,000 generations or
           200 without improvement); 30 runs per instance with seeds SEED_BASE + 200000 + 1000 * rep + i,
           i = 0..29 (disjoint from the seeds of the unseeded GA in extra.composition_limits).
Reference  MILP optimum (model.solve) and greedy plan on the same instance; both are checked against the
           values stored in results/extra/composition_limits.json.
Measures   All gaps in per cent of the optimal plan's material value (stock use + procurement).
           M1  runs that improve on the greedy plan; mean and largest improvement;
           M2  runs that reach the optimum; mean and worst remaining gap;
           M3  number of distinct models in the MILP plan, the greedy plan and the best seeded-GA plan;
           M4  time and evaluations per run.
Tests      Run-level differences seeded GA - greedy per case and family (300 each): two-sided Wilcoxon
           signed-rank test (zero differences dropped) and sign-flip permutation test of the mean non-zero
           difference (analysis.wilcoxon_p, analysis.signflip_p), Holm-adjusted over the four groups.
           Differences within 1e-9 of the plan's material value are set to zero first.

Output: results/extra/stress_seeded.json (fingerprint scope "stress_seeded").
"""
from __future__ import annotations
import argparse
import copy
import json
import statistics as st
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import data, heuristics, model, checks
from .experiment import RESULTS, SEED_BASE

OUT = RESULTS / "extra"
CASES = [(25, 130), (35, 150)]
FAMILIES = ("shared_scarcity", "lognormal_all")
N_INSTANCES = 10
RUNS = 30
TOL = 1e-9


def instances(n: int = N_INSTANCES):
    """Regenerate the first n stressed instances of every case and family exactly as extra.composition_limits."""
    r = data.load()
    out = []
    for k, Q in CASES:
        base = data.build(r, k, Q, 1.0, use_assemblies=True)
        shared = (base.A > 0).sum(1) >= 0.5 * len(base.pool)
        for family in FAMILIES:
            rng = np.random.default_rng(SEED_BASE + 7 * k + Q + (0 if family == "shared_scarcity" else 1))
            for rep in range(n):
                inst = copy.deepcopy(base)
                if family == "shared_scarcity":
                    inst.s = np.where(shared, base.s * rng.random(len(base.s)), base.s)
                else:
                    inst.s = base.s * rng.lognormal(-0.5, 1.0, size=len(base.s))
                out.append(((k, Q, family, rep + 1), inst))
    return out


def _models(x) -> int:
    return int(np.count_nonzero(np.asarray(x)))


def _job(args):
    key, inst, gx, i = args
    seed = SEED_BASE + 200000 + 1000 * key[3] + i
    g = heuristics.ga(inst, seed, seed_x=gx)
    return key, i, dict(seed=seed, Z=g["Z"], x=[int(v) for v in g["x"]], generations=g["generations"],
                        seconds=g["seconds"], evaluations=g["evaluations"])


def run(workers: int = 2, out=None):
    stored = json.loads((OUT / "composition_limits.json").read_text())["results"]["instances"]
    stored = {(s["pool"], s["Q"], s["family"], s["rep"]): s for s in stored}
    rows, jobs = {}, []
    for key, inst in instances():
        sol = model.solve(inst); e = data.evaluate(inst, sol["x"], sol["w"])
        checks.check_assignment(inst, sol["x"], sol["w"])
        gx, gw = heuristics.greedy(inst); ge = data.evaluate(inst, gx, gw)
        scale = e["stock_used"] + e["assembly_value_used"] + e["procurement"]
        s = stored[key]
        assert abs(s["Z_opt"] - e["Z"]) <= 1e-6 * scale, ("optimum differs from stored value", key)
        assert abs(s["greedy_gap_pct"] - 100 * (e["Z"] - ge["Z"]) / scale) <= 1e-6, ("greedy differs", key)
        rows[key] = dict(pool=key[0], Q=key[1], family=key[2], rep=key[3], Z_opt=e["Z"], scale=scale,
                         status=sol["status"], milp_models=_models(sol["x"]), Z_greedy=ge["Z"],
                         greedy_models=_models(gx), runs=[None] * RUNS)
        jobs += [(key, inst, gx, i) for i in range(RUNS)]
        print("prepared", key, flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, (key, i, res) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            rows[key]["runs"][i] = res
            if n % 30 == 0:
                print("runs done", n, "/", len(jobs), flush=True)
    rows = list(rows.values())
    result = dict(design=__doc__, instances=rows, summary=summarise(rows))
    path = (OUT if out is None else out) / "stress_seeded.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(fingerprint=checks.fingerprint("stress_seeded"), results=result), indent=1))
    print("written", path, flush=True)
    return result


def summarise(rows):
    from .analysis import wilcoxon_p, signflip_p
    from .extra import _holm
    summ = []
    for k, Q in CASES:
        for family in FAMILIES:
            rr = [r for r in rows if (r["pool"], r["Q"], r["family"]) == (k, Q, family)]
            imp, gaps, diffs, best_models, secs, evals = [], [], [], [], [], []
            greedy_suboptimal = 0
            for r in rr:
                sc = r["scale"]
                if r["Z_opt"] - r["Z_greedy"] > TOL * sc:
                    greedy_suboptimal += 1
                zs = [run["Z"] for run in r["runs"]]
                for run in r["runs"]:
                    d = run["Z"] - r["Z_greedy"]
                    d = 0.0 if abs(d) <= TOL * sc else 100 * d / sc
                    diffs.append(d)
                    g = r["Z_opt"] - run["Z"]
                    gaps.append(0.0 if abs(g) <= TOL * sc else 100 * g / sc)
                    secs.append(run["seconds"]); evals.append(run["evaluations"])
                best = r["runs"][int(np.argmax(zs))]
                best_models.append(_models(best["x"]))
            imp = [d for d in diffs if d > 0]
            summ.append(dict(
                pool=k, Q=Q, family=family, instances=len(rr), runs=len(diffs),
                greedy_suboptimal_instances=greedy_suboptimal,
                M1_runs_improving_on_greedy=len(imp), M1_improvement_pct_mean=st.mean(imp) if imp else 0.0,
                M1_improvement_pct_max=max(imp) if imp else 0.0,
                M1_runs_below_greedy=sum(d < 0 for d in diffs),
                M2_runs_at_optimum=sum(g == 0.0 for g in gaps), M2_gap_pct_mean=st.mean(gaps), M2_gap_pct_max=max(gaps),
                M3_models_milp_mean=st.mean(r["milp_models"] for r in rr),
                M3_models_greedy_mean=st.mean(r["greedy_models"] for r in rr),
                M3_models_seeded_ga_best_mean=st.mean(best_models),
                M3_models_milp_range=[min(r["milp_models"] for r in rr), max(r["milp_models"] for r in rr)],
                M3_models_greedy_range=[min(r["greedy_models"] for r in rr), max(r["greedy_models"] for r in rr)],
                M3_models_seeded_ga_best_range=[min(best_models), max(best_models)],
                M4_seconds_mean=st.mean(secs), M4_evaluations_mean=st.mean(evals),
                wilcoxon_p=wilcoxon_p(diffs), signflip_p=signflip_p(diffs)))
    for key in ("wilcoxon_p", "signflip_p"):
        for s, h in zip(summ, _holm([s[key] for s in summ])):
            s[key + "_holm"] = h
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run(a.workers)
