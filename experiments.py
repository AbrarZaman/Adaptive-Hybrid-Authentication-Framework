"""Train, tune and evaluate every policy. Usage: python experiments.py OUTDIR"""
import itertools, json, math, random, statistics, sys
from multiprocessing import Pool

import sim

OUT = sys.argv[1]
bench = json.load(open(f"{OUT}/bench.json"))["modes"]
COST = {k: (v["server_ms"] / 1e3, v["latency_ms"]) for k, v in bench.items()}
EVAL_SEEDS = range(200, 230)   # not used during development
VAL_SEEDS = range(5000, 5006)
TRAIN_SEEDS = range(5)
EPISODES = 12000
T975 = {4: 2.776, 29: 2.045}

GRID = list(itertools.product([0.2, 0.25, 0.3, 0.35, 0.5, 0.65], [0.035, 0.045, 0.06],
                              [0, 25000, 50000, 75000, 90000, sim.BUF_CAP], [0, 10, 30, 120]))


def val_score(params, w_key=sim.W_KEY, val=None):
    pol = sim.make_rule(*params)
    return statistics.mean(sim.run(e, pol, COST, w_key=w_key)["ret"] for e in val)


def tune_rule(w_key):
    val = [sim.make_episode(s, i) for s in sim.SCENARIOS for i in VAL_SEEDS]
    return max(GRID, key=lambda p: val_score(p, w_key, val))


def train_one(args):
    seed, w_key = args
    return sim.train(seed, COST, EPISODES, w_key)


def metrics(m):
    ok = max(1, m["ok"])
    return dict(
        exposed_pct=100 * m["classical"] / ok,
        coverage_pct=100 * m["atk_qkd"] / m["atk"] if m["atk"] else None,
        availability_pct=100 * m["ok"] / m["sessions"],
        key_fail_pct=100 * m["failed_key"] / m["sessions"],
        latency_ms=m["lat"] / ok,
        bits_per_session=m["bits"] / ok,
        switches_per_h=m["switches"] * 3600 / sim.EPISODE_S,
        response_s=statistics.mean(m["resp"]) if m["resp"] else None,
        cpu_pct=100 * m["cpu"] / sim.EPISODE_S,
        throughput=m["ok"] / sim.EPISODE_S,
        starved_pct=100 * m["starved"] / ok,
        ret=m["ret"])


def evaluate(policies, sensor=sim.S_ATTACK, w_key=sim.W_KEY):
    """policies: {name: [policy, ...]} (several for independently trained seeds).
    Returns name -> scenario -> list over evaluation seeds of metric dicts."""
    res = {n: {s: [] for s in sim.SCENARIOS} for n in policies}
    for s in sim.SCENARIOS:
        for i in EVAL_SEEDS:
            ep = sim.make_episode(s, i, sensor)
            for name, pols in policies.items():
                ms = [metrics(sim.run(ep, p, COST, w_key=w_key)) for p in pols]
                avg = {}
                for k in ms[0]:
                    v = [m[k] for m in ms if m[k] is not None]
                    avg[k] = statistics.mean(v) if v else None
                res[name][s].append(avg)
    return res


def summarise(res):
    out = {}
    for name, by in res.items():
        out[name] = {}
        groups = dict(by)
        # "all": average over scenarios for each evaluation seed, then CI over seeds
        allrows = []
        for i in range(len(EVAL_SEEDS)):
            row = {}
            for k in by["benign"][0]:
                v = [by[s][i][k] for s in sim.SCENARIOS if by[s][i][k] is not None]
                row[k] = statistics.mean(v) if v else None
            allrows.append(row)
        groups["all"] = allrows
        for s, rows in groups.items():
            out[name][s] = {}
            for k in rows[0]:
                v = [r[k] for r in rows if r[k] is not None]
                if not v:
                    out[name][s][k] = None
                    continue
                half = 2.045 * statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
                out[name][s][k] = [statistics.mean(v), half, len(v)]
    return out


def main():
    rule_params = tune_rule(sim.W_KEY)
    with Pool(2) as pool:
        trained = pool.map(train_one, [(s, sim.W_KEY) for s in TRAIN_SEEDS])
    Qs = [q for q, _ in trained]
    json.dump(dict(Q=Qs, curves=[c for _, c in trained], rule=rule_params),
              open(f"{OUT}/models.json", "w"))
    policies = {
        "classical": [sim.static("classical")],
        "pq": [sim.static("pq")],
        "qkd_strict": [sim.static("qkd_strict")],
        "qkd_greedy": [sim.static("qkd")],
        "submitted": [sim.submitted_design],
        "rule": [sim.make_rule(*rule_params)],
        "rl": [sim.qpolicy(q) for q in Qs],
    }
    res = evaluate(policies)
    json.dump(res, open(f"{OUT}/eval_raw.json", "w"))
    json.dump(summarise(res), open(f"{OUT}/eval_summary.json", "w"), indent=1)

    # paired differences RL - rule, per evaluation seed, averaged over scenarios
    diff = {}
    for k in ("ret", "coverage_pct", "bits_per_session", "switches_per_h", "latency_ms"):
        d = []
        for i in range(len(EVAL_SEEDS)):
            sc = [s for s in sim.SCENARIOS if res["rl"][s][i][k] is not None]
            d.append(statistics.mean(res["rl"][s][i][k] - res["rule"][s][i][k] for s in sc))
        diff[k] = [statistics.mean(d), 2.045 * statistics.stdev(d) / math.sqrt(len(d))]
    # spread between independently trained agents
    per_agent = []
    for q in Qs:
        r = evaluate({"a": [sim.qpolicy(q)]})
        s = summarise(r)["a"]["all"]
        per_agent.append({k: s[k][0] for k in ("ret", "coverage_pct", "switches_per_h")})
    json.dump(dict(rl_minus_rule=diff, per_agent=per_agent, rule_params=rule_params),
              open(f"{OUT}/compare.json", "w"), indent=1)

    # sensor quality: how much each adaptive policy depends on the assumed sensor
    sens = {}
    for mu in (0.3, 0.4, 0.5, 0.6, 0.7, 0.85):
        r = summarise(evaluate({"rule": policies["rule"], "rl": policies["rl"],
                                "pq": policies["pq"]}, sensor=mu))
        sens[mu] = {n: r[n]["all"] for n in r}
    json.dump(sens, open(f"{OUT}/sensor.json", "w"), indent=1)

    # key-use weight sweep: retrain the agent and retune the rule at each weight
    sweep = {}
    for w in (0.0, 0.05, 0.2, 0.4):
        rp = tune_rule(w)
        with Pool(2) as pool:
            tr = pool.map(train_one, [(s, w) for s in range(3)])
        r = summarise(evaluate({"rule": [sim.make_rule(*rp)],
                                "rl": [sim.qpolicy(q) for q, _ in tr]}, w_key=w))
        sweep[w] = {n: r[n]["all"] for n in r}
        sweep[w]["rule_params"] = rp
    json.dump(sweep, open(f"{OUT}/wkey.json", "w"), indent=1)


if __name__ == "__main__":
    main()
