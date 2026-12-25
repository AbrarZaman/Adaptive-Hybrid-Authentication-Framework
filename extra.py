"""Added experiments: QKD aborts, training length, spend limit and dwell, quiet attacker,
policy evolution. Usage: python extra.py DATADIR   (needs bench.json and models.json)"""
import json, math, random, statistics, sys
from multiprocessing import Pool
import sim, eal

D = sys.argv[1]
bench = json.load(open(f"{D}/bench.json"))["modes"]
COST = {k: (v["server_ms"] / 1e3, v["latency_ms"]) for k, v in bench.items()}
eal.COST = COST
M = json.load(open(f"{D}/models.json"))
RULE = M["rule"]; QS = M["Q"]
EVAL = range(200, 230); VAL = range(5000, 5006)

def ci(v):
    return [statistics.mean(v), 2.045 * statistics.stdev(v) / math.sqrt(len(v))]

# ---- 1. QKD block aborts and failed requests ----
def aborts():
    out = {}
    for s in sim.SCENARIOS:
        a, dur = [], []
        for i in EVAL:
            ep = sim.make_episode(s, i)
            a.append(100 * sum(q > sim.QBER_ABORT for q in ep["qhat"]) / sim.EPISODE_S)
            tap = [ep["qhat"][t] > sim.QBER_ABORT for t in range(sim.EPISODE_S) if ep["kind"][t] == "tap"]
            if tap: dur.append(100 * sum(tap) / len(tap))
        out[s] = dict(abort_pct=ci(a), abort_in_tap_pct=ci(dur) if len(dur) > 1 else None)
    return out

# ---- 2. longer training, greedy policy scored on validation traces at checkpoints ----
CHECK = [3000, 6000, 12000, 24000, 48000]
def train_len(args):
    seed, n = args
    Q, curve = sim.train(seed, COST, n)
    val = [sim.make_episode(s, i) for s in sim.SCENARIOS for i in VAL]
    ms = [sim.run(e, sim.qpolicy(Q), COST) for e in val]
    return seed, n, statistics.mean(m["ret"] for m in ms), statistics.mean(m["switches"] for m in ms) * 2, curve

# ---- 3. spend limit per second and minimum dwell time between switches ----
def dwell(pol, d):
    st = dict(mode=None, age=10**9)
    def f(*a):
        want = pol(*a)
        if st["mode"] is None or (want != st["mode"] and st["age"] >= d):
            st["mode"], st["age"] = want, 0
        st["age"] += 1
        return st["mode"]
    def reset():
        st.update(mode=None, age=10**9)
        if hasattr(pol, "reset"): pol.reset()
    f.reset = reset
    return f

def long_decoy(seed, length):
    """Decoy of the given length, a short pause, then tampering (stronger drain attack)."""
    ep = sim.make_episode("decoy_then_tamper", seed)
    rng = random.Random(f"drain-{seed}-{length}")
    start, gap, dur = 200, 30, 300
    kind = [None] * sim.EPISODE_S
    for t in range(start + length + gap, start + length + gap + dur):
        kind[t] = "tamper"
    smooth, score = sim.S_BENIGN, []
    for t in range(sim.EPISODE_S):
        high = start <= t < start + length or kind[t] is not None
        mu = sim.S_ATTACK if high else sim.S_BENIGN
        smooth += sim.EMA * (min(1.0, max(0.0, rng.gauss(mu, sim.S_SD))) - smooth)
        score.append(smooth)
    return dict(ep, kind=kind, score=score)

def policies():
    return {"rule": [sim.make_rule(*RULE)], "rl": [sim.qpolicy(q) for q in QS]}

def measure(plist, eps, cap=None, d=0):
    cov, sw, bits = [], [], []
    for ep in eps:
        ms = [sim.run(ep, dwell(p, d) if d else p, COST, cap=cap) for p in plist]
        c = [100 * m["atk_qkd"] / m["atk"] for m in ms if m["atk"]]
        cov.append(statistics.mean(c) if c else None)
        sw.append(statistics.mean(m["switches"] * 2 for m in ms))
        bits.append(statistics.mean(m["bits"] / max(1, m["ok"]) for m in ms))
    return cov, sw, bits

def overall(plist, seeds, cap=None, d=0):
    per = {s: measure(plist, [sim.make_episode(s, i) for i in seeds], cap, d) for s in sim.SCENARIOS}
    cov = [statistics.mean(per[s][0][k] for s in per if per[s][0][k] is not None) for k in range(len(seeds))]
    sw = [statistics.mean(per[s][1][k] for s in per) for k in range(len(seeds))]
    return dict(coverage=ci(cov), switches=ci(sw))

def limits():
    out = {}
    for name, pl in policies().items():
        out[name] = {}
        for cap in (None, 4, 3, 2, 1):
            for d in (0, 10, 60):
                r = dict(val=overall(pl, VAL, cap, d), test=overall(pl, EVAL, cap, d))
                for L in (600, 1200):
                    r[f"drain{L}"] = ci(measure(pl, [long_decoy(i, L) for i in EVAL], cap, d)[0])
                    r[f"drain{L}_val"] = statistics.mean(measure(pl, [long_decoy(i, L) for i in VAL], cap, d)[0])
                out[name][f"cap={cap},dwell={d}"] = r
    return out

# ---- 4. attacker who keeps the threat score low ----
def quiet():
    out = {}
    for mu in (0.15, 0.2):
        out[mu] = {}
        for name, pl in policies().items():
            res = {}
            for s in ("handshake_tamper", "quantum_tap"):
                cov = measure(pl, [sim.make_episode(s, i, mu) for i in EVAL])[0]
                res[s] = ci(cov)
            out[mu][name] = res
    return out

# ---- 5. policy evolution: same inputs, successive policy versions ----
def evolution():
    agents = [sim.qpolicy(q) for q in QS]
    rule = sim.make_rule(*RULE)
    rows = eal.decision_rows(rule)
    diff_dec, diff_cause = [], []
    logs = [eal.decision_rows(a) for a in agents]
    for i, a in enumerate(agents):
        sample = random.Random(i).sample(logs[i], 3000)
        for j, b in enumerate(agents):
            if i == j: continue
            d = c = 0
            for r in sample:
                new = "qkd" if r["mode"].startswith("qkd") else "pq"
                if eal.decide(b, r, r["load"], r["prev"]) != new:
                    d += 1
                elif set(eal.causes(a, r)) != set(eal.causes(b, r)):
                    c += 1
            diff_dec.append(100 * d / len(sample)); diff_cause.append(100 * c / len(sample))
    # a description written once for the rule, applied to the agents' switches to QKD mixed
    stale = []
    for lg in logs:
        q = [r for r in lg if r["mode"].startswith("qkd")]
        bad = sum(not (r["score"] > RULE[0] or r["qhat"] > RULE[1]) for r in q)
        stale.append(100 * bad / len(q))
    return dict(decision_differs_pct=[statistics.mean(diff_dec), min(diff_dec), max(diff_dec)],
                same_decision_other_causes_pct=[statistics.mean(diff_cause), min(diff_cause), max(diff_cause)],
                rule_description_false_for_agent_pct=[statistics.mean(stale), min(stale), max(stale)],
                rule_switches=len(rows))

def main():
    out = dict(aborts=aborts()); print("aborts", out["aborts"]["quantum_tap"], out["aborts"]["mixed"], flush=True)
    out["quiet"] = quiet(); print("quiet", out["quiet"], flush=True)
    out["evolution"] = evolution(); print("evolution", out["evolution"], flush=True)
    out["limits"] = limits()
    for n, v in out["limits"].items():
        for k, r in v.items():
            print(n, k, "val %.1f/%.1f/%.1f" % (r["val"]["coverage"][0], r["drain600_val"], r["drain1200_val"]),
                  "test %.1f sw %.0f drain %.1f %.1f" % (r["test"]["coverage"][0], r["test"]["switches"][0],
                                                       r["drain600"][0], r["drain1200"][0]), flush=True)
    json.dump(out, open(f"{D}/extra.json", "w"), indent=1)
    with Pool(2) as pool:
        res = pool.map(train_len, [(s, n) for n in CHECK for s in range(5)], chunksize=1)
    train = [dict(seed=s, episodes=n, val_reward=r, switches_h=w, curve=c[::100]) for s, n, r, w, c in res]
    json.dump(train, open(f"{D}/train_len.json", "w"))
    val = [sim.make_episode(s, i) for s in sim.SCENARIOS for i in VAL]
    print("rule val reward", statistics.mean(sim.run(e, sim.make_rule(*RULE), COST)["ret"] for e in val))
    for n in CHECK:
        v = [t for t in train if t["episodes"] == n]
        print("episodes", n, "val reward %.1f (%.1f to %.1f) sw %.0f" % (statistics.mean(t["val_reward"] for t in v),
              min(t["val_reward"] for t in v), max(t["val_reward"] for t in v), statistics.mean(t["switches_h"] for t in v)))

if __name__ == "__main__":
    main()
