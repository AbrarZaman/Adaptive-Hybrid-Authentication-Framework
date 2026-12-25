"""Explanation layer: counterfactual reason codes, template, verifiers, LLM hook.

Usage: python eal.py OUTDIR              (needs models.json and bench.json)
An LLM is any function prompt:str -> str; pass it to advise(). No LLM is bundled.
"""
import json, random, re, sys

import sim

NAME = {"pq": "hybrid PQC", "qkd": "QKD-mixed"}

PLAYBOOK = {
    "P01": ("Inspect the quantum link before trusting new key material.", {"QBER_ROSE"}),
    "P02": ("Review handshake logs for tampering and unexpected certificate changes.", {"THREAT_ROSE"}),
    "P03": ("Restrict key management access to approved hosts until the alert clears.",
            {"THREAT_ROSE", "QBER_ROSE"}),
    "P04": ("Check the key buffer level and the QKD link key rate.", {"KEY_FELL", "KEY_ROSE"}),
    "P05": ("Confirm the alert is closed before relaxing other controls.",
            {"THREAT_FELL", "QBER_FELL"}),
}
REASON_TEXT = {
    "THREAT_ROSE": "the threat score rose",
    "THREAT_FELL": "the threat score fell",
    "QBER_ROSE": "the estimated quantum bit error rate rose",
    "QBER_FELL": "the estimated quantum bit error rate fell",
    "KEY_ROSE": "the QKD key buffer filled",
    "KEY_FELL": "the QKD key buffer drained",
}
FAMILY = {c: {"THREAT": "threat", "QBER": "qber", "KEY": "key"}[c.split("_")[0]]
          for c in REASON_TEXT}
LEXICON = {"threat": r"threat(?: score| level)?",
           "qber": r"error rate|qber",
           "key": r"key buffer|buffer|key supply",
           "cpu": r"\bcpu\b|server load"}
UP, DOWN = r"(rose|increased|went up|filled)", r"(fell|dropped|went down|decreased|drained)"
FEATURE = {"score": "THREAT", "qhat": "QBER", "buf": "KEY"}


def decide(policy, x, load, prev):
    if hasattr(policy, "reset"):
        policy.reset()
    return "qkd" if policy(x["score"], x["qhat"], x["buf"], load, prev).startswith("qkd") else "pq"


def causes(policy, row):
    """Which single input's change since the previous second reverses this switch?

    Each input is put back to its value one second earlier. If the policy then
    keeps the old mode, that input's change is reported as a cause."""
    x = dict(score=row["score"], qhat=row["qhat"], buf=row["buf"])
    to = "qkd" if row["mode"].startswith("qkd") else "pq"
    found = []
    for f in ("score", "qhat", "buf"):
        before = row["last"][f]
        if before == x[f]:
            continue
        if decide(policy, dict(x, **{f: before}), row["load"], row["prev"]) != to:
            found.append(f"{FEATURE[f]}_{'ROSE' if x[f] > before else 'FELL'}")
    return found


def make_record(policy, row):
    to = "qkd" if row["mode"].startswith("qkd") else "pq"
    q = row["qhat"]
    return dict(
        t_s=row["t"], prev=NAME["pq" if to == "qkd" else "qkd"], new=NAME[to],
        threat="high" if row["score"] > 0.5 else "medium" if row["score"] > 0.25 else "low",
        qber="abort" if q > sim.QBER_ABORT else "elevated" if q > 0.035 else "nominal",
        key_buffer="low" if row["buf"] < 25_000 else "ok",
        cpu="high" if row["load"] else "nominal",
        causes=causes(policy, row))


def retrieve(rec):
    return {p: t for p, (t, tags) in PLAYBOOK.items() if tags & set(rec["causes"])}


def fallback(rec):
    why = (" and ".join(REASON_TEXT[c] for c in rec["causes"])
           or "of a combination of inputs that no single factor explains")
    return dict(explanation=f"At t={rec['t_s']} s the system switched from {rec['prev']} "
                            f"to {rec['new']} because {why}.",
                precaution_ids=sorted(retrieve(rec))[:4])


def build_prompt(rec):
    return ("You explain a security system's protocol switch to an operator. Use only the "
            "facts in RECORD. The field 'causes' lists the true reasons for the switch; "
            "mention those reasons and no others. Reply with JSON only, with keys "
            "explanation (at most 3 sentences) and precaution_ids (ids from PLAYBOOK).\n"
            f"RECORD: {json.dumps(rec)}\nPLAYBOOK: {json.dumps(retrieve(rec))}\n")


def verify_basic(out, rec):
    """Form and fact checks: schema, ids, numbers, protocol names."""
    if not isinstance(out, dict) or set(out) != {"explanation", "precaution_ids"}:
        return False, "schema"
    text, ids, got = out["explanation"], out["precaution_ids"], retrieve(rec)
    if not isinstance(text, str) or not isinstance(ids, list) or len(text) > 600:
        return False, "schema"
    if any(i not in got for i in ids) or (got and not ids):
        return False, "precaution"
    if any(n != str(rec["t_s"]) for n in re.findall(r"\d+(?:\.\d+)?", text)):
        return False, "number"
    if re.search(r"classical", text, re.I):
        return False, "protocol"
    a, b = text.find(rec["prev"]), text.find(rec["new"])
    if a < 0 or b < 0:
        return False, "protocol"
    frm = re.search(r"from (hybrid PQC|QKD-mixed)", text)
    to = re.search(r"\bto (hybrid PQC|QKD-mixed)", text)
    if (frm and frm.group(1) != rec["prev"]) or (to and to.group(1) != rec["new"]):
        return False, "protocol"
    return True, "ok"


def verify_causal(out, rec):
    """Basic checks, then: the causes named must be the true ones (keyword lexicon)."""
    ok, why = verify_basic(out, rec)
    if not ok:
        return ok, why
    named = {f for f, rx in LEXICON.items() if re.search(rx, out["explanation"], re.I)}
    true = {FAMILY[c] for c in rec["causes"]}
    if named != true:
        return False, "cause"
    for c in rec["causes"]:
        opposite = DOWN if c.endswith("ROSE") else UP
        if re.search(rf"({LEXICON[FAMILY[c]]})\W+(has |had )?{opposite}", out["explanation"], re.I):
            return False, "direction"
    return True, "ok"


def advise(rec, llm=None):
    if llm is not None:
        try:
            cand = json.loads(llm(build_prompt(rec)))
            ok, why = verify_causal(cand, rec)
            if ok:
                return dict(cand, source="llm")
            return dict(fallback(rec), source=f"fallback ({why})")
        except (ValueError, TypeError):
            return dict(fallback(rec), source="fallback (unparseable)")
    return dict(fallback(rec), source="fallback")


# ---------------------------------------------------------------- evaluation
def decision_rows(policy, seeds=range(200, 230)):
    rows = []
    for s in sim.SCENARIOS:
        for i in seeds:
            log = []
            if hasattr(policy, "reset"):
                policy.reset()
            sim.run(sim.make_episode(s, i), policy, COST, log=log)
            prev_mode, last = "pq", None
            for r in log:
                m = "qkd" if r["mode"].startswith("qkd") else "pq"
                if m != prev_mode and last is not None:
                    rows.append(dict(r, scenario=s, seed=i, last=last))
                prev_mode, last = m, dict(score=r["score"], qhat=r["qhat"], buf=r["buf"], load=r["load"])
    return rows


def records_for(policy, rows):
    """The rule's hold timer is internal state, so causes are probed with it reset."""
    return [make_record(policy, r) for r in rows]


# Hand-written test sentences for the verifiers (a test of the checks, not of any model)
def faults(rec, rng):
    good = fallback(rec)
    t = good["explanation"]
    fam = {FAMILY[c] for c in rec["causes"]}
    other = sorted({"threat", "qber", "key"} - fam)
    wrong = {"threat": "the threat score rose", "qber": "the quantum bit error rate rose",
             "key": "the QKD key buffer drained"}
    oblique = {"threat": "the intrusion monitor raised its score",
               "qber": "the fibre link became noisier",
               "key": "the store of quantum secrets shrank"}
    head = t.split(" because ")[0]
    w = rng.choice(other)
    bad_to = "hybrid PQC" if rec["new"] == "QKD-mixed" else "QKD-mixed"
    return {
        "correct": good,
        "invented number": dict(good, explanation=t + " Latency is now 99 ms."),
        "wrong protocol": dict(good, explanation=t.replace(f"to {rec['new']}", f"to {bad_to}", 1)),
        "unretrieved precaution": dict(good, precaution_ids=["P99"]),
        "wrong cause": dict(good, explanation=f"{head} because {wrong[w]}."),
        "wrong cause, indirect wording": dict(good, explanation=f"{head} because {oblique[w]}."),
        "wrong direction": dict(good, explanation=re.sub(
            r"\b(rose|fell|filled|drained)\b",
            lambda m: {"rose": "fell", "fell": "rose", "filled": "drained", "drained": "filled"}[m[1]], t)),
        "negated true cause": dict(good, explanation=t.replace(" because ", " although not because ")),
        "correct, indirect wording": dict(good, explanation=f"{head} because " + " and ".join(
            oblique[f] for f in sorted(fam)) + "."),
    }


if __name__ == "__main__":
    out = sys.argv[1]
    bench = json.load(open(f"{out}/bench.json"))["modes"]
    COST = {k: (v["server_ms"] / 1e3, v["latency_ms"]) for k, v in bench.items()}
    models = json.load(open(f"{out}/models.json"))
    pols = {"rule": [sim.make_rule(*models["rule"])],
            "rl": [sim.qpolicy(q) for q in models["Q"]]}
    stats, sample = {}, []
    for name, plist in pols.items():
        recs = []
        for p in plist:
            recs += records_for(p, decision_rows(p))
        to_qkd = [r for r in recs if r["new"] == "QKD-mixed"]
        unchanged = changed = 0      # unexplained switches, classed by the binned inputs
        for p in (plist if name == "rl" else []):
            for r in decision_rows(p):
                if causes(p, r):
                    continue
                l = r["last"]
                same = (sim.state_of(r["score"], r["qhat"], r["buf"], r["load"], 0)
                        == sim.state_of(l["score"], l["qhat"], l["buf"], l["load"], 0))
                unchanged += same
                changed += not same
        stats[name] = dict(
            decisions=len(recs), to_qkd=len(to_qkd),
            explained_pct=100 * sum(bool(r["causes"]) for r in recs) / len(recs),
            explained_to_qkd_pct=100 * sum(bool(r["causes"]) for r in to_qkd) / len(to_qkd),
            explained_to_pq_pct=100 * sum(bool(r["causes"]) for r in recs if r["new"] != "QKD-mixed")
            / (len(recs) - len(to_qkd)),
            unexplained_same_bins=unchanged, unexplained_new_bins=changed,
            cause_counts={c: sum(c in r["causes"] for r in recs) for c in REASON_TEXT})
        if name == "rl":
            sample = random.Random(0).sample([r for r in recs if r["causes"]], 200)
    rng = random.Random(1)
    table = {}
    for rec in sample:
        for kind, cand in faults(rec, rng).items():
            row = table.setdefault(kind, dict(n=0, basic=0, causal=0))
            row["n"] += 1
            row["basic"] += verify_basic(cand, rec)[0]
            row["causal"] += verify_causal(cand, rec)[0]
    json.dump(dict(reasons=stats, verifier=table), open(f"{out}/eal.json", "w"), indent=1)
    json.dump(sample, open(f"{out}/eal_records.json", "w"))
    ex = next(r for r in sample if r["new"] == "QKD-mixed")
    json.dump(dict(record=ex, output=advise(ex)), open(f"{out}/eal_example.json", "w"), indent=1)
    print(json.dumps(dict(reasons=stats, verifier=table), indent=1))
    print(json.dumps(dict(record=ex, output=advise(ex))))
