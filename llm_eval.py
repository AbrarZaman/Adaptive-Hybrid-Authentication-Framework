"""Score the verifiers against the manual labels and the fault set.
Usage: python llm_eval.py DATADIR   (needs llm_extract.json and llm_labels.json)"""
import json, re, sys
from collections import Counter
import eal

D = sys.argv[1]
data = json.load(open(f"{D}/llm_extract.json"))
labels = {(l["i"], l["condition"]): l for l in json.load(open(f"{D}/llm_labels.json"))}

def truth(causes):
    return {(eal.FAMILY[c], "rose" if c.endswith("ROSE") else "fell") for c in causes}

def claims(x):
    return {(f, v) for f, v in (x or {}).items() if v != "not a cause"}

def keyword_causes(text, causes):
    """The cause part of eal.verify_causal, without the format checks."""
    named = {f for f, rx in eal.LEXICON.items() if re.search(rx, text, re.I)}
    if named != {eal.FAMILY[c] for c in causes}:
        return False
    for c in causes:
        opposite = eal.DOWN if c.endswith("ROSE") else eal.UP
        if re.search(rf"({eal.LEXICON[eal.FAMILY[c]]})\W+(has |had )?{opposite}", text, re.I):
            return False
    return True

stats = {}
for g in data["generated"]:
    lab = labels[g["i"], g["condition"]]
    st = stats.setdefault(g["condition"], Counter())
    st["n"] += 1
    st["correct"] += lab["causes_correct"]
    st["unsupported"] += lab["unsupported"]
    if not g["output"]:
        st["unparsed"] += 1
        continue
    rec, text = g["record"], g["output"]["explanation"]
    basic = eal.verify_basic(g["output"], rec)[0]
    checks = dict(basic=basic,
                  keyword=eal.verify_causal(g["output"], rec)[0],
                  extraction=basic and claims(g["extracted"]) == truth(rec["causes"]),
                  keyword_cause_only=keyword_causes(text, rec["causes"]),
                  extraction_cause_only=claims(g["extracted"]) == truth(rec["causes"]))
    for name, ok in checks.items():
        st[name + " accepted"] += ok
        st[name + " accepted wrong"] += ok and not lab["causes_correct"]
        st[name + " rejected correct"] += (not ok) and lab["causes_correct"]

faults = {}
for r in data["faults"]:
    f = faults.setdefault(r["kind"], Counter())
    f["n"] += 1
    f["basic"] += r["basic"]
    f["keyword"] += r["keyword"]
    f["extraction"] += r["basic"] and claims(r["extracted"]) == truth(r["causes"])
    f["extraction_cause_only"] += claims(r["extracted"]) == truth(r["causes"])

out = dict(generated={k: dict(v) for k, v in stats.items()}, faults={k: dict(v) for k, v in faults.items()})
json.dump(out, open(f"{D}/llm_eval.json", "w"), indent=1)
print(json.dumps(out, indent=1))
