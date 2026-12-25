"""Explanations from a real open model, and a meaning based check that uses the same model.
Usage: python llm.py DATADIR MODEL.gguf {gen|extract}
Model used in the paper: Qwen3-0.6B-Q4_K_M.gguf (unsloth/Qwen3-0.6B-GGUF),
SHA-256 ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"""
import json, os, random, re, sys, time
from llama_cpp import Llama, LlamaGrammar
import sim, eal

D, MODEL, STAGE = sys.argv[1:4]
bench = json.load(open(f"{D}/bench.json"))["modes"]
eal.COST = {k: (v["server_ms"] / 1e3, v["latency_ms"]) for k, v in bench.items()}
models = json.load(open(f"{D}/models.json"))
llm = Llama(model_path=MODEL, n_ctx=1536, n_threads=2, seed=0, verbose=False)

def chat(user, max_tokens, grammar=None):
    r = llm.create_chat_completion(messages=[{"role": "user", "content": user + " /no_think"}],
                                   temperature=0.0, max_tokens=max_tokens, grammar=grammar)
    return re.sub(r"<think>.*?</think>", "", r["choices"][0]["message"]["content"], flags=re.S).strip()

GEN_GRAMMAR = LlamaGrammar.from_string(r'''
root ::= "{\"explanation\": \"" char{10,400} "\", \"precaution_ids\": [" ids? "]}"
ids ::= id (", " id){0,3}
id ::= "\"P0" [1-5] "\""
char ::= [^"\\\n]
''', verbose=False)

def sample_records():
    """100 explained agent switches and 50 rule switches, with the values before and after."""
    rng, out = random.Random(7), []
    for name, pols, n in (("rl", [sim.qpolicy(q) for q in models["Q"]], 20),
                          ("rule", [sim.make_rule(*models["rule"])], 50)):
        for p in pols:
            rows = eal.decision_rows(p)
            rng.shuffle(rows)
            got = 0
            for r in rows:
                rec = eal.make_record(p, r)
                if not rec["causes"]:
                    continue
                before = dict(threat_score=round(r["last"]["score"], 2), qber=round(r["last"]["qhat"], 3),
                              key_buffer_bits=r["last"]["buf"])
                after = dict(threat_score=round(r["score"], 2), qber=round(r["qhat"], 3),
                             key_buffer_bits=r["buf"])
                out.append(dict(policy=name, record=rec, before=before, after=after))
                got += 1
                if got == n:
                    break
    return out

def raw_prompt(x):
    rec = x["record"]
    return ("You explain a security system's protocol switch to an operator. At t="
            f"{rec['t_s']} s the system switched from {rec['prev']} to {rec['new']}. "
            f"Values one second earlier: {json.dumps(x['before'])}. Values now: {json.dumps(x['after'])}. "
            "Say which change caused the switch and no others. Reply with JSON only, with keys "
            "explanation (at most 3 sentences) and precaution_ids (ids from PLAYBOOK).\n"
            f"PLAYBOOK: {json.dumps({k: v[0] for k, v in eal.PLAYBOOK.items()})}")

EXTRACT_GRAMMAR = LlamaGrammar.from_string(r'''
root ::= "{\"threat\": " v ", \"qber\": " v ", \"key\": " v "}"
v ::= "\"rose\"" | "\"fell\"" | "\"not a cause\""
''', verbose=False)
EXTRACT = """Read the sentence and report which changes it gives as CAUSES of the switch.
Factors: threat (threat score, alarm level), qber (quantum bit error rate, noise on the quantum link), key (QKD key buffer, stored key). A buffer that fills has rose; one that drains has fell. A factor that is not mentioned, or is said NOT to be the reason, is "not a cause".
Sentence: The switch happened because the alert level climbed.
Answer: {"threat": "rose", "qber": "not a cause", "key": "not a cause"}
Sentence: The system changed mode since the link grew quieter and stored key ran low, not because of any alarm.
Answer: {"threat": "not a cause", "qber": "fell", "key": "fell"}
Sentence: SENTENCE
Answer:"""

CACHE = f"{D}/llm_extract_cache.json"
SEEN = json.load(open(CACHE)) if os.path.exists(CACHE) else {}

def extract(text):
    """The time stamp says nothing about causes and is masked, so sentences that differ
    only in it are read once. Answers are saved so a run can resume."""
    text = re.sub(r"t=\d+", "t=T", text)
    if text not in SEEN:
        SEEN[text] = json.loads(chat(EXTRACT.replace("SENTENCE", text.replace("\n", " ")), 60, EXTRACT_GRAMMAR))
        json.dump(SEEN, open(CACHE, "w"))
    return SEEN[text]

t0 = time.time()
if STAGE == "gen":
    samples = sample_records()
    path = f"{D}/llm_gen.jsonl"
    done = {(g["i"], g["condition"]) for g in map(json.loads, open(path))} if os.path.exists(path) else set()
    with open(path, "a") as f:      # resumes after an interruption
        for i, x in enumerate(samples):
            for cond in ("causes_given", "raw_values"):
                if (i, cond) in done:
                    continue
                prompt = eal.build_prompt(x["record"]) if cond == "causes_given" else raw_prompt(x)
                text = chat(prompt, 220, GEN_GRAMMAR)
                try:
                    out = json.loads(text)
                except ValueError:
                    out = None
                f.write(json.dumps(dict(x, i=i, condition=cond, raw=text, output=out)) + "\n")
                f.flush()
            if i % 10 == 0:
                print(i, len(samples), round(time.time() - t0), flush=True)
else:
    gen = [json.loads(l) for l in open(f"{D}/llm_gen.jsonl")]
    for g in gen:
        g["extracted"] = extract(g["output"]["explanation"]) if g["output"] else None
    print("generated outputs read", round(time.time() - t0), flush=True)
    sample = json.load(open(f"{D}/eal_records.json"))[:100]
    rng, rows = random.Random(1), []
    for n, rec in enumerate(sample):
        for kind, cand in eal.faults(rec, rng).items():
            rows.append(dict(kind=kind, causes=rec["causes"], text=cand["explanation"],
                             basic=eal.verify_basic(cand, rec)[0], keyword=eal.verify_causal(cand, rec)[0],
                             extracted=extract(cand["explanation"])))
        if n % 10 == 0:
            print(n, round(time.time() - t0), flush=True)
    json.dump(dict(generated=gen, faults=rows), open(f"{D}/llm_extract.json", "w"))
