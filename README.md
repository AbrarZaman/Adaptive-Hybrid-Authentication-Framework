# AHAF simulation and explanation study

Code and data for "Adaptive Hybrid Authentication and Verifiable Operator Explanations
for Quantum Safe Systems" (TEXTUAL 2027 workshop at SANER 2027).
Authors: Abrar Galib Zaman, Imad Khan, Armagan Elibol.

Requires Python 3 with `cryptography` 47 or later (ML-KEM, ML-DSA) and `matplotlib`.
The model scripts also need `llama-cpp-python`.

    # data/ already holds the results used in the paper; rerunning overwrites them
    mkdir -p data
    python bench.py > data/bench.json     # measured handshake cost on your machine
    python experiments.py data            # tuning, training, evaluation
    python eal.py data                    # reason codes and first verifier tests
    python figures.py data figs           # figures used in the paper
    python extra.py data                  # aborts, training length, stability, drain, quiet attacker, policy updates

    python llm.py data MODEL.gguf gen     # 300 explanations from the language model (hours on 2 cores)
    python llm.py data MODEL.gguf extract # extraction verifier on outputs and faults
    python llm_label_notes.py data/llm_labels.json   # manual cause labels
    python llm_eval.py data               # scores of the three verifiers

Model: Qwen3-0.6B-Q4_K_M.gguf (from unsloth/Qwen3-0.6B-GGUF), not included.
SHA-256 ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a

The labels in `llm_label_notes.py` were assigned by an AI assistant reading each output.
Check them against `data/llm_gen.jsonl` before relying on them.

Everything except the benchmark is seeded. Timings differ between machines, so
latency, CPU and throughput values will differ slightly on another computer.
The threat sensor, the attacker and the QKD link are models, not real systems;
their parameters are at the top of `sim.py`.
