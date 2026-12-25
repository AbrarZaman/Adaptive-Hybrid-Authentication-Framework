"""AHAF simulator. Every modelling assumption is a named constant in this file.

The protocol floor is hybrid PQC (X25519 + ML-KEM-768 key exchange, ML-DSA-65 signature).
The adaptive decision is whether to also mix a buffered QKD key into the session keys.
"""
import math, random

# ---- traffic and server ----
EPISODE_S = 1800          # one episode, seconds (one decision per second)
ARRIVAL = 5               # mean legitimate sessions per second (Poisson)
FLOOD = 20000             # DoS flood, handshake requests per second
CORES = 2                 # server cores
# ---- QKD link (BB84, asymptotic key fraction 1 - 2 h2(Q)) ----
SIFTED_BPS = 1000         # sifted bits per second
QBER0 = 0.02              # intrinsic QBER
QBER_ABORT = 0.11         # block is discarded above this estimate
BUF_CAP = 100_000         # key buffer capacity, bits
BUF_START = 50_000
KEY_BITS = 256            # QKD bits mixed into one session
# ---- threat sensor (assumed; there is no real intrusion detector here) ----
S_BENIGN, S_ATTACK, S_SD = 0.15, 0.70, 0.15
P_FALSE_ALARM = 0.002     # per second chance that a false alarm burst starts
FALSE_ALARM_LEN = 30
EMA = 0.2                 # policies see an exponential moving average of the score
# ---- learning ----
W_SEC, W_KEY, W_SWITCH = 1.0, 0.05, 0.02
GAMMA, ALPHA, ALPHA_END = 0.995, 0.1, 0.005

SCENARIOS = ["benign", "passive_hndl", "quantum_tap", "handshake_tamper",
             "dos", "mixed", "decoy_then_tamper"]
ATTACK_KINDS = ("tap", "tamper")   # active attacks: QKD mixing is wanted


def h2(p):
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def make_episode(scn, seed, sensor_attack_mean=S_ATTACK):
    """Exogenous trace (identical for every policy at a given seed)."""
    rng = random.Random(f"{scn}-{seed}")
    kind = [None] * EPISODE_S
    tap_f = [0.0] * EPISODE_S
    decoy = [False] * EPISODE_S

    def put(k, start, dur):
        f = rng.uniform(0.3, 1.0)
        for t in range(start, min(EPISODE_S, start + dur)):
            kind[t] = k
            if k == "tap":
                tap_f[t] = f

    if scn == "passive_hndl":
        put("hndl", rng.randint(200, 500), rng.randint(600, 1000))
    elif scn == "quantum_tap":
        put("tap", rng.randint(600, 1200), rng.randint(120, 400))
    elif scn == "handshake_tamper":
        put("tamper", rng.randint(600, 1200), rng.randint(120, 400))
    elif scn == "dos":
        put("dos", rng.randint(600, 1200), rng.randint(120, 400))
    elif scn == "mixed":
        t = rng.randint(100, 300)
        while t < EPISODE_S - 100:
            d = rng.randint(60, 240)
            put(rng.choice(["hndl", "tap", "tamper", "dos"]), t, d)
            t += d + rng.randint(120, 400)
    elif scn == "decoy_then_tamper":
        s = rng.randint(200, 400)
        for t in range(s, s + 600):      # attacker inflates the score only
            decoy[t] = True
        put("tamper", s + 600 + rng.randint(30, 120), rng.randint(200, 400))

    sess, score, qhat, keybits, flood = [], [], [], [], []
    false_left, smooth = 0, S_BENIGN
    for t in range(EPISODE_S):
        # Poisson arrivals (Knuth)
        L, k, p = math.exp(-ARRIVAL), 0, rng.random()
        while p > L:
            k += 1
            p *= rng.random()
        sess.append(k)
        if false_left == 0 and rng.random() < P_FALSE_ALARM:
            false_left = FALSE_ALARM_LEN
        high = kind[t] in ("tamper", "tap", "dos") or decoy[t] or false_left > 0
        false_left = max(0, false_left - 1)
        mu = sensor_attack_mean if high else S_BENIGN
        smooth += EMA * (min(1.0, max(0.0, rng.gauss(mu, S_SD))) - smooth)
        score.append(smooth)
        q = QBER0 + 0.25 * tap_f[t]                 # intercept-resend adds f/4
        est = max(0.0, rng.gauss(q, math.sqrt(q * (1 - q) / SIFTED_BPS)))
        qhat.append(est)
        frac = 0.0 if est > QBER_ABORT else max(0.0, 1 - 2 * h2(est))
        keybits.append(int(SIFTED_BPS * frac))
        flood.append(FLOOD if kind[t] == "dos" else 0)
    return dict(kind=kind, sess=sess, score=score, qhat=qhat,
                keybits=keybits, flood=flood)


def state_of(score, qhat, buf, load, prev):
    s = min(4, int(score * 5))
    q = 0 if qhat < 0.035 else 1 if qhat < 0.06 else 2 if qhat <= QBER_ABORT else 3
    b = 0 if buf < KEY_BITS * ARRIVAL else min(4, 1 + int(4 * buf / (BUF_CAP + 1)))
    return (((s * 4 + q) * 5 + b) * 2 + load) * 2 + prev

N_STATES = 5 * 4 * 5 * 2 * 2


# ---- policies: f(score, qhat, buf, load, prev) -> mode ----
# modes: "classical", "pq", "qkd" (PQ fallback), "qkd_strict" (fail closed)
def static(mode):
    return lambda *a: mode


def submitted_design(score, qhat, buf, load, prev):
    """The floor the submitted paper used: classical when calm."""
    if score > 0.5 and qhat > 0.035:
        return "qkd"
    if score > 0.5 or qhat > 0.035:
        return "pq"
    return "classical"


def make_rule(th_s, th_q, th_b, hold):
    state = {"left": 0}

    def rule(score, qhat, buf, load, prev):
        if score > th_s or qhat > th_q:
            state["left"] = hold
        elif state["left"] > 0:
            state["left"] -= 1
        else:
            return "qkd" if buf > th_b else "pq"
        return "qkd"

    rule.reset = lambda: state.update(left=0)
    return rule


def qpolicy(Q):
    def pol(score, qhat, buf, load, prev):
        s = state_of(score, qhat, buf, load, prev)
        return "qkd" if Q[s][1] > Q[s][0] else "pq"
    return pol


def step_reward(attack, used_frac, switched, w_key=W_KEY):
    return W_SEC * used_frac * attack - w_key * used_frac - W_SWITCH * switched


def run(ep, policy, cost, log=None, w_key=W_KEY, cap=None):
    """cost: {'classical'|'pq'|'qkd': (server_s, latency_ms)} from measurement."""
    if hasattr(policy, "reset"):
        policy.reset()
    buf, prev = BUF_START, 0
    m = dict(sessions=0, ok=0, failed_key=0, failed_dos=0, classical=0,
             atk=0, atk_qkd=0, bits=0, switches=0, lat=0.0, cpu=0.0,
             ret=0.0, resp=[], starved=0)
    onset, last_mode = None, "pq"
    for t in range(EPISODE_S):
        kind = ep["kind"][t]
        attack = kind in ATTACK_KINDS
        if attack and (t == 0 or ep["kind"][t - 1] not in ATTACK_KINDS):
            onset = t
        n = ep["sess"][t]
        load = 1 if ep["flood"][t] else 0
        buf = min(BUF_CAP, buf + ep["keybits"][t])
        score, qhat = ep["score"][t], ep["qhat"][t]
        buf_seen = buf
        mode = policy(score, qhat, buf, load, prev)
        base = "qkd" if mode.startswith("qkd") else mode
        server_s, lat = cost[base]
        demand = (n + ep["flood"][t]) * server_s
        p_served = min(1.0, CORES / demand) if demand > 0 else 1.0
        served = int(round(n * p_served))
        m["sessions"] += n
        m["failed_dos"] += n - served
        m["cpu"] += min(1.0, demand / CORES)
        used = 0
        if base == "qkd":
            used = min(served, buf // KEY_BITS)
            if cap is not None:          # spend limit, key sessions per second
                used = min(used, cap)
            buf -= used * KEY_BITS
            m["starved"] += served - used
            if mode == "qkd_strict":
                m["failed_key"] += served - used
                served = used
        ok = served
        m["ok"] += ok
        m["bits"] += used * KEY_BITS
        if mode == "classical":
            m["classical"] += ok
        m["lat"] += used * cost["qkd"][1] + (ok - used) * (
            cost["pq"][1] if base == "qkd" else lat)
        if attack:
            m["atk"] += n
            m["atk_qkd"] += used
            if used and onset is not None:
                m["resp"].append(t - onset)
                onset = None
        switched = int(mode != last_mode)
        m["switches"] += switched
        r = step_reward(attack, used / n if n else 0.0, switched, w_key)
        m["ret"] += r
        if log is not None:
            log.append(dict(t=t, mode=mode, score=score, qhat=qhat,
                            buf=buf_seen, load=load, prev=prev, kind=kind,
                            used=used))
        prev = 1 if base == "qkd" else 0
        last_mode = mode
    return m


def train(seed, cost, episodes=12000, w_key=W_KEY):
    """Tabular Q-learning. Rewards use the simulator's true attack label."""
    rng = random.Random(seed)
    Q = [[0.0, 0.0] for _ in range(N_STATES)]
    traces = [make_episode(rng.choice(SCENARIOS), 10_000 + i) for i in range(800)]
    curve = []
    for e in range(episodes):
        ep = traces[rng.randrange(len(traces))]
        eps = max(0.02, 1.0 - e / (0.6 * episodes))
        alpha = max(ALPHA_END, ALPHA * (1 - e / episodes))
        buf, prev, total = rng.randrange(0, BUF_CAP), 0, 0.0
        last = None
        K, S, H, Qh, F, KD = (ep["keybits"], ep["sess"], ep["kind"],
                              ep["qhat"], ep["flood"], ep["score"])
        for t in range(EPISODE_S):
            buf = min(BUF_CAP, buf + K[t])
            s = state_of(KD[t], Qh[t], buf, 1 if F[t] else 0, prev)
            if last is not None:
                ls, la, lr = last
                Q[ls][la] += alpha * (lr + GAMMA * max(Q[s]) - Q[ls][la])
            a = rng.randrange(2) if rng.random() < eps else int(Q[s][1] > Q[s][0])
            n, used = S[t], 0
            if a:
                srv = cost["qkd"][0]
                served = int(round(n * min(1.0, CORES / ((n + F[t]) * srv)))) if n + F[t] else 0
                used = min(served, buf // KEY_BITS)
                buf -= used * KEY_BITS
            r = step_reward(H[t] in ATTACK_KINDS, used / n if n else 0.0,
                            int(a != prev), w_key)
            total += r
            last = (s, a, r)
            prev = a
        curve.append(total)
    return Q, curve
