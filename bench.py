"""Measure real handshake cryptography cost and message bytes on this machine."""
import json, os, platform, random, statistics, time
import cryptography
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, x25519, mlkem, mldsa
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

N = 3000
RTT_MS = 20.0       # assumed network round trip
LINK_BPS = 100e6    # assumed link rate
KMS_MS = 2.0        # assumed local QKD key manager lookup
RAW = (serialization.Encoding.Raw, serialization.PublicFormat.Raw)
raw = lambda k: k.public_bytes(*RAW)
MSG = os.urandom(32)          # stands in for the transcript hash


def kdf(secret):
    return HKDF(hashes.SHA256(), 32, None, b"ahaf").derive(secret)


ec_key = ec.generate_private_key(ec.SECP256R1())
ml_key = mldsa.MLDSA65PrivateKey.generate()


def handshake(mode):
    """One run. Returns (server seconds, client seconds, key-exchange and signature bytes)."""
    pc = time.perf_counter
    c0 = pc()
    cx = x25519.X25519PrivateKey.generate()
    cx_pub = raw(cx.public_key())
    if mode != "classical":
        ck = mlkem.MLKEM768PrivateKey.generate()
        ck_pub = raw(ck.public_key())
    c1 = pc()
    s0 = pc()
    sx = x25519.X25519PrivateKey.generate()
    sx_pub = raw(sx.public_key())
    ss = sx.exchange(x25519.X25519PublicKey.from_public_bytes(cx_pub))
    ct = b""
    if mode != "classical":
        kem_ss, ct = mlkem.MLKEM768PublicKey.from_public_bytes(ck_pub).encapsulate()
        ss += kem_ss
    if mode == "qkd":
        qk = os.urandom(32)          # the buffered QKD key
        ss += qk
    kdf(ss)
    if mode == "classical":
        sig = ec_key.sign(MSG, ec.ECDSA(hashes.SHA256()))
    else:
        sig = ml_key.sign(MSG)
    s1 = pc()
    c2 = pc()
    cs = cx.exchange(x25519.X25519PublicKey.from_public_bytes(sx_pub))
    if mode != "classical":
        cs += ck.decapsulate(ct)
    if mode == "qkd":
        cs += qk
    kdf(cs)
    if mode == "classical":
        ec_key.public_key().verify(sig, MSG, ec.ECDSA(hashes.SHA256()))
    else:
        ml_key.public_key().verify(sig, MSG)
    c3 = pc()
    assert cs == ss
    nbytes = len(cx_pub) + len(sx_pub) + len(sig) + len(ct)
    if mode != "classical":
        nbytes += len(ck_pub)
    if mode == "qkd":
        nbytes += 16                 # key identifier
    return s1 - s0, (c1 - c0) + (c3 - c2), nbytes


def main():
    out = {"n": N, "cpu": platform.processor() or platform.machine(),
           "python": platform.python_version(),
           "cryptography": cryptography.__version__,
           "rtt_ms": RTT_MS, "link_bps": LINK_BPS, "kms_ms": KMS_MS, "modes": {}}
    modes = ["classical", "pq", "qkd"]
    order = random.Random(0)
    for _ in range(300):                      # warm up
        for m in modes:
            handshake(m)
    samples = {m: [] for m in modes}
    for _ in range(N):                        # interleaved, random order
        for m in order.sample(modes, 3):
            samples[m].append(handshake(m))
    for mode in modes:
        runs = samples[mode]
        srv = statistics.median(r[0] for r in runs)
        cli = statistics.median(r[1] for r in runs)
        nb = statistics.median(r[2] for r in runs)
        lat = RTT_MS + (srv + cli) * 1e3 + nb * 8 / LINK_BPS * 1e3
        if mode == "qkd":
            lat += KMS_MS
        out["modes"][mode] = dict(server_ms=srv * 1e3, client_ms=cli * 1e3,
                                  bytes=nb, latency_ms=lat)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
