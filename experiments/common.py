import json
import os
import platform
import random
import sys
import time

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS, exist_ok=True)


def save(name, obj):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2)


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def quantiles(xs):
    xs = sorted(xs)
    n = len(xs)
    pick = lambda q: xs[min(n - 1, int(q * n))]
    return {"median": pick(0.5), "p05": pick(0.05), "p95": pick(0.95), "mean": sum(xs) / n, "n": n}


def timeit_ms(fn, reps, warmup=20):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t = time.perf_counter_ns()
        fn()
        out.append((time.perf_counter_ns() - t) / 1e6)
    return out


def rng_bytes(seed, n):
    return random.Random(seed).randbytes(n)


def environment():
    cpu = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "python": sys.version.split()[0],
            "os": platform.platform(), "liboqs": os.environ.get("LIBOQS_VERSION", "0.12.0")}


def consistent_outputs(r, scorer="msp"):
    """Random but decision-consistent detector outputs (for synthetic benches)."""
    from dtf import Policy
    raw = [r.random() + 0.05 for _ in range(4)]
    s = sum(raw)
    probs = [x / s for x in raw]
    cls = max(range(4), key=lambda i: probs[i])
    score = max(probs)
    thr = 0.5
    policy = Policy(temperature=1.0 + r.random(), threshold=thr, scorer=scorer)
    detection = (int(cls != 0), 1.0 - probs[0])
    attribution = (cls, int(score < thr), score, probs)
    return detection, attribution, policy
