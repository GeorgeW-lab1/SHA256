#!/usr/bin/env python3
"""
Multi-core Monte Carlo simulator for "Probabilistic Analysis of Logic Gates and
Proof-of-Work Search" (G. Wagenknecht).

Parts (each compares simulation with the closed-form value in the paper):
  gates   Section 1/6.4  output probability of NOT/AND/OR/NAND/XOR
  diode   Section 6      noise diode + comparator, bias, entropy, von Neumann, XOR
  pow     Section 5      real double-SHA-256 search, geometric distribution
  faults  Section 7      gate-fault model: valid/faulty x hit/miss per second

Scaling: by default every worker runs the FULL work function (same n / runs /
attempts as the single-core script) and the results are pooled, so total work
and statistical precision grow with the number of workers (weak scaling).
Use --split to instead divide one fixed workload across the workers (faster
wall-clock for the same precision).
Each worker gets its own RNG stream from numpy's SeedSequence.spawn(), so streams
are statistically independent and results are reproducible for a given
(--seed, --workers) pair.

Requires: numpy.
Usage:  python pow_simulator_mp.py [all|gates|diode|pow|faults] [--workers N]
"""
import argparse
import hashlib
import math
import os
import struct
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# SHA-256 compression function gate counts (Bristol netlist, paper Section 7.1)
GATES = {"AND": 90_825, "XOR": 42_029, "INV": 103_258}
G_TOTAL = sum(GATES.values())  # 236,112


# ----------------------------------------------------------------- helpers
def q_func(x):
    """Gaussian tail Q(x) = P(Z > x)."""
    return 0.5 * math.erfc(x / math.sqrt(2))


def entropy(p):
    if p in (0.0, 1.0):
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def lead_zero_bits(digest: bytes) -> int:
    n = int.from_bytes(digest, "big")
    return 256 - n.bit_length()


def header(nonce: int, salt: int) -> bytes:
    # 80-byte stand-in for a block header; salt makes each run independent
    return struct.pack("<Q", salt) * 9 + struct.pack("<II", 0, nonce)


def sha256d(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def split(total, parts):
    """Split `total` into `parts` near-equal positive chunks."""
    parts = max(1, min(parts, total))
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def run_parallel(fn, tasks, workers):
    """Run fn(*task) for each task; in-process when workers == 1."""
    if workers <= 1 or len(tasks) == 1:
        return [fn(*t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, *t) for t in tasks]
        return [f.result() for f in futs]


SCALE = True  # set from --split in main()


def make_tasks(seed, total, workers, *extra, oversub=1):
    """One (seed_seq, size, *extra) task per chunk, each with its own stream.

    SCALE: every worker gets the full `total` (work is duplicated per core).
    otherwise `total` is divided across the chunks.
    """
    if SCALE:
        sizes = [total] * workers
    else:
        sizes = split(total, workers * oversub)
    seqs = np.random.SeedSequence(seed).spawn(len(sizes))
    return [(ss, n, *extra) for ss, n in zip(seqs, sizes)]


def total_of(tasks):
    return sum(t[1] for t in tasks)


# ------------------------------------------------------------------- gates
GATE_PS = (0.5, 0.4602, 0.3085)


def _gates_chunk(ss, n):
    rng = np.random.default_rng(ss)
    counts = {}
    for p in GATE_PS:
        a = rng.random(n) < p
        b = rng.random(n) < p
        outs = {
            "NOT": ~a,
            "AND": a & b,
            "OR": a | b,
            "NAND": ~(a & b),
            "XOR": a ^ b,
        }
        for name, bits in outs.items():
            counts[(p, name)] = int(bits.sum())
    return counts


def sim_gates(seed, workers, n=2_000_000):
    print("\n== GATES: output P(1) with independent inputs P(1)=p ==")
    print(f"{'p':>7} {'gate':>5} {'simulated':>10} {'theory':>10}")
    tasks = make_tasks(seed, n, workers)
    total = total_of(tasks)
    agg = {}
    for c in run_parallel(_gates_chunk, tasks, workers):
        for key, v in c.items():
            agg[key] = agg.get(key, 0) + v
    for p in GATE_PS:
        theory = {
            "NOT": 1 - p,
            "AND": p * p,
            "OR": 2 * p - p * p,
            "NAND": 1 - p * p,
            "XOR": 2 * p * (1 - p),
        }
        for name, th in theory.items():
            print(f"{p:7.4f} {name:>5} {agg[(p, name)] / total:10.4f} {th:10.4f}")


# ------------------------------------------------------------------- diode
DIODE_DELTAS = (0.0, 0.01, 0.1, 0.5, 1.0)


def _diode_chunk(ss, n):
    rng = np.random.default_rng(ss)
    res = {}
    for delta in DIODE_DELTAS:
        bits = rng.standard_normal(n) > delta
        pairs = bits[: n // 2 * 2].reshape(-1, 2)
        keep = pairs[:, 0] != pairs[:, 1]
        vn = pairs[keep, 0]  # 10 -> 1, 01 -> 0
        res[delta] = (int(bits.sum()), int(vn.size), int(vn.sum()))
    p = 0.54  # epsilon = 0.04 each
    a = rng.random(n) < p
    b = rng.random(n) < p
    res["xor"] = int((a ^ b).sum())
    return res


def sim_diode(seed, workers, n=4_000_000):
    print("\n== DIODE: zero-mean Gaussian noise, comparator threshold = delta*sigma ==")
    print(f"{'delta':>6} {'P1 sim':>8} {'P1 th':>8} {'H sim':>8} {'H th':>8} "
          f"{'VN yield':>9} {'VN P1':>7}")
    tasks = make_tasks(seed, n, workers)
    n = total_of(tasks)
    ones = {d: 0 for d in DIODE_DELTAS}
    vn_len = {d: 0 for d in DIODE_DELTAS}
    vn_ones = {d: 0 for d in DIODE_DELTAS}
    xor_ones = 0
    for c in run_parallel(_diode_chunk, tasks, workers):
        for d in DIODE_DELTAS:
            o, l, v = c[d]
            ones[d] += o
            vn_len[d] += l
            vn_ones[d] += v
        xor_ones += c["xor"]

    for d in DIODE_DELTAS:
        p1 = ones[d] / n
        p_th = q_func(d)
        vn_p1 = vn_ones[d] / vn_len[d] if vn_len[d] else float("nan")
        print(f"{d:6.2f} {p1:8.4f} {p_th:8.4f} {entropy(p1):8.4f} "
              f"{entropy(p_th):8.4f} {vn_len[d] / n:9.4f} {vn_p1:7.4f}")

    print("\nXOR of two independent biased sources (piling-up lemma):")
    eps = 0.04
    print(f"  eps=0.04 each -> XOR P(1) sim {xor_ones / n:.4f}, "
          f"theory {0.5 - 2 * eps * eps:.4f}")


# --------------------------------------------------------------------- pow
def _pow_chunk(ss, runs, k):
    rng = np.random.default_rng(ss)
    attempts = []
    for _ in range(runs):
        salt = int(rng.integers(0, 2**63))
        nonce = 0
        while True:
            nonce += 1
            if lead_zero_bits(sha256d(header(nonce, salt))) >= k:
                attempts.append(nonce)
                break
    return attempts


def sim_pow(seed, workers, k=12, runs=1000):
    print(f"\n== POW: real double SHA-256, k={k} leading zero bits, "
          f"{total_of(make_tasks(seed, runs, workers, k, oversub=4)):,} runs "
          f"({workers} workers) ==")
    p = 2.0 ** -k
    # oversubscribe chunks so uneven (geometric) run lengths balance out
    tasks = make_tasks(seed, runs, workers, k, oversub=4)
    runs = total_of(tasks)
    attempts = []
    for part in run_parallel(_pow_chunk, tasks, workers):
        attempts.extend(part)
    a = np.array(attempts)
    print(f"  per-hash p            theory {p:.3e}")
    print(f"  mean attempts         sim {a.mean():9.1f}   theory {1 / p:9.1f}")
    print(f"  median attempts       sim {np.median(a):9.1f}   theory {math.log(2) / p:9.1f}")
    print(f"  std dev               sim {a.std():9.1f}   theory {math.sqrt(1 - p) / p:9.1f}")
    n1 = 2**k
    frac = (a <= n1).mean()
    print(f"  P(success in 2^k)     sim {frac:9.3f}   theory {1 - (1 - p) ** n1:9.3f}")
    # memorylessness: extra attempts after already failing 2^k times
    over = a[a > n1] - n1
    if len(over):
        print(f"  mean EXTRA attempts after 2^k failures: sim {over.mean():.1f} "
              f"(theory {1 / p:.1f}, memoryless)")


# ------------------------------------------------------------------ faults
def _faults_chunk(ss, n, k, eps):
    rng = np.random.default_rng(ss)
    p = 2.0 ** -k
    # number of gate faults per attempt ~ Binomial(G, eps); correct iff zero faults
    valid = rng.binomial(G_TOTAL, eps, size=n) == 0
    # correct output passes with prob p; a wrong output is a random value -> also p
    hit = rng.random(n) < p
    return (
        int((valid & ~hit).sum()),
        int((valid & hit).sum()),
        int((~valid & ~hit).sum()),
        int((~valid & hit).sum()),
    )


def sim_faults(seed, workers, k=8, eps=1e-7, rate_hz=5e8, attempts=3_000_000):
    print(f"\n== FAULTS: G={G_TOTAL:,} gates, eps={eps:g}, k={k}, "
          f"{total_of(make_tasks(seed, attempts, workers, k, eps)):,} attempts ==")
    p = 2.0 ** -k
    C = (1 - eps) ** G_TOTAL
    tasks = make_tasks(seed, attempts, workers, k, eps)
    attempts = total_of(tasks)
    tot = np.zeros(4, dtype=np.int64)
    for c in run_parallel(_faults_chunk, tasks, workers):
        tot += np.array(c)

    names = ["valid, misses target", "valid, hits target",
             "faulty, misses target", "faulty, apparent hit"]
    th = [C * (1 - p), C * p, (1 - C) * (1 - p), (1 - C) * p]
    valid_frac = (tot[0] + tot[1]) / attempts
    # in scale mode every worker is one more hashing unit, so rates scale too
    rate = rate_hz * (workers if SCALE else 1)
    print(f"  C = (1-eps)^G: theory {C:.5f}, simulated {valid_frac:.5f}")
    print(f"  aggregate hash rate: {rate:.3g} H/s "
          f"({workers} x {rate_hz:.0e})" if SCALE else
          f"  hash rate: {rate:.3g} H/s")
    print(f"  {'outcome':<24} {'count':>12} {'sim prob':>10} {'theory':>10} "
          f"{'sim /s':>16} {'theory /s':>16}")
    for name, cnt, t in zip(names, tot, th):
        sim_p = cnt / attempts
        print(f"  {name:<24} {int(cnt):12,} {sim_p:10.5f} {t:10.5f} "
              f"{rate * sim_p:16,.1f} {rate * t:16,.1f}")
    ver = rate * C * p
    print(f"  verified successes/s: {ver:,.2f}; mean time to one: {1 / ver:.4g} s "
          f"(fault-free {1 / (rate * p):.4g} s, ratio 1/C = {1 / C:.4f})")


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", default="all",
                    choices=["all", "gates", "diode", "pow", "faults"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--k", type=int, default=12, help="leading zero bits for pow part")
    ap.add_argument("--eps", type=float, default=1e-7, help="per-gate fault prob")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="worker processes (default: all cores; 1 = no pool)")
    ap.add_argument("--split", action="store_true",
                    help="divide one fixed workload across workers instead of "
                         "duplicating it per worker")
    args = ap.parse_args()
    global SCALE
    SCALE = not args.split
    w = max(1, args.workers)

    if args.part in ("all", "gates"):
        sim_gates(args.seed, w)
    if args.part in ("all", "diode"):
        sim_diode(args.seed, w)
    if args.part in ("all", "pow"):
        sim_pow(args.seed, w, k=args.k)
    if args.part in ("all", "faults"):
        sim_faults(args.seed, w, eps=args.eps)


if __name__ == "__main__":
    main()
