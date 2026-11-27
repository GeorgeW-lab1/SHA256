#!/usr/bin/env python3
"""
Monte Carlo simulator for "Probabilistic Analysis of Logic Gates and
Proof-of-Work Search" (G. Wagenknecht).

Parts (each compares simulation with the closed-form value in the paper):
  gates   Section 1/6.4  output probability of NOT/AND/OR/NAND/XOR
  diode   Section 6      noise diode + comparator, bias, entropy, von Neumann, XOR
  pow     Section 5      real double-SHA-256 search, geometric distribution
  faults  Section 7      gate-fault model: valid/faulty x hit/miss per second

Requires: numpy.   Usage:  python pow_simulator.py [all|gates|diode|pow|faults]
"""
import argparse
import hashlib
import math
import struct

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


# ------------------------------------------------------------------- gates
def sim_gates(rng, n=2_000_000):
    print("\n== GATES: output P(1) with independent inputs P(1)=p ==")
    print(f"{'p':>7} {'gate':>5} {'simulated':>10} {'theory':>10}")
    for p in (0.5, 0.4602, 0.3085):
        a = rng.random(n) < p
        b = rng.random(n) < p
        outs = {
            "NOT": (~a, 1 - p),
            "AND": (a & b, p * p),
            "OR": (a | b, 2 * p - p * p),
            "NAND": (~(a & b), 1 - p * p),
            "XOR": (a ^ b, 2 * p * (1 - p)),
        }
        for name, (bits, th) in outs.items():
            print(f"{p:7.4f} {name:>5} {bits.mean():10.4f} {th:10.4f}")


# ------------------------------------------------------------------- diode
def von_neumann(bits):
    pairs = bits[: len(bits) // 2 * 2].reshape(-1, 2)
    keep = pairs[:, 0] != pairs[:, 1]
    return pairs[keep, 0]  # 10 -> 1, 01 -> 0


def sim_diode(rng, n=4_000_000):
    print("\n== DIODE: zero-mean Gaussian noise, comparator threshold = delta*sigma ==")
    print(f"{'delta':>6} {'P1 sim':>8} {'P1 th':>8} {'H sim':>8} {'H th':>8} "
          f"{'VN yield':>9} {'VN P1':>7}")
    for delta in (0.0, 0.01, 0.1, 0.5, 1.0):
        noise = rng.standard_normal(n)
        bits = noise > delta
        p1 = bits.mean()
        p_th = q_func(delta)
        vn = von_neumann(bits)
        print(f"{delta:6.2f} {p1:8.4f} {p_th:8.4f} {entropy(p1):8.4f} "
              f"{entropy(p_th):8.4f} {len(vn) / n:9.4f} {vn.mean():7.4f}")

    print("\nXOR of two independent biased sources (piling-up lemma):")
    p = 0.54  # epsilon = 0.04 each
    a = rng.random(n) < p
    b = rng.random(n) < p
    eps = p - 0.5
    print(f"  eps=0.04 each -> XOR P(1) sim {np.mean(a ^ b):.4f}, "
          f"theory {0.5 - 2 * eps * eps:.4f}")


# --------------------------------------------------------------------- pow
def sha256d(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def sim_pow(rng, k=12, runs=1000):
    print(f"\n== POW: real double SHA-256, k={k} leading zero bits, {runs} runs ==")
    p = 2.0 ** -k
    attempts = []
    for _ in range(runs):
        salt = int(rng.integers(0, 2**63))
        nonce = 0
        while True:
            nonce += 1
            if lead_zero_bits(sha256d(header(nonce, salt))) >= k:
                attempts.append(nonce)
                break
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
def sim_faults(rng, k=8, eps=1e-7, rate_hz=5e8, attempts=3_000_000):
    print(f"\n== FAULTS: G={G_TOTAL:,} gates, eps={eps:g}, k={k}, "
          f"{attempts:,} attempts ==")
    p = 2.0 ** -k
    C = (1 - eps) ** G_TOTAL
    # number of gate faults per attempt ~ Binomial(G, eps); correct iff zero faults
    faults = rng.binomial(G_TOTAL, eps, size=attempts)
    valid = faults == 0
    # correct output passes with prob p; a wrong output is a random value -> also p
    hit = rng.random(attempts) < p
    cats = {
        "valid, misses target": valid & ~hit,
        "valid, hits target": valid & hit,
        "faulty, misses target": ~valid & ~hit,
        "faulty, apparent hit": ~valid & hit,
    }
    th = {
        "valid, misses target": C * (1 - p),
        "valid, hits target": C * p,
        "faulty, misses target": (1 - C) * (1 - p),
        "faulty, apparent hit": (1 - C) * p,
    }
    print(f"  C = (1-eps)^G: theory {C:.5f}, simulated {valid.mean():.5f}")
    print(f"  {'outcome':<24} {'sim prob':>10} {'theory':>10} {'per sec @ ' + f'{rate_hz:.0e} H/s':>20}")
    for name, mask in cats.items():
        print(f"  {name:<24} {mask.mean():10.5f} {th[name]:10.5f} "
              f"{rate_hz * th[name]:20,.1f}")
    ver = rate_hz * C * p
    print(f"  verified successes/s: {ver:,.2f}; mean time to one: {1 / ver:.4g} s "
          f"(fault-free {1 / (rate_hz * p):.4g} s, ratio 1/C = {1 / C:.4f})")


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", default="all",
                    choices=["all", "gates", "diode", "pow", "faults"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--k", type=int, default=12, help="leading zero bits for pow part")
    ap.add_argument("--eps", type=float, default=1e-7, help="per-gate fault prob")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.part in ("all", "gates"):
        sim_gates(rng)
    if args.part in ("all", "diode"):
        sim_diode(rng)
    if args.part in ("all", "pow"):
        sim_pow(rng, k=args.k)
    if args.part in ("all", "faults"):
        sim_faults(rng, eps=args.eps)


if __name__ == "__main__":
    main()
