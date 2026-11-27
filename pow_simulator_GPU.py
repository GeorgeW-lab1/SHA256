#!/usr/bin/env python3
"""
PyTorch (GPU) Monte Carlo simulator for "Probabilistic Analysis of Logic Gates
and Proof-of-Work Search" (G. Wagenknecht).

Parts (each compares simulation with the closed-form value in the paper):
  gates   Section 1/6.4  output probability of NOT/AND/OR/NAND/XOR
  diode   Section 6      noise diode + comparator, bias, entropy, von Neumann, XOR
  pow     Section 5      real double-SHA-256 search, geometric distribution
  faults  Section 7      gate-fault model: valid/faulty x hit/miss per second

Everything runs as batched tensor ops on the chosen device (CUDA if available).
The proof-of-work part uses a from-scratch batched SHA-256 written with int64
tensor ops (hashlib is CPU-only) and is checked against hashlib on startup.

Scaling: --scale N duplicates the work function N times (N x the samples, runs
and attempts) and multiplies the modelled hash rate in the faults part by N,
mirroring the multi-core version. Use --scale 1 for the original workload.

Requires: torch, numpy.
Usage:  python pow_simulator_gpu.py [all|gates|diode|pow|faults] [--scale N]
"""
import argparse
import hashlib
import math
import struct
import time

import numpy as np
import torch

# SHA-256 compression function gate counts (Bristol netlist, paper Section 7.1)
GATES = {"AND": 90_825, "XOR": 42_029, "INV": 103_258}
G_TOTAL = sum(GATES.values())  # 236,112

CHUNK = 1 << 25  # elements per tensor chunk for the simple parts


# ----------------------------------------------------------------- helpers
def q_func(x):
    """Gaussian tail Q(x) = P(Z > x)."""
    return 0.5 * math.erfc(x / math.sqrt(2))


def entropy(p):
    if p in (0.0, 1.0):
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def header(nonce: int, salt: int) -> bytes:
    # 80-byte stand-in for a block header; salt makes each run independent
    return struct.pack("<Q", salt) * 9 + struct.pack("<II", 0, nonce)


def sha256d_cpu(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def chunks(total, size=CHUNK):
    while total > 0:
        m = min(total, size)
        yield m
        total -= m


class Timer:
    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        self._sync()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self._sync()
        self.dt = time.perf_counter() - self.t

    def _sync(self):
        if str(self.dev).startswith("cuda"):
            torch.cuda.synchronize()


# ------------------------------------------------------------------- gates
GATE_PS = (0.5, 0.4602, 0.3085)


def sim_gates(g, dev, scale, n=2_000_000):
    n *= scale
    print(f"\n== GATES: output P(1) with independent inputs P(1)=p  (n={n:,}) ==")
    print(f"{'p':>7} {'gate':>5} {'simulated':>10} {'theory':>10}")
    with Timer(dev) as t:
        counts = {}
        for p in GATE_PS:
            for m in chunks(n):
                a = torch.rand(m, generator=g, device=dev) < p
                b = torch.rand(m, generator=g, device=dev) < p
                outs = {
                    "NOT": ~a,
                    "AND": a & b,
                    "OR": a | b,
                    "NAND": ~(a & b),
                    "XOR": a ^ b,
                }
                for name, bits in outs.items():
                    counts[(p, name)] = counts.get((p, name), 0) + int(bits.sum())
    for p in GATE_PS:
        theory = {
            "NOT": 1 - p,
            "AND": p * p,
            "OR": 2 * p - p * p,
            "NAND": 1 - p * p,
            "XOR": 2 * p * (1 - p),
        }
        for name, th in theory.items():
            print(f"{p:7.4f} {name:>5} {counts[(p, name)] / n:10.4f} {th:10.4f}")
    print(f"  [{t.dt:.2f} s]")


# ------------------------------------------------------------------- diode
DIODE_DELTAS = (0.0, 0.01, 0.1, 0.5, 1.0)


def sim_diode(g, dev, scale, n=4_000_000):
    n = (n * scale) // 2 * 2  # keep even for von Neumann pairing
    print("\n== DIODE: zero-mean Gaussian noise, comparator threshold = delta*sigma "
          f"(n={n:,}) ==")
    print(f"{'delta':>6} {'P1 sim':>8} {'P1 th':>8} {'H sim':>8} {'H th':>8} "
          f"{'VN yield':>9} {'VN P1':>7}")
    with Timer(dev) as t:
        rows = []
        for delta in DIODE_DELTAS:
            ones = kept = vn_ones = 0
            for m in chunks(n, CHUNK):  # CHUNK and n are even, so m is even
                bits = torch.randn(m, generator=g, device=dev) > delta
                pairs = bits.reshape(-1, 2)
                keep = pairs[:, 0] != pairs[:, 1]
                ones += int(bits.sum())
                kept += int(keep.sum())
                vn_ones += int(pairs[keep, 0].sum())  # 10 -> 1, 01 -> 0
            rows.append((delta, ones / n, kept / n,
                         vn_ones / kept if kept else float("nan")))

        # XOR of two independent biased sources (piling-up lemma), eps = 0.04
        p = 0.54
        xor_ones = 0
        for m in chunks(n):
            a = torch.rand(m, generator=g, device=dev) < p
            b = torch.rand(m, generator=g, device=dev) < p
            xor_ones += int((a ^ b).sum())

    for delta, p1, vn_yield, vn_p1 in rows:
        p_th = q_func(delta)
        print(f"{delta:6.2f} {p1:8.4f} {p_th:8.4f} {entropy(p1):8.4f} "
              f"{entropy(p_th):8.4f} {vn_yield:9.4f} {vn_p1:7.4f}")
    print("\nXOR of two independent biased sources (piling-up lemma):")
    eps = 0.04
    print(f"  eps=0.04 each -> XOR P(1) sim {xor_ones / n:.4f}, "
          f"theory {0.5 - 2 * eps * eps:.4f}")
    print(f"  [{t.dt:.2f} s]")


# ------------------------------------------------- batched SHA-256 (int64)
# Written with only >>, <<, &, |, ^, ~, + so it works on torch int64 tensors
# (and on numpy int64 arrays, which is how it is unit-tested without a GPU).
M32 = 0xFFFFFFFF

K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]
H0 = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]


def _rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def bswap32(x):
    return (((x & 0xFF) << 24) | ((x & 0xFF00) << 8)
            | ((x >> 8) & 0xFF00) | ((x >> 24) & 0xFF))


def compress(state, w):
    """One SHA-256 block. state: 8 words, w: 16 words (arrays or ints)."""
    w = list(w)  # rolling 16-word schedule, local copy
    a, b, c, d, e, f, g, h = state
    for t in range(64):
        if t >= 16:
            w15 = w[(t - 15) % 16]
            w2 = w[(t - 2) % 16]
            s0 = _rotr(w15, 7) ^ _rotr(w15, 18) ^ (w15 >> 3)
            s1 = _rotr(w2, 17) ^ _rotr(w2, 19) ^ (w2 >> 10)
            w[t % 16] = (w[t % 16] + s0 + w[(t - 7) % 16] + s1) & M32
        S1 = _rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25)
        ch = (e & f) ^ (~e & g)
        t1 = (h + S1 + ch + K[t] + w[t % 16]) & M32
        S0 = _rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22)
        maj = (a & b) ^ (a & c) ^ (b & c)
        t2 = (S0 + maj) & M32
        h, g, f, e, d, c, b, a = g, f, e, (d + t1) & M32, c, b, a, (t1 + t2) & M32
    return [(s + v) & M32 for s, v in zip(state, (a, b, c, d, e, f, g, h))]


def sha256d_words(wA, wB, nonce):
    """Double SHA-256 of header(nonce, salt); returns 8 big-endian digest words.

    wA, wB: the salt's two 32-bit halves as they appear in a big-endian word
    (shape [R,1]); nonce: shape [R,C].  The 80-byte header is
    salt*9 || 0 || nonce, i.e. block 1 is salt*8 and block 2 is
    salt || 0 || nonce || padding.
    """
    mid = compress(H0, [wA, wB] * 8)
    block2 = [wA, wB, 0, bswap32(nonce), 0x80000000] + [0] * 10 + [640]
    h = compress(mid, block2)
    block3 = h + [0x80000000, 0, 0, 0, 0, 0, 0, 256]
    return compress(H0, block3)


def hit_mask(d, k):
    """True where the 256-bit digest has >= k leading zero bits."""
    q, r = divmod(k, 32)
    mask = None
    for i in range(min(q, 8)):
        c = d[i] == 0
        mask = c if mask is None else (mask & c)
    if q < 8 and r > 0:
        c = d[q] < (1 << (32 - r))
        mask = c if mask is None else (mask & c)
    return mask


def selftest_sha(dev, g, count=64):
    """Compare the tensor SHA-256d against hashlib on random salts/nonces."""
    salts = torch.randint(0, 2**63 - 1, (count,), generator=g, device=dev)
    nonces = torch.randint(0, 2**32, (count,), generator=g, device=dev)
    wA = bswap32(salts & M32)[:, None]
    wB = bswap32(salts >> 32)[:, None]
    d = sha256d_words(wA, wB, nonces[:, None])
    d = torch.stack(d, dim=-1).reshape(count, 8).cpu().numpy()
    for s, n, row in zip(salts.tolist(), nonces.tolist(), d):
        want = sha256d_cpu(header(n, s))
        got = b"".join(int(x).to_bytes(4, "big") for x in row)
        if want != got:
            raise RuntimeError("GPU SHA-256 does not match hashlib")


# --------------------------------------------------------------------- pow
def pow_search(g, dev, runs, k, batch_elems):
    """First nonce >= 1 meeting k leading zero bits, for `runs` random salts.

    Returns (attempts int64 array [runs], total hashes evaluated).
    """
    C = min(max(2 ** k, 256), 8192)          # nonces tried per run per step
    Rb = max(1, batch_elems // C)            # runs per batch
    ar = torch.arange(C, device=dev, dtype=torch.int64)
    out = []
    hashes = 0
    for r0 in range(0, runs, Rb):
        r = min(Rb, runs - r0)
        salts = torch.randint(0, 2**63 - 1, (r,), generator=g, device=dev)
        wA = bswap32(salts & M32)[:, None]
        wB = bswap32(salts >> 32)[:, None]
        start = torch.ones(r, dtype=torch.int64, device=dev)
        found = torch.zeros(r, dtype=torch.int64, device=dev)
        active = torch.arange(r, device=dev)
        while active.numel():
            nonce = start[active][:, None] + ar              # [a, C]
            if int(nonce.max()) > M32:
                raise RuntimeError("nonce space (2^32) exhausted; lower --k")
            d = sha256d_words(wA[active], wB[active], nonce)
            hit = hit_mask(d, k)
            hashes += nonce.numel()
            anyhit = hit.any(dim=1)
            first = hit.to(torch.int8).argmax(dim=1)
            first_nonce = nonce.gather(1, first[:, None]).squeeze(1)
            found[active[anyhit]] = first_nonce[anyhit]
            start[active] += C
            active = active[~anyhit]
        out.append(found)
    return torch.cat(out).cpu().numpy(), hashes


def sim_pow(g, dev, scale, k=12, runs=1000, batch_elems=1 << 20):
    runs = scale #was runs *= scale
    print(f"\n== POW: real double SHA-256 on {dev}, k={k} leading zero bits, "
          f"{runs:,} runs ==")
    selftest_sha(dev, g)
    print("  tensor SHA-256d verified against hashlib")
    p = 2.0 ** -k
    with Timer(dev) as t:
        a, hashes = pow_search(g, dev, runs, k, batch_elems)
    print(f"  per-hash p            theory {p:.3e}")
    print(f"  mean attempts         sim {a.mean():9.1f}   theory {1 / p:9.1f}")
    print(f"  median attempts       sim {np.median(a):9.1f}   theory {math.log(2) / p:9.1f}")
    print(f"  std dev               sim {a.std():9.1f}   theory {math.sqrt(1 - p) / p:9.1f}")
    n1 = 2 ** k
    frac = (a <= n1).mean()
    print(f"  P(success in 2^k)     sim {frac:9.3f}   theory {1 - (1 - p) ** n1:9.3f}")
    over = a[a > n1] - n1
    if len(over):
        print(f"  mean EXTRA attempts after 2^k failures: sim {over.mean():.1f} "
              f"(theory {1 / p:.1f}, memoryless)")
    print(f"  [{t.dt:.2f} s, {hashes / t.dt / 1e6:.1f} MH/s double-SHA-256 "
          f"incl. overshoot past the first hit]")


# ------------------------------------------------------------------ faults
def sim_faults(g, dev, scale, k=8, eps=1e-7, rate_hz=5e8, attempts=3_000_000):
    attempts *= scale
    print(f"\n== FAULTS: G={G_TOTAL:,} gates, eps={eps:g}, k={k}, "
          f"{attempts:,} attempts ==")
    p = 2.0 ** -k
    C = (1 - eps) ** G_TOTAL
    tot = [0, 0, 0, 0]  # valid-miss, valid-hit, faulty-miss, faulty-hit
    with Timer(dev) as t:
        for m in chunks(attempts):
            # gate faults per attempt ~ Binomial(G, eps); correct iff zero faults
            count = torch.full((m,), float(G_TOTAL), device=dev)
            prob = torch.full((m,), eps, device=dev)
            valid = torch.binomial(count, prob, generator=g) == 0
            # correct output passes w.p. p; a wrong output is random -> also p
            hit = torch.rand(m, generator=g, device=dev) < p
            tot[0] += int((valid & ~hit).sum())
            tot[1] += int((valid & hit).sum())
            tot[2] += int((~valid & ~hit).sum())
            tot[3] += int((~valid & hit).sum())

    names = ["valid, misses target", "valid, hits target",
             "faulty, misses target", "faulty, apparent hit"]
    th = [C * (1 - p), C * p, (1 - C) * (1 - p), (1 - C) * p]
    rate = rate_hz * scale
    valid_frac = (tot[0] + tot[1]) / attempts
    print(f"  C = (1-eps)^G: theory {C:.5f}, simulated {valid_frac:.5f}")
    print(f"  aggregate hash rate: {rate:.3g} H/s ({scale} x {rate_hz:.0e})")
    print(f"  {'outcome':<24} {'count':>12} {'sim prob':>10} {'theory':>10} "
          f"{'sim /s':>16} {'theory /s':>16}")
    for name, cnt, tp in zip(names, tot, th):
        sp = cnt / attempts
        print(f"  {name:<24} {cnt:12,} {sp:10.5f} {tp:10.5f} "
              f"{rate * sp:16,.1f} {rate * tp:16,.1f}")
    ver = rate * C * p
    print(f"  verified successes/s: {ver:,.2f}; mean time to one: {1 / ver:.4g} s "
          f"(fault-free {1 / (rate * p):.4g} s, ratio 1/C = {1 / C:.4f})")
    print(f"  [{t.dt:.2f} s]")


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", default="all",
                    choices=["all", "gates", "diode", "pow", "faults"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--k", type=int, default=12, help="leading zero bits for pow part")
    ap.add_argument("--eps", type=float, default=1e-7, help="per-gate fault prob")
    ap.add_argument("--scale", type=int, default=65535,
                    help="duplicate the work function N times (default 1)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-elems", type=int, default=1 << 20,
                    help="nonce-grid size per SHA-256 batch (lower if GPU memory is tight)")
    args = ap.parse_args()

    dev = torch.device(args.device)
    g = torch.Generator(device=dev)
    g.manual_seed(args.seed)
    scale = max(1, args.scale)
    if dev.type == "cuda":
        print(f"device: {torch.cuda.get_device_name(dev)}")
    else:
        print(f"device: {dev} (no GPU in use)")

    if args.part in ("all", "gates"):
        sim_gates(g, dev, scale)
    if args.part in ("all", "diode"):
        sim_diode(g, dev, scale)
    if args.part in ("all", "pow"):
        sim_pow(g, dev, scale, k=args.k, batch_elems=args.batch_elems)
    if args.part in ("all", "faults"):
        sim_faults(g, dev, scale, eps=args.eps)


if __name__ == "__main__":
    main()
