#!/usr/bin/env python3
"""
Monte Carlo simulator for "Probabilistic Analysis of Logic Gates and
Proof-of-Work Search" (G. Wagenknecht).

Parts (each compares simulation with the closed-form value in the paper):
  gates   Section 1/6.4  output probability of NOT/AND/OR/NAND/XOR
  diode   Section 6      noise diode + comparator, bias, entropy, von Neumann, XOR
  pow     Section 5      real double-SHA-256 search, geometric distribution
  faults  Section 7      gate-fault model: valid/faulty x hit/miss per second
  circuit Section 7      REAL gate-level SHA-256 netlist (AND/XOR/INV) evaluated
                         bit-sliced; inputs come from the noise-diode + comparator
                         + von Neumann chain, and every gate output is flipped by
                         its own comparator (noise > delta*sigma, delta = Qinv(eps)).
                         Valid/faulty is measured against hashlib, not assumed.

  gpu     Section 7/5    GPU proof-of-work search that runs the real gate-level
                         SHA-256 netlist bit-sliced (64 hashes per thread per pass,
                         hash rate scales with --threads and --devices), prints every
                         solution (salt, nonce, message, digest) and re-hashes each
                         hit with hashlib. Optional per-gate diode/comparator faults
                         (--fault-bits m => eps = 2^-m); apparent hits that fail the
                         re-hash are reported as FALSE POSITIVES.
                         Backends: CuPy/CUDA, or numpy CPU emulation of the same
                         compiled program (--backend cpu) for testing without a GPU.

Requires: numpy (+ cupy for the GPU part).
Usage:
  python pow_simulator.py [all|gates|diode|pow|faults|circuit]
  python pow_simulator.py gpu --gpu-k 32 --seconds 60                 # fast native SHA-256
  python pow_simulator.py gpu --gpu-k 32 --devices 0,1,2,3 --seconds 60   # multi-GPU
  python pow_simulator.py gpu --backend cpu --gpu-k 20 --procs 8      # CPU cores
  python pow_simulator.py gpu --mode circuit --gpu-k 8 --fault-bits 19 --seconds 60
  python pow_simulator.py gpu --mode circuit --backend cpu --gpu-k 8 --threads 64 --launches 3 --selftest
  (`all` runs every part except `gpu`.)
"""
import argparse
import hashlib
import math
import multiprocessing as mp
import os
import struct
import sys
import time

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


# ----------------------------------------------------- real SHA-256 circuit
IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
MSG_BITS = 440          # 55-byte message -> exactly one padded 512-bit block
OP_AND, OP_XOR, OP_INV = 0, 1, 2


class Netlist:
    """Gate list over wires. Wire 0 = const 0, wire 1 = const 1, then inputs.
    Constants are folded away, so only real AND/XOR/INV gates are emitted."""

    def __init__(self, n_inputs):
        self.n_inputs = n_inputs
        self.n = 2 + n_inputs
        self.ops = []                       # (op, a, b, out)

    def _emit(self, op, a, b):
        w = self.n
        self.n += 1
        self.ops.append((op, a, b, w))
        return w

    def inv(self, a):
        if a == 0: return 1
        if a == 1: return 0
        return self._emit(OP_INV, a, a)

    def and_(self, a, b):
        if a == 0 or b == 0: return 0
        if a == 1: return b
        if b == 1: return a
        if a == b: return a
        return self._emit(OP_AND, a, b)

    def xor(self, a, b):
        if a == b: return 0
        if a == 0: return b
        if b == 0: return a
        if a == 1: return self.inv(b)
        if b == 1: return self.inv(a)
        return self._emit(OP_XOR, a, b)

    def counts(self):
        c = {"AND": 0, "XOR": 0, "INV": 0}
        for op, *_ in self.ops:
            c[("AND", "XOR", "INV")[op]] += 1
        return c


# 32-bit words are lists of 32 wire ids, LSB first
def w_const(v): return [1 if (v >> i) & 1 else 0 for i in range(32)]
def w_rotr(x, n): return [x[(i + n) % 32] for i in range(32)]
def w_shr(x, n): return [x[i + n] if i + n < 32 else 0 for i in range(32)]
def w_xor(nl, x, y): return [nl.xor(a, b) for a, b in zip(x, y)]


def w_add(nl, x, y):
    """Ripple-carry adder mod 2^32: sum = a^b^c, carry = ab ^ c(a^b)."""
    out, c = [], 0
    for i in range(32):
        t = nl.xor(x[i], y[i])
        out.append(nl.xor(t, c))
        if i < 31:
            c = nl.xor(nl.and_(x[i], y[i]), nl.and_(c, t))
    return out


def build_sha256():
    """One full SHA-256 of a 55-byte message = one compression from the IV."""
    nl = Netlist(MSG_BITS)
    bits = list(range(2, 2 + MSG_BITS)) + [1] + [0] * (512 - MSG_BITS - 1)
    for i in range(64):                      # 64-bit big-endian length field
        bits[448 + i] = 1 if (MSG_BITS >> (63 - i)) & 1 else 0
    w = [[bits[j * 32 + (31 - b)] for b in range(32)] for j in range(16)]
    for t in range(16, 64):
        s0 = [nl.xor(nl.xor(a, b), c) for a, b, c in
              zip(w_rotr(w[t - 15], 7), w_rotr(w[t - 15], 18), w_shr(w[t - 15], 3))]
        s1 = [nl.xor(nl.xor(a, b), c) for a, b, c in
              zip(w_rotr(w[t - 2], 17), w_rotr(w[t - 2], 19), w_shr(w[t - 2], 10))]
        w.append(w_add(nl, w_add(nl, w[t - 16], s0), w_add(nl, w[t - 7], s1)))

    a, b, c, d, e, f, g, h = (w_const(v) for v in IV)
    for t in range(64):
        S1 = [nl.xor(nl.xor(x, y), z) for x, y, z in
              zip(w_rotr(e, 6), w_rotr(e, 11), w_rotr(e, 25))]
        ch = [nl.xor(gi, nl.and_(ei, nl.xor(fi, gi))) for ei, fi, gi in zip(e, f, g)]
        S0 = [nl.xor(nl.xor(x, y), z) for x, y, z in
              zip(w_rotr(a, 2), w_rotr(a, 13), w_rotr(a, 22))]
        maj = [nl.xor(ai, nl.and_(nl.xor(ai, bi), nl.xor(ai, ci)))
               for ai, bi, ci in zip(a, b, c)]
        t1 = w_add(nl, w_add(nl, w_add(nl, h, S1), w_add(nl, ch, w_const(K[t]))), w[t])
        t2 = w_add(nl, S0, maj)
        h, g, f, e, d, c, b, a = g, f, e, w_add(nl, d, t1), c, b, a, w_add(nl, t1, t2)

    state = [w_add(nl, w_const(iv), v) for iv, v in zip(IV, (a, b, c, d, e, f, g, h))]
    outs = [state[i][31 - p] for i in range(8) for p in range(32)]  # digest bit order
    return nl, outs


def diode_random_bits(rng, nbits, delta=0.1):
    """Noise diode -> comparator (threshold delta*sigma, biased) -> von Neumann."""
    got, chunks = 0, []
    while got < nbits:
        raw = rng.standard_normal(5 * (nbits - got) + 4096) > delta
        vn = von_neumann(raw)
        chunks.append(vn)
        got += len(vn)
    return np.concatenate(chunks)[:nbits].astype(np.uint8)


def inv_q(p):
    """Comparator threshold (in sigma) giving tail probability p."""
    lo, hi = 0.0, 12.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if q_func(mid) > p else (lo, mid)
    return (lo + hi) / 2


def diode_fault_masks(rng, n_gates, attempts, delta, chunk=4096):
    """One noise diode + comparator per gate; a '1' flips that gate's output
    in that attempt. Packed 64 attempts per uint64 word."""
    words = attempts // 64
    masks = np.empty((n_gates, words), dtype=np.uint64)
    for s in range(0, n_gates, chunk):
        e = min(s + chunk, n_gates)
        noise = rng.standard_normal((e - s, attempts), dtype=np.float32)
        packed = np.packbits(noise > delta, axis=1, bitorder="little")
        masks[s:e] = np.ascontiguousarray(packed).view(np.uint64)
    return masks


def eval_netlist(nl, outs, in_words, masks=None):
    words = in_words.shape[1]
    W = np.zeros((nl.n, words), dtype=np.uint64)
    W[1] = ~np.uint64(0)
    W[2:2 + nl.n_inputs] = in_words
    for i, (op, a, b, o) in enumerate(nl.ops):
        x = (W[a] & W[b]) if op == OP_AND else (W[a] ^ W[b]) if op == OP_XOR else ~W[a]
        if masks is not None:
            x ^= masks[i]
        W[o] = x
    res = np.ascontiguousarray(W[outs])
    bits = np.unpackbits(res.view(np.uint8), axis=1, bitorder="little")
    return bits.T                             # (attempts, 256), digest bit order


def lz_rows(bits):
    first = bits.argmax(axis=1)
    return np.where(bits.any(axis=1), first, 256)


def sim_circuit(rng, k=4, eps=2e-6, attempts=2048):
    attempts = max(64, attempts // 64 * 64)
    nl, outs = build_sha256()
    G = len(nl.ops)
    cnt = nl.counts()
    print(f"\n== CIRCUIT: real SHA-256 netlist, G={G:,} gates "
          f"(AND {cnt['AND']:,}, XOR {cnt['XOR']:,}, INV {cnt['INV']:,}) ==")
    print(f"  (paper's Bristol netlist: G={G_TOTAL:,}; this one is hand-built, "
          f"same function)")

    # inputs: every attempt is a fresh message drawn from the diode chain
    bits = diode_random_bits(rng, attempts * MSG_BITS).reshape(attempts, MSG_BITS)
    msgs = np.packbits(bits, axis=1)                         # (attempts, 55) bytes
    in_words = np.ascontiguousarray(
        np.packbits(np.ascontiguousarray(bits.T), axis=1, bitorder="little")
    ).view(np.uint64)
    ref = np.unpackbits(np.frombuffer(
        b"".join(hashlib.sha256(m.tobytes()).digest() for m in msgs),
        dtype=np.uint8).reshape(attempts, 32), axis=1)

    clean = eval_netlist(nl, outs, in_words)
    ok = np.array_equal(clean, ref)
    print(f"  diode-fed inputs: P(1)={bits.mean():.4f}; fault-free circuit == "
          f"hashlib on all {attempts:,} inputs: {ok}")
    if not ok:
        raise SystemExit("netlist self-test failed")

    delta = inv_q(eps)
    print(f"  per-gate comparator: delta = {delta:.4f} sigma -> eps = Q(delta) = "
          f"{q_func(delta):.3e}")
    masks = diode_fault_masks(rng, G, attempts, delta)
    eps_meas = np.unpackbits(masks.view(np.uint8)).mean()
    out = eval_netlist(nl, outs, in_words, masks)

    p = 2.0 ** -k
    C = (1 - eps) ** G
    valid = (out == ref).all(axis=1)
    true_hit = lz_rows(ref) >= k
    circ_hit = lz_rows(out) >= k
    print(f"  measured gate fault rate {eps_meas:.3e}")
    print(f"  valid hashes: sim {valid.mean():.4f}   theory C=(1-eps)^G {C:.4f}")
    print(f"  target k={k} (p={p:.4f}); circuit says hit {circ_hit.mean():.4f}, "
          f"true hit {true_hit.mean():.4f}")
    rows = [
        ("valid, misses target", valid & ~circ_hit, C * (1 - p)),
        ("valid, hits target", valid & circ_hit, C * p),
        ("faulty, misses target", ~valid & ~circ_hit, (1 - C) * (1 - p)),
        ("faulty, apparent hit", ~valid & circ_hit, (1 - C) * p),
    ]
    print(f"  {'outcome':<24} {'sim prob':>10} {'theory':>10}")
    for name, m, th in rows:
        print(f"  {name:<24} {m.mean():10.5f} {th:10.5f}")
    fa = ~valid
    if fa.any():
        print(f"  P(circuit hit | faulty): {circ_hit[fa].mean():.4f} (theory p={p:.4f}, "
              f"n={fa.sum()});  P(hit | valid): {circ_hit[valid].mean():.4f}")
    bad = (circ_hit & ~true_hit).sum()
    print(f"  false positives caught by re-hash check: {bad}; "
          f"true solutions lost to faults: {(true_hit & ~circ_hit).sum()}")


# ======================================================================
# GPU part: real gate-level SHA-256 netlist, bit-sliced, CUDA via CuPy
# ======================================================================
SALT_BYTES = 47          # 376 bits; + 8-byte nonce = 55-byte message
LANE_PAT = np.array([0xAAAAAAAAAAAAAAAA, 0xCCCCCCCCCCCCCCCC, 0xF0F0F0F0F0F0F0F0,
                     0xFF00FF00FF00FF00, 0xFFFF0000FFFF0000, 0xFFFFFFFF00000000],
                    dtype=np.uint64)
ALL1 = np.uint64(0xFFFFFFFFFFFFFFFF)

CUDA_SRC = r'''
typedef unsigned long long u64;

__device__ __forceinline__ u64 next64(u64 &s) {
    u64 z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void pow_kernel(
    const int4* __restrict__ ops, const int G,
    const int* __restrict__ in_slots, const int* __restrict__ out_slots,
    u64* __restrict__ S, const int T,
    const unsigned char* __restrict__ salt,
    const u64 nonce_base, const int k, const int fault_m, const u64 seed,
    u64* __restrict__ hits, const int max_hits, unsigned int* __restrict__ nhits)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= T) return;
    const size_t Tz = (size_t)T, tz = (size_t)tid;
    const u64 base = nonce_base + (u64)tid * 64ULL;     // low 6 bits are zero

    const u64 pat[6] = {0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL,
                        0xF0F0F0F0F0F0F0F0ULL, 0xFF00FF00FF00FF00ULL,
                        0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL};
    for (int m = 0; m < 440; ++m) {
        u64 w;
        if (m < 376) {
            w = ((salt[m >> 3] >> (7 - (m & 7))) & 1) ? ~0ULL : 0ULL;
        } else {
            int b = 63 - (m - 376);                      // nonce bit index
            w = (b < 6) ? pat[b] : (((base >> b) & 1ULL) ? ~0ULL : 0ULL);
        }
        S[(size_t)in_slots[m] * Tz + tz] = w;
    }

    u64 rng = seed ^ ((u64)(tid + 1) * 0xD1B54A32D192ED03ULL);
    for (int g = 0; g < G; ++g) {
        const int4 o = ops[g];                           // x=op y=a z=b w=out
        const u64 a = S[(size_t)o.y * Tz + tz];
        u64 r;
        if (o.x == 0)      r = a & S[(size_t)o.z * Tz + tz];
        else if (o.x == 1) r = a ^ S[(size_t)o.z * Tz + tz];
        else               r = ~a;
        if (fault_m > 0) {                               // comparator at eps=2^-m
            u64 f = next64(rng);
            for (int j = 1; j < fault_m && f; ++j) f &= next64(rng);
            r ^= f;
        }
        S[(size_t)o.w * Tz + tz] = r;
    }

    u64 any = 0;                                         // first k digest bits
    for (int i = 0; i < k; ++i) any |= S[(size_t)out_slots[i] * Tz + tz];
    u64 hit = ~any;
    while (hit) {
        int l = __ffsll((long long)hit) - 1;
        hit &= hit - 1ULL;
        unsigned int idx = atomicAdd(nhits, 1u);
        if (idx < (unsigned int)max_hits) hits[idx] = base + (u64)l;
    }
}
'''


CUDA_NATIVE_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
__constant__ u32 KC[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x,n) (((x)>>(n))|((x)<<(32-(n))))

// Plain SHA-256 of salt(47B)||nonce(8B), all in registers. Each thread hashes
// `per` consecutive nonces; no global-memory traffic, so rate scales with
// threads x SMs x devices. pre[0..10]=salt words 0..10, pre[11]=salt[44..46]<<8.
extern "C" __global__ void pow_native(
    const u32* __restrict__ pre, const u64 nonce_base, const int per, const int k,
    u64* __restrict__ hits, const int max_hits, unsigned int* __restrict__ nhits)
{
    const u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 start = nonce_base + tid * (u64)per;
    u32 p[12];
    for (int i = 0; i < 12; ++i) p[i] = pre[i];
    for (int j = 0; j < per; ++j) {
        const u64 n = start + (u64)j;
        u32 w[16];
        for (int i = 0; i < 11; ++i) w[i] = p[i];
        w[11] = p[11] | (u32)(n >> 56);
        w[12] = (u32)(n >> 24);
        w[13] = ((u32)n << 8) | 0x80u;
        w[14] = 0u;
        w[15] = 440u;
        u32 a=0x6a09e667u,b=0xbb67ae85u,c=0x3c6ef372u,d=0xa54ff53au,
            e=0x510e527fu,f=0x9b05688cu,g=0x1f83d9abu,h=0x5be0cd19u;
        #pragma unroll
        for (int t = 0; t < 64; ++t) {
            u32 wt;
            if (t < 16) wt = w[t];
            else {
                u32 x = w[(t-15)&15], y = w[(t-2)&15];
                u32 s0 = ROR(x,7)^ROR(x,18)^(x>>3);
                u32 s1 = ROR(y,17)^ROR(y,19)^(y>>10);
                wt = w[t&15] + s0 + w[(t-7)&15] + s1;
                w[t&15] = wt;
            }
            u32 S1 = ROR(e,6)^ROR(e,11)^ROR(e,25);
            u32 ch = (e&f)^(~e&g);
            u32 t1 = h + S1 + ch + KC[t] + wt;
            u32 S0 = ROR(a,2)^ROR(a,13)^ROR(a,22);
            u32 mj = (a&b)^(a&c)^(b&c);
            u32 t2 = S0 + mj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        const u32 h0 = 0x6a09e667u + a, h1 = 0xbb67ae85u + b;
        const u64 top = ((u64)h0 << 32) | (u64)h1;
        if ((top >> (64 - k)) == 0ULL) {                 // 1 <= k <= 64
            unsigned int idx = atomicAdd(nhits, 1u);
            if (idx < (unsigned int)max_hits) hits[idx] = n;
        }
    }
}
"""


# ---------------------------------------------------------------- compiler
class Program:
    """Netlist compiled to a slot-allocated op list (wires -> reusable slots)."""

    def __init__(self):
        nl, outs = build_sha256()
        n, G = nl.n, len(nl.ops)
        last = np.full(n, -1, dtype=np.int64)
        for i, (_, a, b, _) in enumerate(nl.ops):
            last[a] = i
            last[b] = i
        for w in outs:
            assert w > 1, "constant output wire"
            last[w] = G + 1                               # keep to the end
        slot = np.full(n, -1, dtype=np.int64)
        free, nslots = [], 0

        def alloc():
            nonlocal nslots
            if free:
                return free.pop()
            nslots += 1
            return nslots - 1

        for w in range(2, 2 + MSG_BITS):
            slot[w] = alloc()
        for w in range(2, 2 + MSG_BITS):                  # unused inputs
            if last[w] == -1:
                free.append(int(slot[w]))
        ops = np.zeros((G, 4), dtype=np.int32)
        for i, (op, a, b, o) in enumerate(nl.ops):
            sa, sb = int(slot[a]), int(slot[b])
            for w in {a, b}:
                if last[w] == i:
                    free.append(int(slot[w]))
            slot[o] = alloc()                             # may reuse a/b slot
            ops[i] = (op, sa, sb, slot[o])
        self.nl, self.ops, self.G = nl, ops, G
        self.in_slots = slot[2:2 + MSG_BITS].astype(np.int32)
        self.out_slots = slot[outs].astype(np.int32)
        self.n_slots = nslots
        self.counts = nl.counts()


def input_words(salt: bytes, nonce_base: int, T: int):
    """(440, T) uint64 bit-sliced inputs; mirrors the CUDA kernel exactly."""
    sb = np.unpackbits(np.frombuffer(salt, dtype=np.uint8))          # 376 bits
    W = np.empty((MSG_BITS, T), dtype=np.uint64)
    W[:376] = np.where(sb[:, None] == 1, ALL1, np.uint64(0))
    base = np.uint64(nonce_base) + np.arange(T, dtype=np.uint64) * np.uint64(64)
    for m in range(376, MSG_BITS):
        b = 63 - (m - 376)
        if b < 6:
            W[m] = LANE_PAT[b]
        else:
            W[m] = np.where(((base >> np.uint64(b)) & np.uint64(1)) == 1,
                            ALL1, np.uint64(0))
    return W


def cpu_launch(prog, salt, nonce_base, T, k, fault_m, rng):
    S = np.zeros((prog.n_slots, T), dtype=np.uint64)
    S[prog.in_slots] = input_words(salt, nonce_base, T)
    for op, a, b, o in prog.ops:
        if op == OP_AND:
            r = S[a] & S[b]
        elif op == OP_XOR:
            r = S[a] ^ S[b]
        else:
            r = ~S[a]
        if fault_m > 0:
            f = rng.integers(0, 2**64, size=T, dtype=np.uint64)
            for _ in range(1, fault_m):
                f &= rng.integers(0, 2**64, size=T, dtype=np.uint64)
            r = r ^ f
        S[o] = r
    anyv = np.zeros(T, dtype=np.uint64)
    for i in range(k):
        anyv |= S[prog.out_slots[i]]
    hit = ~anyv
    base = np.uint64(nonce_base) + np.arange(T, dtype=np.uint64) * np.uint64(64)
    nonces = []
    for t in np.nonzero(hit)[0]:
        for l in range(64):
            if (int(hit[t]) >> l) & 1:
                nonces.append(int(base[t]) + l)
    return nonces


# ----------------------------------------------------------------- reporting
def lead_zeros(digest: bytes) -> int:
    return 256 - int.from_bytes(digest, "big").bit_length()


class Reporter:
    def __init__(self, k):
        self.k, self.found, self.real, self.fake = k, 0, 0, 0
        self.t0 = time.perf_counter()

    def solution(self, dev, salt, nonce):
        msg = salt + nonce.to_bytes(8, "big")
        dig = hashlib.sha256(msg).digest()
        lz = lead_zeros(dig)
        ok = lz >= self.k
        self.found += 1
        self.real += ok
        self.fake += not ok
        tag = "VALID" if ok else "FALSE POSITIVE (gate fault)"
        print(f"[{time.perf_counter() - self.t0:9.3f}s] SOLUTION #{self.found} "
              f"dev={dev} {tag}\n"
              f"    nonce  = {nonce} (0x{nonce:016x})\n"
              f"    salt   = {salt.hex()}\n"
              f"    data   = {msg.hex()}\n"
              f"    sha256 = {dig.hex()}  (leading zero bits: {lz}, need {self.k})",
              flush=True)


def new_salt(rng):
    return np.packbits(diode_random_bits(rng, SALT_BYTES * 8)).tobytes()


# ------------------------------------------------------------------ drivers
def run_cpu(args, prog, rng, rep):
    total, L = 0, 0
    t_end = time.perf_counter() + args.seconds if args.seconds else None
    while True:
        salt = new_salt(rng)
        base = L * args.threads * 64
        t = time.perf_counter()
        for n in cpu_launch(prog, salt, base, args.threads, args.k,
                            args.fault_bits, rng):
            rep.solution("cpu", salt, n)
        total += args.threads * 64
        L += 1
        dt = time.perf_counter() - t
        print(f"  launch {L}: {args.threads * 64 / dt:,.0f} H/s", flush=True)
        if (args.launches and L >= args.launches) or (t_end and time.perf_counter() > t_end):
            return total


def run_gpu(args, prog, rng, rep):
    import cupy as cp
    devs = [int(d) for d in args.devices.split(",")]
    state = []
    for d in devs:
        with cp.cuda.Device(d):
            free, _ = cp.cuda.runtime.memGetInfo()
            T = args.threads or int(min(1 << 17, free * 0.6 // (prog.n_slots * 8)))
            T = max(256, T // 256 * 256)
            if prog.n_slots * 8 * T > free:
                sys.exit(f"device {d}: {T} threads need "
                         f"{prog.n_slots * 8 * T / 1e9:.1f} GB, only {free / 1e9:.1f} free")
            mod = cp.RawModule(code=CUDA_SRC)
            state.append(dict(
                d=d, T=T, kern=mod.get_function("pow_kernel"),
                ops=cp.asarray(prog.ops), ins=cp.asarray(prog.in_slots),
                outs=cp.asarray(prog.out_slots),
                S=cp.empty(prog.n_slots * T, dtype=cp.uint64),
                salt=cp.empty(SALT_BYTES, dtype=cp.uint8),
                hits=cp.zeros(args.max_hits, dtype=cp.uint64),
                nh=cp.zeros(1, dtype=cp.uint32), L=0))
            print(f"device {d}: {T:,} threads x 64 lanes = {T * 64:,} hashes/launch, "
                  f"{prog.n_slots * 8 * T / 1e9:.2f} GB of wire slots")
    total, t_end = 0, (time.perf_counter() + args.seconds) if args.seconds else None
    rounds, tb = 0, 256
    while True:
        t = time.perf_counter()
        for s in state:                                   # launch on all GPUs
            with cp.cuda.Device(s["d"]):
                s["saltb"] = new_salt(rng)
                s["salt"][:] = cp.asarray(np.frombuffer(s["saltb"], dtype=np.uint8))
                s["nh"][:] = 0
                # disjoint nonce ranges per device and launch
                s["nb"] = (s["L"] * len(state) + state.index(s)) * s["T"] * 64
                seed = int(rng.integers(0, 2**63))
                s["kern"](((s["T"] + tb - 1) // tb,), (tb,),
                          (s["ops"], np.int32(prog.G), s["ins"], s["outs"], s["S"],
                           np.int32(s["T"]), s["salt"], np.uint64(s["nb"]),
                           np.int32(args.k), np.int32(args.fault_bits),
                           np.uint64(seed), s["hits"], np.int32(args.max_hits), s["nh"]))
                s["L"] += 1
        for s in state:                                   # collect
            with cp.cuda.Device(s["d"]):
                cp.cuda.Device().synchronize()
                n = int(s["nh"][0])
                for nonce in cp.asnumpy(s["hits"][:min(n, args.max_hits)]).tolist():
                    rep.solution(f"gpu{s['d']}", s["saltb"], int(nonce))
                if n > args.max_hits:
                    print(f"  (gpu{s['d']}: {n - args.max_hits} more hits dropped; "
                          f"raise --max-hits or --k)")
                total += s["T"] * 64
        rounds += 1
        dt = time.perf_counter() - t
        if rounds % args.status == 0:
            h = sum(s["T"] * 64 for s in state) / dt
            print(f"  round {rounds}: {h / 1e6:,.2f} MH/s over {len(state)} device(s)",
                  flush=True)
        if (args.launches and rounds >= args.launches) or (t_end and time.perf_counter() > t_end):
            return total


# --------------------------------------------------------------------- main
# ---------------------------------------------------- native fast-path drivers
def salt_words(salt: bytes):
    pre = [int.from_bytes(salt[4 * i:4 * i + 4], "big") for i in range(11)]
    pre.append((salt[44] << 24) | (salt[45] << 16) | (salt[46] << 8))
    return np.array(pre, dtype=np.uint32)


def _cpu_worker(a):
    salt, start, count, k = a
    base = hashlib.sha256(salt)
    shift, hits = 64 - k, []
    for n in range(start, start + count):
        h = base.copy()
        h.update(n.to_bytes(8, "big"))
        if int.from_bytes(h.digest()[:8], "big") >> shift == 0:
            hits.append(n)
    return hits


def run_cpu_native(args, rng, rep):
    procs = args.procs or os.cpu_count() or 1
    chunk = args.per or 200_000
    print(f"cpu native: {procs} processes x {chunk:,} hashes per round")
    total, L = 0, 0
    t_end = time.perf_counter() + args.seconds if args.seconds else None
    with mp.Pool(procs) as pool:
        while True:
            salt = new_salt(rng)
            nb = L * procs * chunk
            t = time.perf_counter()
            res = pool.map(_cpu_worker, [(salt, nb + i * chunk, chunk, args.k)
                                         for i in range(procs)])
            for hits in res:
                for n in hits:
                    rep.solution("cpu", salt, n)
            L += 1
            total += procs * chunk
            dt = time.perf_counter() - t
            print(f"  round {L}: {procs * chunk / dt / 1e6:,.3f} MH/s", flush=True)
            if (args.launches and L >= args.launches) or (t_end and time.perf_counter() > t_end):
                return total


def run_gpu_native(args, rng, rep):
    import cupy as cp
    devs = [int(d) for d in args.devices.split(",")]
    state = []
    for d in devs:
        with cp.cuda.Device(d):
            sms = cp.cuda.Device(d).attributes["MultiProcessorCount"]
            blocks = max(1, args.threads // 256) if args.threads else sms * 32
            per = args.per or 512
            mod = cp.RawModule(code=CUDA_NATIVE_SRC)
            state.append(dict(
                d=d, blocks=blocks, per=per, total=blocks * 256 * per,
                kern=mod.get_function("pow_native"),
                pre=cp.empty(12, dtype=cp.uint32),
                hits=cp.zeros(args.max_hits, dtype=cp.uint64),
                nh=cp.zeros(1, dtype=cp.uint32), L=0))
            print(f"device {d}: {sms} SMs, {blocks * 256:,} threads x {per} nonces "
                  f"= {blocks * 256 * per:,} hashes/launch")
    total, t_end = 0, (time.perf_counter() + args.seconds) if args.seconds else None
    rounds = 0
    while True:
        t = time.perf_counter()
        for i, s in enumerate(state):                    # launch on ALL devices first
            with cp.cuda.Device(s["d"]):
                s["saltb"] = new_salt(rng)
                s["pre"][:] = cp.asarray(salt_words(s["saltb"]))
                s["nh"][:] = 0
                s["nb"] = (s["L"] * len(state) + i) * s["total"]
                s["kern"]((s["blocks"],), (256,),
                          (s["pre"], np.uint64(s["nb"]), np.int32(s["per"]),
                           np.int32(args.k), s["hits"], np.int32(args.max_hits), s["nh"]))
                s["L"] += 1
        for s in state:                                  # then wait for all of them
            with cp.cuda.Device(s["d"]):
                cp.cuda.Device().synchronize()
                n = int(s["nh"][0])
                for nonce in cp.asnumpy(s["hits"][:min(n, args.max_hits)]).tolist():
                    rep.solution(f"gpu{s['d']}", s["saltb"], int(nonce))
                if n > args.max_hits:
                    print(f"  (gpu{s['d']}: {n - args.max_hits} more hits dropped; raise --gpu-k)")
                total += s["total"]
        rounds += 1
        dt = time.perf_counter() - t
        if rounds % args.status == 0:
            print(f"  round {rounds}: {sum(s['total'] for s in state) / dt / 1e6:,.1f} MH/s "
                  f"over {len(state)} device(s)", flush=True)
        if (args.launches and rounds >= args.launches) or (t_end and time.perf_counter() > t_end):
            return total


def selftest(prog, rng):
    """CPU-emulate the compiled program and compare every lane with hashlib."""
    T, k = 4, 3
    salt = new_salt(rng)
    S = np.zeros((prog.n_slots, T), dtype=np.uint64)
    S[prog.in_slots] = input_words(salt, 640, T)
    for op, a, b, o in prog.ops:
        S[o] = (S[a] & S[b]) if op == OP_AND else (S[a] ^ S[b]) if op == OP_XOR else ~S[a]
    out = S[prog.out_slots]                                         # (256, T)
    bad = 0
    for t in range(T):
        for l in range(64):
            nonce = 640 + t * 64 + l
            want = np.unpackbits(np.frombuffer(
                hashlib.sha256(salt + nonce.to_bytes(8, "big")).digest(), dtype=np.uint8))
            got = np.array([(int(out[i, t]) >> l) & 1 for i in range(256)])
            bad += not np.array_equal(want, got)
    print(f"selftest: {T * 64} lanes through slot-allocated program, mismatches: {bad}")
    got = sorted(cpu_launch(prog, salt, 640, T, k, 0, rng))
    want = sorted(n for n in range(640, 640 + T * 64) if lead_zeros(
        hashlib.sha256(salt + n.to_bytes(8, "big")).digest()) >= k)
    print(f"selftest: hit decoding k={k}: {got == want} ({len(want)} hits)")
    return bad == 0 and got == want


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", default="all",
                    choices=["all", "gates", "diode", "pow", "faults", "circuit", "gpu"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--k", type=int, default=12, help="leading zero bits for pow part")
    ap.add_argument("--eps", type=float, default=1e-7, help="per-gate fault prob")
    ap.add_argument("--ck", type=int, default=4, help="leading zero bits for circuit part")
    ap.add_argument("--attempts", type=int, default=2048, help="circuit attempts (x64)")
    ap.add_argument("--circuit-eps", type=float, default=2e-6,
                    help="per-gate fault prob, circuit part")
    # gpu part
    ap.add_argument("--backend", choices=["gpu", "cpu"], default=None)
    ap.add_argument("--gpu-k", type=int, default=20, help="leading zero bits for gpu part")
    ap.add_argument("--threads", type=int, default=0,
                    help="threads per device (x64 hashes each); 0 = auto from free VRAM")
    ap.add_argument("--devices", default="0", help="comma list of CUDA device ids")
    ap.add_argument("--fault-bits", type=int, default=0,
                    help="m: per-gate fault prob eps=2^-m (0 = fault-free)")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--launches", type=int, default=0)
    ap.add_argument("--max-hits", type=int, default=4096)
    ap.add_argument("--status", type=int, default=5, help="print rate every N rounds")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=["native", "circuit"], default="native",
                    help="native = plain SHA-256 in registers (fast, scales); "
                         "circuit = gate-level netlist (fault studies, slow)")
    ap.add_argument("--procs", type=int, default=0, help="cpu native: processes (0 = all cores)")
    ap.add_argument("--per", type=int, default=0,
                    help="nonces per thread per launch (gpu native, default 512) or per "
                         "process per round (cpu native, default 200000)")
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
    if args.part in ("all", "circuit"):
        sim_circuit(rng, k=args.ck, eps=args.circuit_eps, attempts=args.attempts)
    if args.part == "gpu":
        main_gpu(args, rng)


def main_gpu(args, rng):
    args = argparse.Namespace(**vars(args))
    args.k = args.gpu_k
    if not (args.seconds or args.launches):
        args.seconds = 30
    if args.fault_bits > 0 and args.mode == "native":
        print("--fault-bits needs the gate-level netlist -> using --mode circuit")
        args.mode = "circuit"
    if args.mode == "native" and not 1 <= args.k <= 64:
        sys.exit("native mode supports 1 <= --gpu-k <= 64")
    backend = args.backend
    if backend is None:
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            backend = "gpu"
        except Exception as e:
            backend = "cpu"
            print(f"!! no usable CuPy/GPU ({type(e).__name__}) -> running on CPU. "
                  f"See install notes: pip install cupy-cuda12x")
    rep = Reporter(args.k)
    if args.mode == "native":
        total = (run_gpu_native(args, rng, rep) if backend == "gpu"
                 else run_cpu_native(args, rng, rep))
    else:
        prog = Program()
        print(f"netlist: {prog.G:,} gates {prog.counts}, {prog.n_slots:,} live wire slots "
              f"({prog.n_slots * 8 / 1e3:.1f} KB per thread)")
        if args.selftest and not selftest(prog, rng):
            sys.exit("selftest FAILED")
        if backend == "cpu" and args.threads == 0:
            args.threads = 64
        total = (run_gpu if backend == "gpu" else run_cpu)(args, prog, rng, rep)
    dt = time.perf_counter() - rep.t0
    print(f"\n{total:,} hashes in {dt:.1f}s = {total / dt / 1e6:,.3f} MH/s | "
          f"solutions {rep.found} (valid {rep.real}, false positives {rep.fake}) | "
          f"expected valid ~ {total / 2 ** args.k:.1f}")


if __name__ == "__main__":
    main()
