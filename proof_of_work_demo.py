"""
XOR skip, shown as a proof of work.

Same two phases as xor_skip_demo.py:
  1. LEAK : authenticated per-bit tags lock the first m bits (XOR diff = 0 there).
  2. SKIP : Gray-code XOR flips over the free bits only, full SHA-256 compare.

Added: the search is presented as PROOF OF WORK.
  nonce  = the Gray-code step index i          (x = locked_value ^ XOR of the free bits set in gray(i))
  proof  = (known mask, locked_value, nonce)    -- verified with ONE hash, no search
  work   = hashes tried; certified difficulty = free bits = n - popcount(known)

Honest accounting: the leaked bits were free, so the proof certifies only the free-bit work
(log2 of the search), not n bits. A verifier can read that straight off the `known` mask.
Because the work can be banked through the leak, this is a demonstration, not a secure PoW.

Mask strings print bit 0 on the left.
"""
import argparse
import hashlib
import hmac
import math
import random
import time


def mstr(v, n):
    return "".join(str((v >> j) & 1) for j in range(n))


def bar(frac, width=30):
    full = int(round(width * frac))
    return "[" + "#" * full + "." * (width - full) + f"] {frac:6.1%}"


class BitTagOracle:
    def __init__(self, secret, n, key):
        self.key, self.queries = key, 0
        self.tags = [self._tag(j, (secret >> j) & 1) for j in range(n)]

    def _tag(self, j, b):
        return hmac.new(self.key, f"{j}:{b}".encode(), hashlib.sha256).digest()

    def verify(self, j, b):
        self.queries += 1
        return hmac.compare_digest(self._tag(j, b), self.tags[j])


def free_bit_list(known, n):
    return [1 << j for j in range(n) if not (known >> j) & 1]


def rebuild(value, free_bits, nonce):
    """Candidate for a given nonce: locked bits + free bits set by the Gray code of the nonce."""
    g = nonce ^ (nonce >> 1)
    x = value
    for j, fb in enumerate(free_bits):
        if (g >> j) & 1:
            x ^= fb
    return x


def verify_proof(H, target, n, known, value, nonce):
    """ONE hash. Also rejects a locked value that sets bits outside `known`."""
    if value & ~known:
        return False
    if nonce >= 1 << len(free_bit_list(known, n)):
        return False
    return H(rebuild(value, free_bit_list(known, n), nonce)) == target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="secret width in bits")
    ap.add_argument("--m", type=int, default=24, help="bits confirmed by the leak")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    n, m = a.n, min(a.m, a.n)

    rng = random.Random(a.seed)
    nbytes = (n + 7) // 8
    secret = rng.getrandbits(n)
    H = lambda x: hashlib.sha256(x.to_bytes(nbytes, "big")).digest()
    target = H(secret)
    oracle = BitTagOracle(secret, n, rng.randbytes(32))
    full = (1 << n) - 1

    print(f"PROOF OF WORK TARGET: find x ({n} bits) with SHA-256(x) = {target.hex()[:32]}...  (full 256-bit match)\n")

    # ---- phase 1: leak -> lock bits
    known, value = 0, 0
    for j in range(m):
        if not oracle.verify(j, 0):
            value |= 1 << j
        known |= 1 << j
    free = full ^ known
    free_bits = free_bit_list(known, n)
    f = len(free_bits)
    print("1. LEAK (authenticated tags lock bits, XOR diff -> 0 there)")
    print(f"   known (1=locked)  {mstr(known, n)}   queries={oracle.queries}")
    print(f"   diff = x ^ secret {mstr(value ^ secret, n)}   (1 = bit still wrong, all inside the free region)")
    print(f"   work to do: 2^{f} = {2 ** f:,} candidates   (without the leak: 2^{n} = {2 ** n:,})\n")

    # ---- phase 2: mine, nonce = Gray-code step index
    print("2. MINE (Gray-code XOR over free bits; nonce = step index)")
    total = 1 << f
    quarter = max(1, total // 4)
    x, nonce, hashes = value, 0, 1
    t = time.perf_counter()
    found = H(x) == target
    while not found and nonce + 1 < total:
        nonce += 1
        x ^= free_bits[(nonce & -nonce).bit_length() - 1]
        hashes += 1
        if H(x) == target:
            found = True
            break
        if nonce % quarter == 0:
            print(f"   {bar(nonce / total)}  {hashes:,} hashes, no hit yet")
    dt = time.perf_counter() - t
    if not found:
        print("   no solution in the search space")
        return
    print(f"   {bar(nonce / total)}  HIT at nonce {nonce:,}")
    rate = hashes / dt if dt else float("inf")
    print(f"   hashes = {hashes:,}  ({dt:.2f}s, {rate:,.0f} H/s)   expected ~{total // 2:,} for a uniform search")
    print(f"   work done = log2({hashes:,}) = {math.log2(hashes):.1f} bits   "
          f"certified difficulty = {f} bits (free bits)   leaked, not worked for: {m} bits")
    print(f"   x      {mstr(x, n)}")
    print(f"   secret {mstr(secret, n)}")
    print(f"   x ^ secret {mstr(x ^ secret, n)}   <- all zero\n")

    # ---- verification
    print("3. VERIFY (one hash each, no search)")
    print(f"   proof = known mask + locked value + nonce {nonce:,}")
    print(f"   valid proof                 : {verify_proof(H, target, n, known, value, nonce)}")
    print(f"   nonce + 1                   : {verify_proof(H, target, n, known, value, nonce + 1)}")
    low = (known & -known)                              # flip a locked bit of the claimed value
    print(f"   locked bit flipped          : {verify_proof(H, target, n, known, value ^ low, nonce)}")
    print(f"   wrong target                : {verify_proof(H, H(secret ^ 1), n, known, value, nonce)}")
    print(f"   cost  work = {hashes:,} hashes   verify = 1 hash   ratio {hashes:,}:1")
    print(f"\n   unassisted PoW at the same target would be ~2^{n - 1} = {2 ** (n - 1):,} hashes; "
          f"the leak removed {m} bits of work (~{2 ** m:,}x).")


if __name__ == "__main__":
    main()
