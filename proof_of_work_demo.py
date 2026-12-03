"""
Proof-of-work (hashcash style) on SHA-256, using the same search loop.

Correction to "we have a preimage": nothing here (or in the earlier demos) found a FULL
SHA-256 preimage of a chosen hash. What the search finds is a PARTIAL preimage: a nonce whose
hash starts with k zero bits. That is exactly what proof of work is, and its cost is the
2^k guess-and-verify cost we have been measuring.

  work   : ~2^k hashes, found only by guessing (no order helps, see avalanche demo)
  verify : 1 hash, anyone can check it

Run:  python proof_of_work_demo.py            (k = 8, 12, 16, 20)
      python proof_of_work_demo.py --kmax 22
"""
import argparse
import hashlib
import statistics
import time


def leading_zero_bits(digest: bytes) -> int:
    v = int.from_bytes(digest, "big")
    return 256 - v.bit_length()


def mine(header: bytes, k: int):
    """Counter-order search for a nonce with k leading zero bits. Returns (nonce, digest, tries)."""
    base = hashlib.sha256(header)
    nonce = 0
    while True:
        h = base.copy()
        h.update(nonce.to_bytes(8, "big"))
        d = h.digest()
        if leading_zero_bits(d) >= k:
            return nonce, d, nonce + 1
        nonce += 1


def verify(header: bytes, nonce: int, k: int) -> bool:
    """One hash is enough to check the work."""
    return leading_zero_bits(hashlib.sha256(header + nonce.to_bytes(8, "big")).digest()) >= k


def bit_overlay(digest: bytes, k: int, width=48) -> str:
    bits = "".join(f"{b:08b}" for b in digest)[:width]
    groups = " ".join(bits[i:i + 8] for i in range(0, width, 8))
    marks = "".join(("^" if i < k else " ") for i in range(width))
    mark_groups = " ".join(marks[i:i + 8] for i in range(0, width, 8))
    return f"    {groups} ...\n    {mark_groups}     ^ = the {k} zero bits that were worked for"


def histogram(values, expected, bins=8, width=40):
    top = max(values)
    step = top / bins
    counts = [0] * bins
    for v in values:
        counts[min(bins - 1, int(v / step))] += 1
    peak = max(counts)
    lines = []
    for i, c in enumerate(counts):
        lo, hi = i * step, (i + 1) * step
        lines.append(f"    {lo / expected:4.1f}-{hi / expected:4.1f} x expected | " + "#" * round(width * c / peak) + f" {c}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmax", type=int, default=20)
    ap.add_argument("--trials", type=int, default=300)
    a = ap.parse_args()

    header = b"block 1 | prev=00000000 | data=subset-sum-probe | "
    print("1. MINE: find a nonce so SHA-256(header || nonce) has k leading zero bits\n")
    print(f"{'k':>3} {'tries':>11} {'expected 2^k':>13} {'ratio':>6} {'time':>7}  nonce")
    for k in range(8, a.kmax + 1, 4):
        t = time.perf_counter()
        nonce, digest, tries = mine(header, k)
        dt = time.perf_counter() - t
        print(f"{k:>3} {tries:>11,} {2 ** k:>13,} {tries / 2 ** k:>6.2f} {dt:>6.2f}s  {nonce}")
    print(f"\n   hash of the last solution (k={k}):\n   sha256 = {digest.hex()}")
    print(bit_overlay(digest, k))

    print("\n2. VERIFY: one hash, no search")
    print(f"   valid proof          : {verify(header, nonce, k)}")
    print(f"   nonce + 1 (tampered) : {verify(header, nonce + 1, k)}")
    print(f"   header edited        : {verify(header.replace(b'block 1', b'block 2'), nonce, k)}")
    print(f"   cost  work ~ 2^{k} = {2 ** k:,} hashes   vs   verify = 1 hash")

    k_stat = 12
    print(f"\n3. VARIANCE: {a.trials} independent headers at k={k_stat} (expected {2 ** k_stat:,} tries each)")
    tries = [mine(f"trial {i} | ".encode(), k_stat)[2] for i in range(a.trials)]
    print(f"   mean={statistics.mean(tries):,.0f}  median={statistics.median(tries):,.0f} "
          f"(~0.69 x expected for a geometric distribution)  min={min(tries):,}  max={max(tries):,}")
    print(histogram(tries, 2 ** k_stat))
    print("   -> luck matters: any single run can be far from 2^k, the average is what costs.")


if __name__ == "__main__":
    main()
