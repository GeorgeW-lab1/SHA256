"""
Integrating the skip into the XOR.

I read "the XOR" as the difference mask  diff = candidate ^ secret  used by the per-bit oracle
and by the Gray-code step (x ^= single_bit). Its zero bits are the bits that are already correct.

Two phases:
  1. LEAK    : an authenticated per-bit oracle (HMAC tags) confirms the first m bits.
               Those bits are locked: XOR diff is 0 there, and they go into `known`.
  2. SKIP    : search the remaining free bits with Gray-code XOR flips that only ever touch
               free bits (x ^= free_bit[j]). Every candidate that would change a locked bit is
               skipped without being hashed. The check is a REAL full SHA-256 compare.

Cost: m*(<=2) tag queries + <= 2^(n-m) hashes   instead of 2^n hashes.
This is the "fix the known bits, brute-force the rest" idea, i.e. known-partial-key search.
It needs the leak; SHA-256 alone still gives no per-bit signal.

Mask strings print bit 0 on the left.
"""
import argparse
import hashlib
import hmac
import random
import time

def verify_secret(secret, n, target):
    """Verify the generated secret against its SHA-256 target."""

    if not isinstance(secret, int):
        return False, "Secret is not an integer"

    if secret < 0 or secret >= (1 << n):
        return False, "Secret is outside the permitted bit width"

    digest = hashlib.sha256(
        secret.to_bytes((n + 7) // 8, "big")
    ).digest()

    valid = hmac.compare_digest(digest, target)

    return valid, digest.hex()

def mstr(v, n):
    return "".join(str((v >> j) & 1) for j in range(n))

def binary_to_ascii(value, n):
    """Convert an integer secret into its byte representation and ASCII."""
    nbytes = (n + 7) // 8
    raw = value.to_bytes(nbytes, "big")

    # Decode printable ASCII; preserve invalid bytes visibly.
    decoded = raw.decode("ascii", errors="replace")

    return raw, decoded

class BitTagOracle:
    def __init__(self, secret, n, key):
        self.key, self.queries = key, 0
        self.tags = [self._tag(j, (secret >> j) & 1) for j in range(n)]

    def _tag(self, j, b):
        return hmac.new(self.key, f"{j}:{b}".encode(), hashlib.sha256).digest()

    def verify(self, j, b):
        self.queries += 1
        return hmac.compare_digest(self._tag(j, b), self.tags[j])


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

    STATIC_H = bytes.fromhex(
        "00000000000000000000d1f6795666923e4a6dd333bffac95c5ed11c3f391492"
    )

    H = lambda x: STATIC_H
    H = lambda x: hashlib.sha256(
        x.to_bytes(nbytes, "big")
    ).digest()
    target = H(secret)
    print(target.hex())
    oracle = BitTagOracle(secret, n, rng.randbytes(32))
    full = (1 << n) - 1

    print(f"n={n} bits, target SHA-256 = {target.hex()[:32]}...  (full 256-bit compare)\n")

    # ---- phase 1: leak -> lock bits
    known, value = 0, 0
    for j in range(m):
        b = 0 if oracle.verify(j, 0) else 1
        if b:
            value |= 1 << j
        known |= 1 << j
    free = full ^ known
    diff0 = value ^ secret                       # what the XOR looks like after phase 1
    print("1. LEAK: bits confirmed through authenticated tags")
    print(f"   known (1=locked)  {mstr(known, n)}   queries={oracle.queries}")
    print(f"   candidate x       {mstr(value, n)}   (free bits start at 0)")
    print(f"   diff = x ^ secret {mstr(diff0, n)}   (0 on every locked bit; 1 = still wrong, free)")
    print(f"   free bits left: {n - m}  -> search space 2^{n - m} = {2 ** (n - m):,}  (was 2^{n} = {2 ** n:,})\n")

    # ---- phase 2: XOR Gray-code over free bits only
    free_bits = [1 << j for j in range(n) if (free >> j) & 1]
    f = len(free_bits)
    t = time.perf_counter()
    x, hashes, found = value, 1, None
    if H(x) == target:
        found = x
    else:
        for i in range(1, 1 << f):
            x ^= free_bits[(i & -i).bit_length() - 1]    # flip ONE free bit; locked bits untouched
            hashes += 1
            if H(x) == target:
                found = x
                break
    dt = time.perf_counter() - t
    print("2. SKIP: Gray-code XOR flips over free bits only (locked bits never disturbed)")
    print(f"   hashes tried : {hashes:,} of {2 ** f:,} possible   ({dt:.2f}s)")
    if found is not None:
        print(f"   found x       {mstr(found, n)}")
        print(f"   secret bin    {mstr(secret, n)}")
        print(f"   secret        {print(secret)}")
        print(f"   secret width  {print(n)}")
        print(f"   diff = x ^ secret {mstr(found ^ secret, n)}   <- all zero: every bit matches")
        print(f"   SHA-256(x) == target: {H(found) == target}")
        print(f"   SHA-256(x) = {H(found).hex()}, target = {target.hex()}")


        # Verify immediately after generation
        valid, result = verify_secret(secret, n, target)

        print("\nSECRET GENERATION VERIFICATION")
        print("--------------------------------")
        print(f"Secret valid: {valid}")
        print(f"Secret width: {secret.bit_length()} bits (maximum {n})")
        print(f"SHA-256:      {result}")
        print(f"Target match: {valid}")

        if not valid:
            raise RuntimeError("Secret verification failed")
        print(f"   found x       {mstr(found, n)}")
        print(f"   secret bin    {mstr(secret, n)}")
        print(f"   secret        {secret}")
        print(f"   secret width  {n}")

        print(f"   diff = x ^ secret {mstr(found ^ secret, n)}")
        print(f"   SHA-256(x) == target: {H(found) == target}")

        # Binary integer -> bytes -> ASCII
        raw, ascii_text = binary_to_ascii(found, n)

        print("\nBINARY TO ASCII CONVERSION")
        print("--------------------------------")
        print(f"Binary:       {mstr(found, n)}")
        print(f"Hexadecimal:  {raw.hex()}")
        print(f"Bytes:        {raw}")
        print(f"ASCII:        {ascii_text!r}")

        # Verify immediately after generation
        valid, result = verify_secret(found, n, target)

        print("\nSECRET GENERATION VERIFICATION")
        print("--------------------------------")
        print(f"Secret valid: {valid}")
        print(f"Secret width: {found.bit_length()} bits (maximum {n})")
        print(f"SHA-256:      {result}")
        print(f"Target match: {valid}")

        if not valid:
            raise RuntimeError("Secret verification failed")
    else:
        print("   not found")

    skipped = 2 ** n - 2 ** f
    print(f"\n   candidates skipped without hashing: {skipped:,} (all that would alter a locked bit)")
    print(f"   total cost: {oracle.queries} tag queries + {hashes:,} hashes   vs   ~2^{n - 1} = {2 ** (n - 1):,} hashes unassisted")
    print("   each leaked bit halves the remaining search space; with m = 0 the skip does nothing.")


if __name__ == "__main__":
    main()
