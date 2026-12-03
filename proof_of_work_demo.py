"""
XOR skip, mining REAL Bitcoin block-header hashes -- with variable difficulty.

Puzzle (Bitcoin's):
  header (80 bytes) = version | prev_hash | merkle_root | time | bits | nonce
  hash   = SHA-256( SHA-256(header) ),  read as a little-endian integer
  valid  = hash <= target, where target comes from the compact `bits` field
The 32-bit header nonce is the search variable x. Expected hashes = 2^256 / (target + 1).

Modes
  genesis (default) : Bitcoin's genesis block (difficulty 1, ~2^32 hashes unassisted).
      1. LEAK : authenticated tags lock the first m nonce bits (m=0 -> no leak).
      2. SKIP : Gray-code XOR flips over the free nonce bits only, double SHA-256 each.
  easy              : made-up header at a difficulty YOU choose, no leak, ordinary mining.
      --zero-bits K     expected work ~ 2^K hashes (K leading zero bits of the hash)
      --difficulty D    Bitcoin-style difficulty (D=1 is the genesis target; D<1 is easier)
  --sweep           : mine several blocks at each difficulty, compare measured vs expected hashes
  --chain N         : mine an N-block chain with Bitcoin-style RETARGETING (variable difficulty
                      that adapts when the simulated hashrate changes)

Reality check: this cannot earn bitcoin. The genesis block is already mined, nothing talks to
the network, and current mainnet difficulty is many orders of magnitude beyond any CPU.

Mask strings print bit 0 on the left.
"""
import argparse
import hashlib
import hmac
import math
import random
import struct
import time

# Bitcoin genesis block header (merkle root shown in display byte order)
GENESIS = dict(
    version=1,
    prev=bytes(32),
    merkle=bytes.fromhex("4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b")[::-1],
    time=1231006505,
    bits=0x1D00FFFF,
    nonce=2083236893,
)
GENESIS_HASH = "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f"
DIFF1_TARGET = 0xFFFF << (8 * (0x1D - 3))
MAX_BITS_DEFAULT = 64                                   # cap on expected work: 2^26 hashes (~1 min)


# ------------------------------------------------------------------ helpers
def mstr(v, n):
    return "".join(str((v >> j) & 1) for j in range(n))


def bar(frac, width=30):
    full = int(round(width * frac))
    return "[" + "#" * full + "." * (width - full) + f"] {frac:6.1%}"


def compact_to_target(bits):
    exp, mant = bits >> 24, bits & 0x007FFFFF
    return mant << (8 * (exp - 3)) if exp > 3 else mant >> (8 * (3 - exp))


def target_to_compact(t):
    size = (t.bit_length() + 7) // 8
    mant = (t << (8 * (3 - size))) if size <= 3 else (t >> (8 * (size - 3)))
    if mant & 0x00800000:                               # keep the sign bit clear
        mant >>= 8
        size += 1
    return (size << 24) | mant


def snap(target):
    """Round a target to what the 32-bit compact `bits` field can actually store."""
    bits = target_to_compact(target)
    return bits, compact_to_target(bits)


def target_for_zero_bits(k):
    return snap((1 << (256 - k)) - 1)


def target_for_difficulty(d):
    S = 1 << 30
    return snap(DIFF1_TARGET * S // max(1, int(d * S)))


def expected_hashes(target):
    return (1 << 256) // (target + 1)


def header_prefix(h):
    """First 76 bytes of the header (everything except the nonce)."""
    return struct.pack("<I", h["version"]) + h["prev"] + h["merkle"] + struct.pack("<II", h["time"], h["bits"])


def make_hasher(h):
    prefix = header_prefix(h)

    def digests(nonce):
        header = prefix + struct.pack("<I", nonce)
        inner = hashlib.sha256(header).digest()
        return header, inner, hashlib.sha256(inner).digest()

    def pow_hash(nonce):
        return hashlib.sha256(hashlib.sha256(prefix + struct.pack("<I", nonce)).digest()).digest()

    return digests, pow_hash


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


def search(valid, value, free_bits, on_quarter=None):
    """Gray-code XOR walk over the free bits. Returns (found, x, step, hashes)."""
    total = 1 << len(free_bits)
    quarter = max(1, total // 4)
    x, step, hashes = value, 0, 1
    if valid(x):
        return True, x, step, hashes
    while step + 1 < total:
        step += 1
        x ^= free_bits[(step & -step).bit_length() - 1]      # flip ONE free bit
        hashes += 1
        if valid(x):
            return True, x, step, hashes
        if on_quarter and total > 1024 and step % quarter == 0:
            on_quarter(step / total, hashes)
    return False, x, step, hashes


def mine(hdr, target):
    """Mine one block over all 32 nonce bits. Returns (nonce or None, hashes)."""
    _, pow_hash = make_hasher(hdr)
    valid = lambda x: int.from_bytes(pow_hash(x), "little") <= target
    found, x, _, hashes = search(valid, 0, [1 << j for j in range(32)])
    return (x if found else None), hashes


def fresh_header(rng, bits, t=1700000000, prev=None):
    return dict(version=0x20000000, prev=prev if prev is not None else rng.randbytes(32),
                merkle=rng.randbytes(32), time=t, bits=bits, nonce=0)


# ------------------------------------------------------------------ mode: single block
def run_single(a, rng):
    n = 32
    custom = a.zero_bits is not None or a.difficulty is not None
    mode = "easy" if (a.mode == "easy" or custom) else "genesis"
    if mode == "genesis":
        hdr = dict(GENESIS)
        target = compact_to_target(hdr["bits"])
        secret, m = hdr["nonce"], min(a.m, n)
    else:
        if a.difficulty is not None:
            bits, target = target_for_difficulty(a.difficulty)
        else:
            bits, target = target_for_zero_bits(a.zero_bits if a.zero_bits is not None else 20)
        hdr = fresh_header(rng, bits)
        secret, m = None, 0
    exp = expected_hashes(target)
    if mode == "easy" and not (2 <= exp <= 1 << a.max_bits):
        print(f"expected work 2^{math.log2(exp):.1f} is outside [2, 2^{a.max_bits}]; pick an easier/harder "
              f"difficulty or raise --max-bits")
        return
    digests, pow_hash = make_hasher(hdr)
    valid = lambda x: int.from_bytes(pow_hash(x), "little") <= target

    print(f"BITCOIN POW ({mode}): find a 32-bit nonce so double-SHA256(80-byte header) <= target")
    print(f"   bits = 0x{hdr['bits']:08x}   target = {target:064x}")
    print(f"   difficulty = {DIFF1_TARGET / target:.3g}   expected hashes unassisted ~ 2^{math.log2(exp):.1f} = {exp:,}\n")

    known, value, oracle = 0, 0, None
    if secret is not None and m > 0:
        oracle = BitTagOracle(secret, n, rng.randbytes(32))
        for j in range(m):
            if not oracle.verify(j, 0):
                value |= 1 << j
            known |= 1 << j
    free_bits = free_bit_list(known, n)
    f = len(free_bits)
    print("1. LEAK (authenticated tags lock nonce bits, XOR diff -> 0 there)")
    if oracle:
        print(f"   known (1=locked)  {mstr(known, n)}   queries={oracle.queries}")
        print(f"   diff = x ^ nonce  {mstr(value ^ secret, n)}   (1 = bit still wrong, inside the free region)")
    else:
        print("   none (m = 0): ordinary mining over all 32 nonce bits")
    print(f"   work to do: 2^{f} = {2 ** f:,} candidates   (without a leak: 2^{n} = {2 ** n:,})\n")

    print("2. MINE (Gray-code XOR over free nonce bits; one double SHA-256 per candidate)")
    t = time.perf_counter()
    found, x, step, hashes = search(
        valid, value, free_bits,
        on_quarter=lambda fr, h: print(f"   {bar(fr)}  {h:,} hashes, no hit yet"))
    dt = time.perf_counter() - t
    if not found:
        print("   no valid nonce in the search space")
        return
    total = 1 << f
    nonce = x
    print(f"   {bar(step / total)}  HIT  nonce = {nonce} (0x{nonce:08x}) at Gray step {step:,}")
    print(f"   hashes = {hashes:,}  ({dt:.2f}s, {hashes / dt if dt else float('inf'):,.0f} H/s)")
    print(f"   work done = log2({hashes:,}) = {math.log2(hashes):.1f} bits   "
          f"certified difficulty = {min(f, math.log2(exp)):.0f} bits   leaked, not worked for: {m} bits")
    print(f"   x ^ nonce_in_block {mstr(nonce ^ secret, n)}   <- all zero\n" if secret is not None else "")

    header, inner, outer = digests(nonce)
    shown = outer[::-1].hex()
    lz = 256 - int.from_bytes(outer, "little").bit_length()
    print("3. VERIFY (one double SHA-256, no search)")
    print(f"   header (80 bytes) : {header.hex()}")
    print(f"   SHA-256(header)   : {inner.hex()}")
    print(f"   SHA-256 again     : {outer.hex()}")
    print(f"   block hash (rev)  : {shown}")
    print(f"   target            : {target:064x}")
    print(f"   leading zero bits : {lz}")
    print(f"   hash <= target    : {int(shown, 16) <= target}")
    if mode == "genesis":
        print(f"   matches Bitcoin's genesis block hash: {shown == GENESIS_HASH}")
    other = dict(hdr, merkle=bytes(32))
    print(f"   nonce + 1                 : {valid((nonce + 1) & 0xFFFFFFFF)}")
    print(f"   different merkle root     : {int.from_bytes(make_hasher(other)[1](nonce), 'little') <= target}")
    print(f"   cost  work = {hashes:,} hashes   verify = 1 double SHA-256   ratio {hashes:,}:1")
    print(f"\n   unassisted at this target: ~{exp:,} hashes; "
          f"{'the leak removed ' + str(m) + ' bits of work (~' + format(2 ** m, ',') + 'x)' if m else 'no leak used'}.")
    print("   note: this reproduces/mines hashes locally; it cannot earn bitcoin (nothing is submitted).")


# ------------------------------------------------------------------ mode: sweep
def run_sweep(a, rng):
    ks = list(range(a.sweep_from, a.sweep_to + 1, a.sweep_step))
    print(f"SWEEP: {a.trials} fresh headers per difficulty; each row is real mining\n")
    print(f"{'zero bits':>9} {'difficulty':>11} {'bits field':>11} {'expected':>10} {'mean hashes':>12} {'ratio':>6} {'mean time':>10}")
    for k in ks:
        bits, target = target_for_zero_bits(k)
        exp = expected_hashes(target)
        hs, ts = [], []
        for _ in range(a.trials):
            t = time.perf_counter()
            nonce, hashes = mine(fresh_header(rng, bits), target)
            ts.append(time.perf_counter() - t)
            hs.append(hashes)
        mean = sum(hs) / len(hs)
        print(f"{k:>9} {DIFF1_TARGET / target:>11.3g} {'0x%08x' % bits:>11} {exp:>10,} {mean:>12,.0f} "
              f"{mean / exp:>6.2f} {sum(ts) / len(ts):>9.3f}s")
    print("\ndifficulty = DIFF1_TARGET / target (1 = Bitcoin's genesis difficulty). Each +1 zero bit halves the target,")
    print("doubles the expected work. Single runs are lucky/unlucky (geometric spread); the mean tracks the expectation.")


# ------------------------------------------------------------------ mode: chain with retargeting
def run_chain(a, rng):
    N, W, T = a.chain, a.window, 600
    goal = a.zero_bits if a.zero_bits is not None else 12
    bits, target = target_for_zero_bits(goal)
    limit_target = target_for_zero_bits(max(1, goal - 4))[1]       # easiest difficulty we allow
    rate0 = (1 << goal) / T                                         # simulated hashes/second
    clock, prev, blocks = 1700000000, bytes(32), []
    print(f"CHAIN: {N} blocks, retarget every {W} blocks, goal {T}s/block "
          f"(simulated hashrate x{a.jump:g} from block {N // 2}); real mining, simulated clock\n")
    print(f"{'blk':>3} {'bits':>10} {'expected':>9} {'hashes':>8} {'sim rate':>9} {'sim secs':>9}  note")
    for h in range(N):
        rate = rate0 * (a.jump if h >= N // 2 else 1)
        bits = target_to_compact(target)
        hdr = fresh_header(rng, bits, t=clock, prev=prev)
        nonce, hashes = mine(hdr, target)
        hdr["nonce"] = nonce
        dt = max(1, round(hashes / rate))
        _, _, outer = make_hasher(hdr)[0](nonce)
        blocks.append(dict(hdr=hdr, hash=outer, target=target, hashes=hashes))
        note = ""
        if (h + 1) % W == 0:
            span = clock + dt - blocks[h - W + 1]["hdr"]["time"]
            want = W * T
            ratio = min(4.0, max(0.25, span / want))
            new_target = min(limit_target, target * int(ratio * 1_000_000) // 1_000_000)
            new_bits, new_target = snap(new_target)
            note = (f"RETARGET: window took {span}s vs {want}s -> target x{ratio:.2f} "
                    f"(difficulty x{1 / ratio:.2f})")
            target = new_target
        print(f"{h:>3} {'0x%08x' % bits:>10} {expected_hashes(blocks[-1]['target']):>9,} {hashes:>8,} "
              f"{rate:>9.2f} {dt:>9}  {note}")
        clock += dt
        prev = outer
    ok, p = True, bytes(32)
    for b in blocks:
        _, pow_hash = make_hasher(b["hdr"])
        ok &= b["hdr"]["prev"] == p
        ok &= int.from_bytes(pow_hash(b["hdr"]["nonce"]), "little") <= compact_to_target(b["hdr"]["bits"])
        p = b["hash"]
    print(f"\nchain re-verified from headers alone (1 double SHA-256 per block, prev links checked): {ok}")
    print(f"tip hash: {blocks[-1]['hash'][::-1].hex()}")
    print("difficulty moves with the (simulated) hashrate: when blocks come too fast the target shrinks.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["genesis", "easy"], default="genesis")
    ap.add_argument("--m", type=int, default=20, help="nonce bits confirmed by the leak (genesis mode)")
    ap.add_argument("--zero-bits", type=int, default=None, help="difficulty as expected work 2^K hashes (easy)")
    ap.add_argument("--difficulty", type=float, default=32, help="Bitcoin-style difficulty, 1 = genesis (easy)")
    ap.add_argument("--max-bits", type=int, default=MAX_BITS_DEFAULT, help="refuse expected work above 2^this")
    ap.add_argument("--sweep", action="store_true", help="mine at a range of difficulties")
    ap.add_argument("--sweep-from", type=int, default=8)
    ap.add_argument("--sweep-to", type=int, default=20)
    ap.add_argument("--sweep-step", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5, help="blocks mined per difficulty in --sweep")
    ap.add_argument("--chain", type=int, default=0, metavar="N", help="mine an N-block chain with retargeting")
    ap.add_argument("--window", type=int, default=6, help="blocks per retarget window (--chain)")
    ap.add_argument("--jump", type=float, default=4.0, help="simulated hashrate multiplier at mid-chain")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.zero_bits is not None and not (1 <= a.zero_bits <= a.max_bits):
        ap.error(f"--zero-bits must be between 1 and {a.max_bits}")
    if a.difficulty is not None and a.difficulty <= 0:
        ap.error("--difficulty must be > 0")

    if a.sweep:
        run_sweep(a, rng)
    elif a.chain:
        run_chain(a, rng)
    else:
        run_single(a, rng)


if __name__ == "__main__":
    main()
