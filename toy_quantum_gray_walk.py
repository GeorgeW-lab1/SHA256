#!/usr/bin/env python3
"""
Toy proof-of-work "leak + Gray-code skip-XOR" demo as a Qiskit circuit.
NO GROVER.  STANDALONE SIMULATION.

Modes (what counts as success)
  default        exact preimage:   sha256(salt || nonce) == target
  --pow D        proof of work:    digest has at least D leading zero bits
  --target HEX   proof of work:    digest <= HEX (as 256-bit integers)

The isomorphism with toy_skip_xor_demo.py
  classical                         quantum (this file)
  ------------------------------    --------------------------------------
  n-bit candidate integer           n-qubit register in a basis state
  LEAK: set the low m bits          X gates on the leaked qubits that are 1
  gray_walk: x ^= mask (1 bit)      one X gate per step on qubit m + ctz(i)
  hash candidate, compare           read the register, hash it, test accept()
  2^(n-m) candidates worst case     2^(n-m) - 1 X gates after the leak

The register is always a single computational-basis state: no superposition,
no entanglement, no amplitude amplification.  Each step is the same one-bit
XOR as the classical walk, so the hash count is identical to the classical
solver.  This is classical reversible computation written as a circuit; it
gives NO quantum speedup, and the leak oracle is SIMULATED.

Backends for running the X-gate walk
  statevector  real Qiskit Statevector, gate by gate (n <= 12; exponential)
  basis        applies the same X gates to the basis-state integer.  Exact for
               X-only circuits (a basis state stays a basis state), and it
               scales to n = 256.  It is a classical emulation, not Qiskit.
  auto         statevector if Qiskit is installed and n <= 12, else basis.

Limits you can now change
  --n up to 256 bits (Bitcoin's nonce field is 32), --budget caps hashes so a
  huge space stops cleanly, the walk and row display stream in O(1) memory.
  What cannot change: a target needing 2^k hashes still needs ~2^k hashes.

Difficulty 32 (--difficulty 32)
  Needs about 2^32 = 4.3 billion hashes on average (about 33 core-minutes at
  ~2M hashes/s per core, several times longer on a slow run of luck).  It uses
  the fast path: every core walks its own Gray-code sub-space (the top bits
  pick the worker), one X-flip per step.  Workers run persistently and report
  live: a progress line and a checkpoint file every --tick seconds (default 5)
  and on Ctrl-C / kill.  Stop any time and rerun the SAME command to resume.  No oracle is
  used (the referee cannot plant a winner at this scale), so m is 0.

Information barrier
  Secrets live only inside Puzzle (the "oracle side").  The solver gets
  exactly: salt, the public accept() rule, the oracle's verify(bit, value),
  and the widths n and m.  It learns the low m bits ONLY by calling verify.
  It finds a winning nonce by hashing candidates until accept() says yes.
  Only afterwards does the referee (Puzzle.check / reveal) look at the result.
  In PoW modes the oracle leaks bits of a "planted" winning nonce (chosen by
  the referee); if none can be found there is no oracle and m is forced to 0.
  Real mining has no such oracle.  (Python cannot truly hide attributes; the
  barrier is enforced by what the solver functions are passed, and checked in
  --selftest.)

Usage
  python toy_quantum_gray_walk.py                         # exact, n=10, m=4
  python toy_quantum_gray_walk.py --n 12 --pow 6 --m 4    # PoW, 6 zero bits
  python toy_quantum_gray_walk.py --n 32 --pow 20 --m 12  # 32-bit nonce
  python toy_quantum_gray_walk.py --n 32 --target 0000...
  python toy_quantum_gray_walk.py --batch 32 --n 16 --pow 8 --m 6   # 32 puzzles
  python toy_quantum_gray_walk.py --difficulty 32   # ~2^32 hashes, all cores,
                                                    # resumable (see below)
  python toy_quantum_gray_walk.py --selftest
Optional: pip install qiskit   (needed only for the statevector backend)
"""

import argparse
import hashlib
import hmac
import math
import multiprocessing as mp
import os
import queue
import random
import signal
import sys
import time

MAX_N = 256
STATEVECTOR_MAX_QUBITS = 12        # 2^n amplitudes, one evolve() per step
PLANT_ENUMERATE_MAX_N = 16         # referee counts winners exactly up to here
PLANT_SAMPLE_BUDGET = 1 << 20      # above that it samples this many nonces
DEFAULT_BUDGET = 1 << 22           # hashes before the solver stops
CIRCUIT_BUILD_MAX_STEPS = 1 << 16  # larger walks: report gate counts only


class SearchEnded(RuntimeError):
    pass


class NoWinner(SearchEnded):
    """The whole (leak-restricted) space was hashed and nothing won."""


class BudgetExhausted(SearchEnded):
    """The hash budget ran out before the space did."""


def salted_sha256(salt, value, n):
    return hashlib.sha256(salt + value.to_bytes((n + 7) // 8, "big")).digest()


def leading_zero_bits(digest):
    return 256 - int.from_bytes(digest, "big").bit_length()


def log2_hashes_to_win(target):
    """Expected hashes for a random digest to be <= target, as log2."""
    return 256 - math.log2(int.from_bytes(target, "big") + 1)


def fmt_reg(value, bits):
    """Binary for narrow registers, hex for wide ones."""
    return f"{value:0{bits}b}" if bits <= 32 else f"{value:0{(bits + 3) // 4}x}"


def fmt_count(v):
    """Exact below 10^15, else as ~2^k."""
    return f"{v:,}" if v < 10 ** 15 else f"~2^{v.bit_length() - 1}"


def human_duration(seconds):
    if seconds < 120:
        return f"{seconds:.1f} seconds"
    if seconds < 7200:
        return f"{seconds / 60:.1f} minutes"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} hours"
    days = seconds / 86400
    if days < 730:
        return f"{days:.1f} days"
    years = days / 365.25
    return f"{years:.1f} years" if years < 1e6 else f"{years:.2e} years"


# ----------------------------------------------------------------------
# Oracle side: owns the secrets.  The solver never touches this class.
# ----------------------------------------------------------------------

class Puzzle:
    """
    Public to the solver: salt, target (display), accept, n, verify.
    Referee only (after the solve): check, reveal, valid_count.
    """

    def __init__(self, n, seed, salt=b"toy-demo", pow_bits=None, target_hex=None,
                 plant=True):
        if pow_bits is not None and target_hex is not None:
            raise ValueError("use either pow_bits or target_hex, not both")
        if not 1 <= n <= MAX_N:
            raise ValueError(f"n must be 1..{MAX_N}")
        self.n, self.salt = n, salt
        self.__threshold = None
        self.__planted = None
        self.__valid = None
        self.__tags = None

        if target_hex is not None:
            t = target_hex.strip().lower()
            if len(t) != 64 or any(c not in "0123456789abcdef" for c in t):
                raise ValueError("target must be 64 hex characters (32 bytes)")
            self.target = bytes.fromhex(t)       # bytes, never str
            self.__threshold = int.from_bytes(self.target, "big")
        elif pow_bits is not None:
            if not 0 <= pow_bits <= 255:
                raise ValueError("pow_bits must be 0..255")
            self.__threshold = (1 << (256 - pow_bits)) - 1
            self.target = self.__threshold.to_bytes(32, "big")
        else:
            secret = random.Random(f"{seed}:{salt.hex()}").getrandbits(n)
            self.target = salted_sha256(salt, secret, n)
            self.__planted = secret

        self.mode = "exact" if self.__threshold is None else "pow"

        if self.mode == "pow" and plant:
            # Referee plants one winning nonce (if it can find one) for the oracle.
            rng = random.Random(f"{seed}:{salt.hex()}")
            if n <= PLANT_ENUMERATE_MAX_N:
                valid = [x for x in range(1 << n)
                         if self.accept(salted_sha256(salt, x, n))]
                self.__valid = len(valid)
                self.__planted = rng.choice(valid) if valid else None
            else:
                for _ in range(PLANT_SAMPLE_BUDGET):
                    x = rng.getrandbits(n)
                    if self.accept(salted_sha256(salt, x, n)):
                        self.__planted = x
                        break

        self.has_oracle = self.__planted is not None
        if self.has_oracle:
            self.__key = random.Random(seed).randbytes(32)
            self.__tags = [self.__tag(i, (self.__planted >> i) & 1)
                           for i in range(n)]

    def accept(self, digest):
        """Public rule: does this digest win?"""
        if self.__threshold is None:
            return digest == self.target
        return int.from_bytes(digest, "big") <= self.__threshold

    def log2_expected_winners(self):
        """log2 of the expected number of winners among 2^n random digests."""
        if self.__threshold is None:
            return self.n - 256
        return self.n + math.log2(self.__threshold + 1) - 256

    def __tag(self, bit_index, bit_value):
        return hmac.new(self.__key, f"{bit_index}:{bit_value}".encode(),
                        hashlib.sha256).digest()

    def verify(self, bit_index, bit_value):
        """The oracle: is bit `bit_index` of the (planted) nonce `bit_value`?"""
        if not self.has_oracle:
            raise RuntimeError("no oracle: no winning nonce is known here")
        return hmac.compare_digest(self.__tag(bit_index, bit_value),
                                   self.__tags[bit_index])

    def check(self, found):          # referee, after the solve
        return self.accept(salted_sha256(self.salt, found, self.n))

    def reveal(self):                # referee, after the solve
        return self.__planted

    def valid_count(self):           # referee; None = not counted (large n)
        return 1 if self.mode == "exact" else self.__valid


# ----------------------------------------------------------------------
# Solver side: sees only salt, accept, verify, n, m
# ----------------------------------------------------------------------

def leak_low_bits(verify, m):
    """Learn the low m bits through the oracle.  Returns (known, queries)."""
    known, queries = 0, 0
    for bit in range(m):
        queries += 1
        if not verify(bit, 0):
            known |= 1 << bit
    return known, queries


def gray_walk(start, free_masks):
    """Classical reference: yield start, then each value one bit flip apart."""
    x = start
    yield x
    for i in range(1, 1 << len(free_masks)):
        x ^= free_masks[(i & -i).bit_length() - 1]
        yield x


def walk_flips(n, m):
    """Lazily yield the qubit to X at each Gray step (O(1) memory)."""
    for i in range(1, 1 << (n - m)):
        yield m + (i & -i).bit_length() - 1


def x_gate_count(n, m, known):
    return bin(known).count("1") + (1 << (n - m)) - 1


def build_walk_circuit(n, m, known):
    """Whole walk as one circuit; a barrier marks each read-out point."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    for b in range(m):                      # LEAK
        if (known >> b) & 1:
            qc.x(b)
    qc.barrier()
    for q in walk_flips(n, m):              # SKIP-XOR: one X per step
        qc.x(q)
        qc.barrier()
    return qc


def read_register(sv):
    """Candidate held by a basis-state register (qubit i = bit i)."""
    idx = int(abs(sv.data).argmax())
    if abs(sv.data[idx]) < 1 - 1e-9:
        raise RuntimeError("register is not in a basis state")
    return idx


def have_qiskit():
    try:
        import qiskit  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_backend(backend, n):
    if backend == "auto":
        return "statevector" if n <= STATEVECTOR_MAX_QUBITS and have_qiskit() \
            else "basis"
    if backend == "statevector" and n > STATEVECTOR_MAX_QUBITS:
        raise ValueError(f"statevector backend supports n <= "
                         f"{STATEVECTOR_MAX_QUBITS}; use --backend basis")
    return backend


def quantum_gray_walk(n, m, known, backend="auto"):
    """Run the X-gate walk, yielding (register value, qubit just flipped)."""
    backend = resolve_backend(backend, n)
    if backend == "basis":
        state = known                       # LEAK: X on the known 1-bits
        yield state, None
        for q in walk_flips(n, m):          # SKIP-XOR: one X per step
            state ^= 1 << q
            yield state, q
        return

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    sv = Statevector.from_label("0" * n)
    prep = QuantumCircuit(n)
    for b in range(m):
        if (known >> b) & 1:
            prep.x(b)
    sv = sv.evolve(prep)
    yield read_register(sv), None
    for q in walk_flips(n, m):
        step = QuantumCircuit(n)
        step.x(q)
        sv = sv.evolve(step)
        yield read_register(sv), q


def solve_quantum(salt, accept, verify, n, m, on_step=None,
                  backend="auto", budget=None):
    """
    Returns (found, hashes, oracle_queries, known_low_bits).
    Raises NoWinner (space exhausted) or BudgetExhausted.
    on_step(step, flipped_qubit, candidate, digest, matched) is optional.
    """
    m = max(0, min(m, n))
    known, queries = leak_low_bits(verify, m)
    hashes = 0
    for cand, q in quantum_gray_walk(n, m, known, backend):
        if budget is not None and hashes >= budget:
            raise BudgetExhausted(f"stopped after {hashes} hashes")
        digest = salted_sha256(salt, cand, n)
        matched = accept(digest)
        if on_step:
            on_step(hashes, q, cand, digest, matched)
        hashes += 1
        if matched:
            return cand, hashes, queries, known
    raise NoWinner("no winning nonce in the searched space")


def solve_classical(salt, accept, verify, n, m, budget=None):
    m = max(0, min(m, n))
    known, queries = leak_low_bits(verify, m)
    hashes = 0
    for cand in gray_walk(known, [1 << b for b in range(m, n)]) \
            if n - m <= 24 else _lazy_gray(known, n, m):
        if budget is not None and hashes >= budget:
            raise BudgetExhausted(f"stopped after {hashes} hashes")
        hashes += 1
        if accept(salted_sha256(salt, cand, n)):
            return cand, hashes, queries, known
    raise NoWinner("no winning nonce in the searched space")


def _lazy_gray(known, n, m):
    x = known
    yield x
    for q in walk_flips(n, m):
        x ^= 1 << q
        yield x


# ----------------------------------------------------------------------
# Streaming display
# ----------------------------------------------------------------------

class Recorder:
    """Keeps only the rows needed for display plus best-so-far (O(1) memory)."""

    def __init__(self, rows_limit):
        self.limit = rows_limit            # 0 = keep everything
        self.head, self.last = [], None
        self.count = 0
        self.best_cand, self.best_lz = None, -1

    def __call__(self, step, q, cand, digest, hit):
        row = (step, q, cand, digest, hit)
        self.count += 1
        self.last = row
        if self.limit == 0 or len(self.head) < self.limit - 1:
            self.head.append(row)
        z = leading_zero_bits(digest)
        if z > self.best_lz:
            self.best_cand, self.best_lz = cand, z

    def print(self, n):
        w = len(fmt_reg(0, n))
        print(f"{'step':>6} {'X on':>5} {'register':>{w}} {'lz':>4}  "
              "sha256(salt || candidate)")

        def line(r):
            step, q, cand, digest, hit = r
            flip = "leak" if q is None else f"q{q}"
            print(f"{step:>6} {flip:>5} {fmt_reg(cand, n)} "
                  f"{leading_zero_bits(digest):>4}  "
                  f"{digest.hex()}{'  <-- MATCH' if hit else ''}")

        for r in self.head:
            line(r)
        if self.last is not None and self.count > len(self.head):
            hidden = self.count - len(self.head) - 1
            if hidden > 0:
                print(f"{'...':>6}   ({hidden:,} rows hidden; --rows 0 for all)")
            line(self.last)
        print()


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Fast, parallel, resumable PoW walk (basis backend only)
# ----------------------------------------------------------------------

def gray_at(step):
    """Reflected Gray code of a step index: where the walk is at `step`."""
    return step ^ (step >> 1)


def _pow_worker(wid, salt, target, n, m, span, start, first_step, budget,
                counters, steps, stop, out):
    """
    Gray-walk the free bits m..span-1 of its own sub-space (the bits above
    `span` hold the worker id), one X per step, hashing each candidate.
    Invariant: `cand` is the candidate at step `i`, not yet hashed.
    Progress (hashes done, next step) is published every 16,384 hashes.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # the parent handles Ctrl-C
    signal.signal(signal.SIGTERM, signal.SIG_DFL)    # parent's terminate() kills us
    parent = os.getppid()
    nbytes = (n + 7) // 8
    base = hashlib.sha256(salt)
    total_steps = 1 << (span - m)
    i = first_step
    cand = start ^ (gray_at(i) << m)
    done = 0
    while True:
        h = base.copy()
        h.update(cand.to_bytes(nbytes, "big"))
        done += 1
        if h.digest() <= target:
            counters[wid], steps[wid] = done, i
            out.put((wid, cand, done, i, "found"))
            return
        i += 1
        if i >= total_steps:
            counters[wid], steps[wid] = done, i
            out.put((wid, None, done, i, "space"))
            return
        if budget and done >= budget:
            counters[wid], steps[wid] = done, i
            out.put((wid, None, done, i, "budget"))
            return
        if not done & 0x3FFF:
            counters[wid], steps[wid] = done, i
            if stop.is_set() or os.getppid() != parent:   # parent gone: exit
                return
        cand ^= 1 << (m + (i & -i).bit_length() - 1)     # the one-bit XOR


def parallel_pow_search(salt, target, n, m, known, workers, budget=None,
                        first_step=0, on_tick=None, tick_seconds=5.0):
    """
    Returns dict: status ('found'|'space'|'budget'|'interrupted'), nonce,
    hashes (approx), worker, step, next_step (safe resume point: every worker
    has hashed everything below it).  Workers split the top log2(workers) bits
    and run persistently; on_tick(hashes, next_step) is called every
    `tick_seconds` while they work.
    """
    b = workers.bit_length() - 1
    if workers != 1 << b:
        raise ValueError("workers must be a power of two")
    span = n - b
    if span < m or span < 1:
        raise ValueError("too many workers for this n and m")
    counters = mp.Array("Q", workers, lock=False)
    steps = mp.Array("Q", workers, lock=False)
    for w in range(workers):
        steps[w] = first_step
    stop, out = mp.Event(), mp.Queue()
    per = None if not budget else max(1, budget // workers)
    procs = [mp.Process(target=_pow_worker,
                        args=(w, salt, target, n, m, span,
                              known | (w << span), first_step, per,
                              counters, steps, stop, out), daemon=True)
             for w in range(workers)]
    return _run_workers(procs, out, stop, counters, steps, workers, on_tick,
                        tick_seconds)


def _run_workers(procs, out, stop, counters, steps, workers, on_tick,
                 tick_seconds):
    for pr in procs:
        pr.start()
    results, found = [], None
    last_tick = time.perf_counter()
    interrupted = False
    try:
        poll = max(0.01, min(0.25, tick_seconds / 2))
        while len(results) < workers and found is None:
            try:
                r = out.get(timeout=poll)
                results.append(r)
                if r[4] == "found":
                    found = r
            except queue.Empty:
                pass
            now = time.perf_counter()
            if on_tick and found is None and now - last_tick >= tick_seconds:
                last_tick = now
                on_tick(sum(counters), min(steps))
    except KeyboardInterrupt:
        interrupted = True
    finally:
        stop.set()
        for pr in procs:
            pr.terminate()
        for pr in procs:
            pr.join()
    hashes = sum(counters)
    if found:
        return {"status": "found", "nonce": found[1], "hashes": hashes,
                "worker": found[0], "step": found[3], "next_step": None}
    if interrupted:
        return {"status": "interrupted", "nonce": None, "hashes": hashes,
                "worker": None, "step": None, "next_step": min(steps)}
    reasons = {r[4] for r in results}
    status = "budget" if "budget" in reasons else "space"
    return {"status": status, "nonce": None, "hashes": hashes, "worker": None,
            "step": None, "next_step": min(r[3] for r in results)}


def measure_rate(salt, n, count=200_000):
    """Quick single-core hash-rate probe for ETA estimates."""
    base = hashlib.sha256(salt)
    nbytes = (n + 7) // 8
    t0 = time.perf_counter()
    for c in range(count):
        h = base.copy()
        h.update(c.to_bytes(nbytes, "big"))
        h.digest()
    return count / (time.perf_counter() - t0)


def load_checkpoint(path):
    import json
    try:
        with open(path) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def save_checkpoint(path, data):
    import json
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def cmd_fast(args, puzzle, m, workers):
    n = args.n
    known, queries = leak_low_bits(puzzle.verify, m) if m else (0, 0)
    lg = log2_hashes_to_win(puzzle.target)
    b = workers.bit_length() - 1
    budget = args.budget if args.budget > 0 else None
    ident = {"salt": puzzle.salt.hex(), "n": n, "m": m, "workers": workers,
             "target": puzzle.target.hex()}

    # Checkpoint: resume an interrupted run, or report a finished one.
    first_step, prev_hashes, ck = args.resume_step, 0, None
    if args.checkpoint:
        ck = load_checkpoint(args.checkpoint)
        if ck:
            if ck.get("ident") != ident:
                print(f"checkpoint {args.checkpoint} belongs to different "
                      "parameters; delete it or choose another --checkpoint")
                return 1
            if ck.get("found") is not None:
                nonce = ck["found"]
                dig = salted_sha256(puzzle.salt, nonce, n)
                ok = puzzle.check(nonce)
                print(f"Checkpoint already holds a winner for these parameters:")
                print(f"  winning nonce               {nonce}  (0x{nonce:x})")
                print(f"  winning hash                {dig.hex()}")
                print(f"  referee check               {'valid' if ok else 'INVALID'}")
                return 0 if ok else 1
            if not args.resume_step:
                first_step = ck["next_step"]
            prev_hashes = ck.get("hashes", 0)

    rate1 = measure_rate(puzzle.salt, n)
    eta = 2.0 ** lg / (rate1 * workers)
    print(f"Mode: proof of work, fast path: {workers} worker(s), basis backend "
          f"(X-gate walk, no Qiskit).\n  A nonce wins if sha256(salt || nonce) <= "
          f"target ({leading_zero_bits(puzzle.target)} leading zero bits).")
    print(f"  expected hashes to win      about 2^{lg:.1f} = {2 ** lg:,.0f}")
    print(f"  measured rate               {rate1:,.0f} hashes/s per core "
          f"x {workers} worker(s)")
    print(f"  estimated time              ~{human_duration(eta)} on average "
          f"(median ~{human_duration(eta * 0.693)}; can run several times longer)")
    print(f"  oracle                      "
          + (f"leaks {m} bits ({queries} queries)" if m else "none, m=0"))
    print(f"  walk                        top {b} bit(s) split across workers, "
          f"each walks {n - b - m} free bits"
          + (f", resuming at step {first_step:,}" if first_step else ""))
    if args.checkpoint:
        print(f"  checkpoint                  {args.checkpoint} "
              f"(saved every {args.tick:g}s and on Ctrl-C; rerun the same "
              "command to resume)")
    print()

    # `kill` / closing the terminal should checkpoint and stop, like Ctrl-C.
    def _term(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _term)
    except (ValueError, OSError):
        pass
    t0 = time.perf_counter()

    def save(found=None, next_step=None, total=0):
        if args.checkpoint:
            save_checkpoint(args.checkpoint, {
                "ident": ident, "found": found, "next_step": next_step,
                "hashes": total})

    def on_tick(run_hashes, next_step):
        el = time.perf_counter() - t0
        total = prev_hashes + run_hashes
        save(None, next_step, total)
        print(f"  [{el:7.0f}s] {total:,} hashes  {run_hashes / el:,.0f}/s  "
              f"{100 * total / 2.0 ** lg:.1f}% of expected  "
              f"(step {next_step:,})", flush=True)

    res = parallel_pow_search(
        puzzle.salt, puzzle.target, n, m, known, workers, budget=budget,
        first_step=first_step, on_tick=on_tick, tick_seconds=args.tick)
    this_run = res["hashes"]
    elapsed = time.perf_counter() - t0
    rate = this_run / elapsed if elapsed > 0 else float("inf")
    total = prev_hashes + this_run

    if res["status"] == "found":
        save(res["nonce"], res["step"], total)
        nonce = res["nonce"]
        dig = salted_sha256(puzzle.salt, nonce, n)
        ok = puzzle.check(nonce)
        print(f"\n  RESULT                      WINNER FOUND")
        print(f"  winning nonce               {nonce}  (0x{nonce:x})")
        print(f"  winning hash                {dig.hex()}")
        print(f"  leading zero bits           {leading_zero_bits(dig)}")
        print(f"  target                      {puzzle.target.hex()}")
        print(f"  found by worker {res['worker']} at Gray step {res['step']:,}")
        print(f"  referee check               {'valid' if ok else 'INVALID'}")
        print(f"  hashes this run (approx)    {this_run:,}")
        print(f"  hashes all runs (approx)    {total:,}")
        print(f"  hash rate                   {rate:,.0f} hashes/s")
        print(f"  elapsed this run            {human_duration(elapsed)}")
        print("\nOne X-gate flip per step, no superposition, no speedup.")
        return 0 if ok else 1

    if res["status"] in ("budget", "interrupted"):
        save(None, res["next_step"], total)
    label = {"budget": "BUDGET REACHED", "interrupted": "INTERRUPTED (Ctrl-C)",
             "space": "SUB-SPACE EXHAUSTED WITHOUT A WINNER"}[res["status"]]
    print(f"\n  RESULT                      {label}")
    print(f"  hashes this run             {this_run:,}  ({rate:,.0f}/s)")
    if res["status"] in ("budget", "interrupted"):
        print(f"  next step                   {res['next_step']:,}")
        print("  resume                      rerun the same command"
              if args.checkpoint else
              f"  resume                      add --resume-step {res['next_step']}")
        return 130 if res["status"] == "interrupted" else 2
    return 1


def cmd_single(args):
    n = args.n
    # The fast path with m=0 needs no oracle, so skip the referee's (silent,
    # ~3 s) search for a nonce to plant.
    plant = not (args.workers is not None and args.m == 0)
    puzzle = Puzzle(n, args.seed, salt=args.salt.encode(),
                    pow_bits=args.pow, target_hex=args.target, plant=plant)
    m = max(0, min(args.m, n)) if puzzle.has_oracle else 0
    if args.workers is not None:
        return cmd_fast(args, puzzle, m, args.workers)
    backend = resolve_backend(args.backend, n)
    budget = args.budget if args.budget > 0 else None

    if puzzle.mode == "exact":
        print("Mode: exact preimage.  Solver is given: salt, target, oracle, n, m "
              "- NOT the secret.\n")
    else:
        print(f"Mode: proof of work.  A nonce wins if sha256(salt || nonce) <= "
              f"target\n  (target has {leading_zero_bits(puzzle.target)} leading "
              f"zero bits).  Solver is given: salt, target, oracle, n, m.\n")
    print(f"target = {puzzle.target.hex()}\n")

    rec = Recorder(args.rows)
    t0 = time.perf_counter()
    outcome, found, hashes, queries, known = "found", None, 0, 0, 0
    try:
        found, hashes, queries, known = solve_quantum(
            puzzle.salt, puzzle.accept, puzzle.verify, n, m, on_step=rec,
            backend=backend, budget=budget)
    except NoWinner:
        outcome, hashes = "nowinner", rec.count
    except BudgetExhausted:
        outcome, hashes = "budget", rec.count
    elapsed = time.perf_counter() - t0
    rate = hashes / elapsed if elapsed > 0 else float("inf")

    rec.print(n)

    print(f"Quantum Gray walk: n={n} qubits, m={m} bits leaked, "
          f"backend={backend} (SIMULATED)")
    if not puzzle.has_oracle:
        print("  oracle                      none (no winning nonce could be found "
              "by the referee)")

    if outcome != "found":
        print(f"  RESULT                      "
              + (f"NO WINNER among all {hashes:,} candidates (2^{n - m})"
                 if outcome == "nowinner" else
                 f"BUDGET EXHAUSTED after {hashes:,} hashes (space is 2^{n - m}); "
                 f"raise --budget"))
        print(f"  best candidate              {fmt_reg(rec.best_cand, n)} with "
              f"{rec.best_lz} leading zero bits")
        print(f"  hash rate                   {rate:,.0f} hashes/s")
        if puzzle.mode == "pow":
            lg = log2_hashes_to_win(puzzle.target)
            print(f"  hashes this target needs    about 2^{lg:.1f} (expected, "
                  f"any order)")
            print(f"  nonce width it would need   at least {math.ceil(lg)} bits "
                  f"(you have n={n})")
            print(f"  time at this hash rate      "
                  f"{human_duration(2.0 ** lg / rate)}")
        print(f"  expected winners in 2^{n}    about 2^"
              f"{puzzle.log2_expected_winners():.1f}")
        print(f"  elapsed                     {elapsed:.3f}s")
        print("\nThe Gray walk changes the ORDER and the cost per step, not how "
              "many hashes a target\nneeds: 2^k expected hashes stays 2^k.")
        vc = puzzle.valid_count()
        if outcome == "budget":
            return 2
        return 0 if vc == 0 else 1

    steps = 1 << (n - m)
    xg = x_gate_count(n, m, known)
    circuit_line = f"{n} qubits, X gates = {fmt_count(xg)} (counted, not built)"
    if steps <= CIRCUIT_BUILD_MAX_STEPS and have_qiskit():
        qc = build_walk_circuit(n, m, known)
        circuit_line = (f"{qc.num_qubits} qubits, "
                        f"X gates = {qc.count_ops().get('x', 0):,}, "
                        f"depth {qc.depth()}")
    cfound, chashes, _, _ = solve_classical(
        puzzle.salt, puzzle.accept, puzzle.verify, n, m)
    ok = puzzle.check(found) and puzzle.check(cfound)

    fdig = salted_sha256(puzzle.salt, found, n)
    print(f"  bits learned from oracle    {fmt_reg(known, m)}  ({queries} queries)"
          if m else "  bits learned from oracle    none (0 queries)")
    print(f"  free qubits walked          {n - m}")
    print(f"  worst case candidates       2^{n - m} = {fmt_count(steps)}")
    print(f"  winning nonce               {found}  "
          f"({leading_zero_bits(fdig)} leading zero bits)")
    print(f"  winning hash                {fdig.hex()}")
    extra = ""
    if puzzle.mode == "pow":
        vc = puzzle.valid_count()
        extra = (f"planted nonce = {puzzle.reveal()}, "
                 + (f"{vc} winners exist in 2^{n}; " if vc is not None
                    else "winner count not enumerated at this n; "))
    elif puzzle.reveal() is not None:
        extra = f"secret = {puzzle.reveal()}; "
    print(f"  referee check (post-solve)  {extra}"
          f"{'valid' if ok else 'INVALID'}")
    print(f"  hashes (quantum walk)       {hashes:,}")
    print(f"  hashes (classical walk)     {chashes:,}  "
          f"({'identical' if chashes == hashes else 'DIFFERENT'})")
    print(f"  circuit                     {circuit_line}")
    print(f"  hash rate                   {rate:,.0f} hashes/s")
    print(f"  elapsed                     {elapsed:.3f}s")
    print("\nThis is the classical algorithm as a circuit: one X per Gray step, "
          "no superposition,\nno speedup, and the leak oracle is simulated.")
    return 0 if ok else 1


def run_batch(count, n, m, seed, salt_text, pow_bits=None, target_hex=None,
              backend="auto", budget=None):
    """
    Solve `count` independent puzzles (own seed and salt each).  Returns a list
    of result dicts.  Each solve sees only its own salt, accept rule, oracle.
    """
    results = []
    for i in range(count):
        pz = Puzzle(n, seed + i, salt=f"{salt_text}-{i}".encode(),
                    pow_bits=pow_bits, target_hex=target_hex)
        mm = max(0, min(m, n)) if pz.has_oracle else 0
        t0 = time.perf_counter()
        res = {"i": i, "m": mm, "target": pz.target, "found": None,
               "hashes": 0, "queries": 0, "digest": None, "ok": False,
               "status": "found"}
        seen = [0]

        def count_steps(step, q, cand, digest, hit, seen=seen):
            seen[0] += 1

        try:
            found, hashes, queries, _ = solve_quantum(
                pz.salt, pz.accept, pz.verify, n, mm, on_step=count_steps,
                backend=backend, budget=budget)
            res.update(found=found, hashes=hashes, queries=queries,
                       digest=salted_sha256(pz.salt, found, n),
                       ok=pz.check(found))
        except NoWinner:
            res.update(status="no winner", hashes=seen[0])
        except BudgetExhausted:
            res.update(status="budget", hashes=seen[0])
        res["seconds"] = time.perf_counter() - t0
        results.append(res)
    return results


def cmd_batch(args):
    n = args.n
    backend = resolve_backend(args.backend, n)
    budget = args.budget if args.budget > 0 else None
    mode = ("exact preimage" if args.pow is None and args.target is None
            else "proof of work")
    print(f"Batch: {args.batch} independent puzzles, mode={mode}, n={n}, "
          f"m={args.m}, backend={backend} (leak oracle SIMULATED)\n")

    t0 = time.perf_counter()
    results = run_batch(args.batch, n, args.m, args.seed, args.salt,
                        pow_bits=args.pow, target_hex=args.target,
                        backend=backend, budget=budget)
    elapsed = time.perf_counter() - t0

    def nonce_text(v):
        return str(v) if n <= 64 else f"{v:x}"[:16] + "..."

    print(f"{'#':>3} {'m':>3} {'hashes':>10} {'nonce':>20} {'lz':>3}  "
          f"winning sha256(salt || nonce)")
    for r in results:
        if r["found"] is None:
            print(f"{r['i']:>3} {r['m']:>3} {r['hashes']:>10,} {'-':>20} {'-':>3}  "
                  f"({r['status']})")
            continue
        print(f"{r['i']:>3} {r['m']:>3} {r['hashes']:>10,} "
              f"{nonce_text(r['found']):>20} "
              f"{leading_zero_bits(r['digest']):>3}  {r['digest'].hex()}"
              f"{'' if r['ok'] else '  INVALID'}")

    solved = [r for r in results if r["found"] is not None and r["ok"]]
    digests = {r["digest"] for r in solved}
    total = sum(r["hashes"] for r in results)
    print(f"\n  solved                      {len(solved)} / {len(results)}")
    print(f"  distinct winning hashes     {len(digests)}")
    print(f"  total hashes                {total:,}")
    print(f"  oracle queries              {sum(r['queries'] for r in results):,}")
    print(f"  elapsed                     {elapsed:.3f}s  "
          f"({total / elapsed:,.0f} hashes/s)" if elapsed > 0 else "")
    print("\nEach puzzle has its own salt and seed; each solve sees only its own "
          "salt, rule and oracle.\nSame classical-in-a-circuit walk as before: no "
          "speedup, simulated leak.")
    return 0 if len(solved) == len(results) else 1


def cmd_selftest():
    failures = 0

    def check(name, cond):
        nonlocal failures
        print(f"{'PASS' if cond else 'FAIL'}: {name}")
        failures += 0 if cond else 1

    # Gate plan (no qiskit needed).
    n, m = 9, 3
    flips = list(walk_flips(n, m))
    check("one X per step, 2^(n-m)-1 steps", len(flips) == (1 << (n - m)) - 1)
    check("flips only touch free qubits", all(m <= q < n for q in flips))
    x, seen = 0b101, set()
    for q in [None] + flips:
        if q is not None:
            x ^= 1 << q
        seen.add(x)
    check("plan visits every candidate once", len(seen) == 1 << (n - m))
    classical = list(gray_walk(0b101, [1 << b for b in range(m, n)]))
    check("basis backend == classical gray_walk",
          [c for c, _ in quantum_gray_walk(n, m, 0b101, "basis")] == classical)
    check("walk_flips is lazy (n=256 costs no memory)",
          next(walk_flips(256, 0)) == 0)
    check("X gate count formula",
          x_gate_count(9, 3, 0b101) == len(flips) + 2)

    # Exact mode + information barrier (no qiskit needed).
    for n_, m_ in [(10, 0), (10, 5), (12, 12), (20, 12)]:
        pz = Puzzle(n_, 3)
        calls = []

        def spy(bit, val, pz=pz, calls=calls):
            calls.append(bit)
            return pz.verify(bit, val)

        f, h, q, known = solve_classical(pz.salt, pz.accept, spy, n_, m_)
        check(f"exact: solver recovers secret (n={n_}, m={m_})",
              pz.check(f) and f == pz.reveal() and h <= 1 << (n_ - m_))
        check(f"exact: queried only bits 0..m-1, once each (n={n_}, m={m_})",
              calls == list(range(m_)) and q == m_)
        check(f"exact: learned bits equal oracle answers (n={n_}, m={m_})",
              known == pz.reveal() & ((1 << m_) - 1))

    def must_not_call(bit, val):
        raise AssertionError("oracle called")

    pz = Puzzle(10, 3)
    f, _, q, _ = solve_classical(pz.salt, pz.accept, must_not_call, 10, 0)
    check("exact m=0: finds secret without calling the oracle", pz.check(f) and q == 0)

    pz = Puzzle(10, 3)
    try:
        solve_classical(pz.salt, pz.accept, lambda b, v: True, 10, 10)
        trusted = False
    except NoWinner:
        trusted = True
    check("solver relies solely on oracle answers (lying oracle -> no win)", trusted)

    # PoW mode.
    pz = Puzzle(12, 4, pow_bits=6)
    check("pow: target is 32 bytes with 6 leading zero bits",
          isinstance(pz.target, bytes) and len(pz.target) == 32
          and leading_zero_bits(pz.target) == 6)
    check("pow: accept is digest <= target",
          pz.accept(pz.target) and not pz.accept(
              (int.from_bytes(pz.target, "big") + 1).to_bytes(32, "big")))
    check("pow: some winner exists and oracle available",
          pz.valid_count() > 0 and pz.has_oracle and pz.check(pz.reveal()))
    for m_ in [0, 4, 8]:
        calls = []

        def spy2(bit, val, calls=calls):
            calls.append(bit)
            return pz.verify(bit, val)

        f, h, q, known = solve_classical(pz.salt, pz.accept, spy2, 12, m_)
        dig = salted_sha256(pz.salt, f, 12)
        check(f"pow: winner has >= 6 leading zero bits (m={m_})",
              leading_zero_bits(dig) >= 6 and pz.check(f))
        check(f"pow: hashes <= 2^(n-m) and queries == m (m={m_})",
              h <= 1 << (12 - m_) and q == m_ and calls == list(range(m_)))
        check(f"pow: learned bits equal planted nonce bits (m={m_})",
              known == pz.reveal() & ((1 << m_) - 1))

    # Large n: 32-bit nonce, sampled planting, basis backend, budget.
    big = Puzzle(32, 2, pow_bits=10)
    check("n=32 pow: referee plants a winner by sampling", big.has_oracle
          and big.valid_count() is None and big.check(big.reveal()))
    f, h, q, known = solve_quantum(big.salt, big.accept, big.verify, 32, 22,
                                   backend="basis")
    check("n=32 pow: m=22 leaked, walks <= 2^10 and wins",
          big.check(f) and h <= 1 << 10 and known == big.reveal() & ((1 << 22) - 1))

    # Fast parallel path must agree with the sequential Gray walk.
    check("gray_at(i) ^ gray_at(i-1) is one bit (ctz(i))",
          all(gray_at(i) ^ gray_at(i - 1) == 1 << ((i & -i).bit_length() - 1)
              for i in range(1, 4096)))
    pzf = Puzzle(16, 9, pow_bits=9)
    f_seq, h_seq, _, _ = solve_classical(pzf.salt, pzf.accept,
                                         must_not_call, 16, 0) \
        if not pzf.has_oracle else (None, None, None, None)
    if f_seq is None:
        f_seq, h_seq, _, _ = solve_classical(pzf.salt, pzf.accept,
                                             lambda b, v: pzf.verify(b, v), 16, 0)
    r1 = parallel_pow_search(pzf.salt, pzf.target, 16, 0, 0, 1)
    check("fast path (1 worker) finds the same winner at the same step as "
          "the sequential Gray walk",
          r1["status"] == "found" and r1["nonce"] == f_seq
          and r1["step"] + 1 == h_seq)
    r2 = parallel_pow_search(pzf.salt, pzf.target, 16, 0, 0, 2)
    check("fast path (2 workers) finds a valid winner",
          r2["status"] == "found" and pzf.check(r2["nonce"]))
    r3 = parallel_pow_search(pzf.salt, pzf.target, 16, 0, 0, 1,
                             first_step=r1["step"])
    check("resuming exactly at the winning step re-finds it",
          r3["nonce"] == r1["nonce"] and r3["step"] == r1["step"])
    r4 = parallel_pow_search(pzf.salt, pzf.target, 16, 0, 0, 1,
                             first_step=r1["step"] + 1)
    check("resuming after the winning step does not return it",
          r4["nonce"] != r1["nonce"])
    ext2 = Puzzle(12, 1, target_hex="00000000000000000000657059b7bc67df704951"
                  "dfc9113cbe19fe20b3ff3dee")
    rb = parallel_pow_search(ext2.salt, ext2.target, 12, 0, 0, 1, budget=100,
                             first_step=0)
    check("fast path budget stops and reports the next step",
          rb["status"] == "budget" and rb["next_step"] == 100)
    rb2 = parallel_pow_search(ext2.salt, ext2.target, 12, 0, 0, 1, budget=100,
                              first_step=rb["next_step"])
    check("budget chunks tile the walk without gaps (100..200)",
          rb2["status"] == "budget" and rb2["next_step"] == 200)

    # CLI: --difficulty preset and checkpoint/resume (small sizes only).
    import json
    import subprocess
    import tempfile
    me = os.path.abspath(__file__)

    def run_cli(*a):
        r = subprocess.run([sys.executable, me, *a], capture_output=True,
                           text=True, timeout=120)
        nonce = None
        for ln in r.stdout.splitlines():
            if ln.strip().startswith("winning nonce"):
                nonce = int(ln.split()[2])
        return r.returncode, nonce, r.stdout

    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "d12.json")
        rc, nonce_d, out = run_cli("--difficulty", "12", "--checkpoint", ck,
                                   "--workers", "1")
        check("--difficulty 12 sets n=20, no budget cap, finds a valid winner",
              rc == 0 and nonce_d is not None and "valid" in out
              and "WINNER FOUND" in out)
        saved = json.load(open(ck))
        check("checkpoint records the found nonce", saved.get("found") == nonce_d)
        rc, nonce_again, out = run_cli("--difficulty", "12", "--checkpoint", ck,
                                       "--workers", "1")
        check("rerun with a finished checkpoint re-reports the same winner",
              rc == 0 and nonce_again == nonce_d and "Checkpoint already" in out)

        ck2 = os.path.join(td, "resume.json")
        base = ["--pow", "14", "--n", "24", "--workers", "1",
                "--checkpoint", ck2]
        rc1, _, _ = run_cli(*base, "--budget", "100")
        st = json.load(open(ck2))
        check("budget run stops with exit 2 and saves next_step=100",
              rc1 == 2 and st["next_step"] == 100 and st["found"] is None)
        rc2, resumed, _ = run_cli(*base, "--budget", "0")
        rc3, fresh, _ = run_cli("--pow", "14", "--n", "24", "--workers", "1",
                                "--budget", "0")
        check("checkpoint-resumed run finds the same winner as an uninterrupted one",
              rc2 == 0 and rc3 == 0 and resumed == fresh and resumed is not None)
        bad = ["--pow", "13", "--n", "24", "--workers", "1", "--checkpoint", ck2]
        rc4, _, out4 = run_cli(*bad)
        check("checkpoint from other parameters is refused", rc4 == 1
              and "different parameters" in out4)
    ticks = []
    ext3 = Puzzle(24, 1, target_hex="00000000000000000000657059b7bc67df704951"
                  "dfc9113cbe19fe20b3ff3dee", plant=False)
    rt = parallel_pow_search(ext3.salt, ext3.target, 24, 0, 0, 1,
                             budget=1_500_000, on_tick=lambda h, st:
                             ticks.append((h, st)), tick_seconds=0.05)
    check("live ticks arrive during a run and only move forward",
          len(ticks) >= 2 and all(b[0] >= a[0] and b[1] >= a[1]
                                  for a, b in zip(ticks, ticks[1:])))
    check("tick next_step never exceeds the final resume point",
          all(st <= rt["next_step"] for _, st in ticks)
          and rt["next_step"] == 1_500_000)

    if os.name == "posix":
        with tempfile.TemporaryDirectory() as td:
            ck3 = os.path.join(td, "sigint.json")
            args3 = ["--pow", "34", "--n", "42", "--workers", "1", "--m", "0",
                     "--salt", "sigint-test", "--tick", "0.2",
                     "--checkpoint", ck3]
            proc = subprocess.Popen([sys.executable, me, *args3],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True)
            time.sleep(2.5)
            proc.send_signal(signal.SIGINT)
            try:
                out3, err3 = proc.communicate(timeout=20)
                finished = True
            except subprocess.TimeoutExpired:
                proc.kill()
                out3, err3, finished = "", "", False
            check("Ctrl-C stops the run within seconds with exit 130",
                  finished and proc.returncode == 130
                  and "INTERRUPTED" in out3 and "Traceback" not in err3)
            st3 = json.load(open(ck3))
            check("Ctrl-C saved a checkpoint past step 0",
                  st3["next_step"] > 0 and st3["found"] is None)
            rc6, _, _ = run_cli(*args3, "--budget", "1000")
            st4 = json.load(open(ck3))
            check("resuming after Ctrl-C continues from the saved step exactly",
                  rc6 == 2 and st4["next_step"] == st3["next_step"] + 1000)

    rc5 = subprocess.run([sys.executable, me, "--difficulty", "49"],
                         capture_output=True, text=True).returncode
    check("--difficulty above 48 is rejected", rc5 == 2)

    # Batch of independent puzzles.
    res = run_batch(8, 12, 4, 100, "batch", pow_bits=5, backend="basis")
    check("batch: all 8 puzzles solved and valid",
          all(r["found"] is not None and r["ok"] for r in res))
    check("batch: 8 distinct winning hashes",
          len({r["digest"] for r in res}) == 8)
    check("batch: distinct targets/salts per puzzle (exact mode)",
          len({r["target"] for r in run_batch(8, 12, 4, 100, "batch",
                                              backend="basis")}) == 8)
    check("batch: queries == m per puzzle and hashes <= 2^(n-m)",
          all(r["queries"] == r["m"] == 4 and r["hashes"] <= 1 << 8 for r in res))

    # Your external target: a PoW threshold no 2^n space can meet.
    T = "00000000000000000000657059b7bc67df704951dfc9113cbe19fe20b3ff3dee"
    ext = Puzzle(10, 1, target_hex=T)
    check("target hex becomes 32 bytes and round-trips",
          isinstance(ext.target, bytes) and ext.target.hex() == T)
    check("target has 81 leading zero bits", leading_zero_bits(ext.target) == 81)
    check("target needs about 2^81.3 hashes",
          abs(log2_hashes_to_win(ext.target) - 81.3) < 0.1)
    check("target: no winner in 2^10 and no oracle",
          ext.valid_count() == 0 and not ext.has_oracle)
    try:
        solve_classical(ext.salt, ext.accept, must_not_call, 10, 0)
        nf = False
    except NoWinner:
        nf = True
    check("target: solver finds no winner without calling any oracle", nf)
    try:
        solve_classical(ext.salt, ext.accept, must_not_call, 10, 0, budget=5)
        bx = False
    except BudgetExhausted:
        bx = True
    check("classical budget=5 raises BudgetExhausted", bx)
    seen_steps = []
    try:
        solve_quantum(ext.salt, ext.accept, must_not_call, 10, 0, backend="basis",
                      budget=5, on_step=lambda *r: seen_steps.append(r[0]))
        bq = False
    except BudgetExhausted:
        bq = True
    check("quantum walk budget=5 stops after exactly 5 hashes",
          bq and seen_steps == [0, 1, 2, 3, 4])
    for bad in ["abc", "z" * 64, T[:-1]]:
        try:
            Puzzle(10, 1, target_hex=bad)
            rejected = False
        except ValueError:
            rejected = True
        check(f"bad target rejected ({bad[:6]}...)", rejected)
    check("human_duration formats", human_duration(30) == "30.0 seconds"
          and "years" in human_duration(1e12))

    # Quantum execution (needs qiskit).
    if not have_qiskit():
        print("SKIP: qiskit not installed; statevector checks not run")
    else:
        for label, mk in [("exact", lambda n_: Puzzle(n_, 5)),
                          ("pow", lambda n_: Puzzle(n_, 5, pow_bits=5))]:
            for n_, m_ in [(8, 0), (8, 4), (10, 6)]:
                pz = mk(n_)
                f, h, q, known = solve_quantum(pz.salt, pz.accept, pz.verify,
                                               n_, m_, backend="statevector")
                cseq = list(gray_walk(known, [1 << b for b in range(m_, n_)]))
                qseq = [c for c, _ in quantum_gray_walk(n_, m_, known, "statevector")]
                bseq = [c for c, _ in quantum_gray_walk(n_, m_, known, "basis")]
                check(f"{label}: statevector == classical gray_walk "
                      f"(n={n_}, m={m_})", qseq == cseq)
                check(f"{label}: statevector == basis backend (n={n_}, m={m_})",
                      qseq == bseq)
                check(f"{label}: quantum walk finds a valid nonce (n={n_}, m={m_})",
                      pz.check(f) and h <= 1 << (n_ - m_))
                ops = build_walk_circuit(n_, m_, known).count_ops()
                check(f"{label}: X count = formula (n={n_}, m={m_})",
                      ops.get("x", 0) == x_gate_count(n_, m_, known))

    print("\nAll self-tests passed." if not failures
          else f"\n{failures} test(s) FAILED.")
    return 1 if failures else 0


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)   # show output live when piped
    except AttributeError:
        pass
    p = argparse.ArgumentParser(
        description="Quantum-circuit Gray-code skip-XOR PoW demo (simulation only)")
    p.add_argument("--n", type=int, default=None,
                   help=f"nonce width in bits (1..{MAX_N}); default 10, or "
                        "difficulty+8 with --difficulty")
    p.add_argument("--m", type=int, default=4,
                   help="bits leaked by the oracle (ignored if no oracle exists)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--salt", default="toy-demo", help="text prepended to the nonce")
    p.add_argument("--rows", type=int, default=40,
                   help="hash rows to print (0 = all); the last row is always shown")
    p.add_argument("--budget", type=int, default=None,
                   help=f"max hashes (default {DEFAULT_BUDGET:,}; unlimited on the "
                        "fast path, i.e. with --workers or --difficulty; "
                        "0 = unlimited)")
    p.add_argument("--backend", choices=["auto", "statevector", "basis"],
                   default="auto")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--pow", type=int, metavar="D",
                   help="PoW: win with at least D leading zero bits")
    g.add_argument("--difficulty", type=int, metavar="D",
                   help="preset: PoW with D leading zero bits on the fast, "
                        "parallel, resumable path (all cores, no hash cap, "
                        "checkpoint file); D up to 48")
    g.add_argument("--target", metavar="HEX",
                   help="PoW: win if digest <= this 64-hex-char target")
    p.add_argument("--workers", type=int, default=None, metavar="W",
                   help="fast parallel PoW path with W processes (power of two; "
                        "0 = use all cores). Needs --pow or --target")
    p.add_argument("--checkpoint", metavar="FILE", default=None,
                   help="fast path: save progress here after each chunk and "
                        "resume from it (default with --difficulty)")
    p.add_argument("--tick", type=float, default=5.0, metavar="SECONDS",
                   help="fast path: progress line + checkpoint interval")
    p.add_argument("--resume-step", type=int, default=0, metavar="S",
                   help="fast path: continue each worker's Gray walk at step S")
    p.add_argument("--batch", type=int, default=0, metavar="K",
                   help="solve K independent puzzles (own seed and salt each)")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.difficulty is not None:
        if not 1 <= args.difficulty <= 48:
            p.error("--difficulty must be between 1 and 48")
        args.pow = args.difficulty
        if args.workers is None:
            args.workers = 0                      # all cores
        if args.budget is None:
            args.budget = 0                       # run until a winner
        if args.n is None:
            args.n = min(MAX_N, args.difficulty + 8)
        args.m = 0                                # no oracle at this scale
        if args.checkpoint is None and not args.selftest:
            args.checkpoint = (f"gray_pow_d{args.difficulty}_n{args.n}"
                               f"_s{args.seed}.ckpt.json")
    if args.n is None:
        args.n = 10
    if args.budget is None:
        # The hash cap protects the slow table-printing path; the fast path is
        # meant for long runs, so it is unlimited unless you set --budget.
        args.budget = 0 if args.workers is not None else DEFAULT_BUDGET
    if not 1 <= args.n <= MAX_N:
        p.error(f"--n must be between 1 and {MAX_N}")
    if args.tick <= 0:
        p.error("--tick must be > 0")
    if args.pow is not None and not 0 <= args.pow <= 255:
        p.error("--pow must be between 0 and 255")
    if args.backend == "statevector" and args.n > STATEVECTOR_MAX_QUBITS:
        p.error(f"--backend statevector supports --n up to {STATEVECTOR_MAX_QUBITS}")

    if args.batch < 0:
        p.error("--batch must be >= 0")
    if args.workers is not None:
        if args.pow is None and args.target is None:
            p.error("--workers needs --pow, --difficulty or --target "
                    "(proof-of-work mode)")
        if args.batch:
            p.error("--workers and --batch cannot be combined")
        if args.workers == 0:
            args.workers = 1 << ((os.cpu_count() or 1).bit_length() - 1)
        if args.workers < 1 or args.workers & (args.workers - 1):
            p.error("--workers must be a power of two (or 0 for all cores)")
    elif args.resume_step or args.checkpoint:
        p.error("--resume-step and --checkpoint need --workers or --difficulty")
    if args.selftest:
        sys.exit(cmd_selftest())
    sys.exit(cmd_batch(args) if args.batch else cmd_single(args))


if __name__ == "__main__":
    main()
