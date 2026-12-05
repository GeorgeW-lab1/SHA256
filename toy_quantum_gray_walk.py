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

Backends for running the X-gate walk (memory is for the simulator state)
  statevector  real Qiskit Statevector, gate by gate (n <= 12; 2^n amplitudes)
  aer          Qiskit Aer statevector simulator, single precision, read out
               with 1-shot measurements (no 2^n probability tables).
               --device GPU runs it through CUDA.  n <= 28 (2^n * 8 bytes).
  stabilizer   Qiskit Aer stabilizer simulator (CPU).  X-only circuits are
               Clifford, so memory is O(n^2) bits.  Real Qiskit circuits up
               to n = 256 qubits.
  mps          Qiskit Aer matrix-product-state simulator (CPU).  A basis
               state is a product state (bond dimension 1), so memory is
               O(n).  Real Qiskit circuits up to n = 256 qubits.
  ibm          REAL IBM QUANTUM HARDWARE (or a local noisy fake of it) through
               qiskit-ibm-runtime's SamplerV2.  Needs an IBM account; see
               "IBM backend" below.  n <= the device's qubit count.
  basis        applies the same X gates to the basis-state integer.  Exact for
               X-only circuits.  It is a classical emulation, not Qiskit.
  auto         (never picks ibm) statevector if n <= 12 and Qiskit is installed, else stabilizer
               if Aer is installed, else basis.

GPU note
  The circuit is X gates on a basis state, so the GPU has nothing to speed up:
  expect the aer backend to be SLOWER than basis.  The SHA-256 hashing runs on
  the CPU either way and is the real bottleneck.

IBM backend
  The same circuit, run on a device.  Each job covers --ibm-chunk walk steps:
  prepare the planned register, then one X and one whole-register
  measurement per step (mid-circuit), repeated for --ibm-shots shots.  The
  register read at each step is the per-bit MAJORITY over the shots, which
  absorbs readout noise.  Each job is re-prepared from the PLANNED register
  (what the X gates should have produced), so hardware errors cannot drift
  the walk; the value that gets hashed is always the value read from the
  device.  The run reports how many steps the device read differently from
  the ideal register.  Real devices are noisy, so a win can be missed.
  Setup (once):  pip install qiskit-ibm-runtime
                 python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; \\
                   S.save_account(channel='ibm_quantum_platform', token='<API key>', \\
                   instance='<CRN or name>')"
  or set QISKIT_IBM_TOKEN (and QISKIT_IBM_INSTANCE).  Without --ibm-backend
  the least busy real device with enough qubits is used.  Hardware costs
  queue time and runtime, so the default budget there is 256 hashes.
  --ibm-fake FakeSherbrooke etc. runs a local noisy simulation of a device
  (no account, no network; only small n, it is simulated by Aer).

Memory
  Everything except the simulator state is O(1) or O(n): the walk, the row
  display, the referee's winner count (reservoir sampling, no list), and the
  Aer read-out (a bounded number of clbits per job).
  What cannot change: a target needing 2^k hashes still needs ~2^k hashes.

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
  python toy_quantum_gray_walk.py                         # exact, n=25, m=25
  python toy_quantum_gray_walk.py --n 12 --pow 6 --m 4    # PoW, 6 zero bits
  python toy_quantum_gray_walk.py --n 32 --pow 20 --m 12  # 32-bit nonce
  python toy_quantum_gray_walk.py --n 128 --pow 12 --m 116 --backend mps
  python toy_quantum_gray_walk.py --n 32 --target 0000...
  python toy_quantum_gray_walk.py --backend aer --device GPU --n 20 --pow 8 --m 8
  python toy_quantum_gray_walk.py --backend ibm --n 20 --pow 4 --m 16
  python toy_quantum_gray_walk.py --backend ibm --ibm-backend ibm_brisbane \\
         --n 100 --pow 6 --m 94 --ibm-shots 256
  python toy_quantum_gray_walk.py --backend ibm --ibm-fake FakeManilaV2 --n 5 --m 1
  python toy_quantum_gray_walk.py --selftest
Optional: pip install qiskit                 (statevector backend)
          pip install qiskit qiskit-aer      (aer, stabilizer, mps backends)
          pip install qiskit qiskit-aer-gpu  (aer on GPU; CUDA 12, Linux)
          pip install qiskit-aer-gpu-cu11    (CUDA 11)
"""

import argparse
import hashlib
import hmac
import itertools
import math
import os
import random
import sys
import time

MAX_N = 256
STATEVECTOR_MAX_QUBITS = 12        # 2^n amplitudes, one evolve() per step
AER_MAX_QUBITS = 28                # 2^n amplitudes (8 bytes each, single precision)
AER_CHUNK = 256                    # max walk steps simulated per Aer job
AER_CHUNK_CLBITS = 1 << 15         # max classical bits read out per Aer job
PLANT_ENUMERATE_MAX_N = 16         # referee counts winners exactly up to here
PLANT_SAMPLE_BUDGET = 1 << 20      # above that it samples this many nonces
DEFAULT_BUDGET = 1 << 22           # hashes before the solver stops
CIRCUIT_BUILD_MAX_STEPS = 1 << 14  # larger walks: report gate counts only

IBM_DEFAULT_BUDGET = 256           # hashes on IBM when --budget is not given
IBM_DEFAULT_SHOTS = 128            # shots per job; per-bit majority vote
IBM_DEFAULT_CHUNK = 16             # walk steps per job (limits circuit depth)

# Set by main() / tests; read by the ibm backend.
IBM = {"name": None, "fake": None, "instance": None,
       "shots": IBM_DEFAULT_SHOTS, "chunk": IBM_DEFAULT_CHUNK}
IBM_STATS = {"steps": 0, "misread": 0, "jobs": [], "device": None}
_IBM_CACHE = {}

# backend name -> Aer simulation method
AER_METHODS = {"aer": "statevector",
               "stabilizer": "stabilizer",
               "mps": "matrix_product_state"}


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

    def __init__(self, n, seed, salt=b"toy-demo", pow_bits=None, target_hex=None):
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

        if self.mode == "pow":
            # Referee plants one winning nonce (if it can find one) for the oracle.
            rng = random.Random(f"{seed}:{salt.hex()}")
            if n <= PLANT_ENUMERATE_MAX_N:
                # Reservoir sampling: count winners and pick one uniformly
                # without storing the list of winners.
                count = 0
                for x in range(1 << n):
                    if self.accept(salted_sha256(salt, x, n)):
                        count += 1
                        if rng.randrange(count) == 0:
                            self.__planted = x
                self.__valid = count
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
    """Classical reference: yield start, then each value one bit flip apart.
    Lazy: O(len(free_masks)) memory even when 2^len is astronomically large."""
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


def have_aer():
    try:
        import qiskit_aer  # noqa: F401
        return True
    except ImportError:
        return False


def aer_devices():
    """Devices Aer reports (e.g. ('CPU', 'GPU')); empty tuple if no Aer."""
    if not have_aer():
        return ()
    from qiskit_aer import AerSimulator
    return tuple(AerSimulator().available_devices())


def resolve_backend(backend, n):
    if backend == "auto":
        if n <= STATEVECTOR_MAX_QUBITS and have_qiskit():
            return "statevector"
        return "stabilizer" if have_aer() else "basis"
    if backend == "statevector" and n > STATEVECTOR_MAX_QUBITS:
        raise ValueError(f"statevector backend supports n <= "
                         f"{STATEVECTOR_MAX_QUBITS}; use --backend "
                         f"stabilizer, mps or basis")
    if backend == "aer" and n > AER_MAX_QUBITS:
        raise ValueError(f"aer backend supports n <= {AER_MAX_QUBITS}; "
                         f"use --backend stabilizer, mps or basis")
    return backend


def aer_simulator(device, n, method="statevector"):
    if not have_aer():
        raise RuntimeError("qiskit-aer is not installed. Try: "
                           "pip install qiskit qiskit-aer "
                           "(GPU: qiskit-aer-gpu)")
    from qiskit_aer import AerSimulator
    if method in ("stabilizer", "matrix_product_state"):   # CPU only
        return AerSimulator(method=method)
    avail = aer_devices()
    if device not in avail:
        raise RuntimeError(
            f"Aer device {device} not available (have {list(avail)}). For GPU: "
            "pip install qiskit-aer-gpu on Linux with an NVIDIA GPU + CUDA.")
    # Basis-state amplitudes are exactly 0 or 1, so single precision is exact
    # and halves the statevector memory.
    return AerSimulator(method="statevector", device=device, precision="single")


def aer_walk(n, m, known, device="GPU", method="statevector"):
    """
    Same X-gate walk, simulated by Aer.  The walk is cut into chunks; each
    chunk is one circuit that measures the whole register after every X into
    its own slice of one classical register, with a single shot.  Measuring a
    basis state is deterministic, and unlike save_probabilities_dict it never
    builds a 2^n table.  The state is carried between chunks by re-preparing
    it with X gates.  Chunk length is capped so a job reads out at most
    AER_CHUNK_CLBITS classical bits, which keeps memory bounded for large n.
    """
    from qiskit import ClassicalRegister, QuantumCircuit

    sim = aer_simulator(device, n, method)
    chunk_len = max(1, min(AER_CHUNK, AER_CHUNK_CLBITS // n))
    state = known
    yield state, None
    flips = walk_flips(n, m)
    while True:
        chunk = list(itertools.islice(flips, chunk_len))
        if not chunk:
            return
        creg = ClassicalRegister(n * len(chunk), "c")
        qc = QuantumCircuit(n)
        qc.add_register(creg)
        for b in range(n):                    # re-prepare current register
            if (state >> b) & 1:
                qc.x(b)
        qc.barrier()
        for i, q in enumerate(chunk):
            qc.x(q)
            qc.measure(list(range(n)), creg[i * n:(i + 1) * n])
        # No transpile: the circuit is only X and measure, which Aer runs
        # natively, and transpile would cap the width at the target's qubit
        # count (63 for the stabilizer and MPS methods).
        counts = sim.run(qc, shots=1).result().get_counts()
        (key,) = counts                       # one shot -> one outcome
        bits = key.replace(" ", "")[::-1]     # clbit j is now at index j
        for i, q in enumerate(chunk):
            state = int(bits[i * n:(i + 1) * n][::-1], 2)
            yield state, q


def have_ibm():
    try:
        import qiskit_ibm_runtime  # noqa: F401
        return True
    except ImportError:
        return False


def get_ibm_backend(n):
    """Return (backend, sampler, pass_manager) for the configured IBM device."""
    key = (IBM["name"], IBM["fake"], IBM["instance"])
    if key not in _IBM_CACHE:
        if not have_ibm():
            raise RuntimeError("qiskit-ibm-runtime is not installed: "
                               "pip install qiskit-ibm-runtime")
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_runtime import SamplerV2
        if IBM["fake"]:
            from qiskit_ibm_runtime import fake_provider
            cls = getattr(fake_provider, IBM["fake"], None)
            if cls is None:
                raise RuntimeError(f"unknown fake backend {IBM['fake']!r}; try "
                                   "FakeManilaV2, FakeSherbrooke, FakeTorino")
            if not have_aer():
                raise RuntimeError("fake backends need qiskit-aer")
            backend = cls()
        else:
            from qiskit_ibm_runtime import QiskitRuntimeService
            try:
                service = (QiskitRuntimeService(instance=IBM["instance"])
                           if IBM["instance"] else QiskitRuntimeService())
            except Exception as e:                   # no saved account, bad token
                raise RuntimeError(f"could not open an IBM account: {e}. Save one "
                                   "with QiskitRuntimeService.save_account(...) or "
                                   "set QISKIT_IBM_TOKEN") from e
            try:
                backend = (service.backend(IBM["name"]) if IBM["name"] else
                           service.least_busy(operational=True, simulator=False,
                                              min_num_qubits=n))
            except Exception as e:
                raise RuntimeError(f"no usable IBM backend: {e}") from e
        _IBM_CACHE[key] = (backend, SamplerV2(mode=backend),
                           generate_preset_pass_manager(optimization_level=0,
                                                        backend=backend))
    backend = _IBM_CACHE[key][0]
    if backend.num_qubits < n:
        raise RuntimeError(f"{backend.name} has {backend.num_qubits} qubits, "
                           f"need n={n}")
    IBM_STATS["device"] = backend.name
    return _IBM_CACHE[key]


def ibm_walk(n, m, known):
    """
    The X-gate walk on an IBM device.  Per job: prepare the planned register,
    then for each step apply X and measure all n qubits into that step's slice
    of one classical register.  The read value of a step is the per-bit
    majority over the shots.  Jobs are prepared from the planned register, not
    from what was read, so noise does not accumulate across jobs.
    """
    import numpy as np
    from qiskit import ClassicalRegister, QuantumCircuit

    _, sampler, pm = get_ibm_backend(n)
    shots = max(1, IBM["shots"])
    chunk_len = max(1, min(IBM["chunk"], AER_CHUNK_CLBITS // n))
    planned = known
    yield known, None                  # leak step: the prepare-only register
    flips = walk_flips(n, m)
    first = True
    while True:
        chunk = list(itertools.islice(flips, chunk_len))
        if not chunk and not first:
            return
        first = False
        creg = ClassicalRegister(n * max(1, len(chunk)), "c")
        qc = QuantumCircuit(n)
        qc.add_register(creg)
        for b in range(n):
            if (planned >> b) & 1:
                qc.x(b)
        qc.barrier()
        for i, q in enumerate(chunk):
            qc.x(q)
            qc.measure(list(range(n)), creg[i * n:(i + 1) * n])
        if not chunk:
            return
        job = sampler.run([pm.run(qc)], shots=shots)
        IBM_STATS["jobs"].append(job.job_id() if hasattr(job, "job_id") else "?")
        strings = job.result()[0].data.c.get_bitstrings()
        bits = (np.frombuffer("".join(strings).encode(), dtype=np.uint8)
                .reshape(len(strings), -1) - 48)
        voted = (bits.sum(axis=0) * 2 > len(strings))        # per-bit majority
        text = "".join("1" if v else "0" for v in voted)[::-1]  # clbit j at index j
        for i, q in enumerate(chunk):
            planned ^= 1 << q
            read = int(text[i * n:(i + 1) * n][::-1], 2)
            IBM_STATS["steps"] += 1
            IBM_STATS["misread"] += read != planned
            yield read, q


def quantum_gray_walk(n, m, known, backend="auto", device="GPU"):
    """Run the X-gate walk, yielding (register value, qubit just flipped)."""
    backend = resolve_backend(backend, n)
    if backend == "ibm":
        yield from ibm_walk(n, m, known)
        return
    if backend in AER_METHODS:
        yield from aer_walk(n, m, known, device, AER_METHODS[backend])
        return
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
                  backend="auto", budget=None, device="GPU"):
    """
    Returns (found, hashes, oracle_queries, known_low_bits).
    Raises NoWinner (space exhausted) or BudgetExhausted.
    on_step(step, flipped_qubit, candidate, digest, matched) is optional.
    `device` is only used by the aer backend.
    """
    m = max(0, min(m, n))
    known, queries = leak_low_bits(verify, m)
    hashes = 0
    for cand, q in quantum_gray_walk(n, m, known, backend, device):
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
    for cand in gray_walk(known, [1 << b for b in range(m, n)]):
        if budget is not None and hashes >= budget:
            raise BudgetExhausted(f"stopped after {hashes} hashes")
        hashes += 1
        if accept(salted_sha256(salt, cand, n)):
            return cand, hashes, queries, known
    raise NoWinner("no winning nonce in the searched space")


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
        print(f"{'step':>6} {'X on':>5} {'register':>{max(n, 8)}} {'lz':>4}  "
              "sha256(salt || candidate)")

        def line(r):
            step, q, cand, digest, hit = r
            flip = "leak" if q is None else f"q{q}"
            print(f"{step:>6} {flip:>5} {cand:0{max(n, 8)}b} "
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

def cmd_single(args):
    n = args.n
    puzzle = Puzzle(n, args.seed, salt=args.salt.encode(),
                    pow_bits=args.pow, target_hex=args.target)
    m = max(0, min(args.m, n)) if puzzle.has_oracle else 0
    backend = resolve_backend(args.backend, n)
    if args.budget is None:
        args.budget = IBM_DEFAULT_BUDGET if backend == "ibm" else DEFAULT_BUDGET
    budget = args.budget if args.budget > 0 else None
    if backend == "ibm":
        IBM_STATS.update(steps=0, misread=0, jobs=[], device=None)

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
            backend=backend, budget=budget, device=args.device)
    except NoWinner:
        outcome, hashes = "nowinner", rec.count
    except BudgetExhausted:
        outcome, hashes = "budget", rec.count
    elapsed = time.perf_counter() - t0
    rate = hashes / elapsed if elapsed > 0 else float("inf")

    rec.print(n)

    dev = (f" on {args.device}" if backend == "aer"
           else " on CPU" if backend in ("stabilizer", "mps") else
           f" on {'fake ' if IBM['fake'] else ''}"
           f"{IBM_STATS['device'] or IBM['fake'] or IBM['name'] or 'IBM'}"
           if backend == "ibm" else "")
    print(f"Quantum Gray walk: n={n} qubits, m={m} bits leaked, "
          f"backend={backend}{dev} "
          f"({'REAL DEVICE' if backend == 'ibm' and not IBM['fake'] else 'SIMULATED'})")
    if backend == "ibm":
        print(f"  device read-out             {IBM_STATS['steps'] - IBM_STATS['misread']}"
              f"/{IBM_STATS['steps']} walk steps read back as the ideal register "
              f"({IBM['shots']} shots, majority vote)")
        if IBM_STATS["jobs"]:
            print(f"  IBM jobs                    {len(IBM_STATS['jobs'])}: "
                  + ", ".join(map(str, IBM_STATS["jobs"][:5]))
                  + (" ..." if len(IBM_STATS["jobs"]) > 5 else ""))
    if not puzzle.has_oracle:
        print("  oracle                      none (no winning nonce could be found "
              "by the referee)")

    if outcome != "found":
        print(f"  RESULT                      "
              + (f"NO WINNER among all {hashes:,} candidates (2^{n - m})"
                 if outcome == "nowinner" else
                 f"BUDGET EXHAUSTED after {hashes:,} hashes (space is 2^{n - m}); "
                 f"raise --budget"))
        print(f"  best candidate              {rec.best_cand:0{max(n, 8)}b} with "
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
    circuit_line = f"{n} qubits, X gates = {xg:,} (counted, not built)"
    if steps <= CIRCUIT_BUILD_MAX_STEPS and have_qiskit():
        qc = build_walk_circuit(n, m, known)
        circuit_line = (f"{qc.num_qubits} qubits, "
                        f"X gates = {qc.count_ops().get('x', 0):,}, "
                        f"depth {qc.depth()}")
        del qc
    cfound, chashes, _, _ = solve_classical(
        puzzle.salt, puzzle.accept, puzzle.verify, n, m)
    ok = puzzle.check(found) and puzzle.check(cfound)

    fdig = salted_sha256(puzzle.salt, found, n)
    print(f"  bits learned from oracle    {known:0{m}b}  ({queries} queries)"
          if m else "  bits learned from oracle    none (0 queries)")
    print(f"  free qubits walked          {n - m}")
    print(f"  worst case candidates       2^{n - m} = {steps:,}")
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
    if backend == "ibm":
        print("Running it on IBM hardware changes nothing about the algorithm; "
              "the device only\nholds and reads back a basis state, with noise.")
    return 0 if ok else 1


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
    check("gray_walk is lazy (n=256 costs no memory)",
          next(gray_walk(0, [1 << b for b in range(256)])) == 0)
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
    check("pow: reservoir winner count matches brute force",
          pz.valid_count() == sum(
              pz.accept(salted_sha256(pz.salt, v, 12)) for v in range(1 << 12)))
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

    huge = Puzzle(256, 2, pow_bits=8)
    f, h, q, known = solve_quantum(huge.salt, huge.accept, huge.verify, 256, 246,
                                   backend="basis")
    check("n=256 pow: m=246 leaked, walks <= 2^10 and wins",
          huge.check(f) and h <= 1 << 10
          and known == huge.reveal() & ((1 << 246) - 1))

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

        # Aer statevector: every device it reports (CPU, and GPU if present).
        devs = aer_devices()
        if not devs:
            print("SKIP: qiskit-aer not installed; aer checks not run")
        for dev in devs:
            # n=10, m=0 -> 1023 steps, crosses several AER_CHUNK boundaries.
            for n_, m_ in [(8, 2), (10, 0)]:
                pz = Puzzle(n_, 5)
                f, h, q, known = solve_quantum(pz.salt, pz.accept, pz.verify,
                                               n_, m_, backend="aer", device=dev)
                cseq = list(gray_walk(known, [1 << b for b in range(m_, n_)]))
                aseq = [c for c, _ in quantum_gray_walk(n_, m_, known, "aer", dev)]
                check(f"aer[{dev}] == classical gray_walk (n={n_}, m={m_})",
                      aseq == cseq)
                check(f"aer[{dev}] finds valid nonce (n={n_}, m={m_})",
                      pz.check(f) and h <= 1 << (n_ - m_))

    # IBM backend, exercised on local noisy fakes (no account needed).
    if have_ibm() and have_aer():
        IBM.update(name=None, instance=None, shots=64, chunk=7)
        for fake, n_, m_ in [("FakeManilaV2", 5, 1), ("FakeManilaV2", 4, 0)]:
            IBM["fake"] = fake
            pz = Puzzle(n_, 5)
            IBM_STATS.update(steps=0, misread=0, jobs=[], device=None)
            f, h, q, known = solve_quantum(pz.salt, pz.accept, pz.verify, n_, m_,
                                           backend="ibm")
            seq = [c for c, _ in quantum_gray_walk(n_, m_, known, "ibm")]
            cseq = list(gray_walk(known, [1 << b for b in range(m_, n_)]))
            check(f"ibm[{fake}] walk == classical gray_walk (n={n_}, m={m_}), "
                  f"crosses chunk boundary", seq == cseq)
            check(f"ibm[{fake}] finds valid nonce (n={n_}, m={m_})", pz.check(f))
            check(f"ibm[{fake}] reports read-out statistics",
                  IBM_STATS["steps"] > 0 and IBM_STATS["device"] == "fake_manila")
        try:
            list(quantum_gray_walk(40, 30, 0, "ibm"))
            toowide = False
        except RuntimeError:
            toowide = True
        check("ibm: n larger than the device raises a clear error", toowide)
        IBM["fake"] = "NoSuchFake"
        try:
            list(quantum_gray_walk(4, 0, 0, "ibm"))
            unk = False
        except RuntimeError:
            unk = True
        check("ibm: unknown fake backend raises a clear error", unk)
        IBM.update(fake=None, shots=IBM_DEFAULT_SHOTS, chunk=IBM_DEFAULT_CHUNK)
    else:
        print("SKIP: qiskit-ibm-runtime not installed; ibm checks not run")

    # Low-memory Aer methods, up to 256 qubits.
    if have_aer():
        for method in ("stabilizer", "mps"):
            for n_, m_ in [(10, 0), (32, 22), (256, 246)]:
                pz = Puzzle(n_, 5) if n_ <= 12 else Puzzle(n_, 5, pow_bits=8)
                f, h, q, known = solve_quantum(pz.salt, pz.accept, pz.verify,
                                               n_, m_, backend=method)
                cseq = list(itertools.islice(
                    gray_walk(known, [1 << b for b in range(m_, n_)]), 700))
                sseq = list(itertools.islice(
                    (c for c, _ in quantum_gray_walk(n_, m_, known, method)), 700))
                check(f"{method} == classical gray_walk (n={n_}, m={m_})",
                      sseq == cseq)
                check(f"{method} finds valid nonce (n={n_}, m={m_})", pz.check(f))

    print("\nAll self-tests passed." if not failures
          else f"\n{failures} test(s) FAILED.")
    return 1 if failures else 0


def main():
    p = argparse.ArgumentParser(
        description="Quantum-circuit Gray-code skip-XOR PoW demo (simulation only)")
    p.add_argument("--n", type=int, default=25, help=f"nonce width in bits (1..{MAX_N})")
    p.add_argument("--m", type=int, default=25,
                   help="bits leaked by the oracle (ignored if no oracle exists)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--salt", default="toy-demo", help="text prepended to the nonce")
    p.add_argument("--rows", type=int, default=40,
                   help="hash rows to print (0 = all); the last row is always shown")
    p.add_argument("--budget", type=int, default=None,
                   help=f"max hashes (default {DEFAULT_BUDGET:,}, or "
                        f"{IBM_DEFAULT_BUDGET} on ibm; 0 = unlimited)")
    p.add_argument("--backend",
                   choices=["auto", "statevector", "basis", "aer", "stabilizer",
                            "mps", "ibm"],
                   default="auto")
    p.add_argument("--device", choices=["GPU", "CPU"], default="CPU",
                   help="Aer device (only used with --backend aer)")
    p.add_argument("--ibm-backend", metavar="NAME",
                   help="IBM device, e.g. ibm_brisbane (default: least busy)")
    p.add_argument("--ibm-fake", metavar="CLASS",
                   help="local noisy fake device instead, e.g. FakeManilaV2")
    p.add_argument("--ibm-instance", metavar="CRN",
                   help="IBM Quantum Platform instance (default: saved account's)")
    p.add_argument("--ibm-shots", type=int, default=IBM_DEFAULT_SHOTS,
                   help="shots per job, majority-voted per bit")
    p.add_argument("--ibm-chunk", type=int, default=IBM_DEFAULT_CHUNK,
                   help="walk steps per job (each step = X + full read-out)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--pow", type=int, metavar="D",
                   help="PoW: win with at least D leading zero bits")
    g.add_argument("--target", metavar="HEX",
                   help="PoW: win if digest <= this 64-hex-char target")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if not 1 <= args.n <= MAX_N:
        p.error(f"--n must be between 1 and {MAX_N}")
    if args.pow is not None and not 0 <= args.pow <= 255:
        p.error("--pow must be between 0 and 255")
    if args.backend == "statevector" and args.n > STATEVECTOR_MAX_QUBITS:
        p.error(f"--backend statevector supports --n up to {STATEVECTOR_MAX_QUBITS}")
    if args.backend == "aer" and args.n > AER_MAX_QUBITS:
        p.error(f"--backend aer supports --n up to {AER_MAX_QUBITS}")

    IBM.update(name=args.ibm_backend, fake=args.ibm_fake,
               instance=args.ibm_instance or os.environ.get("QISKIT_IBM_INSTANCE"),
               shots=args.ibm_shots, chunk=args.ibm_chunk)

    try:
        code = cmd_selftest() if args.selftest else cmd_single(args)
    except RuntimeError as e:          # e.g. Aer/GPU not available
        if isinstance(e, SearchEnded):
            raise
        sys.exit(f"error: {e}")
    sys.exit(code)


if __name__ == "__main__":
    main()
