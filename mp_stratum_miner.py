#!/usr/bin/env python3
"""
Multi-core Stratum v1 Bitcoin share miner, built on the same architecture as
pow_simulator_mp.py.

  * Real double-SHA-256 via hashlib (first-block midstate computed once per
    header, so each nonce costs one 64-byte-tail hash plus one 32-byte hash).
  * Work is split into independent chunks of the 2^32 nonce space that run in a
    ProcessPoolExecutor (default: one worker per core, --workers N).
  * Every session gets its own RNG stream from numpy's SeedSequence.spawn(),
    used to pick a random extranonce2 start, so restarts / several rigs on the
    same account do not redo identical work. Reproducible for a given
    (--seed, --workers) pair.
  * The parent process owns the pool connection (mining.notify / set_difficulty
    / submit). Chunks are small, so a new job is picked up within ~one chunk and
    shares are submitted as soon as a chunk returns.

Requires: numpy.
Usage:
  python mp_stratum_miner.py -o stratum+tcp://pool.example.com:3333 \
        -u YOUR_BTC_ADDRESS.rig1 -p x --workers 8
  python mp_stratum_miner.py --selftest
  python mp_stratum_miner.py --bench --workers 8
"""
import argparse
import hashlib
import json
import math
import os
import socket
import ssl
import struct
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction

import numpy as np

M32 = 0xFFFFFFFF
NONCE_SPACE = 1 << 32
DIFF1 = 0xFFFF << (8 * (0x1D - 3))  # difficulty-1 target (nBits 0x1d00ffff)
MAX_TARGET = (1 << 256) - 1
CHUNK = 1 << 17  # nonces per task (~0.1-0.3 s per core)

_logl = threading.Lock()


def log(msg):
    with _logl:
        print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ----------------------------------------------------------------- helpers
# (same helpers as pow_simulator_mp.py)
def sha256d(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def split(total, parts):
    """Split `total` into `parts` near-equal positive chunks."""
    parts = max(1, min(parts, total))
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def run_parallel(pool, fn, tasks):
    """Run fn(*task) for each task on the pool, preserving order."""
    futs = [pool.submit(fn, *t) for t in tasks]
    return [f.result() for f in futs]


def make_tasks(seed, total, workers, *extra, oversub=1):
    """One (seed_seq, size, *extra) task per chunk, each with its own stream."""
    sizes = split(total, workers * oversub)
    seqs = np.random.SeedSequence(seed).spawn(len(sizes))
    return [(ss, n, *extra) for ss, n in zip(seqs, sizes)]


# ------------------------------------------------------------- hashing chunk
def scan_chunk(h76, start, count, top_limit):
    """Hash nonces [start, start+count) of an 80-byte header whose first 76
    bytes are `h76`. Returns every nonce whose hash's most-significant 32-bit
    word is <= top_limit (a cheap prefilter; the parent verifies exactly)."""
    base = hashlib.sha256(h76[:64])  # midstate of the first block
    cp = base.copy
    tail = h76[64:76]
    sha = hashlib.sha256
    pack = struct.Struct("<I").pack
    out = []
    end = start + count
    if top_limit == 0:
        zero = b"\x00\x00\x00\x00"
        for n in range(start, end):
            h = cp()
            h.update(tail + pack(n & M32))
            if sha(h.digest()).digest()[28:] == zero:
                out.append(n & M32)
    else:
        frm = int.from_bytes
        for n in range(start, end):
            h = cp()
            h.update(tail + pack(n & M32))
            if frm(sha(h.digest()).digest()[28:], "little") <= top_limit:
                out.append(n & M32)
    return out


# --------------------------------------------------------- bitcoin helpers
def diff_to_target(diff):
    if diff <= 0:
        return MAX_TARGET
    return min(MAX_TARGET, int(Fraction(DIFF1) / Fraction(diff)))


def fix_prevhash(hexstr):
    raw = bytes.fromhex(hexstr)
    return b"".join(raw[i:i + 4][::-1] for i in range(0, 32, 4))


class Job:
    def __init__(self, params):
        (self.job_id, prev, c1, c2, branch, version, nbits, ntime,
         self.clean) = params[:9]
        self.prevhash = fix_prevhash(prev)
        self.coinb1 = bytes.fromhex(c1)
        self.coinb2 = bytes.fromhex(c2)
        self.branch = [bytes.fromhex(x) for x in branch]
        self.version = int(version, 16)
        self.nbits = int(nbits, 16)
        self.ntime = int(ntime, 16)
        self.dead = False


def build_header76(job, en1, en2):
    root = sha256d(job.coinb1 + en1 + en2 + job.coinb2)
    for b in job.branch:
        root = sha256d(root + b)
    return (struct.pack("<I", job.version) + job.prevhash + root
            + struct.pack("<II", job.ntime, job.nbits))


def cpu_check(h76, nonce, target):
    return int.from_bytes(sha256d(h76 + struct.pack("<I", nonce & M32)),
                          "little") <= target


# ------------------------------------------------------------------ stratum
class AuthError(Exception):
    pass


class Stratum:
    def __init__(self, host, port, tls, user, password, suggest=None,
                 insecure=False):
        self.host, self.port, self.tls = host, port, tls
        self.user, self.password = user, password
        self.suggest, self.insecure = suggest, insecure
        self.cond = threading.Condition()
        self.job = None
        self.difficulty = 1.0
        self.target = diff_to_target(1.0)
        self.en1 = b""
        self.en2_size = 4
        self.alive = False
        self.accepted = 0
        self.rejected = 0
        self._id = 0
        self._pending = {}
        self._wlock = threading.Lock()
        self._plock = threading.Lock()
        self.sock = None

    def _send(self, obj):
        data = (json.dumps(obj) + "\n").encode()
        with self._wlock:
            self.sock.sendall(data)

    def _next_id(self):
        with self._plock:
            self._id += 1
            return self._id

    def call(self, method, params, timeout=30):
        i = self._next_id()
        ev, slot = threading.Event(), [None]
        with self._plock:
            self._pending[i] = ("call", ev, slot)
        self._send({"id": i, "method": method, "params": params})
        if not ev.wait(timeout):
            raise TimeoutError(f"{method}: no response in {timeout}s")
        if not self.alive and slot[0] is None:
            raise ConnectionError("connection lost")
        msg = slot[0]
        if msg.get("error"):
            raise RuntimeError(f"{method} error: {msg['error']}")
        return msg.get("result")

    def connect(self):
        raw = socket.create_connection((self.host, self.port), timeout=15)
        if self.tls:
            ctx = ssl.create_default_context()
            if self.insecure:
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            raw = ctx.wrap_socket(raw, server_hostname=self.host)
        raw.settimeout(300)
        self.sock = raw
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()

        res = self.call("mining.subscribe", ["mp_stratum_miner/1.0"])
        self.en1 = bytes.fromhex(res[1])
        self.en2_size = int(res[2])
        log(f"subscribed: extranonce1={res[1]} extranonce2_size={self.en2_size}")
        try:
            ok = self.call("mining.authorize", [self.user, self.password])
        except RuntimeError as e:
            raise AuthError(str(e))
        if ok is not True:
            raise AuthError("pool rejected worker credentials")
        log(f"authorized as {self.user}")
        if self.suggest:
            self._send({"id": self._next_id(), "method": "mining.suggest_difficulty",
                        "params": [self.suggest]})

    def close(self):
        self.alive = False
        try:
            if self.sock:
                self.sock.close()
        except OSError:
            pass
        with self.cond:
            self.cond.notify_all()

    def _reader(self):
        buf = b""
        try:
            while True:
                data = self.sock.recv(65536)
                if not data:
                    raise ConnectionError("pool closed the connection")
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        self._handle(json.loads(line))
        except Exception as e:  # noqa: BLE001
            if self.alive:
                log(f"connection lost: {e}")
        finally:
            self.alive = False
            with self._plock:
                entries = list(self._pending.values())
            for entry in entries:
                if entry[0] == "call":
                    entry[1].set()
            with self.cond:
                self.cond.notify_all()

    def _handle(self, msg):
        method = msg.get("method")
        if method:
            p = msg.get("params") or []
            if method == "mining.notify":
                job = Job(p)
                with self.cond:
                    if job.clean and self.job is not None:
                        self.job.dead = True
                    self.job = job
                    self.cond.notify_all()
                log(f"new job {job.job_id}" + (" (clean)" if job.clean else ""))
            elif method == "mining.set_difficulty":
                self.difficulty = float(p[0])
                self.target = diff_to_target(self.difficulty)
                log(f"difficulty set to {self.difficulty:g}")
            elif method == "mining.set_extranonce":
                self.en1 = bytes.fromhex(p[0])
                self.en2_size = int(p[1])
            elif method == "client.reconnect":
                log("pool requested reconnect")
                raise ConnectionError("client.reconnect")
            elif method == "client.show_message":
                log(f"pool message: {p[0] if p else ''}")
            return
        with self._plock:
            entry = self._pending.pop(msg.get("id"), None)
        if not entry:
            return
        if entry[0] == "call":
            entry[2][0] = msg
            entry[1].set()
        else:
            if msg.get("result") is True:
                self.accepted += 1
                log(f"share ACCEPTED  ({self.accepted} accepted, "
                    f"{self.rejected} rejected)")
            else:
                self.rejected += 1
                log(f"share REJECTED: {msg.get('error')}  "
                    f"({self.accepted} accepted, {self.rejected} rejected)")

    def wait_job(self, timeout=1.0):
        with self.cond:
            if self.job is None:
                self.cond.wait(timeout)
            return self.job

    def submit(self, job, en2_hex, nonce):
        i = self._next_id()
        with self._plock:
            self._pending[i] = ("submit",)
        self._send({"id": i, "method": "mining.submit",
                    "params": [self.user, job.job_id, en2_hex,
                               f"{job.ntime:08x}", f"{nonce & M32:08x}"]})


# ------------------------------------------------------------------ mining
class Stats:
    def __init__(self):
        self.hashes = 0
        self.t0 = self.tlast = time.time()
        self.hlast = 0

    def tick(self, cl, every=10.0):
        now = time.time()
        if now - self.tlast >= every:
            rate = (self.hashes - self.hlast) / (now - self.tlast)
            log(f"{rate / 1e6:8.3f} MH/s | diff {cl.difficulty:g} | "
                f"accepted {cl.accepted} rejected {cl.rejected}")
            self.tlast, self.hlast = now, self.hashes


def chunk_stream(cl, job, en2_start, seen):
    """Yield (en2_hex, h76, start, count) chunks covering every nonce of every
    extranonce2 for `job`, starting at `en2_start`."""
    en2 = en2_start
    mod = 1 << (8 * cl.en2_size)
    while True:
        en2_hex = f"{en2:0{2 * cl.en2_size}x}"
        h76 = build_header76(job, cl.en1, bytes.fromhex(en2_hex))
        seen[en2_hex] = set()
        for start in range(0, NONCE_SPACE, CHUNK):
            yield en2_hex, h76, start, min(CHUNK, NONCE_SPACE - start)
        en2 = (en2 + 1) % mod


def mine_session(cl, pool, workers, stats, seed):
    # independent stream per session -> random extranonce2 start
    (ss,) = np.random.SeedSequence([seed, int(time.time())]).spawn(1)
    en2_rng = np.random.default_rng(ss)
    inflight = {}  # future -> (job, en2_hex, h76, count)
    depth = workers * 3

    while cl.alive:
        job = cl.wait_job()
        if job is None:
            continue
        seen = {}
        en2_start = int(en2_rng.integers(0, 1 << (8 * min(cl.en2_size, 6))))
        stream = chunk_stream(cl, job, en2_start, seen)

        while cl.alive and cl.job is job:
            top_limit = min(cl.target >> 224, M32)
            while len(inflight) < depth:
                en2_hex, h76, start, count = next(stream)
                fut = pool.submit(scan_chunk, h76, start, count, top_limit)
                inflight[fut] = (job, en2_hex, h76, count)
            done, _ = wait(list(inflight), timeout=0.5, return_when=FIRST_COMPLETED)
            for fut in done:
                j, en2_hex, h76, count = inflight.pop(fut)
                stats.hashes += count
                for n in fut.result():
                    s = seen.get(en2_hex)
                    if s is not None and n in s:
                        continue
                    if cpu_check(h76, n, cl.target):
                        if s is not None:
                            s.add(n)
                        if j.dead:
                            log("share found for a stale job; dropped")
                        else:
                            log(f"share found: job={j.job_id} nonce={n:08x}")
                            cl.submit(j, en2_hex, n)
            stats.tick(cl)

        # job changed or connection lost: drop work that has not started yet
        for fut in list(inflight):
            if fut.cancel():
                del inflight[fut]
        # chunks already running finish within ~one chunk; their results are
        # collected (and dropped if stale) at the top of the next round.
    for fut in list(inflight):
        fut.cancel()


# ----------------------------------------------------------- selftest & bench
GENESIS_HDR = bytes.fromhex(
    "01000000" + "00" * 32
    + "3ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e5e4a"
    + "29ab5f49" + "ffff001d" + "1dac2b7c")
GENESIS_HASH = "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f"


def selftest(pool, workers):
    # 1. chunked/parallel result == brute force with hashlib
    rng = np.random.default_rng(1234)
    h76 = bytes(rng.integers(0, 256, 76, dtype=np.uint8))
    total, limit, start = 20_000, 1 << 28, 12345
    want = [n for n in range(start, start + total)
            if int.from_bytes(sha256d(h76 + struct.pack("<I", n))[28:], "little") <= limit]
    tasks, pos = [], start
    for size in split(total, workers * 2):
        tasks.append((h76, pos, size, limit))
        pos += size
    got = sorted(n for part in run_parallel(pool, scan_chunk, tasks) for n in part)
    if got != want:
        raise RuntimeError("parallel scan mismatch vs hashlib")
    # 2. genesis block
    if sha256d(GENESIS_HDR)[::-1].hex() != GENESIS_HASH:
        raise RuntimeError("genesis header constant is wrong")
    gn = struct.unpack("<I", GENESIS_HDR[76:])[0]
    found = pool.submit(scan_chunk, GENESIS_HDR[:76], gn - 500, 1000,
                        DIFF1 >> 224).result()
    if gn not in [n for n in found if cpu_check(GENESIS_HDR[:76], n, DIFF1)]:
        raise RuntimeError("search failed to find the genesis nonce")
    log("selftest OK (parallel scan matches hashlib; genesis block nonce found)")


def benchmark(pool, workers, seconds=5.0):
    run_parallel(pool, scan_chunk, [(GENESIS_HDR[:76], 0, 1 << 14, 0)] * workers)  # warm-up
    t0, hashes, nonce = time.perf_counter(), 0, 0
    while time.perf_counter() - t0 < seconds:
        tasks = [(GENESIS_HDR[:76], (nonce + i * CHUNK) & M32, CHUNK, 0)
                 for i in range(workers * 2)]
        run_parallel(pool, scan_chunk, tasks)
        nonce = (nonce + len(tasks) * CHUNK) & M32
        hashes += len(tasks) * CHUNK
    dt = time.perf_counter() - t0
    log(f"benchmark: {hashes:,} hashes in {dt:.2f} s -> {hashes / dt / 1e6:.3f} MH/s "
        f"({workers} workers, {hashes / dt / workers / 1e6:.3f} MH/s per worker)")


# --------------------------------------------------------------------- main
def parse_url(url):
    if "://" not in url:
        url = "stratum+tcp://" + url
    scheme, rest = url.split("://", 1)
    tls = scheme.lower() in ("stratum+ssl", "stratum+tls", "ssl", "tls", "tcp+tls")
    hostport = rest.split("/", 1)[0]
    host, _, port = hostport.rpartition(":")
    if not host or not port.isdigit():
        raise SystemExit("pool URL needs host:port, e.g. stratum+tcp://pool:3333")
    return host, int(port), tls


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--url", help="pool URL, e.g. stratum+tcp://host:3333")
    ap.add_argument("-u", "--user", help="pool username (usually address.worker)")
    ap.add_argument("-p", "--password", default="x")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="worker processes (default: all cores)")
    ap.add_argument("--suggest-diff", type=float, default=None,
                    help="send mining.suggest_difficulty to the pool")
    ap.add_argument("--insecure", action="store_true",
                    help="skip TLS certificate verification (stratum+ssl)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench", action="store_true",
                    help="run a 5-second throughput benchmark and exit")
    args = ap.parse_args()
    w = max(1, args.workers)

    # create the pool before any network threads exist
    pool = ProcessPoolExecutor(max_workers=w)
    try:
        log(f"{w} worker process(es)")
        selftest(pool, w)
        if args.bench:
            benchmark(pool, w)
            return
        if args.selftest:
            return
        if not args.url or not args.user:
            ap.error("-o/--url and -u/--user are required")

        host, port, tls = parse_url(args.url)
        stats = Stats()
        backoff = 5
        cl = None
        try:
            while True:
                cl = Stratum(host, port, tls, args.user, args.password,
                             args.suggest_diff, args.insecure)
                try:
                    log(f"connecting to {host}:{port}{' (TLS)' if tls else ''}")
                    cl.connect()
                    backoff = 5
                    mine_session(cl, pool, w, stats, args.seed)
                except AuthError as e:
                    sys.exit(f"authorization failed: {e}")
                except (OSError, ConnectionError, TimeoutError, RuntimeError) as e:
                    log(f"error: {e}")
                finally:
                    cl.close()
                log(f"reconnecting in {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
        except KeyboardInterrupt:
            el = time.time() - stats.t0
            acc = cl.accepted if cl else 0
            rej = cl.rejected if cl else 0
            log(f"stopped. {stats.hashes / max(el, 1e-9) / 1e6:.3f} MH/s average, "
                f"{acc} accepted / {rej} rejected")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
