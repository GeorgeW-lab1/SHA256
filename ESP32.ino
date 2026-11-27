/*
 * Arduino Monte Carlo simulator for "Probabilistic Analysis of Logic Gates and
 * Proof-of-Work Search" (G. Wagenknecht).
 *
 * Parts (each compares simulation with the closed-form value in the paper):
 *   gates   Section 1/6.4  output probability of NOT/AND/OR/NAND/XOR
 *   diode   Section 6      noise diode + comparator, bias, entropy, von Neumann, XOR
 *   pow     Section 5      real double-SHA-256 search, geometric distribution
 *   faults  Section 7      gate-fault model: valid/faulty x hit/miss per second
 *
 * Works on any Arduino board with a 32-bit core (ESP32 / ESP32-C3 via the
 * Arduino-ESP32 core, RP2040, SAMD, STM32, ...) and also on 8-bit AVR boards
 * (Uno, Nano, Mega) with smaller default sample counts.  Output goes to the
 * Serial Monitor at 115200 baud.
 *
 * ESP32-C3 boards with native USB: set Tools > "USB CDC On Boot" = Enabled,
 * otherwise nothing shows up in the Serial Monitor.
 *
 * Everything is integer-first (Bernoulli draws are 32-bit threshold compares);
 * only the Gaussian noise source uses floating point.  No printf, no 64-bit
 * float, no erfc/log1p/expm1, so it also fits small cores.
 */
#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(ARDUINO_ARCH_ESP32)
#include "esp_random.h"
#endif
#if defined(__AVR__)
#include <avr/pgmspace.h>
#ifndef sinf
#define sinf sin
#define cosf cos
#define logf log
#define sqrtf sqrt
#endif
#endif

/* ------------------------------------------------------------ configuration */
#ifndef SEED
#define SEED 2026UL          /* 0 = seed from the hardware RNG / timer */
#endif
#ifndef SCALE
#define SCALE 1              /* duplicate the work N times; also scales the
                                modelled hash rate in the faults part */
#endif
#if defined(__AVR__)         /* 8-bit, 2 KB RAM: much smaller defaults */
#define GATES_N 200000UL
#define DIODE_N 20000UL      /* even */
#define POW_K 8
#define POW_RUNS 20
#define FAULT_N 200000UL
#else
#define GATES_N 2000000UL
#define DIODE_N 1000000UL    /* even */
#define POW_K 10             /* leading zero bits */
#define POW_RUNS 100
#define FAULT_N 3000000UL
#endif
#define FAULT_K 8
#define FAULT_EPS 1e-7
#define RATE_HZ 5e8

#define RUN_GATES 1
#define RUN_DIODE 1
#define RUN_POW 1
#define RUN_FAULTS 1

/* SHA-256 compression function gate counts (Bristol netlist, paper Section 7.1) */
#define G_AND 90825UL
#define G_XOR 42029UL
#define G_INV 103258UL
#define G_TOTAL (G_AND + G_XOR + G_INV) /* 236,112 */

/* ----------------------------------------------------------------- printing */
#define P(s) Serial.print(F(s))
#define PL(s) Serial.println(F(s))
#define PT() Serial.print('\t')

/* print a double: fixed notation normally, scientific for huge/tiny values */
static void pn(double v, uint8_t prec) {
    if (isnan(v)) { P("n/a"); return; }
    double a = fabs(v);
    if (a != 0.0 && (a >= 1e9 || a < 1e-3)) {
        int e = (int)floor(log10(a));
        double m = v / pow(10.0, e);
        Serial.print(m, prec);
        Serial.print('e');
        Serial.print(e);
    } else {
        Serial.print(v, prec);
    }
}
static void pu(uint32_t v) { Serial.print((unsigned long)v); }
static void psec(uint32_t t0_us) { /* "[1.23 s]" */
    P("  [");
    Serial.print((uint32_t)(micros() - t0_us) / 1e6, 2);
    PL(" s]");
}

/* ----------------------------------------------------------------- helpers */
static void yield_check(void) { /* keep the idle task / watchdog fed (ESP32) */
#if defined(ARDUINO_ARCH_ESP32)
    static uint32_t last;
    uint32_t t = micros();
    if (t - last > 200000UL) { delay(1); last = micros(); }
#endif
}

/* complementary error function, fractional error < 1.2e-7 (Numerical Recipes) */
static double erfc_approx(double x) {
    double z = fabs(x), t = 1.0 / (1.0 + 0.5 * z);
    double r = t * exp(-z * z - 1.26551223 +
        t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 +
        t * 0.17087277)))))))));
    return x >= 0.0 ? r : 2.0 - r;
}
static double q_func(double x) { return 0.5 * erfc_approx(x / 1.4142135623730951); }

static double entropy(double p) {
    if (p <= 0.0 || p >= 1.0) return 0.0;
    return -p * log(p) / M_LN2 - (1.0 - p) * log(1.0 - p) / M_LN2;
}

/* xoshiro128** */
static uint32_t rs[4];
static inline uint32_t rotl(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
static inline uint32_t rnd32(void) {
    uint32_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 9;
    rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3];
    rs[2] ^= t; rs[3] = rotl(rs[3], 11);
    return r;
}
static uint32_t splitmix32(uint32_t *x) {
    uint32_t z = (*x += 0x9E3779B9UL);
    z = (z ^ (z >> 16)) * 0x85EBCA6BUL;
    z = (z ^ (z >> 13)) * 0xC2B2AE35UL;
    return z ^ (z >> 16);
}
static void seed_rng(uint32_t seed) {
    uint32_t x = seed;
    for (int i = 0; i < 4; i++) rs[i] = splitmix32(&x);
}
/* P(rnd32() < thr(p)) = p, to 2^-32 */
static uint32_t thr(double p) { return (uint32_t)(p * 4294967296.0); }
/* uniform in (0,1] */
static double unit_open(void) { return ((double)rnd32() + 1.0) / 4294967296.0; }

/* ------------------------------------------------------------------- gates */
static void sim_gates(void) {
    const uint32_t n = GATES_N * SCALE;
    const double ps[3] = {0.5, 0.4602, 0.3085};
    P("\n== GATES: output P(1) with independent inputs P(1)=p  (n="); pu(n); PL(") ==");
    PL("p\tgate\tsimulated\ttheory");
    uint32_t t0 = micros();
    for (int pi = 0; pi < 3; pi++) {
        double p = ps[pi];
        uint32_t t = thr(p);
        uint32_t c[5] = {0, 0, 0, 0, 0}; /* NOT AND OR NAND XOR */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t a = rnd32() < t, b = rnd32() < t;
            c[0] += !a;
            c[1] += a & b;
            c[2] += a | b;
            c[3] += !(a & b);
            c[4] += a ^ b;
            if (!(i & 0xFFFF)) yield_check();
        }
        static const char nm0[] PROGMEM = "NOT", nm1[] PROGMEM = "AND", nm2[] PROGMEM = "OR",
                          nm3[] PROGMEM = "NAND", nm4[] PROGMEM = "XOR";
        const char *nm[5] = {nm0, nm1, nm2, nm3, nm4};
        double th[5] = {1 - p, p * p, 2 * p - p * p, 1 - p * p, 2 * p * (1 - p)};
        for (int g = 0; g < 5; g++) {
            Serial.print(p, 4); PT();
            Serial.print((const __FlashStringHelper *)nm[g]); PT();
            Serial.print((double)c[g] / n, 4); PT();
            Serial.println(th[g], 4);
        }
    }
    psec(t0);
}

/* ------------------------------------------------------------------- diode */
#define ND 5
static void sim_diode(void) {
    const uint32_t n = (DIODE_N * SCALE) & ~1UL;
    const float delta[ND] = {0.0f, 0.01f, 0.1f, 0.5f, 1.0f};
    uint32_t ones[ND] = {0}, kept[ND] = {0}, vn1[ND] = {0};
    P("\n== DIODE: zero-mean Gaussian noise, comparator threshold = delta*sigma (n="); pu(n); PL(") ==");
    PL("(one noise stream compared against all thresholds; Box-Muller)");
    uint32_t t0 = micros();
    for (uint32_t i = 0; i < n; i += 2) {
        float u1 = (float)((rnd32() >> 8) + 1) * (1.0f / 16777216.0f);
        float u2 = (float)(rnd32() >> 8) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * logf(u1)), ang = 6.2831853f * u2;
        float z0 = r * cosf(ang), z1 = r * sinf(ang);
        for (int d = 0; d < ND; d++) {
            uint32_t b0 = z0 > delta[d], b1 = z1 > delta[d];
            ones[d] += b0 + b1;
            if (b0 != b1) { kept[d]++; vn1[d] += b0; } /* 10 -> 1, 01 -> 0 */
        }
        if (!(i & 0x3FFF)) yield_check();
    }
    PL("delta\tP1 sim\tP1 th\tH sim\tH th\tVN yield\tVN P1");
    for (int d = 0; d < ND; d++) {
        double p1 = (double)ones[d] / n, pth = q_func(delta[d]);
        Serial.print(delta[d], 2); PT();
        Serial.print(p1, 4); PT();
        Serial.print(pth, 4); PT();
        Serial.print(entropy(p1), 4); PT();
        Serial.print(entropy(pth), 4); PT();
        Serial.print((double)kept[d] / n, 4); PT();
        if (kept[d]) Serial.println((double)vn1[d] / kept[d], 4); else PL("n/a");
    }

    /* XOR of two independent biased sources (piling-up lemma), eps = 0.04 */
    uint32_t t = thr(0.54), x = 0;
    for (uint32_t i = 0; i < n; i++) {
        x += (rnd32() < t) ^ (rnd32() < t);
        if (!(i & 0xFFFF)) yield_check();
    }
    PL("\nXOR of two independent biased sources (piling-up lemma):");
    P("  eps=0.04 each -> XOR P(1) sim "); Serial.print((double)x / n, 4);
    P(", theory "); Serial.println(0.5 - 2 * 0.04 * 0.04, 4);
    psec(t0);
}

/* ---------------------------------------------------------- SHA-256 (soft) */
static const uint32_t K[64] PROGMEM = {
    0x428a2f98UL, 0x71374491UL, 0xb5c0fbcfUL, 0xe9b5dba5UL, 0x3956c25bUL, 0x59f111f1UL, 0x923f82a4UL, 0xab1c5ed5UL,
    0xd807aa98UL, 0x12835b01UL, 0x243185beUL, 0x550c7dc3UL, 0x72be5d74UL, 0x80deb1feUL, 0x9bdc06a7UL, 0xc19bf174UL,
    0xe49b69c1UL, 0xefbe4786UL, 0x0fc19dc6UL, 0x240ca1ccUL, 0x2de92c6fUL, 0x4a7484aaUL, 0x5cb0a9dcUL, 0x76f988daUL,
    0x983e5152UL, 0xa831c66dUL, 0xb00327c8UL, 0xbf597fc7UL, 0xc6e00bf3UL, 0xd5a79147UL, 0x06ca6351UL, 0x14292967UL,
    0x27b70a85UL, 0x2e1b2138UL, 0x4d2c6dfcUL, 0x53380d13UL, 0x650a7354UL, 0x766a0abbUL, 0x81c2c92eUL, 0x92722c85UL,
    0xa2bfe8a1UL, 0xa81a664bUL, 0xc24b8b70UL, 0xc76c51a3UL, 0xd192e819UL, 0xd6990624UL, 0xf40e3585UL, 0x106aa070UL,
    0x19a4c116UL, 0x1e376c08UL, 0x2748774cUL, 0x34b0bcb5UL, 0x391c0cb3UL, 0x4ed8aa4aUL, 0x5b9cca4fUL, 0x682e6ff3UL,
    0x748f82eeUL, 0x78a5636fUL, 0x84c87814UL, 0x8cc70208UL, 0x90befffaUL, 0xa4506cebUL, 0xbef9a3f7UL, 0xc67178f2UL};
static const uint32_t H0[8] = {0x6a09e667UL, 0xbb67ae85UL, 0x3c6ef372UL, 0xa54ff53aUL,
                               0x510e527fUL, 0x9b05688cUL, 0x1f83d9abUL, 0x5be0cd19UL};

static inline uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t bswap32(uint32_t x) {
    return (x << 24) | ((x & 0xFF00UL) << 8) | ((x >> 8) & 0xFF00UL) | (x >> 24);
}

static void compress(uint32_t st[8], const uint32_t in[16]) {
    uint32_t w[64];
    memcpy(w, in, 64);
    for (int t = 16; t < 64; t++) {
        uint32_t s0 = ror(w[t - 15], 7) ^ ror(w[t - 15], 18) ^ (w[t - 15] >> 3);
        uint32_t s1 = ror(w[t - 2], 17) ^ ror(w[t - 2], 19) ^ (w[t - 2] >> 10);
        w[t] = w[t - 16] + s0 + w[t - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int t = 0; t < 64; t++) {
        uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + pgm_read_dword(&K[t]) + w[t];
        uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

/*
 * Double SHA-256 of the 80-byte header  salt(LE u64) x9 || 0u32 || nonce(LE u32).
 * Block 1 (= salt x8) depends only on the salt, so its midstate is computed once
 * per run; each attempt costs 2 compressions (block 2 + the second hash).
 * wa, wb: the salt's two 32-bit halves as big-endian words.
 */
static void salt_midstate(uint32_t mid[8], uint32_t wa, uint32_t wb) {
    uint32_t blk[16];
    for (int i = 0; i < 16; i += 2) { blk[i] = wa; blk[i + 1] = wb; }
    memcpy(mid, H0, 32);
    compress(mid, blk);
}

static void sha256d_nonce(uint32_t out[8], const uint32_t mid[8], uint32_t wa, uint32_t wb, uint32_t nonce) {
    uint32_t blk[16] = {wa, wb, 0, bswap32(nonce), 0x80000000UL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 640};
    uint32_t h[8];
    memcpy(h, mid, 32);
    compress(h, blk);
    uint32_t blk2[16] = {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7],
                         0x80000000UL, 0, 0, 0, 0, 0, 0, 256};
    memcpy(out, H0, 32);
    compress(out, blk2);
}

static int lead_zero_bits(const uint32_t d[8]) {
    int n = 0;
    for (int i = 0; i < 8; i++) {
        if (d[i] == 0) { n += 32; continue; }
        uint32_t x = d[i];               /* portable 32-bit count-leading-zeros */
        while (!(x & 0x80000000UL)) { x <<= 1; n++; }
        return n;
    }
    return n;
}

static void split_salt(uint64_t salt, uint32_t *wa, uint32_t *wb) {
    *wa = bswap32((uint32_t)salt);
    *wb = bswap32((uint32_t)(salt >> 32));
}

/* Known-answer test against hashlib (Python) values */
static int sha_selftest(void) {
    static const uint64_t salt[2] = {0x0123456789abcdefULL, 0x7edcba9876543210ULL};
    static const uint32_t nonce[2] = {1UL, 0xdeadbeefUL};
    static const uint32_t want[2][8] = {
        {0x4e33577bUL, 0x43d80718UL, 0x995c5584UL, 0xb2726fb9UL, 0x7e2d1fb0UL, 0xaa592930UL, 0x022e4d68UL, 0xf577edaaUL},
        {0x65760fbfUL, 0x1c10ecb5UL, 0x77c54c34UL, 0x8cd9269bUL, 0x713b5cd2UL, 0x1fe7065cUL, 0xb36644d9UL, 0xae21c5dbUL}};
    for (int i = 0; i < 2; i++) {
        uint32_t wa, wb, mid[8], out[8];
        split_salt(salt[i], &wa, &wb);
        salt_midstate(mid, wa, wb);
        sha256d_nonce(out, mid, wa, wb, nonce[i]);
        if (memcmp(out, want[i], 32) != 0) return 0;
    }
    return 1;
}

/* --------------------------------------------------------------------- pow */
static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static void sim_pow(void) {
    const uint32_t runs = POW_RUNS * SCALE;
    const int k = POW_K;
    P("\n== POW: real double SHA-256, k="); Serial.print(k); P(" leading zero bits, ");
    pu(runs); PL(" runs ==");
    if (!sha_selftest()) {
        PL("  SHA-256 known-answer test FAILED - skipping this part");
        return;
    }
    PL("  SHA-256d known-answer test OK");
    uint32_t *att = (uint32_t *)malloc(runs * sizeof(uint32_t));
    if (!att) { PL("  out of memory"); return; }
    double hashes = 0;
    uint32_t t0 = micros();
    for (uint32_t r = 0; r < runs; r++) {
        uint64_t salt = (((uint64_t)rnd32() << 32) | rnd32()) & 0x7FFFFFFFFFFFFFFFULL;
        uint32_t wa, wb, mid[8], d[8], nonce = 0;
        split_salt(salt, &wa, &wb);
        salt_midstate(mid, wa, wb);
        for (;;) {
            nonce++;
            sha256d_nonce(d, mid, wa, wb, nonce);
            if (lead_zero_bits(d) >= k) break;
            if (!(nonce & 0xFF)) yield_check();
        }
        att[r] = nonce;
        hashes += nonce;
    }
    double dt = (uint32_t)(micros() - t0) / 1e6;

    double p = ldexp(1.0, -k), sum = 0, sq = 0;
    for (uint32_t i = 0; i < runs; i++) sum += att[i];
    double mean = sum / runs;
    for (uint32_t i = 0; i < runs; i++) sq += ((double)att[i] - mean) * ((double)att[i] - mean);
    qsort(att, runs, sizeof(uint32_t), cmp_u32);
    double med = (runs & 1) ? att[runs / 2] : 0.5 * ((double)att[runs / 2 - 1] + att[runs / 2]);
    uint32_t n1 = 1UL << k, le = 0, over = 0;
    double over_sum = 0;
    for (uint32_t i = 0; i < runs; i++) {
        if (att[i] <= n1) le++;
        else { over++; over_sum += att[i] - n1; }
    }
    P("  per-hash p            theory "); pn(p, 3); Serial.println();
    P("  mean attempts         sim "); pn(mean, 1); P("\ttheory "); pn(1.0 / p, 1); Serial.println();
    P("  median attempts       sim "); pn(med, 1); P("\ttheory "); pn(M_LN2 / p, 1); Serial.println();
    P("  std dev               sim "); pn(sqrt(sq / runs), 1); P("\ttheory "); pn(sqrt(1 - p) / p, 1); Serial.println();
    P("  P(success in 2^k)     sim "); pn((double)le / runs, 3); P("\ttheory "); pn(1.0 - pow(1.0 - p, (double)n1), 3);
    Serial.println();
    if (over) {
        P("  mean EXTRA attempts after 2^k failures: sim "); pn(over_sum / over, 1);
        P(" (theory "); pn(1.0 / p, 1); PL(", memoryless)");
    }
    P("  ["); Serial.print(dt, 2); P(" s, "); Serial.print(hashes / dt / 1e3, 2); PL(" kH/s double-SHA-256]");
    free(att);
}

/* ------------------------------------------------------------------ faults */
/*
 * Each gate fails independently with probability eps; an attempt is valid iff
 * none of its G gates fails.  Instead of drawing G Bernoullis per attempt we
 * walk the global gate stream and jump from fault to fault with geometric
 * gaps (one log per fault), which is exactly the same distribution.
 */
static uint32_t geom_gap(double inv_log1m) { /* # of OK gates before next fault */
    double g = floor(log(unit_open()) * inv_log1m);
    return g > 4e9 ? 4000000000UL : (uint32_t)g;
}

static void sim_faults(void) {
    const uint32_t n = FAULT_N * SCALE;
    const int k = FAULT_K;
    const double eps = FAULT_EPS, rate = RATE_HZ * SCALE;
    P("\n== FAULTS: G="); pu(G_TOTAL); P(" gates, eps="); pn(eps, 1); P(", k="); Serial.print(k);
    P(", "); pu(n); PL(" attempts ==");
    const double p = ldexp(1.0, -k);
    /* ln(1-eps) by series: log() of 1-1e-7 is useless in 32-bit floats */
    const double ln1m = -(eps + 0.5 * eps * eps);
    const double C = exp((double)G_TOTAL * ln1m);
    const double inv = 1.0 / ln1m;
    uint32_t tot[4] = {0, 0, 0, 0}; /* valid-miss valid-hit faulty-miss faulty-hit */
    uint64_t next = geom_gap(inv);   /* index of the next faulty gate */
    uint32_t t0 = micros();
    for (uint32_t i = 0; i < n; i++) {
        uint64_t hi = ((uint64_t)i + 1) * G_TOTAL;
        int valid = next >= hi;
        while (next < hi) next += 1 + (uint64_t)geom_gap(inv); /* all faults inside this attempt */
        /* correct output passes w.p. p; a wrong output is random -> also p */
        int hit = (rnd32() >> (32 - k)) == 0;
        tot[(valid ? 0 : 2) + hit]++;
        if (!(i & 0xFFFF)) yield_check();
    }
    static const char n0[] PROGMEM = "valid, misses target", n1[] PROGMEM = "valid, hits target",
                      n2[] PROGMEM = "faulty, misses target", n3[] PROGMEM = "faulty, apparent hit";
    const char *nm[4] = {n0, n1, n2, n3};
    const double th[4] = {C * (1 - p), C * p, (1 - C) * (1 - p), (1 - C) * p};
    P("  C = (1-eps)^G: theory "); Serial.print(C, 5);
    P(", simulated "); Serial.println((double)(tot[0] + tot[1]) / n, 5);
    P("  aggregate hash rate: "); pn(rate, 3); P(" H/s ("); Serial.print((int)SCALE); P(" x "); pn(RATE_HZ, 1); PL(")");
    PL("  outcome\tcount\tsim prob\ttheory\tsim /s\ttheory /s");
    for (int i = 0; i < 4; i++) {
        double sp = (double)tot[i] / n;
        P("  "); Serial.print((const __FlashStringHelper *)nm[i]); PT();
        pu(tot[i]); PT(); Serial.print(sp, 5); PT(); Serial.print(th[i], 5); PT();
        pn(rate * sp, 2); PT(); pn(rate * th[i], 2); Serial.println();
    }
    double ver = rate * C * p;
    P("  verified successes/s: "); pn(ver, 2); P("; mean time to one: "); pn(1.0 / ver, 4);
    P(" s (fault-free "); pn(1.0 / (rate * p), 4); P(" s, ratio 1/C = "); Serial.print(1.0 / C, 4); PL(")");
    psec(t0);
}

/* -------------------------------------------------------------------- main */
static void run_all(void) {
#if defined(ARDUINO_ARCH_ESP32)
    seed_rng(SEED ? (uint32_t)SEED : esp_random());
#else
    seed_rng(SEED ? (uint32_t)SEED : (uint32_t)micros());
#endif
#if RUN_GATES
    sim_gates();
#endif
#if RUN_DIODE
    sim_diode();
#endif
#if RUN_POW
    sim_pow();
#endif
#if RUN_FAULTS
    sim_faults();
#endif
    PL("\ndone.");
}

void setup() {
    Serial.begin(115200);
    uint32_t t = millis();
    while (!Serial && millis() - t < 3000) { /* wait for native-USB serial */ }
    delay(500);
    run_all();
}

void loop() {
    delay(1000);
}
