#!/usr/bin/env python3
"""Build, verify and benchmark the sang_inflate_raw AVX2/BMI2 DEFLATE kernel.

Correctness is checked against Python's zlib (wbits=-15) and against an
independent LZ77 model for hand-built streams; throughput is compared with
the system zlib, libdeflate (only if actually present) and Python's zlib.
"""
import argparse
import ctypes
import heapq
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
DATA = os.path.join(BUILD, "data")

OK, E_TRUNC, E_BTYPE, E_STORED, E_TABLE, E_SYM, E_DIST, E_OVER, E_ARG = 0, -1, -2, -3, -4, -5, -6, -7, -8
ERR_NAMES = {0: "OK", -1: "TRUNCATED", -2: "BAD_BLOCK_TYPE", -3: "STORED_LEN", -4: "BAD_TABLE",
             -5: "BAD_SYMBOL", -6: "BAD_DISTANCE", -7: "OVERFLOW", -8: "ARG"}

CFLAGS = ["-O3", "-mavx2", "-mbmi2", "-Wall", "-Wextra"]


def sh(cmd, check=True, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if check and r.returncode != 0:
        sys.stderr.write("command failed: %s\n%s%s\n" % (" ".join(cmd), r.stdout, r.stderr))
        raise SystemExit(2)
    return r


# ---------------------------------------------------------------- toolchain

def probe_lib(cc, header, call, lib):
    src = os.path.join(BUILD, "probe.c")
    with open(src, "w") as f:
        f.write("#include <%s>\nint main(void){%s}\n" % (header, call))
    r = sh([cc, src, "-o", os.path.join(BUILD, "probe"), "-l" + lib], check=False)
    return r.returncode == 0


def pkg_version(name):
    if not shutil.which("pkg-config"):
        return None
    r = sh(["pkg-config", "--modversion", name], check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def build_all(cc):
    os.makedirs(DATA, exist_ok=True)
    info = {"cc": cc, "cc_version": sh([cc, "--version"]).stdout.splitlines()[0]}
    info["zlib_header"] = os.path.exists("/usr/include/zlib.h")
    info["libdeflate_header"] = os.path.exists("/usr/include/libdeflate.h")
    info["zlib_pkg"] = pkg_version("zlib")
    info["libdeflate_pkg"] = pkg_version("libdeflate")
    have_z = probe_lib(cc, "zlib.h", "z_stream s; return inflateInit2(&s,-15);", "z")
    have_ld = probe_lib(cc, "libdeflate.h", "return libdeflate_alloc_decompressor()==0;", "deflate")
    info["have_zlib"], info["have_libdeflate"] = have_z, have_ld

    src_c = os.path.join(HERE, "inflate_avx2.c")
    bench_c = os.path.join(HERE, "inflate_bench.c")
    defs, libs = [], []
    if have_z:
        defs.append("-DHAVE_ZLIB"); libs.append("-lz")
    if have_ld:
        defs.append("-DHAVE_LIBDEFLATE"); libs.append("-ldeflate")

    sh([cc] + CFLAGS + ["-shared", "-fPIC", src_c, "-o", os.path.join(BUILD, "libsanginflate.so")])
    sh([cc] + CFLAGS + defs + [src_c, bench_c, "-o", os.path.join(BUILD, "inflate_bench")] + libs)
    san = sh([cc, "-O1", "-g", "-mavx2", "-mbmi2", "-fsanitize=address,undefined",
              "-fno-sanitize-recover=undefined"] + defs + [src_c, bench_c, "-o",
              os.path.join(BUILD, "inflate_bench_asan")] + libs, check=False)
    info["asan"] = san.returncode == 0
    return info


def freestanding_check(cc, results):
    """Standalone object must have zero undefined symbols and link into a no-libc ELF."""
    obj = os.path.join(BUILD, "inflate_avx2_freestanding.o")
    flags = ["-ffreestanding", "-fno-stack-protector", "-mno-red-zone", "-O3", "-mavx2", "-mbmi2"]
    sh([cc] + flags + ["-Wall", "-Wextra", "-c", os.path.join(HERE, "inflate_avx2.c"), "-o", obj])
    undef = sh(["nm", "-u", obj]).stdout.split()
    results.check("freestanding object compiles (-ffreestanding -fno-stack-protector -mno-red-zone -O3 -mavx2 -mbmi2)", True)
    results.check("freestanding object has no undefined symbols (nm -u empty)", not undef, str(undef))

    raw = zlib.compressobj(9, zlib.DEFLATED, -15)
    text = (b"freestanding sang_inflate_raw smoke test payload; " * 40) + bytes(range(256)) * 3
    comp = raw.compress(text) + raw.flush()
    def arr(b):
        return ",".join(str(x) for x in b)
    with open(os.path.join(BUILD, "smoke_data.h"), "w") as f:
        f.write("static const unsigned char k_comp[]={%s};\nstatic const unsigned char k_orig[]={%s};\n"
                % (arr(comp), arr(text)))
    exe = os.path.join(BUILD, "freestanding_smoke")
    r = sh([cc] + flags + ["-nostdlib", "-static", "-I", BUILD, "-I", HERE,
                           os.path.join(HERE, "freestanding_smoke.c"), obj, "-o", exe], check=False)
    results.check("freestanding object links into a -nostdlib -static ELF", r.returncode == 0, r.stderr)
    if r.returncode == 0:
        run = sh([exe], check=False)
        results.check("no-libc ELF decodes and verifies its embedded stream (exit 0)", run.returncode == 0,
                      "exit=%d" % run.returncode)


# ---------------------------------------------------------------- results

class Results:
    def __init__(self):
        self.total = 0
        self.failed = []

    def check(self, name, cond, detail=""):
        self.total += 1
        if not cond:
            self.failed.append("%s %s" % (name, detail))
            print("  FAIL: %s %s" % (name, detail))


# ---------------------------------------------------------------- stream builders

class BW:
    """LSB-first bit writer."""

    def __init__(self):
        self.v = 0
        self.n = 0

    def put(self, val, nbits):
        self.v |= val << self.n
        self.n += nbits

    def huff(self, code, nbits):
        r = 0
        for i in range(nbits):
            r |= ((code >> i) & 1) << (nbits - 1 - i)
        self.put(r, nbits)

    def bytes(self):
        return self.v.to_bytes((self.n + 7) // 8, "little")


LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
LEN_EXTRA = [0] * 8 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4 + [0]
DST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049,
            3073, 4097, 6145, 8193, 12289, 16385, 24577]
DST_EXTRA = [0, 0, 0, 0] + [i for i in range(1, 14) for _ in (0, 1)]


def len_sym(length):
    for s in range(28, -1, -1):
        if length >= LEN_BASE[s]:
            if s == 28 and length != 258:
                continue
            return 257 + s
    raise ValueError(length)


def dst_sym(dist):
    for s in range(29, -1, -1):
        if dist >= DST_BASE[s]:
            return s
    raise ValueError(dist)


def canon_codes(lens):
    maxl = max(lens) if lens else 0
    count = [0] * (maxl + 2)
    for l in lens:
        if l:
            count[l] += 1
    code, nxt = 0, {}
    for l in range(1, maxl + 1):
        code = (code + count[l - 1]) << 1 if l > 1 else 0
        nxt[l] = code
    out = {}
    for s, l in enumerate(lens):
        if l:
            out[s] = (nxt[l], l)
            nxt[l] += 1
    return out


def fixed_lens():
    return [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8


# Items: ("l", byte) ("m", length, dist) ("S", litlen_sym) ("D", dist_sym) raw symbols
def emit_items(bw, items, lit_codes, dst_codes, eob=True):
    def put_sym(codes, s):
        c, n = codes[s]
        bw.huff(c, n)

    for it in items:
        if it[0] == "l":
            put_sym(lit_codes, it[1])
        elif it[0] == "m":
            _, length, dist = it
            ls, ds = len_sym(length), dst_sym(dist)
            put_sym(lit_codes, ls)
            bw.put(length - LEN_BASE[ls - 257], LEN_EXTRA[ls - 257])
            put_sym(dst_codes, ds)
            bw.put(dist - DST_BASE[ds], DST_EXTRA[ds])
        elif it[0] == "S":
            put_sym(lit_codes, it[1])
        elif it[0] == "D":
            put_sym(dst_codes, it[1])
        elif it[0] == "R":
            bw.put(it[1], it[2])
    if eob:
        put_sym(lit_codes, 256)


FIXED_LIT = canon_codes(fixed_lens())
FIXED_DST = {s: (s, 5) for s in range(32)}


def fixed_block(bw, items, final=1):
    bw.put(final, 1)
    bw.put(1, 2)
    emit_items(bw, items, FIXED_LIT, FIXED_DST)


def stored_block(bw, data, final=1, nlen_xor=0):
    bw.put(final, 1)
    bw.put(0, 2)
    bw.n = (bw.n + 7) // 8 * 8
    n = len(data)
    bw.put(n, 16)
    bw.put((n ^ 0xFFFF) ^ nlen_xor, 16)
    for b in data:
        bw.put(b, 8)


def dyn_block(bw, lit_lens, dst_lens, items, final=1, hlit=None, hdist=None,
              pre_lens=None, header_syms=None, eob=True):
    """Dynamic block. header_syms overrides the (sym, extra, extra_bits) code-length stream."""
    hlit = hlit if hlit is not None else len(lit_lens)
    hdist = hdist if hdist is not None else len(dst_lens)
    pre_lens = pre_lens if pre_lens is not None else [4] * 16 + [0] * 3
    bw.put(final, 1)
    bw.put(2, 2)
    bw.put(hlit - 257, 5)
    bw.put(hdist - 1, 5)
    order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
    bw.put(19 - 4, 4)
    for s in order:
        bw.put(pre_lens[s], 3)
    pcodes = canon_codes(pre_lens)
    syms = header_syms if header_syms is not None else [(l, 0, 0) for l in (list(lit_lens) + list(dst_lens))]
    for s, ev, eb in syms:
        c, n = pcodes[s]
        bw.huff(c, n)
        bw.put(ev, eb)
    emit_items(bw, items, canon_codes(lit_lens), canon_codes(dst_lens), eob)


def huffman_lens(freqs, maxlen=15):
    """Plain Huffman lengths; raises if any exceeds maxlen."""
    heap = [(f, i, (i,)) for i, f in enumerate(freqs) if f > 0]
    heapq.heapify(heap)
    lens = [0] * len(freqs)
    if len(heap) == 1:
        lens[heap[0][2][0]] = 1
        return lens
    uid = len(freqs)
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            lens[s] += 1
        heapq.heappush(heap, (f1 + f2, uid, s1 + s2))
        uid += 1
    if max(lens) > maxlen:
        raise ValueError("too deep")
    return lens


def model_decode(items, start=b""):
    out = bytearray(start)
    for it in items:
        if it[0] == "l":
            out.append(it[1])
        else:
            _, length, dist = it
            assert dist <= len(out)
            for _ in range(length):
                out.append(out[-dist])
    return bytes(out)


def random_items(rng, lit_syms, dst_syms, n_items, start_len=0):
    """Random valid token stream restricted to the given symbol sets."""
    items, out_len = [], start_len
    lit_only = [s for s in lit_syms if s < 256]
    len_syms = [s for s in lit_syms if 257 <= s <= 285]
    for _ in range(n_items):
        if len_syms and dst_syms and out_len > 0 and rng.random() < 0.5:
            ls = rng.choice(len_syms)
            ok = [d for d in dst_syms if DST_BASE[d] <= out_len]
            if ok:
                ds = rng.choice(ok)
                length = LEN_BASE[ls - 257] + rng.randrange(1 << LEN_EXTRA[ls - 257])
                if ls == 285:
                    length = 258
                elif length > 257 and ls == 284:
                    length = 257
                hi = min(DST_BASE[ds] + (1 << DST_EXTRA[ds]) - 1, out_len)
                dist = rng.randrange(DST_BASE[ds], hi + 1)
                items.append(("m", length, dist))
                out_len += length
                continue
        items.append(("l", rng.choice(lit_only)))
        out_len += 1
    return items


# ---------------------------------------------------------------- reference helpers

def ref_inflate(data, cap=None):
    """(ok, output) according to Python zlib with raw wbits."""
    d = zlib.decompressobj(-15)
    try:
        out = d.decompress(data, (cap + 1) if cap is not None else 0)
    except zlib.error:
        return False, b""
    if not d.eof:
        return False, b""
    if cap is not None and len(out) > cap:
        return False, b""
    return True, out


class Lib:
    def __init__(self):
        self.lib = ctypes.CDLL(os.path.join(BUILD, "libsanginflate.so"))
        f = self.lib.sang_inflate_raw
        f.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                      ctypes.POINTER(ctypes.c_size_t)]
        f.restype = ctypes.c_int

    def inflate(self, data, cap):
        buf = ctypes.create_string_buffer(max(cap, 1))
        n = ctypes.c_size_t(12345)
        rc = self.lib.sang_inflate_raw(data, len(data), buf, cap, ctypes.byref(n))
        return rc, (buf.raw[:n.value] if rc == 0 else b""), n.value


# ---------------------------------------------------------------- payloads

SYL = ["ka", "to", "ri", "ne", "so", "mu", "ta", "le", "vo", "shi", "an", "er", "ion", "al", "st", "pr",
       "con", "de", "re", "in", "or", "ex", "mi", "po", "du", "ge", "fa", "bu", "ly", "ing"]


def vocab(rng, n):
    seen, words = set(), []
    while len(words) < n:
        w = "".join(rng.choice(SYL) for _ in range(rng.randrange(1, 4)))
        if w not in seen:
            seen.add(w)
            words.append(w)
    return words


def gen_prose(size, seed):
    rng = random.Random(seed)
    words = vocab(rng, 3000)
    cum, t = [], 0.0
    for r in range(len(words)):
        t += 1.0 / (r + 1)
        cum.append(t)
    import bisect
    out, total = [], 0
    while total < size:
        sent = []
        for i in range(rng.randrange(6, 20)):
            w = words[min(bisect.bisect_left(cum, rng.random() * t), len(words) - 1)]
            sent.append(w.capitalize() if i == 0 else w)
        s = " ".join(sent) + rng.choice([".", ".", ".", "!", "?"]) + (" " if rng.random() > 0.08 else "\n\n")
        out.append(s)
        total += len(s)
    return "".join(out).encode()[:size]


def gen_json(size, seed):
    rng = random.Random(seed)
    words = vocab(rng, 800)
    out, total, i = [], 0, 0
    while total < size:
        rec = {"id": 100000 + i * 7 + rng.randrange(7), "name": words[rng.randrange(800)].title() + " " + words[rng.randrange(800)].title(),
               "email": "%s%d@%s.example.com" % (words[rng.randrange(800)], rng.randrange(1000), words[rng.randrange(60)]),
               "active": rng.random() > 0.3, "score": round(rng.random() * 100, 3),
               "tags": [words[rng.randrange(120)] for _ in range(rng.randrange(1, 6))],
               "address": {"city": words[rng.randrange(300)].title(), "zip": "%05d" % rng.randrange(100000), "geo": [round(rng.random() * 180 - 90, 5), round(rng.random() * 360 - 180, 5)]},
               "created": "2026-%02d-%02dT%02d:%02d:%02dZ" % (rng.randrange(1, 13), rng.randrange(1, 29), rng.randrange(24), rng.randrange(60), rng.randrange(60))}
        s = json.dumps(rec) + ",\n"
        out.append(s)
        total += len(s)
        i += 1
    return ("[" + "".join(out)).encode()[:size]


def gen_source(size, seed):
    rng = random.Random(seed)
    ids = vocab(rng, 400)
    ty = ["u32", "u64", "usize", "i32", "f64", "&str", "Vec<u8>", "Option<usize>"]
    out, total = [], 0
    while total < size:
        name = "_".join(rng.sample(ids, 2))
        lines = ["/// %s the %s of a %s." % (rng.choice(["Computes", "Returns", "Validates"]), rng.choice(ids), rng.choice(ids)),
                 "pub fn %s(%s: %s, %s: %s) -> %s {" % (name, ids[rng.randrange(60)], rng.choice(ty), ids[rng.randrange(60)], rng.choice(ty), rng.choice(ty))]
        for _ in range(rng.randrange(3, 14)):
            k = rng.randrange(5)
            a, b, c = (rng.choice(ids) for _ in range(3))
            if k == 0:
                lines.append("    let %s = %s.%s(%s, %d);" % (a, b, c, rng.choice(ids), rng.randrange(1000)))
            elif k == 1:
                lines.append("    if %s > %d { return %s.%s(); }" % (a, rng.randrange(256), b, c))
            elif k == 2:
                lines.append("    for %s in 0..%s.len() {" % (a[:1], b))
                lines.append("        %s[%s] ^= %s as u8;" % (c, a[:1], rng.choice(ids)))
                lines.append("    }")
            elif k == 3:
                lines.append("    // %s: %s %s" % (a, b, c))
            else:
                lines.append("    match %s { Some(%s) => %s, None => %d }" % (a, b, c, rng.randrange(64)))
        lines.append("}\n")
        s = "\n".join(lines) + "\n"
        out.append(s)
        total += len(s)
    return "".join(out).encode()[:size]


def gen_repetitive(size, seed):
    rng = random.Random(seed)
    hosts = ["srv-%02d" % i for i in range(12)]
    out, total, i = [], 0, 0
    while total < size:
        s = "2026-03-14T09:%02d:%02d.%03dZ INFO  %s request id=%08d method=GET path=/api/v1/items/%d status=200 bytes=%d\n" % (
            (i // 3600) % 60, (i // 60) % 60, i % 1000, hosts[i % 12], i, rng.randrange(40), 512 + rng.randrange(8) * 64)
        out.append(s)
        total += len(s)
        i += 1
    return "".join(out).encode()[:size]


GENS = {"json": gen_json, "source": gen_source, "prose": gen_prose, "repetitive": gen_repetitive}
SIZES = {"1KiB": 1 << 10, "64KiB": 64 << 10, "1MiB": 1 << 20, "8MiB": 8 << 20}


def deflate(data, level=6, strategy=zlib.Z_DEFAULT_STRATEGY):
    c = zlib.compressobj(level, zlib.DEFLATED, -15, 8, strategy)
    return c.compress(data) + c.flush()


# ---------------------------------------------------------------- correctness

def expect(res, lib, name, stream, want_rc, want_out=None, cap=None, check_zlib=True):
    cap = cap if cap is not None else (len(want_out) if want_out is not None else 1 << 16)
    rc, out, n = lib.inflate(stream, cap)
    ok = rc == want_rc and (want_out is None or out == want_out)
    res.check(name, ok, "rc=%s (%s) want %s (%s)" % (rc, ERR_NAMES.get(rc), want_rc, ERR_NAMES.get(want_rc)))
    if check_zlib:
        zok, zout = ref_inflate(stream, cap)
        res.check(name + " [zlib agrees]", zok == (want_rc == OK) and (not zok or zout == out),
                  "zlib ok=%s sang rc=%d" % (zok, rc))


def test_valid(res, lib, name, stream, want, prefixes="auto"):
    """Exact-cap success, overflow at cap-1, slack cap, zlib agreement, truncation rejection."""
    expect(res, lib, name + " exact", stream, OK, want, cap=len(want))
    rc, out, n = lib.inflate(stream, len(want) + 77)
    res.check(name + " slack-cap", rc == OK and out == want)
    if want:
        rc, _, _ = lib.inflate(stream, len(want) - 1)
        res.check(name + " cap-1 -> OVERFLOW", rc == E_OVER, "rc=%d" % rc)
    cuts = range(len(stream)) if (prefixes == "all" or (prefixes == "auto" and len(stream) <= 600)) \
        else sorted(set(random.Random(len(stream)).randrange(len(stream)) for _ in range(40)))
    bad = []
    for k in cuts:
        rc, _, _ = lib.inflate(stream[:k], len(want) + 8)
        zok, _ = ref_inflate(stream[:k], len(want) + 8)
        if rc == OK or zok:
            bad.append((k, rc, zok))
    res.check(name + " truncated prefixes rejected", not bad, str(bad[:3]))


def run_correctness(res, lib, args):
    rng = random.Random(1234)

    print("[1] basic shapes")
    for label, data in [("empty", b""), ("1-byte", b"x"), ("2-byte", b"ab"), ("zeros-300", bytes(300)),
                        ("ascii-1k", bytes(rng.randrange(32, 127) for _ in range(1024)))]:
        test_valid(res, lib, "zlib-l6 " + label, deflate(data, 6), data)
    # empty / minimal hand-built streams
    bw = BW(); fixed_block(bw, []); test_valid(res, lib, "fixed empty", bw.bytes(), b"")
    bw = BW(); stored_block(bw, b""); test_valid(res, lib, "stored empty", bw.bytes(), b"")
    res.check("0-byte input -> TRUNCATED", lib.inflate(b"", 10)[0] == E_TRUNC)
    res.check("0-byte input, cap 0 -> TRUNCATED", lib.inflate(b"", 0)[0] == E_TRUNC)

    print("[2] stored blocks")
    for n in (1, 5, 255, 256, 4096, 65535, 65536, 200000):
        data = bytes(rng.randrange(256) for _ in range(n))
        test_valid(res, lib, "zlib-l0 stored %d" % n, deflate(data, 0), data, prefixes="sample")
    bw = BW(); stored_block(bw, b"abc", final=0); stored_block(bw, b"", final=0); stored_block(bw, b"defg", final=1)
    test_valid(res, lib, "stored x3 incl. empty", bw.bytes(), b"abcdefg")
    # bit-misaligned stored block: fixed block then stored block
    bw = BW(); fixed_block(bw, [("l", 1), ("l", 2), ("l", 3)], final=0); stored_block(bw, b"XYZ", final=1)
    test_valid(res, lib, "fixed then stored (unaligned)", bw.bytes(), bytes([1, 2, 3]) + b"XYZ")

    print("[3] fixed Huffman")
    for lvl_name, strat in (("Z_FIXED", zlib.Z_FIXED),):
        for n in (10, 1000, 70000):
            data = bytes(rng.choice(b"abcdefgh \n") for _ in range(n))
            test_valid(res, lib, "zlib %s %d" % (lvl_name, n), deflate(data, 9, strat), data, prefixes="sample")
    items = [("l", c) for c in range(256)]
    bw = BW(); fixed_block(bw, items); test_valid(res, lib, "fixed all 256 literals", bw.bytes(), bytes(range(256)))
    bw = BW(); fixed_block(bw, [("l", 7)] + [("m", 258, 1)] * 40)
    test_valid(res, lib, "fixed RLE 258 x40", bw.bytes(), bytes([7]) * (1 + 258 * 40))
    items = [("l", i) for i in range(40)] + [("m", 258, 40), ("m", 3, 1), ("m", 258, 40)]
    bw = BW(); fixed_block(bw, items); test_valid(res, lib, "fixed long/short mix", bw.bytes(), model_decode(items))
    # max distance 32768 and every length 3..258 / distance-symbol edge
    prefix = [("l", rng.randrange(256)) for _ in range(32768)]
    items = prefix + [("m", 258, 32768), ("m", 3, 32768), ("m", 100, 24577), ("m", 4, 16385)]
    bw = BW(); fixed_block(bw, items); test_valid(res, lib, "fixed dist 32768 edge", bw.bytes(), model_decode(items), prefixes="sample")
    items = [("l", rng.randrange(256)) for _ in range(300)]
    items += [("m", L, 1 + (L * 7) % 300) for L in range(3, 259)]
    bw = BW(); fixed_block(bw, items); test_valid(res, lib, "fixed every length 3..258", bw.bytes(), model_decode(items), prefixes="sample")
    items = [("l", rng.randrange(256)) for _ in range(32768)]
    for s in range(30):
        items.append(("m", 5, DST_BASE[s]))
        items.append(("m", 5, min(32768, DST_BASE[s] + (1 << DST_EXTRA[s]) - 1)))
    bw = BW(); fixed_block(bw, items); test_valid(res, lib, "fixed every distance symbol", bw.bytes(), model_decode(items), prefixes="sample")

    print("[4] dynamic Huffman (zlib-produced)")
    for kind in GENS:
        for n in (3000, 100000):
            data = GENS[kind](n, 7)
            for lvl in (1, 6, 9):
                test_valid(res, lib, "zlib-l%d dyn %s %d" % (lvl, kind, n), deflate(data, lvl), data, prefixes="sample")
    data = GENS["prose"](50000, 3)
    test_valid(res, lib, "Z_HUFFMAN_ONLY", deflate(data, 6, zlib.Z_HUFFMAN_ONLY), data, prefixes="sample")
    test_valid(res, lib, "Z_RLE", deflate(bytes([9]) * 5000 + data[:2000], 6, zlib.Z_RLE), bytes([9]) * 5000 + data[:2000], prefixes="sample")
    test_valid(res, lib, "Z_FILTERED", deflate(data, 6, zlib.Z_FILTERED), data, prefixes="sample")

    print("[5] dynamic Huffman (hand-built: deep codes, subtables, edge tables)")
    deep_ok = 0
    for trial in range(200):
        r2 = random.Random(5000 + trial)
        lit_syms = sorted(set([256] + r2.sample(range(0, 256), r2.randrange(2, 200)) + r2.sample(range(257, 286), r2.randrange(1, 29))))
        dst_syms = sorted(r2.sample(range(30), r2.randrange(1, 30)))
        freqs = [0] * 286
        for s in lit_syms:
            freqs[s] = max(1, int(2 ** (r2.random() * (14 if trial % 2 else 6))))
        dfreqs = [0] * 30
        for s in dst_syms:
            dfreqs[s] = max(1, int(2 ** (r2.random() * (14 if trial % 3 == 0 else 5))))
        try:
            ll, dl = huffman_lens(freqs), huffman_lens(dfreqs)
        except ValueError:
            continue
        if max(ll) > 11 or max(dl) > 8:
            deep_ok += 1
        items = random_items(r2, lit_syms, dst_syms, 1500)
        bw = BW(); dyn_block(bw, ll, dl, items)
        test_valid(res, lib, "dyn random code #%d (max litlen %d, max dist %d)" % (trial, max(ll), max(dl)),
                   bw.bytes(), model_decode(items), prefixes="sample")
    res.check("hand-built dynamic tests exercised subtables (>=10 codes deeper than root)", deep_ok >= 10, "deep=%d" % deep_ok)

    # staircase code: lengths 1..14,15,15 force 15-bit codes through the subtable path
    stair = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15]
    ll = [0] * 286
    for s, l in zip([256] + list(range(15)), stair):
        ll[s] = l
    items = [("l", s) for s in range(15) for _ in range(3)]
    bw = BW(); dyn_block(bw, ll, [1], items)
    test_valid(res, lib, "dyn staircase 15-bit literal codes", bw.bytes(), model_decode(items))

    ll = [0] * 286
    for s, l in zip([256, 97, 98, 257, 258], [1, 2, 3, 4, 4]):
        ll[s] = l
    dl = [0] * 30
    for s, l in zip(range(16), stair):
        dl[s] = l
    items = [("l", 97), ("l", 98)] * 150
    for s in range(16):
        items += [("m", 3, DST_BASE[s]), ("m", 4, DST_BASE[s] + (1 << DST_EXTRA[s]) - 1 if s < 15 else 256)]
    bw = BW(); dyn_block(bw, ll, dl, items)
    test_valid(res, lib, "dyn deep (15-bit) distance codes", bw.bytes(), model_decode(items))

    ll = [0] * 286
    for s in (256, 65, 66, 67):
        ll[s] = 2
    items = [("l", 65), ("l", 66), ("l", 67)] * 50
    bw = BW(); dyn_block(bw, ll, [0], items)
    test_valid(res, lib, "dyn literals-only, empty distance code", bw.bytes(), model_decode(items))

    ll = [0] * 286
    for s, l in zip([257, 256, 97, 98], [1, 2, 3, 3]):
        ll[s] = l
    items = [("l", 97), ("l", 98), ("m", 3, 1), ("m", 3, 1), ("l", 97)]
    bw = BW(); dyn_block(bw, ll, [1], items)
    test_valid(res, lib, "dyn single 1-bit distance code", bw.bytes(), model_decode(items))

    ll = [0] * 286; ll[256] = 1
    bw = BW(); dyn_block(bw, ll, [0], [])
    test_valid(res, lib, "dyn EOB-only single 1-bit code", bw.bytes(), b"")

    # header RLE using precode symbols 16/17/18
    ll = [0] * 286
    for s in (97, 98, 99, 100, 101, 102, 106, 256):
        ll[s] = 3
    allsyms = ll + [0]
    hs, i = [], 0
    while i < len(allsyms):
        v = allsyms[i]
        j = i
        while j < len(allsyms) and allsyms[j] == v:
            j += 1
        run = j - i
        if v == 0 and run >= 11:
            take = min(run, 138); hs.append((18, take - 11, 7)); i += take
        elif v == 0 and run >= 3:
            take = min(run, 10); hs.append((17, take - 3, 3)); i += take
        elif v != 0 and run >= 4:
            hs.append((v, 0, 0)); take = min(run - 1, 6); hs.append((16, take - 3, 2)); i += 1 + take
        else:
            hs.append((v, 0, 0)); i += 1
    pre = [0] * 19
    pre[3] = pre[16] = pre[17] = pre[18] = 2
    used = {h[0] for h in hs}
    res.check("header RLE test uses 16, 17 and 18", {16, 17, 18} <= used, str(used))
    items = [("l", c) for c in (97, 98, 99, 100, 101, 102, 106)] * 20
    bw = BW(); dyn_block(bw, ll, [0], items, pre_lens=pre, header_syms=hs)
    test_valid(res, lib, "dyn header using codes 16/17/18", bw.bytes(), model_decode(items))

    print("[6] multi-block streams")
    parts = [GENS[k](9000, 11) for k in GENS]
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    stream = b"".join(c.compress(p) + c.flush(zlib.Z_FULL_FLUSH) for p in parts[:-1]) + c.compress(parts[-1]) + c.flush()
    test_valid(res, lib, "zlib sync-flush multi-block", stream, b"".join(parts), prefixes="sample")
    data = GENS["json"](3 << 20, 5)
    test_valid(res, lib, "zlib l1 3MiB many blocks", deflate(data, 1), data, prefixes="sample")
    bw = BW()
    items1 = [("l", 65)] + [("m", 250, 1)]
    fixed_block(bw, items1, final=0)
    stored_block(bw, b"--mid--", final=0)
    ll = [0] * 286
    for s, l in zip([256, 97, 98, 257], [2, 2, 2, 2]):
        ll[s] = l
    items3 = [("l", 97), ("l", 98), ("m", 3, 1), ("m", 3, 1)]
    dyn_block(bw, ll, [1], items3, final=0)
    items4 = [("l", 33), ("m", 5, 3)]
    fixed_block(bw, items4, final=0)
    items5 = [("m", 9, 1)]
    fixed_block(bw, items5, final=1)
    want = model_decode(items1) + b"--mid--"
    for it in (items3, items4, items5):
        want = model_decode(it, want)
    test_valid(res, lib, "mixed fixed/stored/dynamic/fixed/fixed", bw.bytes(), want)
    # trailing garbage after final block is ignored
    data = b"trailing" * 10
    z = deflate(data) + b"\xde\xad\xbe\xef"
    rc, out, n = lib.inflate(z, len(data))
    res.check("trailing bytes after final block ignored", rc == OK and out == data)

    print("[7] overlapping copies (distance < length)")
    for d in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 257):
        r2 = random.Random(d)
        seed_bytes = [("l", r2.randrange(256)) for _ in range(d)]
        for length in (3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 258):
            items = seed_bytes + [("m", length, d), ("m", length, d)]
            bw = BW(); fixed_block(bw, items)
            test_valid(res, lib, "overlap fixed dist=%d len=%d" % (d, length), bw.bytes(), model_decode(items), prefixes="none")
        items = seed_bytes + [("m", 258, d)] * 6 + [("l", 1)] + [("m", 5, d)]
        bw = BW(); fixed_block(bw, items)
        test_valid(res, lib, "overlap fixed dist=%d repeated" % d, bw.bytes(), model_decode(items))
        # same distance via zlib's own dynamic encoder
        pat = bytes(r2.randrange(256) for _ in range(d))
        data = pat * (4000 // d + 3)
        test_valid(res, lib, "overlap zlib dist=%d" % d, deflate(data, 9), data, prefixes="none")
    # copies placed so the 32-byte slack path is skipped: tight output cap at every tail position
    items = [("l", 5), ("l", 6), ("l", 7)] + [("m", 258, 3)]
    bw = BW(); fixed_block(bw, items); want = model_decode(items)
    for cap in range(len(want) - 40, len(want) + 40):
        rc, out, _ = lib.inflate(bw.bytes(), cap)
        res.check("tight cap %d vs %d" % (cap, len(want)), (rc == OK and out == want) if cap >= len(want) else rc == E_OVER)

    print("[8] malformed / hostile streams")
    def mk(fn):
        bw = BW(); fn(bw); return bw.bytes()
    expect(res, lib, "BTYPE=3", bytes([0x07]), E_BTYPE)
    expect(res, lib, "BTYPE=3 non-final", bytes([0x06, 0, 0]), E_BTYPE)
    expect(res, lib, "stored LEN/NLEN mismatch", mk(lambda b: stored_block(b, b"abc", nlen_xor=1)), E_STORED)
    expect(res, lib, "stored header truncated", mk(lambda b: stored_block(b, b"abc"))[:3], E_TRUNC)
    expect(res, lib, "stored data truncated", mk(lambda b: stored_block(b, b"abcdef"))[:-2], E_TRUNC)
    expect(res, lib, "stored overflow", mk(lambda b: stored_block(b, b"abcdef")), E_OVER, cap=5)
    expect(res, lib, "stored only bits then EOF", bytes([0x01]), E_TRUNC)
    expect(res, lib, "fixed: dist before start (empty out)", mk(lambda b: fixed_block(b, [("m", 3, 1)])), E_DIST)
    expect(res, lib, "fixed: dist 2 after 1 literal", mk(lambda b: fixed_block(b, [("l", 97), ("m", 3, 2)])), E_DIST)
    expect(res, lib, "fixed: dist 32768 after 100 bytes", mk(lambda b: fixed_block(b, [("l", 1)] * 100 + [("m", 3, 32768)])), E_DIST)
    expect(res, lib, "fixed: dist symbol 30", mk(lambda b: fixed_block(b, [("l", 97), ("S", 257), ("D", 30)])), E_SYM)
    expect(res, lib, "fixed: dist symbol 31", mk(lambda b: fixed_block(b, [("l", 97), ("S", 257), ("D", 31)])), E_SYM)
    expect(res, lib, "fixed: litlen symbol 286", mk(lambda b: fixed_block(b, [("l", 97), ("S", 286)])), E_SYM)
    expect(res, lib, "fixed: litlen symbol 287", mk(lambda b: fixed_block(b, [("l", 97), ("S", 287)])), E_SYM)
    good = mk(lambda b: fixed_block(b, [("l", 97)] * 10 + [("m", 100, 5)]))
    for cap in (0, 1, 9, 10, 50, 109):
        expect(res, lib, "fixed: match overflow cap=%d" % cap, good, E_OVER, cap=cap)
    expect(res, lib, "fixed: literal overflow cap=0", mk(lambda b: fixed_block(b, [("l", 1)])), E_OVER, cap=0)
    expect(res, lib, "fixed: no end-of-block", good[:-1], E_TRUNC)
    expect(res, lib, "non-final block then EOF", mk(lambda b: fixed_block(b, [("l", 65)], final=0)), E_TRUNC)

    base_ll = [0] * 286
    for s, l in zip([256, 97, 98, 257], [2, 2, 2, 2]):
        base_ll[s] = l
    items = [("l", 97), ("l", 98)]
    def dynb(**kw):
        ll = kw.pop("ll", base_ll)
        dl = kw.pop("dl", [1])
        it = kw.pop("items", items)
        bw = BW(); dyn_block(bw, ll, dl, it, **kw); return bw.bytes()
    expect(res, lib, "dyn baseline valid", dynb(), OK, b"ab")
    expect(res, lib, "dyn HLIT=287", dynb(ll=base_ll + [0], hlit=287), E_TABLE)
    expect(res, lib, "dyn HLIT=288", dynb(ll=base_ll + [0, 0], hlit=288), E_TABLE)
    expect(res, lib, "dyn HDIST=31", dynb(dl=[1] + [0] * 30), E_TABLE)
    over = list(base_ll); over[99] = 1
    expect(res, lib, "dyn litlen over-subscribed", dynb(ll=over), E_TABLE)
    inc = list(base_ll); inc[257] = 0
    expect(res, lib, "dyn litlen incomplete (3 x 2-bit)", dynb(ll=inc), E_TABLE)
    inc2 = [0] * 286; inc2[256] = 2; inc2[97] = 2
    expect(res, lib, "dyn litlen incomplete (2 x 2-bit, no match)", dynb(ll=inc2, items=[("l", 97)]), E_TABLE)
    noeob = list(base_ll); noeob[256] = 0; noeob[99] = 2
    expect(res, lib, "dyn missing end-of-block code", dynb(ll=noeob, items=[("l", 97)], eob=False), E_TABLE)
    odst = dynb(dl=[1, 1, 1])
    expect(res, lib, "dyn distance over-subscribed", odst, E_TABLE)
    idst = dynb(dl=[2, 2, 0])
    expect(res, lib, "dyn distance incomplete (2 x 2-bit)", idst, E_TABLE)
    expect(res, lib, "dyn precode over-subscribed", dynb(pre_lens=[4] * 17 + [0, 0]), E_TABLE, check_zlib=True)
    expect(res, lib, "dyn precode incomplete", dynb(pre_lens=[4] * 15 + [0] * 4), E_TABLE)
    P = [0] * 19
    P[0] = P[1] = P[2] = 2
    P[16] = P[18] = 3
    hs_first16 = [(16, 0, 2)] + [(0, 0, 0)] * 286
    expect(res, lib, "dyn code 16 with no previous length", dynb(header_syms=hs_first16, pre_lens=P), E_TABLE)
    hs_over = [(18, 127, 7)] * 3
    expect(res, lib, "dyn repeat run past total", dynb(header_syms=hs_over, pre_lens=P), E_TABLE)
    expect(res, lib, "dyn truncated in header", dynb()[:3], E_TRUNC)
    expect(res, lib, "dyn truncated in data", dynb(items=[("l", 97)] * 40)[:-3], E_TRUNC)
    expect(res, lib, "dyn overflow", dynb(items=[("l", 97)] * 40), E_OVER, cap=39)
    expect(res, lib, "dyn empty distance code, literals only", dynb(dl=[0], items=[("l", 97)]), OK, b"a")
    ll1 = [0] * 286
    for s, l in zip([257, 256, 97, 98], [1, 2, 3, 3]):
        ll1[s] = l
    expect(res, lib, "dyn unused distance code (incomplete 1-bit table)",
           dynb(ll=ll1, dl=[1], items=[("l", 97), ("S", 257), ("R", 1, 1)]), E_SYM)

    print("[9] differential fuzz (ctypes): random mutations vs zlib")
    mism, nfuzz, accepted = [], 0, 0
    seeds = [deflate(GENS["json"](1500, 1), 6), deflate(GENS["source"](1500, 2), 9), deflate(GENS["prose"](1500, 3), 1),
             deflate(GENS["repetitive"](1500, 4), 6), deflate(bytes(rng.randrange(256) for _ in range(500)), 0)]
    frng = random.Random(99)
    for _ in range(args.py_fuzz):
        s = bytearray(frng.choice(seeds))
        mode = frng.randrange(4)
        if mode == 0:
            for _ in range(frng.randrange(1, 4)):
                s[frng.randrange(len(s))] ^= 1 << frng.randrange(8)
        elif mode == 1:
            s = s[:frng.randrange(len(s))]
        elif mode == 2:
            s[frng.randrange(len(s))] = frng.randrange(256)
        else:
            s = bytearray(frng.randrange(256) for _ in range(frng.randrange(1, 200)))
        s = bytes(s)
        cap = 1 << 16
        rc, out, _ = lib.inflate(s, cap)
        zok, zout = ref_inflate(s, cap)
        nfuzz += 1
        accepted += rc == OK
        if (rc == OK) != zok or (zok and out != zout):
            mism.append((s.hex()[:80], rc, zok))
    res.check("python fuzz: %d mutated streams agree with zlib (%d accepted)" % (nfuzz, accepted), not mism, str(mism[:2]))


def run_payload_tests(res, lib, payloads):
    print("[10] realistic payloads vs zlib (1 KiB .. 8 MiB, levels 1/6/9)")
    for (kind, sname, level), (raw, comp) in payloads.items():
        rc, out, n = lib.inflate(comp, len(raw))
        res.check("payload %s %s l%d" % (kind, sname, level), rc == OK and out == raw, "rc=%d" % rc)
        if len(raw) > 0:
            rc, _, _ = lib.inflate(comp, len(raw) - 1)
            res.check("payload %s %s l%d cap-1 overflow" % (kind, sname, level), rc == E_OVER, "rc=%d" % rc)


def run_cli_checks(res, cc, args):
    print("[11] CLI wrapper + sanitizer fuzz")
    exe = os.path.join(BUILD, "inflate_bench")
    data = GENS["json"](200000, 21)
    z = deflate(data, 6)
    with open(os.path.join(DATA, "cli.raw"), "wb") as f:
        f.write(z)
    r = sh([exe, "decode", os.path.join(DATA, "cli.raw"), os.path.join(DATA, "cli.out"), str(len(data))], check=False)
    ok = r.returncode == 0 and open(os.path.join(DATA, "cli.out"), "rb").read() == data
    res.check("CLI decode mode round-trips", ok, r.stderr)
    r = sh([exe, "decode", os.path.join(DATA, "cli.raw"), os.path.join(DATA, "cli.out"), str(len(data) - 1)], check=False)
    res.check("CLI decode mode reports overflow with nonzero exit", r.returncode == 1 and "overflow" in r.stderr)
    asan = os.path.join(BUILD, "inflate_bench_asan")
    # A host-wide LD_PRELOAD allocator (e.g. jemalloc) would shadow the ASan runtime.
    env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
    if os.path.exists(asan):
        for name, d in (("json", data), ("source", GENS["source"](100000, 3)), ("repetitive", GENS["repetitive"](100000, 4))):
            zz = deflate(d, 6)
            p = os.path.join(DATA, "fz_%s.raw" % name)
            with open(p, "wb") as f:
                f.write(zz)
            r = sh([asan, "fuzz", p, str(len(d)), str(args.asan_fuzz), "7"], check=False, env=env)
            line = (r.stdout.strip().splitlines() or [""])[-1]
            res.check("ASan/UBSan fuzz %s: %s" % (name, line), r.returncode == 0, (r.stderr or "")[-400:])
        r = sh([asan, "bench", os.path.join(DATA, "cli.raw"), str(len(data)), "3"], check=False, env=env)
        res.check("ASan/UBSan clean on full decode path", r.returncode == 0, (r.stderr or "")[-400:])
    else:
        print("  (ASan/UBSan unavailable with this compiler; skipped)")


# ---------------------------------------------------------------- benchmark

def py_zlib_mibs(comp, size, samples):
    f = lambda: zlib.decompress(comp, -15, size + 1)
    f()
    t0 = time.perf_counter(); f(); per = time.perf_counter() - t0
    reps = max(1, min(int(3e-3 / max(per, 1e-8)) + 1, 200000))
    vals = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(reps):
            f()
        vals.append(size * reps / (time.perf_counter() - t0) / (1 << 20))
    return statistics.median(vals)


def run_bench(payloads, info, samples):
    exe = os.path.join(BUILD, "inflate_bench")
    rows = []
    for (kind, sname, level), (raw, comp) in payloads.items():
        path = os.path.join(DATA, "%s_%s_l%d.deflate" % (kind, sname, level))
        with open(path, "wb") as f:
            f.write(comp)
        r = sh([exe, "bench", path, str(len(raw)), str(samples)])
        row = {"kind": kind, "size": sname, "level": level, "raw": len(raw), "comp": len(comp)}
        for line in r.stdout.splitlines():
            kv = dict(p.split("=", 1) for p in line.split())
            if kv.get("ok") == "1":
                row[kv["engine"]] = float(kv["median_mibs"])
            else:
                row[kv["engine"]] = None
                print("  engine %s FAILED on %s" % (kv["engine"], path))
        row["python"] = py_zlib_mibs(comp, len(raw), samples)
        rows.append(row)
        print("  measured %-10s %-5s l%d" % (kind, sname, level))
    return rows


def geomean(vals):
    vals = [v for v in vals if v]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else None


def print_table(rows, info):
    engines = [("sang", "sang AVX2/BMI2")]
    if info["have_zlib"]:
        engines.append(("zlib", "system zlib"))
    if info["have_libdeflate"]:
        engines.append(("libdeflate", "libdeflate"))
    engines.append(("python", "Python zlib"))
    hdr = "| payload | level | ratio | " + " | ".join(n + " MiB/s" for _, n in engines) + " |"
    if info["have_zlib"]:
        hdr += " sang/zlib |"
    if info["have_libdeflate"]:
        hdr += " sang/libdeflate |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for r in rows:
        cells = ["%s %s" % (r["kind"], r["size"]), str(r["level"]), "%.1f%%" % (100.0 * r["comp"] / r["raw"])]
        cells += ["%.0f" % r[k] if r.get(k) else "n/a" for k, _ in engines]
        if info["have_zlib"]:
            cells.append("%.2fx" % (r["sang"] / r["zlib"]) if r.get("sang") and r.get("zlib") else "n/a")
        if info["have_libdeflate"]:
            cells.append("%.2fx" % (r["sang"] / r["libdeflate"]) if r.get("sang") and r.get("libdeflate") else "n/a")
        print("| " + " | ".join(cells) + " |")
    gm = ["**geomean**", "", ""] + ["%.0f" % geomean([r.get(k) for r in rows]) for k, _ in engines]
    if info["have_zlib"]:
        gm.append("%.2fx" % geomean([r["sang"] / r["zlib"] for r in rows if r.get("zlib") and r.get("sang")]))
    if info["have_libdeflate"]:
        gm.append("%.2fx" % geomean([r["sang"] / r["libdeflate"] for r in rows if r.get("libdeflate") and r.get("sang")]))
    print("| " + " | ".join(gm) + " |")


def host_info(info):
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    gov = "unknown"
    try:
        gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        pass
    ver = sh([os.path.join(BUILD, "inflate_bench"), "engines"]).stdout
    zl = re.search(r"engine=zlib available=1 version=(\S+)", ver)
    print("host: %s (governor=%s)" % (cpu, gov))
    print("compiler: %s; flags: %s" % (info["cc_version"], " ".join(CFLAGS)))
    print("python: %s, python zlib runtime %s / compiled %s" % (sys.version.split()[0], zlib.ZLIB_RUNTIME_VERSION, zlib.ZLIB_VERSION))
    print("system zlib: %s" % (("linked, zlibVersion()=%s, pkg-config=%s, header=%s" % (zl.group(1) if zl else "?", info["zlib_pkg"], info["zlib_header"])) if info["have_zlib"] else "NOT available (header=%s)" % info["zlib_header"]))
    print("libdeflate: %s" % (("linked, pkg-config=%s, header=%s" % (info["libdeflate_pkg"], info["libdeflate_header"])) if info["have_libdeflate"] else "NOT available (header=%s, pkg-config=%s)" % (info["libdeflate_header"], info["libdeflate_pkg"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default="gcc")
    ap.add_argument("--samples", type=int, default=21)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--py-fuzz", type=int, default=6000)
    ap.add_argument("--asan-fuzz", type=int, default=3000)
    ap.add_argument("--cpu", type=int, default=None, help="pin to this CPU (default: last allowed)")
    args = ap.parse_args()

    allowed = sorted(os.sched_getaffinity(0))
    cpu = args.cpu if args.cpu is not None else allowed[-1]
    os.sched_setaffinity(0, {cpu})
    print("pinned to CPU %d" % cpu)

    os.makedirs(BUILD, exist_ok=True)
    info = build_all(args.cc)
    host_info(info)
    res = Results()
    t0 = time.time()

    print("[0] freestanding build")
    freestanding_check(args.cc, res)

    lib = Lib()
    run_correctness(res, lib, args)

    payloads = {}
    for kind, gen in GENS.items():
        for sname, size in SIZES.items():
            raw = gen(size, 42)
            payloads[(kind, sname, 6)] = (raw, deflate(raw, 6))
    for kind, gen in GENS.items():
        raw = gen(SIZES["1MiB"], 42)
        for lvl in (1, 9):
            payloads[(kind, "1MiB", lvl)] = (raw, deflate(raw, lvl))
    run_payload_tests(res, lib, payloads)
    run_cli_checks(res, args.cc, args)

    print("\nCORRECTNESS: %d checks, %d failed (%.1fs)" % (res.total, len(res.failed), time.time() - t0))
    for f in res.failed[:30]:
        print("  FAIL:", f)
    if res.failed:
        return 1

    if not args.skip_bench:
        print("\nbenchmark: warm cache, no I/O, median of %d samples (each sample batched to >=3 ms)" % args.samples)
        rows = run_bench(payloads, info, args.samples)
        print()
        print_table(rows, info)
        with open(os.path.join(BUILD, "results.json"), "w") as f:
            json.dump({"info": info, "rows": rows}, f, indent=1)
    print("\nALL CORRECTNESS TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
