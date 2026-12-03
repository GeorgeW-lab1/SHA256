#!/usr/bin/env python3
"""
sha256_verifier.py — compute and verify SHA-256 digests.

Usage:
  # Compute the SHA-256 of a file
  python3 sha256_verifier.py hash path/to/file

  # Compute the SHA-256 of a text string
  python3 sha256_verifier.py hash --text "hello world"

  # Verify a file against an expected digest
  python3 sha256_verifier.py verify path/to/file <expected_hex_digest>

  # Verify a file against a checksums file (same format as `sha256sum`)
  #   e.g. a file containing lines like:
  #   9e107d9d372bb6826bd81d3542a419d6  somefile.txt
  python3 sha256_verifier.py verify-list checksums.sha256

  # Verify a text string against an expected digest
  python3 sha256_verifier.py verify --text "hello world" <expected_hex_digest>

Exit codes:
  0 = all checks passed
  1 = at least one check failed
  2 = usage / input error
"""
import argparse
import hashlib
import hmac
import sys
from pathlib import Path


CHUNK_SIZE = 1024 * 1024  # 1 MiB


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def constant_time_eq(a: str, b: str) -> bool:
    # Compare digests without leaking timing info about where they differ.
    return hmac.compare_digest(a.lower(), b.lower())


def cmd_hash(args) -> int:
    if args.text is not None:
        digest = sha256_of_text(args.text)
        print(digest)
        return 0
    path = Path(args.path)
    if not path.is_file():
        print(f"error: no such file: {path}", file=sys.stderr)
        return 2
    print(sha256_of_file(path))
    return 0


def cmd_verify(args) -> int:
    expected = args.expected.strip()
    if args.text is not None:
        actual = sha256_of_text(args.text)
        label = "text"
    else:
        path = Path(args.path)
        if not path.is_file():
            print(f"error: no such file: {path}", file=sys.stderr)
            return 2
        actual = sha256_of_file(path)
        label = str(path)

    ok = constant_time_eq(actual, expected)
    status = "OK" if ok else "MISMATCH"
    print(f"{label}: {status}")
    if not ok:
        print(f"  expected: {expected}")
        print(f"  actual:   {actual}")
    return 0 if ok else 1


def cmd_verify_list(args) -> int:
    checklist_path = Path(args.checklist)
    if not checklist_path.is_file():
        print(f"error: no such file: {checklist_path}", file=sys.stderr)
        return 2

    base_dir = checklist_path.parent
    all_ok = True
    checked = 0

    for lineno, raw_line in enumerate(checklist_path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            print(f"warning: skipping malformed line {lineno}: {raw_line!r}", file=sys.stderr)
            continue
        expected, target_name = parts
        # sha256sum marks binary mode with a leading '*' before the filename
        target_name = target_name.lstrip("*").strip()
        target_path = base_dir / target_name

        checked += 1
        if not target_path.is_file():
            print(f"{target_name}: MISSING")
            all_ok = False
            continue

        actual = sha256_of_file(target_path)
        ok = constant_time_eq(actual, expected)
        print(f"{target_name}: {'OK' if ok else 'MISMATCH'}")
        if not ok:
            all_ok = False

    if checked == 0:
        print("warning: no checksum entries found", file=sys.stderr)
        return 2

    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute and verify SHA-256 digests.")
    sub = p.add_subparsers(dest="command", required=True)

    p_hash = sub.add_parser("hash", help="compute a SHA-256 digest")
    group = p_hash.add_mutually_exclusive_group(required=True)
    group.add_argument("path", nargs="?", help="file to hash")
    group.add_argument("--text", help="text string to hash instead of a file")
    p_hash.set_defaults(func=cmd_hash)

    p_verify = sub.add_parser("verify", help="verify a file or string against an expected digest")
    group2 = p_verify.add_mutually_exclusive_group(required=True)
    group2.add_argument("path", nargs="?", help="file to verify")
    group2.add_argument("--text", help="text string to verify instead of a file")
    p_verify.add_argument("expected", help="expected SHA-256 hex digest")
    p_verify.set_defaults(func=cmd_verify)

    p_list = sub.add_parser(
        "verify-list", help="verify files listed in a sha256sum-style checksum file"
    )
    p_list.add_argument("checklist", help="path to a checksums file (format: <hash>  <filename>)")
    p_list.set_defaults(func=cmd_verify_list)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
