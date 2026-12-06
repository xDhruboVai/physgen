"""Verify a m2_pack archive against the source tree: every xz member decompresses to exactly the original file."""
import hashlib, lzma, os, sys, zipfile, io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PACK, ROOT = sys.argv[1], Path(sys.argv[2])

def sha(stream):
    h = hashlib.sha256()
    while b := stream.read(1 << 22):
        h.update(b)
    return h.hexdigest()

def check(name):
    with zipfile.ZipFile(PACK) as z, z.open(name) as raw:
        if name.endswith(".xz"):
            rel = name[len("m2/"):-3]
            got = sha(lzma.LZMAFile(raw))
        else:
            rel = name[len("m2/"):]
            got = sha(raw)
    src = ROOT / rel
    with open(src, "rb") as f:
        want = sha(f)
    return name, got == want

if __name__ == "__main__":
    with zipfile.ZipFile(PACK) as z:
        bad = z.testzip()
        names = [n for n in z.namelist() if not n.endswith("/")]
    print("zip crc test:", "OK" if bad is None else f"BAD {bad}", "| members:", len(names), flush=True)
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(check, names))
    wrong = [n for n, ok in res if not ok]
    print(f"verified {len(res)} members, {len(wrong)} mismatches", wrong[:5])
    sys.exit(1 if wrong else 0)
