"""Compare two m2_pack archives (e.g. the private and the public m2_subset.pack) without extracting them to disk.

    python tools/compare_packs.py A.pack B.pack --label-a private --label-b public --out results/m2_subset_pack_compare.md

Step 1 reads both zip central directories and compares every member by name, size and CRC-32. A .pack is a stored
(uncompressed) zip whose shards are .tar.xz files, so these are the sizes and CRCs of the xz bytes.

Step 2 (skip with --no-deep) handles members whose CRC or size differs. Shards are decompressed in a stream and the
SHA-256 of the result is compared. Re-compressing the same tar with other xz settings changes the xz bytes but not the
data. If the decompressed bytes still differ, the tar members are compared one by one (name, size, SHA-256). Other
members (manifests, splits, configs) are compared as they are. Standard library only.
"""
import argparse
import hashlib
import lzma
import sys
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def kind(name):
    if "/shards/" in name:
        return "shard"
    if "/manifest/" in name:
        return "manifest"
    if "/splits/" in name or Path(name).name.startswith("config-"):
        return "split/config"
    return "other"


def central(path):
    with zipfile.ZipFile(path) as z:
        return {i.filename: (i.file_size, i.CRC) for i in z.infolist() if not i.is_dir()}


def _sha(stream):
    h, n = hashlib.sha256(), 0
    while b := stream.read(1 << 22):
        h.update(b)
        n += len(b)
    return h.hexdigest(), n


def content_hash(pack, name):
    """SHA-256 and length of a member's data: decompressed for .xz, as stored otherwise."""
    with zipfile.ZipFile(pack) as z, z.open(name) as raw:
        return _sha(lzma.LZMAFile(raw) if name.endswith(".xz") else raw)


def tar_listing(pack, name):
    out = {}
    with zipfile.ZipFile(pack) as z, z.open(name) as raw, tarfile.open(fileobj=lzma.LZMAFile(raw), mode="r|") as tf:
        for m in tf:
            if m.isfile():
                out[m.name] = (m.size, _sha(tf.extractfile(m))[0])
    return out


def _deep(args):
    a, b, name = args
    ha, hb = content_hash(a, name), content_hash(b, name)
    detail = None
    if ha != hb and name.endswith(".tar.xz"):
        ta, tb = tar_listing(a, name), tar_listing(b, name)
        detail = {"only_a": sorted(set(ta) - set(tb)), "only_b": sorted(set(tb) - set(ta)),
                  "differ": sorted(k for k in set(ta) & set(tb) if ta[k] != tb[k]), "members": (len(ta), len(tb))}
    return name, ha, hb, detail


def compare(a, b, deep=True, workers=4):
    ca, cb = central(a), central(b)
    common = sorted(set(ca) & set(cb))
    res = {"n_a": len(ca), "n_b": len(cb), "only_a": sorted(set(ca) - set(cb)), "only_b": sorted(set(cb) - set(ca)),
           "same": [n for n in common if ca[n] == cb[n]], "diff": [n for n in common if ca[n] != cb[n]],
           "ca": ca, "cb": cb, "deep": {}}
    if deep and res["diff"]:
        with ProcessPoolExecutor(workers) as ex:
            for name, ha, hb, detail in ex.map(_deep, [(a, b, n) for n in res["diff"]]):
                res["deep"][name] = (ha, hb, detail)
    return res


def report(res, label_a, label_b, path_a, path_b, deep):
    real = [n for n in res["diff"] if n not in res["deep"] or res["deep"][n][0] != res["deep"][n][1]]
    if not deep:
        real = list(res["diff"])
    rewrapped = [n for n in res["diff"] if n not in real]
    data_diff = [n for n in res["only_a"] + res["only_b"] + real if kind(n) != "other"]
    L = [f"# m2_subset.pack: {label_a} vs {label_b}", "",
         f"- {label_a}: `{path_a}`", f"- {label_b}: `{path_b}`",
         f"- Made with `tools/compare_packs.py`{'' if deep else ' --no-deep'}.", "",
         "## Central directory (name, size, CRC-32 of each member)", "",
         "| | count |", "|---|---|",
         f"| members in {label_a} | {res['n_a']} |", f"| members in {label_b} | {res['n_b']} |",
         f"| only in {label_a} | {len(res['only_a'])} |", f"| only in {label_b} | {len(res['only_b'])} |",
         f"| same name, size and CRC | {len(res['same'])} |", f"| same name, different size or CRC | {len(res['diff'])} |", ""]
    by_kind = {}
    for n in set(res["ca"]) | set(res["cb"]):
        by_kind.setdefault(kind(n), [0, 0, 0])
        by_kind[kind(n)][0 if n in res["same"] else 1 if n in res["diff"] else 2] += 1
    L += ["| member type | identical | size/CRC differs | in one pack only |", "|---|---|---|---|"]
    L += [f"| {k} | {v[0]} | {v[1]} | {v[2]} |" for k, v in sorted(by_kind.items())] + [""]
    for title, names in ((f"Only in {label_a}", res["only_a"]), (f"Only in {label_b}", res["only_b"])):
        if names:
            L += [f"### {title}", ""] + [f"- `{n}` ({kind(n)}, {res['ca'].get(n, res['cb'].get(n))[0]:,} bytes)" for n in names] + [""]
    if res["diff"]:
        L += ["### Members with a different size or CRC", "",
              f"| member | type | size {label_a} | size {label_b} | data after decompression |", "|---|---|---|---|---|"]
        for n in res["diff"]:
            if deep:
                ha, hb, d = res["deep"][n]
                verdict = "identical (SHA-256 %s…, %s bytes)" % (ha[0][:12], f"{ha[1]:,}") if ha == hb else "DIFFERENT"
                if d:
                    verdict += f"; tar members {d['members'][0]} vs {d['members'][1]}, only {label_a} {len(d['only_a'])}, " \
                               f"only {label_b} {len(d['only_b'])}, differing {len(d['differ'])}"
            else:
                verdict = "not checked (--no-deep)"
            L.append(f"| `{n}` | {kind(n)} | {res['ca'][n][0]:,} | {res['cb'][n][0]:,} | {verdict} |")
        L.append("")
        for n in real:
            d = res["deep"].get(n, (None, None, None))[2] if deep else None
            if d and (d["only_a"] or d["only_b"] or d["differ"]):
                L += [f"#### `{n}`", ""] + [f"- only in {label_a}: `{x}`" for x in d["only_a"][:50]] + \
                     [f"- only in {label_b}: `{x}`" for x in d["only_b"][:50]] + [f"- differs: `{x}`" for x in d["differ"][:50]] + [""]
    L += ["## Conclusion", ""]
    if not deep and res["diff"]:
        L.append(f"{len(res['diff'])} members differ in the central directory; rerun without --no-deep to see whether the data differs.")
    elif not data_diff:
        extra = f" {len(rewrapped)} members differ only in their xz compression; their decompressed data is identical." if rewrapped else ""
        other = [n for n in res["only_a"] + res["only_b"] + real if kind(n) == "other"]
        extra += f" {len(other)} non-data member(s) differ: {', '.join(f'`{n}`' for n in other)}." if other else ""
        L.append(f"Every shard, manifest, split and config holds the same data in both packs.{extra} "
                 "Runs on either pack trained and were scored on the same clips.")
    else:
        L.append(f"{len(data_diff)} data member(s) (shard, manifest, split or config) differ or are missing in one pack: "
                 "listed above. Runs on the two packs must not be mixed without Dhrubo's decision.")
    return "\n".join(L) + "\n", not data_diff


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("pack_a")
    p.add_argument("pack_b")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--out", help="write the markdown here (default: print it)")
    p.add_argument("--no-deep", action="store_true", help="central directory only, no decompression")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    res = compare(a.pack_a, a.pack_b, deep=not a.no_deep, workers=a.workers)
    md, same = report(res, a.label_a, a.label_b, a.pack_a, a.pack_b, not a.no_deep)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    print(md)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
