# m2_subset.pack: private (gourobg/physgen-m2-subset) vs public (xdhrubo/purple-yak-teapot-x7q2)

- private (gourobg/physgen-m2-subset): `/kaggle/input/datasets/gourobg/physgen-m2-subset/m2_subset.pack`
- public (xdhrubo/purple-yak-teapot-x7q2): `/kaggle/input/datasets/xdhrubo/purple-yak-teapot-x7q2/m2_subset.pack`
- Made with `tools/compare_packs.py`.

## Central directory (name, size, CRC-32 of each member)

| | count |
|---|---|
| members in private (gourobg/physgen-m2-subset) | 199 |
| members in public (xdhrubo/purple-yak-teapot-x7q2) | 199 |
| only in private (gourobg/physgen-m2-subset) | 0 |
| only in public (xdhrubo/purple-yak-teapot-x7q2) | 0 |
| same name, size and CRC | 199 |
| same name, different size or CRC | 0 |

| member type | identical | size/CRC differs | in one pack only |
|---|---|---|---|
| manifest | 95 | 0 | 0 |
| shard | 95 | 0 | 0 |
| split/config | 9 | 0 | 0 |

## Conclusion

Every shard, manifest, split and config holds the same data in both packs. Runs on either pack trained and were scored on the same clips.

## Where the 2,184-byte file size difference comes from

Both packs hold the same 199 members with the same xz bytes (stored zip, so equal size and CRC-32 means equal bytes). The
difference between the two files is in the zip headers only. This was read on Kaggle from both packs' local and central
headers (`zipfile.ZipInfo.extra`, plus the extra-field length in each local header). The notebook was a separate one-off,
not part of `tools/compare_packs.py`:

| | private | public | difference |
|---|---|---|---|
| file size (bytes) | 3,535,698,361 | 3,535,700,545 | 2,184 |
| extra fields in local headers (bytes) | 0 | 2,076 | 2,076 |
| extra fields in central directory (bytes) | 1,968 | 2,076 | 108 |
| zip comment, data descriptors, directory entries | none | none | 0 |

2,076 + 108 = 2,184. Re-zipping on 13 December wrote extra fields (zip64 / version-45 entries: 173 vs 164) into the headers.
It did not touch any member's data.

Runs: Kaggle notebook `gourobg/physgen-g7a-pack-compare` (CPU only, no GPU) ran `tools/compare_packs.py`, with the same
SHA-256 as the committed file, `2a454d14…59ec016`. Both datasets were attached; it finished in about 5 minutes. Header
check: `gourobg/physgen-g7a-zip-headers` (CPU only).
