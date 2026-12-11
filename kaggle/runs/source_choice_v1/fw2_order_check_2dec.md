# FineWeb2 document order check (2 December 2026)

Copied verbatim from the session transcript; not re-run. It read only the Parquet metadata over HTTP.

## FineWeb2 ita_Latn train/000_00000.parquet: crawl dump per row group (metadata only), 2 December 2026

Started (UTC): 2026-12-02T15:26:59.742Z

Command, exactly as run:

```
S=/tmp/session/scratchpad; $S/venv/bin/pip install -q huggingface_hub 2>&1 | grep -v -i -E "warn|upgrade"; $S/venv/bin/python -I - <<'EOF'
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs = HfFileSystem()
R = "af9c13333eb981300149d5ca60a8e9d659b276b9"
p = f"datasets/HuggingFaceFW/fineweb-2@{R}/data/ita_Latn/train/000_00000.parquet"
f = pq.ParquetFile(fs.open(p, block_size=1<<20))
md = f.metadata
print("rows", md.num_rows, "row_groups", md.num_row_groups, "cols", md.schema.names)
names = md.schema.names
for i in list(range(0, md.num_row_groups, max(1, md.num_row_groups//12))) + [md.num_row_groups-1]:
    rg = md.row_group(i)
    out = [f"rg {i:4d} rows {rg.num_rows}"]
    for c in ("dump", "date"):
        st = rg.column(names.index(c)).statistics
        out.append(f"{c}: {st.min}..{st.max}" if st is not None and st.has_min_max else f"{c}: no stats")
    print(" | ".join(out))
EOF
```

Output:

```
rows 3333000 row_groups 3333 cols ['text', 'id', 'dump', 'url', 'date', 'file_path', 'language', 'language_score', 'language_script', 'minhash_cluster_size', 'top_langs']
rg    0 rows 1000 | dump: CC-MAIN-2013-20..CC-MAIN-2013-20 | date: 2013-05-19T08:42:51Z..2013-06-19T12:13:50Z
rg  277 rows 1000 | dump: CC-MAIN-2018-22..CC-MAIN-2018-22 | date: 2018-05-21T06:36:41Z..2018-05-27T16:28:32Z
rg  554 rows 1000 | dump: CC-MAIN-2019-51..CC-MAIN-2019-51 | date: 2019-12-06T00:05:03Z..2019-12-16T06:56:27Z
rg  831 rows 1000 | dump: CC-MAIN-2021-31..CC-MAIN-2021-39 | date: 2021-08-02T11:02:19Z..2021-09-16T17:03:10Z
rg 1108 rows 1000 | dump: CC-MAIN-2023-40..CC-MAIN-2023-40 | date: 2023-09-21T21:01:14Z..2023-09-25T14:35:18Z
rg 1385 rows 1000 | dump: CC-MAIN-2018-26..CC-MAIN-2018-26 | date: 2018-06-18T20:35:00Z..2018-06-25T05:03:26Z
rg 1662 rows 1000 | dump: CC-MAIN-2020-34..CC-MAIN-2020-34 | date: 2020-08-03T11:21:17Z..2020-08-14T09:54:51Z
rg 1939 rows 1000 | dump: CC-MAIN-2022-49..CC-MAIN-2022-49 | date: 2022-11-28T03:44:46Z..2022-12-03T07:23:58Z
rg 2216 rows 1000 | dump: CC-MAIN-2018-05..CC-MAIN-2018-05 | date: 2018-01-16T20:48:54Z..2018-01-23T20:25:29Z
rg 2493 rows 1000 | dump: CC-MAIN-2020-40..CC-MAIN-2020-40 | date: 2020-09-19T07:57:40Z..2020-09-30T20:26:58Z
rg 2770 rows 1000 | dump: CC-MAIN-2023-23..CC-MAIN-2023-23 | date: 2023-05-29T11:00:50Z..2023-06-04T02:06:50Z
rg 3047 rows 1000 | dump: CC-MAIN-2019-04..CC-MAIN-2019-04 | date: 2019-01-16T13:45:45Z..2019-01-24T01:28:58Z
rg 3324 rows 1000 | dump: CC-MAIN-2021-43..CC-MAIN-2021-43 | date: 2021-10-18T09:38:22Z..2021-10-25T18:30:50Z
rg 3332 rows 1000 | dump: CC-MAIN-2021-49..CC-MAIN-2021-49 | date: 2021-11-27T07:37:17Z..2021-12-07T13:28:03Z
```

## Same file: how the dumps are spread over the 3,333 row groups, 2 December 2026

Started (UTC): 2026-12-02T15:27:26.257Z

Command, exactly as run:

```
S=/tmp/session/scratchpad; $S/venv/bin/python -I - <<'EOF'
import collections, itertools
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs = HfFileSystem()
R = "af9c13333eb981300149d5ca60a8e9d659b276b9"
p = f"datasets/HuggingFaceFW/fineweb-2@{R}/data/ita_Latn/train/000_00000.parquet"
md = pq.ParquetFile(fs.open(p, block_size=1<<20)).metadata
ci = md.schema.names.index("dump")
labels = []
for i in range(md.num_row_groups):
    st = md.row_group(i).column(ci).statistics
    labels.append(st.min if st.min == st.max else f"{st.min}|{st.max}")
runs = [(k, len(list(g))) for k, g in itertools.groupby(labels)]
lens = [n for _, n in runs]
print("distinct dumps:", len({l.split('|')[0] for l in labels}), "| runs:", len(runs),
      "| run length (row groups of 1000 docs): min", min(lens), "median", sorted(lens)[len(lens)//2], "max", max(lens))
print("mixed-dump row groups:", sum('|' in l for l in labels))
print("first 12 runs:", runs[:12])
# what would the first ~1B tokens cover? ~1170 docs/MB... use rows: 3.33M docs ~ 3.8B tok -> ~1.14k tok/doc
first = labels[:880]  # ~1B tokens at ~1140 tok/doc
yrs = collections.Counter(l[8:12] for l in first)
print("first ~880k docs (~1B tok) by year:", dict(sorted(yrs.items())))
yrs_all = collections.Counter(l[8:12] for l in labels)
print("whole shard by year:", dict(sorted(yrs_all.items())))
EOF
```

Output:

```
distinct dumps: 96 | runs: 641 | run length (row groups of 1000 docs): min 1 median 1 max 26
mixed-dump row groups: 349
first 12 runs: [('CC-MAIN-2013-20', 2), ('CC-MAIN-2013-20|CC-MAIN-2013-48', 1), ('CC-MAIN-2013-48', 1), ('CC-MAIN-2013-48|CC-MAIN-2014-10', 1), ('CC-MAIN-2014-10', 1), ('CC-MAIN-2014-10|CC-MAIN-2014-15', 1), ('CC-MAIN-2014-15', 2), ('CC-MAIN-2014-15|CC-MAIN-2014-23', 1), ('CC-MAIN-2014-23', 2), ('CC-MAIN-2014-23|CC-MAIN-2014-35', 1), ('CC-MAIN-2014-35', 1), ('CC-MAIN-2014-35|CC-MAIN-2014-41', 1)]
first ~880k docs (~1B tok) by year: {'2013': 5, '2014': 21, '2015': 15, '2016': 34, '2017': 141, '2018': 161, '2019': 181, '2020': 157, '2021': 165}
whole shard by year: {'2013': 16, '2014': 45, '2015': 31, '2016': 93, '2017': 413, '2018': 465, '2019': 524, '2020': 465, '2021': 534, '2022': 324, '2023': 316, '2024': 107}
```
