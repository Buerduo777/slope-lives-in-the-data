# Local data (not in git)

The inputs and intermediate files of the paper's analyses, about 5.4 GB. Git ignores everything in this folder except
this file and `SHA256SUMS`. To check the files, run `sha256sum -c SHA256SUMS` here.

| Folder | Contents | Source | Size |
|---|---|---|---|
| `datadecide/` | `ppl.parquet` and `macro_avg.parquet`, the inputs of analyses 1–8 | downloaded 2026-11-21, see `paper/anc_README.md` | 141 MB |
| `datadecide/cards/` | dataset cards and Hub metadata at download time | downloaded 2026-11-21 | 1 MB |
| `wikipedia/shards/` | shards 0–3 of the 41 of `wikimedia/wikipedia`, configuration `20231101.en`, and the download script | downloaded 2026-11-21 | 1.4 GB |
| `wikipedia/prep/` | tokenizer, tokens, clusters and held-out split of analysis 9 | `paper/reweighting/prepare.py` | 1.3 GB |
| `wikipedia/streams/` | the nine training streams of analysis 9, 160M tokens each | `paper/reweighting/make_streams.py` | 2.7 GB |

The checksums of the shards match `paper/reweighting/PROVENANCE.md`, and those of the two DataDecide files match
`paper/anc_README.md`. The Hub revisions at download time were `c4a9fa360a0c8351e71f3ede04dd165995fab68c`
(`allenai/DataDecide-ppl-results`) and `9919b5a0e61e57a85021263918fa82d6ceaee038` (`allenai/DataDecide-eval-results`).

The files in `prep/` and `streams/` were written before the nine runs of analysis 9 began (file times 2026-11-21
20:57–21:34; the runs started at 21:37), so `SHA256SUMS` identifies the data those runs read.
