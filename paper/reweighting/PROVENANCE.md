# Provenance of analysis 9 (reweighting within one domain)

"Pre-registered" means here what it means for the DataDecide analyses: the plan (`PREREGISTRATION_9.md`) was
committed to this project's git repository before any model was trained on the experiment's data, and was never
edited afterwards. The times below are the author's own git commit times (UTC+8). They are not certified by a third
party.

## Order of events

| Step | Commit | Time |
|---|---|---|
| Code and data preparation (no model trained) | `05e5571` | 2026-11-21 21:02 |
| Plan | `2d74354` | 2026-11-21 21:32 |
| Calibration on synthetic curves (passes: null rejection 4-6.7%) | `a1bbf4e` | 2026-11-21 21:33 |
| Smoke test (D = 0.5M and 1M tokens; not analysed) and one change to `train.py` | `0502017` | 2026-11-21 21:37 |
| Nine training runs | not a commit | 2026-11-21 21:37 to 2026-11-22 02:58 |
| Raw outputs of the nine runs, before any analysis | `6d9cee4` | 2026-11-22 02:58 |
| Pre-registered analysis (`analysis9.py`, unchanged since `05e5571`) | `7256730` | 2026-11-22 03:01 |
| Exploratory diagnostics (`exploratory9.py`; not pre-registered) | `59cd532` | 2026-11-22 03:07 |

`git diff 05e5571 7256730 -- paper/reweighting/analysis9.py` is empty.

## Disclosures

- The design-stage calibration and a throughput benchmark on random tokens were run before the plan. Both are reported
  in it.
- Temperature T = 0.5 was replaced by T = 2/3 before the plan was written, because T = 0.5 would have had to repeat
  articles. The plan records this.
- The only change to the code after the plan is in `0502017`, before the runs: `train.py` keeps the training loss on
  the GPU instead of copying it to the host at every step. This changes speed, not training. The smoke test, run
  before and after the change, gave the same held-out losses to within 10⁻⁴ (7.1896 and 7.1896; 6.8105 and 6.8104).
- Each run writes its result file after every point, so the files in `runs/` are the runs' own outputs.

## Data

English Wikipedia, `wikimedia/wikipedia` on the Hugging Face Hub, configuration `20231101.en`, the first four of its
41 parquet shards:

| File | SHA-256 |
|---|---|
| `train-00000-of-00041.parquet` | `382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677` |
| `train-00001-of-00041.parquet` | `6cd57a5825312ca966313d4a1b614690b5c4fb53cee9b124bc0e999977eb36cf` |
| `train-00002-of-00041.parquet` | `b18674f163d4f106e43396fd58412a79b80a418c72bb728c20af439e7ca4d5b7` |
| `train-00003-of-00041.parquet` | `0b8a6f452f5ef59d0986a067f70110feb16d7c1d281ba2db0b3df32933618fcc` |

## Reproduction

```
python prepare.py <shard_dir> <prep_dir>            # tokenizer, clusters, held-out split (a few minutes)
python make_streams.py <prep_dir> <stream_dir>      # nine streams of 160M tokens, 2.9 GB
./run_all.sh <prep_dir> <stream_dir> runs <python>  # about 35 minutes per run on an RTX 2000 Ada laptop GPU (8 GB)
python analysis9.py runs results9.json
python exploratory9.py runs <prep_dir> exploratory9.json
python calibration9.py calibration9.json
```

Software: Python 3.14, torch 2.15.0 (CUDA 13.2), tokenizers 0.23.3, numpy 2.5.5, scipy 1.18.1, pyarrow 26.0.1.
Training uses `torch.compile` and bf16 autocast, which are not bitwise deterministic on GPUs, so a re-run gives
losses that differ in the last digits. The analysis scripts are deterministic given `runs/`.

## Corrections to commit messages

The history is not rewritten, because the paper cites commit hashes. Four figures in the message of `59cd532`
(exploratory diagnostics) were rounded loosely; the files themselves are correct, and the paper uses these values.
- Flat streams hold about 26% more articles per token, not 27%: 1,200 against 951 tokens per article in the first
  40M tokens.
- The two tilts stay within 0.070–0.093 nats from 10M tokens on (flat 0.070–0.087, conc 0.074–0.093), not 0.07–0.09.
- Flat's exchange rate on the rarest fifth starts at 1.05× at 5M (1.0549), not 1.06×.
- Flat's seed SD at 160M is 0.0065, not 0.007.
