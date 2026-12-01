# Commit map

The paper, its appendices and the `PROVENANCE.md` files cite commits by the hashes of the author's original repository.
This public repository holds the same 66 commits with two changes: the author and committer e-mail address was
replaced by the GitHub no-reply address, and a tool-attribution line at the end of each commit message was removed.
Everything else is unchanged: the file contents (so every **tree hash** below is identical in both histories), the
author and committer dates, the rest of each message and the order. A commit hash covers the e-mail address and the
message, so the hashes differ; this table maps one to the other. Commits after the last row are new in this
repository and do not change the paper.

To check a row, run `git log --format='%h %T %aI' <public hash> -1` and compare the tree hash and date.
Dates are the author's local time (UTC+8) and, like any git dates, are not certified by a third party.

| # | Date (UTC+8) | Original | Public | Tree | Cited in | Message |
|---|---|---|---|---|---|---|
| 1 | 2026-11-20 20:29 | `522bd02` | `a0e32f4` | `e232cd5c36` |  | Baseline: paper, memo, code and results before ablation-bias revision |
| 2 | 2026-11-20 20:31 | `edd47d5` | `c71d8f5` | `980e025de0` |  | Add ablation-bias result: single-scale data ablations misrank slope recipes |
| 3 | 2026-11-20 20:56 | `4c4fc4d` | `5c98cf5` | `673d239eeb` |  | Sync remaining files with the ablation-bias revision |
| 4 | 2026-11-20 23:15 | `e41f57a` | `66f5c28` | `65675b371b` |  | Address external review: correct overclaims, rerun experiments with held-out selection |
| 5 | 2026-11-21 01:01 | `2bb21b5` | `77a6963` | `f110180260` |  | Retell the paper around one story: slopes are invisible where recipes are chosen |
| 6 | 2026-11-21 01:08 | `1e80cc6` | `fc68ce7` | `5905187b1b` |  | Move the compute section before the theory; add the rank-flip chart to the memo |
| 7 | 2026-11-21 01:15 | `0c824c4` | `5a688fc` | `e9355eb0b5` | paper, PROVENANCE | Pre-register the DataDecide test of Prediction 6 (before any analysis) |
| 8 | 2026-11-21 01:28 | `b18529b` | `1a39d64` | `957c41c747` | PROVENANCE | Add DataDecide analysis code and its calibration check (before running on real data) |
| 9 | 2026-11-21 01:37 | `0e2f57f` | `315b56d` | `2904fec448` | PROVENANCE | Run the pre-registered DataDecide test of Prediction 6 and report it |
| 10 | 2026-11-21 02:10 | `bcaaaa5` | `55dd689` | `bd43364139` | paper, PROVENANCE | Pre-register analysis 2: do true rank reversals grow with the log scale gap? (before computing it) |
| 11 | 2026-11-21 02:11 | `16e6e09` | `c4846a5` | `519c9c914e` | PROVENANCE | Add analysis 2 code and calibration (before running on real data) |
| 12 | 2026-11-21 02:14 | `efbc2fb` | `e8b98e8` | `6a072601f6` | PROVENANCE | Analysis 2 results: true reversals grow with the scale gap (H1 supported); small-scale forecast fails (H2) |
| 13 | 2026-11-21 02:14 | `b5a0e73` | `59ce632` | `ade9aea56a` | paper, PROVENANCE | Pre-register analysis 3: does stronger filtering win early and lose late? (before computing it) |
| 14 | 2026-11-21 02:15 | `4db2641` | `cdf40d9` | `a0e1958eb9` | PROVENANCE | Add analysis 3 code with a direction unit check (before running on real data) |
| 15 | 2026-11-21 02:17 | `1e00425` | `fc73cfd` | `b7bb70b977` | PROVENANCE | Analysis 3 results: within-family reversals all go the predicted way (33/0), but too few pairs to conclude |
| 16 | 2026-11-21 02:24 | `211072c` | `2179b07` | `5cedf3d1f2` |  | Make real pretraining runs a pillar of the paper: rankings are not scale-invariant |
| 17 | 2026-11-21 02:27 | `37d3bb1` | `ec715fc` | `1b482ac29d` | paper, PROVENANCE | Pre-register analysis 4: replication of analysis 2 on downstream accuracy (before computing it) |
| 18 | 2026-11-21 02:28 | `eeb982a` | `9463921` | `c63090e516` | PROVENANCE | Add analysis 4 code (calibration runs first; before running on real data) |
| 19 | 2026-11-21 02:30 | `6ed8634` | `ee664b5` | `1740379434` | PROVENANCE | Analysis 4 (downstream replication) is not interpretable: its calibration failed |
| 20 | 2026-11-21 02:32 | `f81be3a` | `19f3fd4` | `3559121891` |  | Report the failed downstream replication (analysis 4) in the paper, memo and docs |
| 21 | 2026-11-21 02:32 | `0428efc` | `bd0c88a` | `158c9a26cd` |  | Fix the last overfull line (long identifiers in Appendix B) |
| 22 | 2026-11-21 11:48 | `c0f49f3` | `094f792` | `2875f536ea` | paper, PROVENANCE | Pre-register analyses 5 and 6 (before computing them on real data) |
| 23 | 2026-11-21 11:51 | `64eff1a` | `c715ef9` | `8c9df7eb6e` | PROVENANCE | Add code for analyses 5 and 6 and their calibrations (before running on real data) |
| 24 | 2026-11-21 11:51 | `b837d4a` | `cb4d4d1` | `7b9261d00b` | PROVENANCE | Calibrations of analyses 5 and 6 pass (run before the real analyses) |
| 25 | 2026-11-21 11:52 | `b099398` | `922921c` | `002727ee77` | PROVENANCE | Analysis 5 results: downstream accuracy rankings change beyond noise (H5 supported) |
| 26 | 2026-11-21 11:54 | `0bdbbe3` | `886c933` | `451a8929e3` | PROVENANCE | Analysis 6 results: recipes do not share one curve shape; rankings change within a single 1B run |
| 27 | 2026-11-21 11:59 | `c942aa4` | `91e8daa` | `1bdb9460ae` | PROVENANCE | Exploratory: the departure from a shared shape is exponent-shaped; stronger filters steeper with higher floors |
| 28 | 2026-11-21 12:07 | `30b480f` | `316f7ab` | `628b5e5338` |  | Paper: six pre-registered analyses; downstream, shape and within-run evidence |
| 29 | 2026-11-21 12:08 | `8480f89` | `418c4aa` | `71f3eaf077` |  | Sync the memo and the early report with analyses 5 and 6 |
| 30 | 2026-11-21 12:09 | `f683a8c` | `8ee7bd2` | `3994af9507` |  | Paper: state the noise baseline of the departure's smoothness precisely |
| 31 | 2026-11-21 14:03 | `719a928` | `7f9ed08` | `dd98e0ab18` | PROVENANCE | Exploratory 6: measure how seed noise couples the floor and exponent estimates |
| 32 | 2026-11-21 14:03 | `ae8dbf4` | `2afed58` | `3c1d46ec79` | PROVENANCE | Record the provenance of the pre-registered plans; pin the environment; track the anc README |
| 33 | 2026-11-21 14:03 | `8a45321` | `d153664` | `2077c98ef6` |  | Paper: credibility pass without changing any result |
| 34 | 2026-11-21 14:03 | `73112e9` | `0a76fe9` | `befd8b9059` |  | Sync the memo and the early report with the credibility pass |
| 35 | 2026-11-21 14:04 | `d0446c2` | `383a91d` | `85aadfddfe` |  | Docs: the DataDecide outputs reproduce bit for bit in a clean environment |
| 36 | 2026-11-21 16:10 | `f7aa4af` | `119400d` | `7c8eb89bf9` |  | Paper: cite AutoScale; the tail means rare skills, not small domains |
| 37 | 2026-11-21 16:58 | `e440d6a` | `eba3e0e` | `754598f47e` |  | Abstract: lead with the reversal finding |
| 38 | 2026-11-21 18:30 | `e3541e3` | `b5e63c1` | `e7c906b83e` |  | Theory: geometry of data effects in the decoupled quanta model |
| 39 | 2026-11-21 18:31 | `7d8140c` | `133f954` | `a6e6fbc7a8` | paper, PROVENANCE | Pre-register analysis 7: do all evaluation sets order the models the same way? |
| 40 | 2026-11-21 18:46 | `174fa36` | `8d5620d` | `35da8b8950` | paper, PROVENANCE | Analysis 7, amendment 1: add a same-size test before touching real data |
| 41 | 2026-11-21 18:51 | `c398cd1` | `e52409d` | `e3d2711c38` | PROVENANCE | Analysis 7: code and calibration (calibrated; run before the real analysis) |
| 42 | 2026-11-21 18:55 | `858c334` | `0ac87fa` | `975e4091f6` | PROVENANCE | Analysis 7 results: quality filters change what is learned, not only how fast |
| 43 | 2026-11-21 18:55 | `f7d1ddd` | `5ea557d` | `faf8c1fb39` | PROVENANCE | Exploratory 7: what the filters change, set by set; provenance for analysis 7 |
| 44 | 2026-11-21 18:56 | `cabc6c2` | `9e55ee7` | `2a6f61c96c` | PROVENANCE | Provenance: correct a count in the message of f7d1ddd |
| 45 | 2026-11-21 19:13 | `8968066` | `eab8040` | `1e04538a87` |  | Theory, part 2: several domains; composition alone mimics exponent differences |
| 46 | 2026-11-21 19:30 | `83c41b4` | `5ac4b75` | `bdbc3f5890` | paper, PROVENANCE | Pre-register analysis 8: how many directions, each with its own size profile? |
| 47 | 2026-11-21 19:35 | `e36f0b1` | `cb308e8` | `759f5820de` | PROVENANCE | Analysis 8: code and calibration (calibrated; run before the real analysis) |
| 48 | 2026-11-21 19:40 | `c892c01` | `abc9352` | `770b0cde52` | PROVENANCE | Analysis 8 results: data effects are many-dimensional; both predictions fail |
| 49 | 2026-11-21 19:41 | `adf9532` | `5329868` | `930b9183b9` |  | Provenance: analysis 8 (plan, code and calibration, results) |
| 50 | 2026-11-21 19:52 | `5a494ca` | `a09c584` | `097bd67529` |  | Paper: composition against the target (analyses 7-8, theory part 2) |
| 51 | 2026-11-21 19:53 | `7a98914` | `0d631f7` | `21f2ed8c8d` |  | Sync the memo and the early report with analyses 7-8 and theory part 2 |
| 52 | 2026-11-21 19:53 | `3e4ae54` | `f3c8cda` | `94c896b30b` |  | Theory note: record the outcome of analysis 8 under its predictions |
| 53 | 2026-11-21 19:53 | `915e531` | `69be84a` | `8b104bdb4a` |  | Theory note: predictions 2 and 4 were not pre-registered, so say so |
| 54 | 2026-11-21 20:04 | `cb164c4` | `d74497c` | `5d6bb5071a` |  | Docs: analyses 7-8 and the theory checks in both READMEs; reproduction |
| 55 | 2026-11-21 21:02 | `05e5571` | `3c9e63c` | `9b66d2cea4` | PROVENANCE | Reweighting experiment (Prediction 10): code and data preparation, not yet pre-registered |
| 56 | 2026-11-21 21:32 | `2d74354` | `bf2a580` | `56d71ced51` | paper, PROVENANCE | Pre-register analysis 9: does reweighting within one domain change its exponent? |
| 57 | 2026-11-21 21:33 | `a1bbf4e` | `aea247b` | `b4c17a7bb8` | paper, PROVENANCE | Analysis 9: calibration passes (run after the plan, before any training) |
| 58 | 2026-11-21 21:37 | `0502017` | `80357ab` | `d3520a8abe` | paper, PROVENANCE | Analysis 9: smoke test of the pipeline and data summaries (before the runs) |
| 59 | 2026-11-22 02:58 | `6d9cee4` | `68be93c` | `ae5cd057a8` | paper, PROVENANCE | Analysis 9: raw outputs of the nine training runs (before the analysis) |
| 60 | 2026-11-22 03:01 | `7256730` | `567b583` | `4d370952e8` | paper, PROVENANCE | Analysis 9 results: inconclusive (neither hypothesis supported) |
| 61 | 2026-11-22 03:07 | `59cd532` | `c45d179` | `d0600e86c5` | paper, PROVENANCE | Analysis 9: exploratory diagnostics (not pre-registered) |
| 62 | 2026-11-22 03:08 | `1e36742` | `35d2a4c` | `9b2771e687` |  | Analysis 9: provenance file and the tokenizers requirement |
| 63 | 2026-11-22 03:15 | `8502f96` | `09b4f29` | `47c62009f6` |  | Paper: report analysis 9 (reweighting within one domain): inconclusive |
| 64 | 2026-11-22 03:17 | `57ec373` | `4e3c98d` | `1c1bb5c8f2` |  | Bundles, READMEs and metadata for analysis 9; fix a hard-coded path |
| 65 | 2026-11-22 03:18 | `b941d90` | `62317c6` | `efe2db4324` |  | Memos: round 6, the within-domain reweighting experiment (analysis 9) |
| 66 | 2026-11-22 11:33 | `d050603` | `801663a` | `d39e9f193e` |  | Keep the data of analyses 1-9 in data/, outside git, with checksums |
