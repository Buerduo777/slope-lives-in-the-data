"""Training streams for the within-domain reweighting experiment (PREREGISTRATION_9.md).

For each recipe (temperature T over the k-means clusters) and seed: pool articles drawn WITHOUT replacement so that the
stream's cluster composition is q_c ∝ p_c^(1/T), where p_c is cluster c's share of pool tokens. Within a cluster,
articles are taken in random order; the selected articles are then shuffled together, so every prefix of the stream
has composition q in expectation. Articles are separated by the end-of-text token. Each stream holds D_MAX + 1 tokens.
The script aborts if any cluster lacks the tokens a recipe needs (no article is ever repeated).

Usage: python make_streams.py <prep_dir> <stream_dir>
"""
import json
import os
import sys

import numpy as np

RECIPES = {"conc": 2.0 / 3.0, "natural": 1.0, "flat": 2.0}     # temperature T of each recipe
SEEDS, D_MAX, MARGIN, EOT_ID = [0, 1, 2], 160_000_000, 1.02, 0


def recipe_shares(p, T):
    q = p ** (1.0 / T)
    return q / q.sum()


if __name__ == "__main__":
    prep, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    tokens = np.memmap(os.path.join(prep, "tokens.u16"), dtype=np.uint16, mode="r")
    offs = np.load(os.path.join(prep, "offsets.npy"))
    pool = np.load(os.path.join(prep, "pool_docs.npy"))
    cl = np.load(os.path.join(prep, "pool_cluster.npy"))
    lens = (offs[pool + 1] - offs[pool]) + 1                     # + end-of-text token
    C = cl.max() + 1
    avail = np.bincount(cl, weights=lens, minlength=C)
    p = avail / avail.sum()
    summary = {"D_max": D_MAX, "clusters": int(C), "natural_shares": p.tolist(), "recipes": {}}
    for name, T in RECIPES.items():
        q = recipe_shares(p, T)
        need = D_MAX * q * MARGIN
        ratio = need / avail
        summary["recipes"][name] = {"T": T, "max_need_over_available": float(ratio.max()),
                                      "upweight_max": float((q / p).max()), "upweight_min": float((q / p).min())}
        print(f"{name} (T={T:.3f}): max need/available {ratio.max():.3f}, upweighting from {(q / p).min():.3f} to {(q / p).max():.3f}",
              flush=True)
        assert ratio.max() <= 1.0, f"T={T} would need to repeat articles"
        for seed in SEEDS:
            rng = np.random.default_rng([seed, int(round(100 * T))])
            chosen = []
            for c in range(C):
                docs = np.where(cl == c)[0]
                docs = docs[rng.permutation(len(docs))]
                cum = np.cumsum(lens[docs])
                chosen.append(docs[:int(np.searchsorted(cum, need[c])) + 1])
            order = np.concatenate(chosen)
            order = order[rng.permutation(len(order))]
            path = os.path.join(out, f"stream_{name}_s{seed}.u16")
            buf = np.memmap(path, dtype=np.uint16, mode="w+", shape=(D_MAX + 1,))
            pos, comp = 0, np.zeros(C)
            for i in order:
                d = pool[i]
                seg = np.append(np.asarray(tokens[offs[d]:offs[d + 1]]), np.uint16(EOT_ID))
                take = min(len(seg), D_MAX + 1 - pos)
                buf[pos:pos + take] = seg[:take]
                comp[cl[i]] += take
                pos += take
                if pos >= D_MAX + 1:
                    break
            assert pos == D_MAX + 1, (T, seed, pos)
            buf.flush()
            comp /= comp.sum()
            summary["recipes"][name][f"seed{seed}_tv_distance_to_q"] = float(0.5 * np.abs(comp - q).sum())
            print(f"  seed {seed}: total-variation distance of the stream's composition to q = "
                  f"{0.5 * np.abs(comp - q).sum():.4f}", flush=True)
    json.dump(summary, open(os.path.join(out, "streams_summary.json"), "w"))
