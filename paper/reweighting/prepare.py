"""Data preparation for the within-domain reweighting experiment (PREREGISTRATION_9.md).

Steps
 1. Read English Wikipedia (wikimedia/wikipedia, 20231101.en) parquet shards; keep articles with >= 500 characters.
 2. Split articles at random (seed 0): 1% held out as the natural evaluation set, the rest form the training pool.
 3. Train a byte-level BPE tokenizer (vocabulary 8192, one end-of-text token) on 50,000 pool articles; encode all.
 4. Features: TF-IDF of BPE unigrams (sublinear tf, smoothed idf) projected to 256 dimensions with a fixed Gaussian
    matrix (seed 0), L2-normalized.
 5. Spherical k-means with C = 1024 clusters on the pool (GPU, k-means++ init on 100,000 articles, 30 iterations,
    seed 0). Clusters holding fewer than 200,000 pool tokens are merged into the nearest larger centroid, repeatedly.
    Held-out articles are assigned to the nearest final centroid.
 6. Write token streams and metadata to <out>/.

Usage: python prepare.py <shard_dir> <out_dir>
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB, EOT = 8192, "<|endoftext|>"
MIN_CHARS, HOLDOUT, TOK_SAMPLE = 500, 0.01, 50_000
DIM, C, KM_INIT, KM_ITERS, MIN_CLUSTER_TOKENS = 256, 1024, 100_000, 30, 200_000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_articles(shard_dir):
    texts = []
    for f in sorted(glob.glob(os.path.join(shard_dir, "train-*.parquet"))):
        t = pq.read_table(f, columns=["text"]).column("text").to_pylist()
        texts += [x for x in t if len(x) >= MIN_CHARS]
        log("read", os.path.basename(f), len(texts))
    return texts


def train_tokenizer(texts, rng):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    idx = rng.choice(len(texts), size=min(TOK_SAMPLE, len(texts)), replace=False)
    tok.train_from_iterator((texts[i] for i in idx), trainer=trainer)
    return tok


def encode_all(tok, texts, batch=20_000):
    lens, chunks = np.empty(len(texts), np.int64), []
    for s in range(0, len(texts), batch):
        enc = tok.encode_batch(texts[s:s + batch])
        for j, e in enumerate(enc):
            a = np.asarray(e.ids, dtype=np.uint16)
            lens[s + j] = len(a)
            chunks.append(a)
        log("encoded", min(s + batch, len(texts)), "of", len(texts))
    offs = np.zeros(len(texts) + 1, np.int64)
    offs[1:] = np.cumsum(lens)
    return np.concatenate(chunks), offs


def features(tokens, offs, idf, R, docs, batch=2_000):
    """TF-IDF of BPE unigrams, projected by R (VOCAB x DIM) and L2-normalized; rows follow `docs`."""
    out = np.empty((len(docs), DIM), np.float32)
    for s in range(0, len(docs), batch):
        ds = docs[s:s + batch]
        rows = []
        for k, d in enumerate(ds):
            c = np.bincount(tokens[offs[d]:offs[d + 1]], minlength=VOCAB).astype(np.float32)
            rows.append(c)
        X = np.stack(rows)
        X = np.where(X > 0, 1.0 + np.log(np.maximum(X, 1.0)), 0.0) * idf[None, :]
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        Z = X @ R
        out[s:s + len(ds)] = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return out


def kmeans(X, k, rng, iters=KM_ITERS, init_n=KM_INIT, dev="cuda"):
    Xt = torch.from_numpy(X).to(dev)
    n = Xt.shape[0]
    sub = Xt[torch.from_numpy(rng.choice(n, size=min(init_n, n), replace=False)).to(dev)]
    # k-means++ on the subsample (cosine distance)
    g = torch.Generator(device=dev).manual_seed(0)
    cent = [sub[torch.randint(len(sub), (1,), generator=g, device=dev)]]
    d2 = (1 - sub @ cent[0].T).clamp_min(0).squeeze(1)
    for _ in range(1, k):
        i = torch.multinomial(d2 / d2.sum(), 1, generator=g)
        cent.append(sub[i])
        d2 = torch.minimum(d2, (1 - sub @ sub[i].T).clamp_min(0).squeeze(1))
    Cm = torch.cat(cent)
    for it in range(iters):
        assign = torch.cat([(Xt[s:s + 100_000] @ Cm.T).argmax(1) for s in range(0, n, 100_000)])
        newC = torch.zeros_like(Cm).index_add_(0, assign, Xt)
        empty = newC.norm(dim=1) == 0
        newC[empty] = Cm[empty]
        Cm = newC / newC.norm(dim=1, keepdim=True)
    assign = torch.cat([(Xt[s:s + 100_000] @ Cm.T).argmax(1) for s in range(0, n, 100_000)])
    return Cm.cpu().numpy(), assign.cpu().numpy()


def merge_small(cent, assign, doc_tokens, min_tokens):
    """Merge clusters holding fewer than min_tokens pool tokens into the nearest remaining centroid, repeatedly."""
    cent = cent.copy()
    alive = np.ones(len(cent), bool)
    while True:
        mass = np.bincount(assign, weights=doc_tokens, minlength=len(cent))
        small = np.where(alive & (mass < min_tokens))[0]
        if len(small) == 0:
            break
        c = small[np.argmin(mass[small])]
        alive[c] = False
        sims = cent[alive] @ cent[c]
        target = np.where(alive)[0][np.argmax(sims)]
        assign[assign == c] = target
    keep = np.where(alive)[0]
    remap = -np.ones(len(cent), np.int64)
    remap[keep] = np.arange(len(keep))
    return cent[keep], remap[assign]


if __name__ == "__main__":
    shard_dir, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    texts = read_articles(shard_dir)
    n = len(texts)
    perm = rng.permutation(n)
    n_hold = int(round(HOLDOUT * n))
    hold, pool = np.sort(perm[:n_hold]), np.sort(perm[n_hold:])
    log("articles", n, "pool", len(pool), "held out", len(hold))
    tok = train_tokenizer([texts[i] for i in pool], rng)
    tok.save(os.path.join(out, "tokenizer.json"))
    tokens, offs = encode_all(tok, texts)
    del texts
    doc_tokens = np.diff(offs)
    tokens.tofile(os.path.join(out, "tokens.u16"))
    np.save(os.path.join(out, "offsets.npy"), offs)
    log("tokens", tokens.size, "pool tokens", int(doc_tokens[pool].sum()), "held-out tokens", int(doc_tokens[hold].sum()))

    # IDF over pool documents
    df = np.zeros(VOCAB, np.float64)
    for d in pool:
        df[np.unique(tokens[offs[d]:offs[d + 1]])] += 1
    idf = (np.log((1 + len(pool)) / (1 + df)) + 1).astype(np.float32)
    R = (np.random.default_rng(0).standard_normal((VOCAB, DIM)) / np.sqrt(DIM)).astype(np.float32)
    Xp = features(tokens, offs, idf, R, pool)
    log("features (pool)", Xp.shape)
    cent, assign = kmeans(Xp, C, np.random.default_rng(0))
    cent, assign = merge_small(cent, assign, doc_tokens[pool].astype(np.float64), MIN_CLUSTER_TOKENS)
    Xh = features(tokens, offs, idf, R, hold)
    hold_assign = (Xh @ cent.T).argmax(1)
    mass = np.bincount(assign, weights=doc_tokens[pool], minlength=len(cent))
    log("clusters after merging", len(cent), "token mass: min", int(mass.min()), "median", int(np.median(mass)),
        "max", int(mass.max()))
    np.save(os.path.join(out, "pool_docs.npy"), pool)
    np.save(os.path.join(out, "pool_cluster.npy"), assign)
    np.save(os.path.join(out, "holdout_docs.npy"), hold)
    np.save(os.path.join(out, "holdout_cluster.npy"), hold_assign)
    np.save(os.path.join(out, "centroids.npy"), cent)
    json.dump({"articles": n, "pool_articles": int(len(pool)), "holdout_articles": int(len(hold)),
               "pool_tokens": int(doc_tokens[pool].sum()), "holdout_tokens": int(doc_tokens[hold].sum()),
               "clusters": int(len(cent)), "cluster_token_mass": mass.astype(int).tolist()},
              open(os.path.join(out, "prepare_summary.json"), "w"))
    log("done")
