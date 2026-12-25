#!/usr/bin/python3.11
"""Unified dataset preparation for the LANC-2027 (LANGER resubmission) experiments.

Output (under <root>/data/<name>/):
  base.fbin            int32 n, int32 d, float32 rows (all methods consume float32)
  base_labels.csr      int64 n, int64 nnz, int64 indptr[n+1], uint32 indices[nnz]  (sorted, unique per row)
  labels_meta.json     label id -> name, count ; label model description ; statistics
  DATASET_IDENTITY.json  provenance (sources, sha256, sizes, urls)
Label model: every vector carries a *set* of label ids.  For attribute datasets the id of
"attribute a = value v" is a label; the query predicate "a = v" is membership of that id.
"""
import argparse, hashlib, json, os, struct, sys, time
from pathlib import Path
import numpy as np

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(64 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def bin_header(path):
    n, d = np.fromfile(path, dtype='<i4', count=2)
    return int(n), int(d)

def write_csr(path, indptr, indices):
    indptr = np.asarray(indptr, dtype=np.int64); indices = np.asarray(indices, dtype=np.uint32)
    with open(path, 'wb') as f:
        f.write(struct.pack('<qq', int(indptr.size - 1), int(indices.size)))
        f.write(indptr.tobytes()); f.write(indices.tobytes())

def read_csr(path):
    with open(path, 'rb') as f:
        n, nnz = struct.unpack('<qq', f.read(16))
        indptr = np.frombuffer(f.read(8 * (n + 1)), dtype=np.int64)
        indices = np.frombuffer(f.read(4 * nnz), dtype=np.uint32)
    return indptr, indices

def canonical_rows(indptr, indices):
    """sort + unique inside every row; returns new indptr, indices"""
    n = indptr.size - 1
    lens = np.diff(indptr)
    row_of = np.repeat(np.arange(n, dtype=np.int64), lens)
    key = row_of * (int(indices.max()) + 2) + indices.astype(np.int64)
    key = np.unique(key)
    row_of2 = key // (int(indices.max()) + 2)
    idx2 = (key % (int(indices.max()) + 2)).astype(np.uint32)
    counts = np.bincount(row_of2, minlength=n)
    indptr2 = np.zeros(n + 1, dtype=np.int64); np.cumsum(counts, out=indptr2[1:])
    return indptr2, idx2

def u8bin_to_fbin(src, dst, chunk_rows=1_000_000):
    n, d = bin_header(src)
    with open(dst, 'wb') as out:
        out.write(struct.pack('<ii', n, d))
        off = 8
        for s in range(0, n, chunk_rows):
            m = min(chunk_rows, n - s)
            a = np.fromfile(src, dtype=np.uint8, count=m * d, offset=off).reshape(m, d)
            out.write(a.astype(np.float32).tobytes()); off += m * d
    return n, d

def bitstring_codes(csv_path, n_blocks, width=3):
    rows = [l.strip() for l in open(csv_path, encoding='utf-8') if l.strip()]
    L = len(rows[0])
    assert all(len(r) == L for r in rows), "ragged label rows"
    A = (np.frombuffer(''.join(rows).encode(), dtype=np.uint8).reshape(len(rows), L) - 48).astype(np.int64)
    assert A.min() >= 0 and A.max() <= 1
    codes = np.zeros((len(rows), n_blocks), dtype=np.int64)
    for b in range(n_blocks):
        blk = A[:, b * width:(b + 1) * width]
        codes[:, b] = (blk * (1 << np.arange(width - 1, -1, -1))).sum(1)
    return codes

def attributes_to_labels(codes, attr_names):
    """codes: (n, A) ints -> compact label ids; returns indptr, indices, names, counts"""
    n, A = codes.shape
    names, ids = [], np.zeros_like(codes)
    off = 0
    for a in range(A):
        vals, inv = np.unique(codes[:, a], return_inverse=True)
        ids[:, a] = off + inv
        names += [f"{attr_names[a]}={int(v)}" for v in vals]
        off += vals.size
    indptr = np.arange(0, n * A + 1, A, dtype=np.int64)
    indices = ids.ravel().astype(np.uint32)
    counts = np.bincount(indices, minlength=off)
    return indptr, indices, names, counts

def label_stats(indptr, indices, counts, n):
    lens = np.diff(indptr)
    sel = counts / n
    nz = sel[counts > 0]
    q = lambda p: float(np.quantile(nz, p)) if nz.size else 0.0
    return {
        "n_vectors": int(n), "n_labels": int(counts.size), "n_labels_nonempty": int((counts > 0).sum()),
        "labels_per_vector": {"mean": float(lens.mean()), "min": int(lens.min()), "max": int(lens.max())},
        "selectivity": {"max": float(nz.max()) if nz.size else 0, "median": q(0.5), "q10": q(0.1), "q90": q(0.9),
                         "n_ge_1pct": int((sel >= 0.01).sum()), "n_ge_0.1pct": int((sel >= 0.001).sum()),
                         "n_ge_0.01pct": int((sel >= 0.0001).sum()), "n_count_ge_50": int((counts >= 50).sum())},
    }

def finish(out, name, n, d, indptr, indices, names, counts, model, sources, extra=None):
    write_csr(out / 'base_labels.csr', indptr, indices)
    meta = {"dataset": name, "label_model": model, "names": names, "counts": [int(c) for c in counts],
            "stats": label_stats(indptr, indices, counts, n)}
    (out / 'labels_meta.json').write_text(json.dumps(meta))
    ident = {"dataset": name, "n": n, "d": d, "n_labels": len(names), "created": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
             "sources": sources, "files": {}, "label_model": model}
    if extra: ident.update(extra)
    for f in ('base.fbin', 'base_labels.csr'):
        p = out / f
        ident["files"][f] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    (out / 'DATASET_IDENTITY.json').write_text(json.dumps(ident, indent=1))
    log(name, "done", json.dumps(meta["stats"]))

def src_entry(path, url=None):
    p = Path(path)
    e = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
    if url: e["url"] = url
    return e

OLD = None  # set from --attr_src: directory holding <name>/vectors.csv and <name>/label_values.csv
ATTRS = {"arxiv": 4, "hnm": 3, "fanns": 3}

def prep_attribute(name, root):
    out = root / 'data' / name; out.mkdir(parents=True, exist_ok=True)
    fb = out / 'base.fbin'
    n, d = bin_header(fb)
    codes = bitstring_codes(OLD / name / 'label_values.csv', ATTRS[name])
    assert codes.shape[0] == n, f"label rows {codes.shape[0]} != vectors {n}"
    indptr, indices, names, counts = attributes_to_labels(codes, [f"a{i}" for i in range(ATTRS[name])])
    model = f"first {ATTRS[name]} 3-bit blocks of label_values.csv = {ATTRS[name]} categorical attributes (<=8 values each); label id = (attribute,value)"
    finish(out, name, n, d, indptr, indices, names, counts, model,
           {"vectors_csv": src_entry(OLD / name / 'vectors.csv'), "label_values_csv": src_entry(OLD / name / 'label_values.csv')})

def prep_sift20m(root):
    out = root / 'data' / 'sift20m'; out.mkdir(parents=True, exist_ok=True)
    raw = root / 'raw' / 'bigann'
    part = raw / 'base.20M.u8bin.part'; u8 = out / 'base.u8bin'
    N, D = 20_000_000, 128
    assert part.stat().st_size == 8 + N * D, part.stat().st_size
    if not u8.exists():
        os.link(part, u8) if not u8.exists() else None
        with open(u8, 'r+b') as f:
            f.seek(0); f.write(struct.pack('<ii', N, D))
    assert bin_header(u8) == (N, D)
    log("sift20m: u8 -> f32")
    n, d = u8bin_to_fbin(u8, out / 'base.fbin')
    # labels: four categorical attributes with 8 / 16 / 64 / 256 values, each value drawn i.i.d. from a Zipf(1) law
    # (p(v) ~ 1/(v+1)); gives selectivities from ~37% down to ~0.06% so that low-selectivity predicates exist (seed 123)
    rng = np.random.default_rng(123); cards = (8, 16, 64, 256)
    codes = np.zeros((N, 4), dtype=np.int64)
    for j, c in enumerate(cards):
        pz = 1.0 / np.arange(1, c + 1); pz /= pz.sum(); codes[:, j] = rng.choice(c, size=N, p=pz)
    indptr, indices, names, counts = attributes_to_labels(codes, [f"a{i}" for i in range(4)])
    model = "synthetic: 4 categorical attributes with 8/16/64/256 values, values i.i.d. Zipf(1) (p(v) proportional to 1/(v+1)), numpy PCG64 seed 123"
    finish(out, 'sift20m', n, d, indptr, indices, names, counts, model,
           {"bigann_base_first_20M_rows": src_entry(part, 'https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin (bytes 0-2560000007)'),
            "bigann_queries": src_entry(raw / 'query.public.10K.u8bin', 'https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/query.public.10K.u8bin')})

def read_spmat(path):
    with open(path, 'rb') as f:
        nrow, ncol, nnz = np.fromfile(f, dtype='<i8', count=3)
        indptr = np.fromfile(f, dtype='<i8', count=nrow + 1)
        indices = np.fromfile(f, dtype='<i4', count=nnz)
    assert indptr[-1] == nnz
    return int(nrow), int(ncol), indptr, indices

def prep_yfcc10m(root):
    out = root / 'data' / 'yfcc10m'; out.mkdir(parents=True, exist_ok=True)
    raw = root / 'raw' / 'yfcc10m'
    U = 'https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/'
    u8 = raw / 'base.10M.u8bin'
    N, D = bin_header(u8); assert (N, D) == (10_000_000, 192), (N, D)
    assert u8.stat().st_size == 8 + N * D
    log("yfcc10m: u8 -> f32")
    n, d = u8bin_to_fbin(u8, out / 'base.fbin')
    nrow, ncol, indptr, indices = read_spmat(raw / 'base.metadata.10M.spmat')
    assert nrow == N
    indptr, indices = canonical_rows(indptr, indices.astype(np.int64))
    counts = np.bincount(indices, minlength=ncol)
    names = [f"tag{i}" for i in range(ncol)]
    # official queries
    qn, qd = bin_header(raw / 'query.public.100K.u8bin'); assert qd == D
    q = np.fromfile(raw / 'query.public.100K.u8bin', dtype=np.uint8, offset=8).reshape(qn, qd).astype(np.float32)
    with open(out / 'queries_official.fbin', 'wb') as f:
        f.write(struct.pack('<ii', qn, qd)); f.write(q.tobytes())
    qr, qc, qptr, qidx = read_spmat(raw / 'query.metadata.public.100K.spmat'); assert qr == qn and qc == ncol
    qptr, qidx = canonical_rows(qptr, qidx.astype(np.int64))
    write_csr(out / 'queries_official_labels.csr', qptr, qidx)
    qlens = np.diff(qptr)
    extra = {"official_queries": {"n": int(qn), "labels_per_query": {str(k): int((qlens == k).sum()) for k in np.unique(qlens)}},
             "gt_public": str(raw / 'GT.public.ibin')}
    model = "YFCC-10M real tag sets (big-ann-benchmarks filter track); label id = tag column of base.metadata.10M.spmat"
    finish(out, 'yfcc10m', n, d, indptr, indices, names, counts, model,
           {k: src_entry(raw / k, U + k) for k in ('base.10M.u8bin', 'base.metadata.10M.spmat', 'query.public.100K.u8bin',
                                                    'query.metadata.public.100K.spmat', 'GT.public.ibin')}, extra)

def prep_fudan_arxiv(root):
    out = root / 'data' / 'fudan_arxiv'; out.mkdir(parents=True, exist_ok=True)
    raw = root / 'raw' / 'fudan_arxiv'
    U = 'https://huggingface.co/datasets/ffa500/filterbenchmark/resolve/master/arxiv/'
    N, D = bin_header(raw / 'arxiv_base.bin'); assert (N, D) == (132687, 768), (N, D)
    assert (raw / 'arxiv_base.bin').stat().st_size == 8 + N * D * 4
    if not (out / 'base.fbin').exists():
        os.link(raw / 'arxiv_base.bin', out / 'base.fbin')
    rows = [l.strip() for l in open(raw / 'label_base.txt') if l.strip()]
    assert len(rows) == N
    sets = [np.array(sorted({int(x) - 1 for x in r.split(',')}), dtype=np.int64) for r in rows]
    lens = np.array([s.size for s in sets]); indptr = np.zeros(N + 1, dtype=np.int64); np.cumsum(lens, out=indptr[1:])
    indices = np.concatenate(sets).astype(np.uint32)
    ncol = int(indices.max()) + 1
    counts = np.bincount(indices, minlength=ncol)
    names = [f"label{i+1}" for i in range(ncol)]  # original ids are 1-based
    # official query vectors and AND queries
    for stem in ('arxiv_query', 'arxiv_query_and'):
        qn, qd = bin_header(raw / f'{stem}.bin'); assert qd == D
        os.link(raw / f'{stem}.bin', out / f'{stem}.fbin') if not (out / f'{stem}.fbin').exists() else None
    qrows = [l.strip() for l in open(raw / 'arxiv_query_and.txt') if l.strip()]
    qsets = [np.array(sorted({int(x) - 1 for x in r.split(',')}), dtype=np.int64) for r in qrows]
    ql = np.array([s.size for s in qsets]); qptr = np.zeros(len(qsets) + 1, dtype=np.int64); np.cumsum(ql, out=qptr[1:])
    write_csr(out / 'arxiv_query_and_labels.csr', qptr, np.concatenate(qsets).astype(np.uint32))
    extra = {"official_and_queries": {"n": len(qsets), "labels_per_query": {str(k): int((ql == k).sum()) for k in np.unique(ql)}},
             "official_gt_and_txt": str(raw / 'arxiv_gt_and.txt')}
    model = "Fudan filterbenchmark arXiv: real multi-attribute label sets (year, month, task, method, dataset); label id = original id - 1"
    finish(out, 'fudan_arxiv', N, D, indptr, indices, names, counts, model,
           {k: src_entry(raw / k, U + k) for k in ('arxiv_base.bin', 'label_base.txt', 'arxiv_query.bin', 'arxiv_query_and.bin',
                                                    'arxiv_query_and.txt', 'arxiv_gt_and.txt')}, extra)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', required=True); ap.add_argument('--root', default=os.environ.get('LANGER_ROOT', 'lanc2027'))
    ap.add_argument('--attr_src', default=None, help='attribute datasets (arxiv, hnm, fanns): directory with <name>/vectors.csv and <name>/label_values.csv; default <root>/raw/attribute')
    a = ap.parse_args(); root = Path(a.root)
    OLD = Path(a.attr_src) if a.attr_src else root / 'raw' / 'attribute'
    if a.dataset in ATTRS: prep_attribute(a.dataset, root)
    elif a.dataset == 'sift20m': prep_sift20m(root)
    elif a.dataset == 'yfcc10m': prep_yfcc10m(root)
    elif a.dataset == 'fudan_arxiv': prep_fudan_arxiv(root)
    else: raise SystemExit('unknown dataset')
