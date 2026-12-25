#!/usr/bin/python3.11
"""Freeze query workloads and exact ground truth for one dataset (LANC-2027).

Reads  <root>/data/<ds>/{base.fbin, base_labels.csr, labels_meta.json}
Writes <root>/data/<ds>/queries/<workload>.fbin | .labels.csr | .gt.ibin  and QUERY_RECORDS.jsonl, QUERY_SUMMARY.json
gt.ibin = int32 nq, int32 k, int32 ids[nq*k], float32 sqdist[nq*k]   (bigann GT layout)
Workloads: single, lowsel, multi2, multi3, multi4, sweep_single_<bin>, sweep_multi2_<bin>,
           corr_pos / corr_rand / corr_neg (same query vectors), official_* where the dataset has them.
Rule: query vectors never supply their own labels; labels are sampled from the base label statistics.
"""
import argparse, json, os, struct, sys, time
from pathlib import Path
import numpy as np
import torch

T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def bin_header(p):
    n, d = np.fromfile(p, dtype='<i4', count=2); return int(n), int(d)
def read_fbin(p, dtype=np.float32):
    n, d = bin_header(p); return np.fromfile(p, dtype=dtype, offset=8).reshape(n, d)
def write_fbin(p, a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    with open(p, 'wb') as f: f.write(struct.pack('<ii', a.shape[0], a.shape[1])); f.write(a.tobytes())
def read_csr(p):
    with open(p, 'rb') as f:
        n, nnz = struct.unpack('<qq', f.read(16))
        indptr = np.frombuffer(f.read(8 * (n + 1)), dtype=np.int64).copy()
        indices = np.frombuffer(f.read(4 * nnz), dtype=np.uint32).copy()
    return indptr, indices
def write_csr(p, sets):
    lens = np.array([len(s) for s in sets], dtype=np.int64); indptr = np.zeros(len(sets) + 1, dtype=np.int64); np.cumsum(lens, out=indptr[1:])
    idx = np.concatenate([np.asarray(sorted(s), dtype=np.uint32) for s in sets]) if sets else np.zeros(0, np.uint32)
    with open(p, 'wb') as f: f.write(struct.pack('<qq', len(sets), int(idx.size))); f.write(indptr.tobytes()); f.write(idx.tobytes())
def write_gt(p, ids, dists):
    ids = np.ascontiguousarray(ids, dtype=np.int32); dists = np.ascontiguousarray(dists, dtype=np.float32)
    with open(p, 'wb') as f: f.write(struct.pack('<ii', ids.shape[0], ids.shape[1])); f.write(ids.tobytes()); f.write(dists.tobytes())

class Labels:
    """inverted index over the base label CSR"""
    def __init__(self, indptr, indices, n_labels):
        self.n = indptr.size - 1; self.indptr = indptr; self.indices = indices; self.L = n_labels
        rows = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(indptr))
        order = np.argsort(indices.astype(np.int64) * self.n + rows, kind='stable')  # by label then row
        self.inv_rows = rows[order].astype(np.int64)
        self.counts = np.bincount(indices, minlength=n_labels).astype(np.int64)
        self.inv_ptr = np.zeros(n_labels + 1, dtype=np.int64); np.cumsum(self.counts, out=self.inv_ptr[1:])
        self.attr_of = None
    def rows_of(self, lab):
        return self.inv_rows[self.inv_ptr[lab]:self.inv_ptr[lab + 1]]
    def cand(self, labs):
        labs = sorted(set(int(x) for x in labs), key=lambda l: self.counts[l])
        ids = self.rows_of(labs[0])
        for l in labs[1:]:
            ids = np.intersect1d(ids, self.rows_of(l), assume_unique=True)
            if ids.size == 0: break
        return ids
    def row_labels(self, r):
        return self.indices[self.indptr[r]:self.indptr[r + 1]].astype(np.int64)

class Brute:
    """chunked GPU brute force: exact filtered top-k and rank counting"""
    def __init__(self, base, device, chunk_bytes=1 << 30):
        self.base = base; self.n, self.d = base.shape; self.dev = device
        self.rows = max(1, min(self.n, chunk_bytes // (self.d * 4)))
    def _chunks(self):
        for s in range(0, self.n, self.rows):
            e = min(self.n, s + self.rows)
            x = torch.from_numpy(self.base[s:e]).to(self.dev, non_blocking=True)
            yield s, e, x, (x * x).sum(1)
    def topk(self, Q, cand_lists, k, exclude=None):
        """Q: (nq,d) float32 numpy; cand_lists[i]: sorted int64 candidate ids (or None = all). returns ids,dists (nq,k)"""
        q = torch.from_numpy(np.ascontiguousarray(Q)).to(self.dev); qn = (q * q).sum(1)
        nq = q.shape[0]
        best_d = torch.full((nq, k), float('inf'), device=self.dev); best_i = torch.full((nq, k), -1, dtype=torch.int64, device=self.dev)
        for s, e, x, xn in self._chunks():
            D = qn[:, None] + xn[None, :] - 2.0 * (q @ x.T)
            D.clamp_(min=0)
            mask = torch.ones((nq, e - s), dtype=torch.bool, device=self.dev)
            for i, c in enumerate(cand_lists):
                if c is None: continue
                lo, hi = np.searchsorted(c, s), np.searchsorted(c, e)
                m = torch.zeros(e - s, dtype=torch.bool, device=self.dev)
                if hi > lo: m[torch.from_numpy(c[lo:hi] - s).to(self.dev)] = True
                mask[i] = m
            if exclude is not None:
                for i, ex in enumerate(exclude):
                    if ex is not None and s <= ex < e: mask[i, ex - s] = False
            D = torch.where(mask, D, torch.full_like(D, float('inf')))
            kk = min(k, e - s)
            d, j = torch.topk(D, kk, dim=1, largest=False)
            cd = torch.cat([best_d, d], 1); ci = torch.cat([best_i, j + s], 1)
            d2, o = torch.topk(cd, k, dim=1, largest=False)
            best_d = d2; best_i = torch.gather(ci, 1, o)
        return best_i.cpu().numpy(), best_d.cpu().numpy()
    def count_leq(self, Q, thr, exclude=None):
        """number of base vectors with sqdist <= thr[i] for each query (unfiltered)"""
        q = torch.from_numpy(np.ascontiguousarray(Q)).to(self.dev); qn = (q * q).sum(1)
        t = torch.from_numpy(np.asarray(thr, dtype=np.float32)).to(self.dev)
        cnt = torch.zeros(q.shape[0], dtype=torch.int64, device=self.dev)
        for s, e, x, xn in self._chunks():
            D = (qn[:, None] + xn[None, :] - 2.0 * (q @ x.T)).clamp_(min=0)
            le = D <= t[:, None]
            if exclude is not None:
                for i, ex in enumerate(exclude):
                    if ex is not None and s <= ex < e: le[i, ex - s] = False
            cnt += le.sum(1)
        return cnt.cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True); ap.add_argument('--root', default=os.environ.get('LANGER_ROOT', 'lanc2027'))
    ap.add_argument('--nq', type=int, default=200); ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--seed', type=int, default=2026); ap.add_argument('--device', default='cuda')
    ap.add_argument('--min_count', type=int, default=50, help='a predicate must match at least this many base vectors')
    ap.add_argument('--chunk_mb', type=int, default=512); ap.add_argument('--only_sweep', action='store_true', help='generate only the selectivity-sweep workloads (own seed+1), leave P0/correlation files untouched')
    ap.add_argument('--holdout', type=int, default=1000, help='base rows removed to serve as query vectors (datasets without official queries)')
    a = ap.parse_args()
    root = Path(a.root); D = root / 'data' / a.dataset; Q = D / 'queries'; Q.mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed); k = a.k
    meta = json.loads((D / 'labels_meta.json').read_text()); names = meta['names']
    log(a.dataset, 'loading base')
    base = read_fbin(D / 'base.fbin'); indptr, indices = read_csr(D / 'base_labels.csr')
    n, d = base.shape; L = len(names)
    attr_of = np.array([nm.split('=')[0] if '=' in nm else '' for nm in names])
    attribute_dataset = all('=' in nm for nm in names)
    ident = json.loads((D / 'DATASET_IDENTITY.json').read_text())

    # ---- query vectors -------------------------------------------------------------------------
    exclude = None
    if a.dataset == 'sift20m':
        qpool = read_fbin(root / 'raw' / 'bigann' / 'query.public.10K.u8bin', np.uint8).astype(np.float32); qsrc = 'bigann query.public.10K'
    elif a.dataset == 'yfcc10m':
        qpool = read_fbin(D / 'queries_official.fbin'); qsrc = 'yfcc query.public.100K'
    elif a.dataset == 'fudan_arxiv':
        qpool = read_fbin(D / 'arxiv_query.fbin'); qsrc = 'filterbenchmark arxiv_query.bin'
    else:
        # hold out base rows as queries: base shrinks by `holdout` rows (base_full.* keeps the original)
        if not (D / 'base_full.fbin').exists():
            os.rename(D / 'base.fbin', D / 'base_full.fbin'); os.rename(D / 'base_labels.csr', D / 'base_labels_full.csr')
            hold = np.sort(rng.choice(n, size=a.holdout, replace=False))
            keep = np.ones(n, dtype=bool); keep[hold] = False
            write_fbin(D / 'base.fbin', base[keep])
            sets = [indices[indptr[r]:indptr[r + 1]] for r in np.flatnonzero(keep)]
            write_csr(D / 'base_labels.csr', sets)
            np.save(D / 'holdout_ids_in_full.npy', hold)
            write_fbin(D / 'queries_holdout.fbin', base[hold])
            ident['holdout'] = {"rows_removed_from_base": int(a.holdout), "seed": a.seed, "query_pool": "queries_holdout.fbin"}
            (D / 'DATASET_IDENTITY.json').write_text(json.dumps(ident, indent=1))
            log('held out', a.holdout, 'rows; base now', int(keep.sum()))
            base = read_fbin(D / 'base.fbin'); indptr, indices = read_csr(D / 'base_labels.csr'); n = base.shape[0]
        qpool = read_fbin(D / 'queries_holdout.fbin'); qsrc = f'held-out base rows (seed {a.seed})'
    qsel = rng.choice(qpool.shape[0], size=a.nq, replace=False)
    QV = np.ascontiguousarray(qpool[qsel], dtype=np.float32)
    log('query vectors', QV.shape, 'from', qsrc)

    lab = Labels(indptr, indices, L); counts = lab.counts; sel = counts / n
    brute = Brute(base, a.device, chunk_bytes=a.chunk_mb << 20)
    records = []; summary = {}

    def freeze(wl, labsets, extra=None):
        """labsets: list (len nq) of label-id lists; computes GT and writes files"""
        cands = [lab.cand(s) for s in labsets]
        ids, dist = brute.topk(QV, cands, k)
        write_fbin(Q / f'{wl}.fbin', QV); write_csr(Q / f'{wl}.labels.csr', labsets); write_gt(Q / f'{wl}.gt.ibin', ids, dist)
        sels = [float(c.size) / n for c in cands]
        for i, s in enumerate(labsets):
            rec = {"workload": wl, "qid": i, "query_source": qsrc, "query_pool_index": int(qsel[i]),
                   "labels": [int(x) for x in s], "label_names": [names[x] for x in s], "n_match": int(cands[i].size),
                   "selectivity": sels[i], "gt_k": k, "gt_valid": int((ids[i] >= 0).sum())}
            if extra: rec.update(extra[i] if isinstance(extra, list) else extra)
            records.append(rec)
        summary[wl] = {"n_queries": len(labsets), "labels_per_query": float(np.mean([len(s) for s in labsets])),
                       "selectivity_mean": float(np.mean(sels)), "selectivity_min": float(np.min(sels)), "selectivity_max": float(np.max(sels)),
                       "distinct_predicates": len(set(tuple(sorted(s)) for s in labsets))}
        log(wl, json.dumps(summary[wl]))
        return cands, ids, dist

    def sample_labels(pool, m):
        return [int(x) for x in rng.choice(pool, size=m, replace=True)]

    def sample_conj(mlab, lo, hi, tries=4000):
        """m distinct labels taken from a random base row (not a query row) with joint selectivity in [lo,hi]"""
        out = []
        for _ in range(tries):
            r = int(rng.integers(0, n)); rl = lab.row_labels(r)
            if attribute_dataset:
                attrs = attr_of[rl]; uniq = np.unique(attrs)
                if uniq.size < mlab: return out  # impossible
                pick = rng.choice(uniq, size=mlab, replace=False)
                s = [int(rl[np.flatnonzero(attrs == at)[0]]) for at in pick]
            else:
                if rl.size < mlab: continue
                s = [int(x) for x in rng.choice(rl, size=mlab, replace=False)]
            c = lab.cand(s).size
            if c >= a.min_count and lo <= c / n <= hi:
                out.append(sorted(s))
                if len(out) >= a.nq: break
        return out

    # ---- P0 workloads ------------------------------------------------------------------------------
    ok = np.flatnonzero(counts >= a.min_count)
    if a.only_sweep: rng = np.random.default_rng(a.seed + 1)
    single_pool = ok[sel[ok] >= 0.01] if (sel[ok] >= 0.01).sum() >= 2 else ok
    if not a.only_sweep: freeze('single', [[x] for x in sample_labels(single_pool, a.nq)])
    low_pool = ok[sel[ok] <= 0.01]
    if a.only_sweep: pass
    elif low_pool.size >= 2:
        freeze('lowsel', [[x] for x in sample_labels(low_pool, a.nq)], {"lowsel_form": "single label <=1%"})
    else:
        conj = sample_conj(2, 0.0, 0.01)
        if len(conj) >= a.nq // 2:
            freeze('lowsel', [conj[i % len(conj)] for i in range(a.nq)], {"lowsel_form": "2-label conjunction <=1% (no single label <=1% in this dataset)"})
        else:
            log('lowsel: not enough predicates <=1%, skipped')
    for m in ((2, 3, 4) if not a.only_sweep else ()):
        conj = sample_conj(m, 0.0, 1.0)
        if len(conj) >= a.nq // 2:
            freeze(f'multi{m}', [conj[i % len(conj)] for i in range(a.nq)])
        else:
            log(f'multi{m}: only {len(conj)} predicates, skipped')

    # ---- selectivity sweep -------------------------------------------------------------------------
    edges = [1e-4, 1e-3, 1e-2, 1e-1, 1.0001]
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        pool = ok[(sel[ok] >= lo) & (sel[ok] < hi)]
        if pool.size >= 1:
            freeze(f'sweep_single_b{b}', [[x] for x in sample_labels(pool, a.nq)], {"bin": [lo, hi]})
        conj = sample_conj(2, lo, hi)
        if len(conj) >= 10:
            freeze(f'sweep_multi2_b{b}', [conj[i % len(conj)] for i in range(a.nq)], {"bin": [lo, hi]})

    # ---- correlation workloads (single label, same query vectors) ----------------------------------
    if a.dataset != 'sift20m' and not a.only_sweep:
        band = (0.002, 0.02)
        cpool = ok[(sel[ok] >= band[0]) & (sel[ok] <= band[1])]
        if cpool.size < 5:
            band = (0.001, 0.05); cpool = ok[(sel[ok] >= band[0]) & (sel[ok] <= band[1])]
        cpool = cpool[np.argsort(counts[cpool])][:: max(1, cpool.size // 60)][:60]  # at most 60 candidate labels, spread over the band
        log('correlation band', band, 'candidate labels', cpool.size)
        if cpool.size >= 3:
            rho = np.zeros((a.nq, cpool.size))
            for j, lb in enumerate(cpool):
                c = lab.rows_of(int(lb))
                ids, dist = brute.topk(QV, [c] * a.nq, k)
                dk = dist[:, k - 1]
                rk = brute.count_leq(QV, dk)  # unfiltered rank of the k-th filtered neighbour
                rho[:, j] = (k / sel[lb]) / np.maximum(rk, 1)
            pos = cpool[np.argmax(rho, 1)]; neg = cpool[np.argmin(rho, 1)]; rnd = cpool[rng.integers(0, cpool.size, size=a.nq)]
            for wl, labs in (('corr_pos', pos), ('corr_neg', neg), ('corr_rand', rnd)):
                freeze(wl, [[int(x)] for x in labs], [{"rho": float(rho[i, list(cpool).index(int(labs[i]))]), "band": list(band)} for i in range(a.nq)])
            np.save(Q / 'corr_rho_matrix.npy', rho); np.save(Q / 'corr_candidate_labels.npy', cpool)

    # ---- official query sets ------------------------------------------------------------------------
    if a.dataset == 'yfcc10m' and not a.only_sweep:
        qptr, qidx = read_csr(D / 'queries_official_labels.csr'); qall = read_fbin(D / 'queries_official.fbin')
        ql = np.diff(qptr)
        for m in (1, 2):
            pick = np.flatnonzero(ql == m)[:a.nq]
            labsets = [[int(x) for x in qidx[qptr[i]:qptr[i + 1]]] for i in pick]
            QV_save = QV; QV = np.ascontiguousarray(qall[pick]); qsel_save = qsel; qsel = pick
            freeze(f'official_m{m}', labsets, {"query_source": "yfcc official query+filter"}); QV = QV_save; qsel = qsel_save
    if a.dataset == 'fudan_arxiv' and not a.only_sweep:
        qptr, qidx = read_csr(D / 'arxiv_query_and_labels.csr'); qall = read_fbin(D / 'arxiv_query_and.fbin')
        labsets = [[int(x) for x in qidx[qptr[i]:qptr[i + 1]]] for i in range(qptr.size - 1)]
        QV_save = QV; QV = np.ascontiguousarray(qall); qsel_save = qsel; qsel = np.arange(qall.shape[0])
        freeze('official_and', labsets, {"query_source": "filterbenchmark arxiv_query_and"}); QV = QV_save; qsel = qsel_save

    with open(Q / ('QUERY_RECORDS_sweep.jsonl' if a.only_sweep else 'QUERY_RECORDS.jsonl'), 'w') as f:
        for r in records: f.write(json.dumps(r) + '\n')
    (Q / ('QUERY_SUMMARY_sweep.json' if a.only_sweep else 'QUERY_SUMMARY.json')).write_text(json.dumps({"dataset": a.dataset, "k": k, "seed": a.seed, "nq": a.nq, "min_count": a.min_count,
                                                      "query_source": qsrc, "workloads": summary}, indent=1))
    log('all done')

if __name__ == '__main__':
    main()
