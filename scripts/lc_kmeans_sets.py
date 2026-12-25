#!/usr/bin/python3.11
"""Label-Conscious (LC) k-means for label-SET data (LANGER build stage 1), GPU (torch).

Same objective as the sealed active-LANGER v2r1 implementation, generalised from
(attribute,value) predicates to arbitrary label sets:
  * rare label  = min_count <= count < tau * n      (tau = 1% by default)
  * clustering entries: one entry per (vector, rare label) pair (at most `cap` rare labels per vector,
    rarest first); a vector with no rare label contributes one untagged entry
  * objective(entry (x,t) -> cluster c) = ||x - mu_c||^2
        - sigma^2 * P[c,t] / f(t)                     (reward: cluster already rich in t, scaled by rarity)
        + sigma^2 * share[c] * [dominant[c] != t]     (penalty: cluster dominated by another rare label)
    untagged entries use the plain squared distance.  sigma^2 = total variance of the corpus.
  * P[c,t] = (#distinct vectors of cluster c carrying t) / |c|,  dominant[c] = argmax_t P[c,t]
Modes: lc (full) | reward (no penalty) | plain (ordinary k-means, one entry per vector, no label terms)
Outputs (<out>/): centroids_f32.npy, posting_offsets_i64.npy, posting_ids_u32.bin, cluster_sizes_i64.npy,
  label_cluster_counts.npz (CSR label -> (cluster, count) over all labels), rare_labels.json, convergence.json, PARAMS.json
"""
import argparse, json, os, struct, time
from pathlib import Path
import numpy as np
import torch

T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def read_fbin(p):
    n, d = np.fromfile(p, dtype='<i4', count=2); return np.fromfile(p, dtype=np.float32, offset=8).reshape(int(n), int(d))
def read_csr(p):
    with open(p, 'rb') as f:
        n, nnz = struct.unpack('<qq', f.read(16))
        indptr = np.frombuffer(f.read(8 * (n + 1)), dtype=np.int64).copy(); indices = np.frombuffer(f.read(4 * nnz), dtype=np.uint32).copy()
    return indptr, indices

def strided_init(base, K, seed):
    b = (np.arange(K + 1, dtype=np.int64) * base.shape[0]) // K
    g = np.random.default_rng(seed)
    ids = np.array([g.integers(b[i], b[i + 1]) for i in range(K)], dtype=np.int64)
    return base[ids].astype(np.float32).copy(), ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='dataset dir with base.fbin and base_labels.csr')
    ap.add_argument('--out', required=True); ap.add_argument('--K', type=int, default=0, help='0 => n/1000')
    ap.add_argument('--tau', type=float, default=0.01); ap.add_argument('--min_count', type=int, default=20)
    ap.add_argument('--cap', type=int, default=3); ap.add_argument('--iters', type=int, default=20); ap.add_argument('--tol', type=float, default=0.001)
    ap.add_argument('--mode', default='lc', choices=['lc', 'reward', 'plain']); ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--keep_plain', action='store_true', help='every vector also keeps one untagged (geometric) entry; rare-label entries are extra copies')
    ap.add_argument('--lam', type=float, default=1.0, help='weight of the label reward/penalty terms relative to sigma^2 (1.0 = original objective)')
    ap.add_argument('--balance', type=float, default=0.0, help='cluster-size regularisation: entries pay sigma^2 * (size/(balance*mean) - 1) for clusters larger than balance x mean size (0 = off)')
    ap.add_argument('--batch', type=int, default=65536); ap.add_argument('--chunk', type=int, default=2048); ap.add_argument('--device', default='cuda')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = False
    base = read_fbin(Path(a.data) / 'base.fbin'); n, d = base.shape
    indptr, indices = read_csr(Path(a.data) / 'base_labels.csr'); indices = indices.astype(np.int64)
    L = int(indices.max()) + 1; counts = np.bincount(indices, minlength=L)
    K = a.K if a.K > 0 else max(1, n // 1000)
    log(f'n={n} d={d} L={L} K={K} mode={a.mode}')

    # ---- rare labels and clustering entries ------------------------------------------------------
    rare_mask = (counts >= a.min_count) & (counts < a.tau * n)
    rare_labels = np.flatnonzero(rare_mask); R = rare_labels.size
    tag_of = np.full(L, -1, dtype=np.int64); tag_of[rare_labels] = np.arange(R)
    freq = counts[rare_labels] / n
    if a.mode == 'plain' or R == 0:
        ent_vec = np.arange(n, dtype=np.int64); ent_tag = np.full(n, -1, dtype=np.int64)
    else:
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        tags = tag_of[indices]; keep = tags >= 0
        r, t = rows[keep], tags[keep]
        order = np.lexsort((counts[rare_labels][t], r))           # by row, then rarest first
        r, t = r[order], t[order]
        first = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
        rank = np.arange(r.size) - np.repeat(first, np.diff(np.r_[first, r.size]))
        sel = rank < a.cap; r, t = r[sel], t[sel]
        has = np.zeros(n, dtype=bool); has[r] = True
        untagged = np.arange(n, dtype=np.int64) if a.keep_plain else np.flatnonzero(~has)
        ent_vec = np.concatenate([r, untagged]); ent_tag = np.concatenate([t, np.full(untagged.size, -1, dtype=np.int64)])
        o = np.argsort(ent_vec, kind='stable'); ent_vec, ent_tag = ent_vec[o], ent_tag[o]
    E = ent_vec.size
    log(f'rare labels R={R} (count in [{a.min_count}, {a.tau*n:.0f})), entries E={E} ({E/n:.2f} per vector), tagged={int((ent_tag>=0).sum())}')

    # ---- sigma^2 ---------------------------------------------------------------------------------
    mean = np.zeros(d, dtype=np.float64); sq = 0.0
    for s in range(0, n, 1 << 20):
        b = base[s:s + (1 << 20)].astype(np.float64); mean += b.sum(0); sq += float((b * b).sum())
    mean /= n; sigma2 = sq / n - float(mean @ mean)
    log(f'sigma2={sigma2:.6g}')

    centroids, init_ids = strided_init(base, K, a.seed)
    C = torch.from_numpy(centroids).to(dev)
    freq_t = torch.from_numpy(freq.astype(np.float32)).to(dev) if R else None
    P = None; dominant = None; share = None; size_pen = None
    assign = np.full(E, -1, dtype=np.int32)
    history = []
    vec_t = torch.from_numpy(ent_vec); tag_np = ent_tag.astype(np.int64)

    def membership(assign):
        """unique (cluster, vector) pairs -> postings CSR, cluster sizes, and (cluster,label) counts"""
        key = np.unique(assign.astype(np.int64) * n + ent_vec)
        cl = key // n; vec = key % n
        sizes = np.bincount(cl, minlength=K).astype(np.int64)
        offs = np.zeros(K + 1, dtype=np.int64); np.cumsum(sizes, out=offs[1:])
        # (cluster, label) counts over distinct members
        lens = np.diff(indptr)[vec]
        cl_rep = np.repeat(cl, lens)
        lab_rep = np.concatenate([indices[indptr[v]:indptr[v + 1]] for v in vec]) if vec.size < 200000 else None
        if lab_rep is None:  # vectorised gather of CSR slices
            starts = indptr[vec]; tot = int(lens.sum())
            idx = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(tot)
            lab_rep = indices[idx]
        u = c = None
        if (cl_rep.size * 8) < (400 << 20):
            try:
                k2 = torch.from_numpy(cl_rep * L + lab_rep).to(dev); u, c = torch.unique(k2, return_counts=True); u = u.cpu().numpy(); c = c.cpu().numpy(); del k2
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); u = None
        if u is None:
            u, c = np.unique(cl_rep * L + lab_rep, return_counts=True)
        return cl, vec, sizes, offs, u // L, u % L, c

    for it in range(a.iters + 1):
        use_labels = a.mode != 'plain' and R > 0 and it > 0
        changed = 0; obj_sum = 0.0; dist_sum = 0.0
        sums = torch.zeros((K, d), dtype=torch.float64, device=dev); cnts = torch.zeros(K, dtype=torch.int64, device=dev)
        new_assign = np.empty(E, dtype=np.int32)
        for s in range(0, E, a.batch):
            e = min(E, s + a.batch)
            X = torch.from_numpy(base[ent_vec[s:e]]).to(dev, non_blocking=True)
            tg = torch.from_numpy(tag_np[s:e]).to(dev)
            xn = (X * X).sum(1, keepdim=True)
            best = torch.full((e - s,), float('inf'), device=dev); best_i = torch.zeros(e - s, dtype=torch.int64, device=dev)
            best_dist = torch.zeros(e - s, device=dev)
            for cs in range(0, K, a.chunk):
                ce = min(K, cs + a.chunk); Cc = C[cs:ce]
                dist = (xn + (Cc * Cc).sum(1)[None, :] - 2.0 * (X @ Cc.T)).clamp_(min=0)
                obj = dist
                if use_labels:
                    tt = tg.clamp(min=0)
                    att = (P[cs:ce][:, tt].T) / freq_t[tt][:, None]           # (B, chunk)
                    att = att * (tg >= 0)[:, None].float()
                    obj = dist - a.lam * sigma2 * att
                    if a.mode == 'lc':
                        pen = share[cs:ce][None, :] * (dominant[cs:ce][None, :] != tg[:, None]).float() * (tg >= 0)[:, None].float()
                        obj = obj + a.lam * sigma2 * pen
                if size_pen is not None: obj = obj + size_pen[cs:ce][None, :]
                v, i = torch.min(obj, 1)
                better = v < best
                best = torch.where(better, v, best); best_i = torch.where(better, i + cs, best_i)
                best_dist = torch.where(better, dist.gather(1, i[:, None])[:, 0], best_dist)
            new_assign[s:e] = best_i.cpu().numpy()
            obj_sum += float(best.double().sum()); dist_sum += float(best_dist.double().sum())
            sums.index_add_(0, best_i, X.double()); cnts += torch.bincount(best_i, minlength=K)
        changed = int((new_assign != assign).sum()); assign = new_assign
        cl, vec, sizes, offs, lc_cl, lc_lab, lc_cnt = membership(assign)
        # centroid update (mean over entries), empty clusters re-seeded deterministically
        nonempty = cnts > 0
        Cn = C.double().clone(); Cn[nonempty] = sums[nonempty] / cnts[nonempty][:, None]
        empty = torch.nonzero(~nonempty).flatten().cpu().numpy()
        if empty.size:
            rep = ent_vec[(a.seed + empty) % E]
            Cn[torch.from_numpy(empty).to(dev)] = torch.from_numpy(base[rep].astype(np.float64)).to(dev)
        C = Cn.float()
        # profiles for the next iteration
        if a.mode != 'plain' and R > 0:
            m = tag_of[lc_lab] >= 0
            P = torch.zeros((K, R), dtype=torch.float32, device=dev)
            P[torch.from_numpy(lc_cl[m]).to(dev), torch.from_numpy(tag_of[lc_lab[m]]).to(dev)] = torch.from_numpy((lc_cnt[m] / np.maximum(sizes[lc_cl[m]], 1)).astype(np.float32)).to(dev)
            share, dominant = torch.max(P, 1)
            dominant = torch.where(share > 0, dominant, torch.full_like(dominant, -1))
        if a.balance > 0:  # size regularisation for the next iteration (soft cap at balance x mean entries per cluster)
            mean_sz = float(E) / K; over = torch.from_numpy((sizes / (a.balance * mean_sz) - 1.0).clip(min=0).astype(np.float32)).to(dev)
            size_pen = sigma2 * over
        rec = {"iteration": it, "entries_changed": changed, "changed_frac": changed / E, "objective_sum": obj_sum, "distance_sum": dist_sum,
               "max_cluster_size": int(sizes.max()), "mean_cluster_size": float(sizes.mean()), "empty_clusters": int(empty.size), "p99_cluster_size": float(np.percentile(sizes, 99)), "balance": a.balance,
               "label_terms_active": bool(use_labels), "elapsed_s": time.time() - T0}
        history.append(rec); log(json.dumps(rec))
        if it > 0 and changed / E <= a.tol: break

    # ---- outputs ----------------------------------------------------------------------------------
    np.save(out / 'centroids_f32.npy', C.cpu().numpy().astype(np.float32))
    np.save(out / 'posting_offsets_i64.npy', offs); vec.astype(np.uint32).tofile(out / 'posting_ids_u32.bin')
    np.save(out / 'cluster_sizes_i64.npy', sizes)
    o = np.argsort(lc_lab * K + lc_cl, kind='stable')
    lab_sorted = lc_lab[o]; lptr = np.zeros(L + 1, dtype=np.int64); np.cumsum(np.bincount(lab_sorted, minlength=L), out=lptr[1:])
    np.savez(out / 'label_cluster_counts.npz', indptr=lptr, cluster=lc_cl[o].astype(np.int32), count=lc_cnt[o].astype(np.int32), n_labels=L, n_clusters=K)
    # raw little-endian copies for the C++ builder
    C.cpu().numpy().astype(np.float32).tofile(out / 'centroids.f32'); offs.astype(np.int64).tofile(out / 'post_off.i64')
    vec.astype(np.uint32).tofile(out / 'post_ids.u32'); sizes.astype(np.int64).tofile(out / 'csize.i64')
    lptr.astype(np.int64).tofile(out / 'lc_ptr.i64'); lc_cl[o].astype(np.int32).tofile(out / 'lc_cluster.i32'); lc_cnt[o].astype(np.int32).tofile(out / 'lc_count.i32')
    json.dump({"rare_labels": rare_labels.tolist(), "tau": a.tau, "min_count": a.min_count, "cap": a.cap, "n": n, "label_counts": counts.tolist()}, open(out / 'rare_labels.json', 'w'))
    json.dump(history, open(out / 'convergence.json', 'w'), indent=1)
    json.dump({**vars(a), "K": K, "n": n, "d": d, "L": L, "R": R, "E": E, "sigma2": sigma2, "iterations_run": len(history) - 1,
               "init": "one PCG64(seed) row per equal-width stratum", "elapsed_s": time.time() - T0}, open(out / 'PARAMS.json', 'w'), indent=1)
    log('done; postings', int(offs[-1]), 'max cluster', int(sizes.max()))

if __name__ == '__main__':
    main()
