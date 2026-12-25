# LANGER experimental engine

`langer_v14.cpp` is the C++17/OpenMP engine used for the experiments in the
paper. It builds the label-aware navigation graphs over a given clustering and
runs filtered queries. The multi-label results were measured with
`--msr_mode route --msr_esc 1`.

This directory is separate from the CPU reference implementation in `src/`,
`include/`, `examples/` and `tests/`, which is unchanged.

## Requirements

Linux, a C++17 compiler with OpenMP, and BLAS/LAPACK (`sgemm_`, `ssyev_`),
for example OpenBLAS. The code uses POSIX `mmap` and x86 SIMD intrinsics.

```bash
g++ -O3 -march=native -std=c++17 -fopenmp langer_v14.cpp -o langer -lopenblas
```

## Commands

Arguments are passed as `--key value`.

```bash
# optional: PCA rotation stored next to the graph index
./langer pca --data DATA --out INDEX

# build the navigation graphs over a clustering
./langer build --lc CLUSTERS --data DATA --out INDEX \
    --M 20 --efc 200 --tau 0.01 --graphs frequent

# run queries and report recall and QPS over a grid of ef and nprobe
./langer search --index INDEX --data DATA --queries Q --qlabels QL --gt GT \
    --ef 64,128,256 --nprobe 4,8,16,32,64,128 --msr_mode route --msr_esc 1
```

With `--graphs frequent` (the default), graphs are built only for label values
whose support is at least `tau`; a query on any other value scans the clusters
that hold it directly.

## Inputs

- `DATA/base.fbin`: base vectors; `DATA/base_labels.csr`: label values of each
  vector.
- `CLUSTERS/`: output of the clustering stage: `centroids.f32`, `csize.i64`,
  `post_ids.u32`, `post_off.i64`, `lc_cluster.i32`, `lc_count.i32`,
  `lc_ptr.i64`.

`DATA/` is produced by `scripts/prepare_dataset.py`, the query files by
`scripts/make_queries_gt.py`, and `CLUSTERS/` by the clustering stage
`scripts/lc_kmeans_sets.py`; see the top-level README for the full pipeline.
