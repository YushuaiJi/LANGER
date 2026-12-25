# LANGER

**LANGER** (label-aware navigation graph over clusters) is a research
implementation for multi-label filtered approximate nearest-neighbor search
(MLANNS): given a query vector and one or more label values, return the
top-k vectors closest to the query among those that carry every queried value.

LANGER has three components:

- **Label-concentrating partitioning** clusters the vectors with k-means and
  adds a label reward and penalty to the assignment, so that vectors sharing
  a highly selective label value fall into a few clusters.
- **Label-aware navigation graphs** are built over the cluster centroids, one
  per frequent label value. Neighbors are chosen by predicate-aware dominance
  pruning, which keeps the PAPF frontier of candidates that trade off vector
  proximity against label support and orders it with One-Pass Dominance
  Layering (ODL).
- **Minimal-Support Re-ranking (MSR)** orders the candidate clusters of a
  multi-label query by their minimum label support and vector proximity.

This repository contains source code only. It does not contain the manuscript,
datasets, benchmark results, or cluster configuration.

## Repository layout

| Path | Content |
|---|---|
| `engine/langer_v14.cpp` | Experiment engine (C++17/OpenMP): graph construction and search. This is the code used for the experiments. See `engine/README.md`. |
| `scripts/prepare_dataset.py` | Converts the raw datasets into `base.fbin` and `base_labels.csr`. |
| `scripts/csv2fbin.py` | Converts a CSV of vectors to `.fbin` (attribute datasets). |
| `scripts/make_queries_gt.py` | Generates the query workloads and their exact ground truth. |
| `scripts/lc_kmeans_sets.py` | Label-concentrating partitioning (clustering stage, PyTorch). |
| `src/`, `include/`, `examples/`, `tests/`, `CMakeLists.txt` | Legacy reference implementation (see the last section). |

The scripts and code comments use internal names: `lc` / LC k-means is
label-concentrating partitioning, PAPF/OPPL are the PAPF frontier and ODL
layering, and the dataset `fudan_arxiv` is the Paper dataset. The workload
files map to the paper as follows: `single` = W1, `lowsel` = W2,
`multi2`/`multi3`/`multi4` = W3, `sweep_multi2_b*` = W4, and
`corr_pos`/`corr_rand`/`corr_neg` = W5.

## Requirements

- Data preparation, queries and clustering: Python 3.11 and NumPy; PyTorch for
  `lc_kmeans_sets.py` and `make_queries_gt.py` (both default to CUDA and accept
  `--device`); pandas for `csv2fbin.py`.
- Engine: Linux, a C++17 compiler with OpenMP, BLAS/LAPACK (for example
  OpenBLAS), and an x86 CPU with SIMD support.

## Pipeline

All scripts work under one root directory, given by `--root` or the
environment variable `LANGER_ROOT` (default: `./lanc2027`).

1. **Raw data** (not included), under `ROOT/raw/`:
   - `sift20m`: `raw/bigann/base.20M.u8bin.part` (the first 2,560,000,008
     bytes of the BigANN `base.1B.u8bin`, i.e., its header and first 20M rows)
     and `raw/bigann/query.public.10K.u8bin`.
   - `yfcc10m`: `raw/yfcc10m/` with `base.10M.u8bin`,
     `base.metadata.10M.spmat`, `query.public.100K.u8bin`,
     `query.metadata.public.100K.spmat` and `GT.public.ibin`
     (big-ann-benchmarks, filter track).
   - `fudan_arxiv`: `raw/fudan_arxiv/` with `arxiv_base.bin`,
     `label_base.txt`, `arxiv_query.bin`, `arxiv_query_and.bin`,
     `arxiv_query_and.txt` and `arxiv_gt_and.txt` (Hugging Face
     `ffa500/filterbenchmark`, folder `arxiv`).
   - `arxiv`, `hnm`, `fanns`: `<attr_src>/<name>/vectors.csv` and
     `<attr_src>/<name>/label_values.csv`, where every row of
     `label_values.csv` is a 0/1 string whose first 3·A bits encode A
     categorical attributes (A = 4 for `arxiv`, 3 for `hnm` and `fanns`).
     `attr_src` defaults to `ROOT/raw/attribute`.

2. **Attribute datasets only**: convert the vectors.

   ```bash
   mkdir -p ROOT/data/<name>
   python scripts/csv2fbin.py <attr_src>/<name>/vectors.csv ROOT/data/<name>/base.fbin
   ```

3. **Unified dataset**: writes `base.fbin`, `base_labels.csr`,
   `labels_meta.json` and `DATASET_IDENTITY.json` to `ROOT/data/<name>/`.

   ```bash
   python scripts/prepare_dataset.py --dataset <name> --root ROOT [--attr_src DIR]
   ```

4. **Queries and ground truth**: writes
   `ROOT/data/<name>/queries/<workload>.{fbin,labels.csr,gt.ibin}`. For
   `arxiv`, `hnm` and `fanns` this step holds out 1,000 base rows as query
   vectors and rewrites `base.fbin` and `base_labels.csr` (the originals are
   kept as `base_full.*`), so run it before clustering.

   ```bash
   python scripts/make_queries_gt.py --dataset <name> --root ROOT
   ```

5. **Clustering** (label-concentrating partitioning): writes `centroids.f32`,
   `csize.i64`, `post_ids.u32`, `post_off.i64`, `lc_cluster.i32`,
   `lc_count.i32` and `lc_ptr.i64` to `CLUSTERS/`.

   ```bash
   python scripts/lc_kmeans_sets.py --data ROOT/data/<name> --out CLUSTERS --K <K> --tau <tau>
   ```

6. **Graphs and search** with the engine (build commands in
   `engine/README.md`):

   ```bash
   ./langer build --lc CLUSTERS --data ROOT/data/<name> --out INDEX --M 20 --efc 200 --tau <tau>
   ./langer pca --data ROOT/data/<name> --out INDEX     # optional PCA rotation, stored in INDEX
   ./langer search --index INDEX --data ROOT/data/<name> \
       --queries Q.fbin --qlabels Q.labels.csr --gt Q.gt.ibin \
       --ef 16,32,64,128,256,512,1024 --nprobe 2,4,8,16,64,256,1024 \
       --threads 8 --order oppl --out results.jsonl
   ```

## Settings of the reported runs

Taken from the run scripts of the experiments; the index directory names are
given in brackets.

| Dataset | Clustering and graphs |
|---|---|
| SIFT | K = n/1000, τ = 0.1% (`k1000_t001`); search with `--u8 1` |
| YFCC | K = n/1000, `--lam 0`, PCA (`k1000_lam0_pca1108`); search with `--u8 1` |
| Paper (`fudan_arxiv`) | K = n/250, `--lam 0` (`k250_lam0`) |
| Arxiv | K = n/200, PAPF disabled when building (`--no_papf 1`), PCA (`k200_nopapf_pca1108`) |
| H&M, Fanns | K = n/250, PCA (`k250_pca1108`) |

All graphs use M = 20 and ef_c = 200. Search used 8 threads and `--order
oppl`, and was measured with both `--prefilter_auto 0` and `1`. The
multi-label workloads used `--msr_mode route --msr_esc 1`; the engine's
default is `--msr_mode min`. `--lam 0` switches off the label reward and
penalty of the clustering objective.

## Known discrepancies

- **Clustering entries per vector.** `lc_kmeans_sets.py` defaults to
  `--cap 3`: a vector contributes one clustering entry for each of up to three
  rare labels, rarest first. The paper describes one entry per vector, paired
  with its rarest highly selective value, which corresponds to `--cap 1`. The
  cap used for the reported indexes is not recorded in the surviving files;
  one ablation run used `--cap 1`.
- **Default number of clusters.** `lc_kmeans_sets.py --K 0` selects n/1000.
  Pass `--K` explicitly for the other settings above.
- **Versions.** `engine/langer_v14.cpp` is the engine build used for the
  multi-label runs. Earlier runs used earlier engine builds, which are not
  included. `scripts/lc_kmeans_sets.py` is the only surviving version of the
  clustering script (last modified 2026-11-05); it has not been verified to
  be byte-identical to the version used for every reported index.

## Legacy reference implementation

`src/`, `include/`, `examples/`, `tests/` and `CMakeLists.txt` contain the
self-contained CPU reference implementation released in September 2026. It is
kept for reading and API experiments. It is **not** the code used for the
experiments, and it uses the names and defaults of that earlier release
(Label-Concentrating K-Means, PAPF, OPPL, LANNS, K = n/1000).

### Requirements

- A C++17 compiler (AppleClang, Clang, or GCC)
- CMake 3.16 or newer

The legacy implementation has no Python or third-party runtime dependency.

### Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run the self-contained example:

```bash
./build/langer_synthetic_smoke
```

Run the minimal test:

```bash
ctest --test-dir build --output-on-failure
```

### Build an index from CSV

`vectors.csv` must contain one floating-point vector per row. `labels.csv` must
contain one integer label value per attribute, with the same number of rows.

```bash
./build/langer_cli build vectors.csv labels.csv index.langer 100
```

The last argument is the number of coarse centroids. The command writes a
binary index containing the vectors, labels, clusters, value-specific graphs,
and all metadata needed for search.

### Query an index

Pass the query vector and predicates as comma-separated strings. A predicate
`0=12` means that label attribute 0 must equal 12.

```bash
./build/langer_cli query index.langer \
  "0.12,0.05,-0.31,0.88" \
  "0=12,1=7" \
  10 100 32
```

The final three arguments are `top_k`, `ef_search`, and the maximum number of
clusters to scan. The command prints `vector_id,distance` pairs. A
single-predicate query traverses one value-specific graph. A multi-predicate
query traverses one graph per predicate and applies MSR before cluster scans.

### C++ API

```cpp
#include <langer/langer.hpp>

std::vector<float> vectors = /* row-major: n * dimension */;
std::vector<std::int32_t> labels = /* row-major: n * attributes */;

langer::BuildParameters build;
build.num_clusters = 100;
build.selectivity_cutoff = 0.01F;
build.max_degree = 20;
build.construction_ef = 200;

auto index = langer::Index::build(
    vectors, n, dimension, labels, attributes, build);
index.save("index.langer");

auto loaded = langer::Index::load("index.langer");
langer::SearchParameters search;
search.top_k = 10;
search.ef_search = 100;
search.cluster_scan_budget = 32;

auto result = loaded.search(
    query, {{0, 12}, {1, 7}}, search);
```

`BuildParameters::num_clusters = 0` selects `max(1, n / 1000)` automatically.

### Source layout

```text
include/langer/langer.hpp  Public C++ API
src/langer.cpp             Construction, search, and persistence
examples/synthetic_smoke.cpp
examples/langer_cli.cpp
tests/test_langer.cpp
```
