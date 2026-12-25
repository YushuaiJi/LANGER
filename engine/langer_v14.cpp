// LANGER — LC-k-means centroids + per-label navigation graphs (PAPF/OPPL neighbour selection,
// LCSI entry points) + MSR multi-label ordering.  C++17 / OpenMP port of the sealed Python
// reference (active_langer v2r1), generalised to label SETS.  Build stage 1 (LC k-means) is
// lc_kmeans_sets.py; this program builds the graphs ("build") and runs queries ("search").
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef MAP_POPULATE
#define MAP_POPULATE_FLAG MAP_POPULATE
#else
#define MAP_POPULATE_FLAG 0
#endif

using namespace std;
typedef chrono::steady_clock Clock;

// ----------------------------------------------------------------------------- utilities
static void die(const string& m) { fprintf(stderr, "FATAL: %s\n", m.c_str()); exit(1); }
template <class T> static vector<T> read_raw(const string& p) {
    ifstream f(p, ios::binary); if (!f) die("cannot open " + p);
    f.seekg(0, ios::end); size_t n = (size_t)f.tellg() / sizeof(T); f.seekg(0);
    vector<T> v(n); f.read((char*)v.data(), n * sizeof(T)); return v;
}
template <class T> static void write_raw(const string& p, const vector<T>& v) {
    ofstream f(p, ios::binary); if (!f) die("cannot write " + p); f.write((const char*)v.data(), v.size() * sizeof(T));
}
struct FBin { int n = 0, d = 0; const float* data = nullptr; void* map = nullptr; size_t bytes = 0; };
static FBin mmap_fbin(const string& p) {
    FBin r; int fd = open(p.c_str(), O_RDONLY); if (fd < 0) die("cannot open " + p);
    struct stat st; fstat(fd, &st); r.bytes = st.st_size;
    r.map = mmap(nullptr, r.bytes, PROT_READ, MAP_PRIVATE | MAP_POPULATE_FLAG, fd, 0); close(fd);
    if (r.map == MAP_FAILED) die("mmap failed " + p);
    const int* h = (const int*)r.map; r.n = h[0]; r.d = h[1]; r.data = (const float*)(h + 2);
    if ((size_t)r.n * r.d * 4 + 8 != r.bytes) die("fbin size mismatch " + p);
    return r;
}
struct CSR { int64_t n = 0; vector<int64_t> ptr; vector<uint32_t> idx; };
static CSR read_csr(const string& p) {
    CSR c; ifstream f(p, ios::binary); if (!f) die("cannot open " + p);
    int64_t n, nnz; f.read((char*)&n, 8); f.read((char*)&nnz, 8);
    c.n = n; c.ptr.resize(n + 1); c.idx.resize(nnz);
    f.read((char*)c.ptr.data(), 8 * (n + 1)); f.read((char*)c.idx.data(), 4 * nnz); return c;
}
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
static inline float l2sq(const float* a, const float* b, int d) {
    int i = 0; float res = 0.f;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (; i + 32 <= d; i += 32) { __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)); __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0); acc1 = _mm512_fmadd_ps(d1, d1, acc1); }
    for (; i + 16 <= d; i += 16) { __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)); acc0 = _mm512_fmadd_ps(d0, d0, acc0); }
    res = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16 <= d; i += 16) { __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)); __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0); acc1 = _mm256_fmadd_ps(d1, d1, acc1); }
    for (; i + 8 <= d; i += 8) { __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)); acc0 = _mm256_fmadd_ps(d0, d0, acc0); }
    __m256 acc = _mm256_add_ps(acc0, acc1); __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1); lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo); res = _mm_cvtss_f32(lo);
#endif
    for (; i < d; ++i) { float t = a[i] - b[i]; res += t * t; }
    return res;
}
static map<string, string> parse_args(int argc, char** argv) {
    map<string, string> m; for (int i = 2; i < argc; ++i) { string k = argv[i]; if (k.rfind("--", 0) != 0) die("bad arg " + k);
        k = k.substr(2); if (i + 1 < argc && string(argv[i + 1]).rfind("--", 0) != 0) m[k] = argv[++i]; else m[k] = "1"; } return m;
}
static string arg(map<string, string>& m, const string& k, const string& def) { return m.count(k) ? m[k] : def; }
static vector<int> int_list(const string& s) { vector<int> v; stringstream ss(s); string t; while (getline(ss, t, ',')) if (!t.empty()) v.push_back(stoi(t)); return v; }

// ----------------------------------------------------------------------------- OPPL layering
// Faithful port of oppl_layers(): items sorted by (-similarity, -lower, upper, id); rank = 1 + max rank of
// already-placed items whose lower >= upper_i (global) or lower > upper_i (same-similarity group).
struct MaxFenwick {
    vector<double> coord; vector<int> tree; int size = 0;
    void init(vector<double> c) { sort(c.begin(), c.end()); c.erase(unique(c.begin(), c.end()), c.end()); coord = c; size = (int)c.size(); tree.assign(size + 1, 0); }
    int rev(int ci) const { return size - ci; }
    void update(double v, int rank) { int ci = (int)(lower_bound(coord.begin(), coord.end(), v) - coord.begin()); for (int p = rev(ci); p <= size; p += p & -p) tree[p] = max(tree[p], rank); }
    int query(int ci) const { if (ci >= size) return 0; int ans = 0; for (int p = rev(ci); p > 0; p -= p & -p) ans = max(ans, tree[p]); return ans; }
    int query_ge(double t) const { return query((int)(lower_bound(coord.begin(), coord.end(), t) - coord.begin())); }
    int query_gt(double t) const { return query((int)(upper_bound(coord.begin(), coord.end(), t) - coord.begin())); }
};
// returns rank (1-based layer) per item, in the input order
static vector<int> oppl_ranks(const vector<int>& ids, const vector<double>& sim, const vector<double>& lo, const vector<double>& hi) {
    size_t m = ids.size(); vector<int> order(m); iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) {
        if (sim[a] != sim[b]) return sim[a] > sim[b]; if (lo[a] != lo[b]) return lo[a] > lo[b]; if (hi[a] != hi[b]) return hi[a] < hi[b]; return ids[a] < ids[b]; });
    MaxFenwick g; g.init(lo); vector<int> rank(m, 0);
    size_t s = 0;
    while (s < m) {
        size_t e = s + 1; while (e < m && sim[order[e]] == sim[order[s]]) ++e;
        MaxFenwick loc; vector<double> lc; for (size_t j = s; j < e; ++j) lc.push_back(lo[order[j]]); loc.init(lc);
        for (size_t j = s; j < e; ++j) { int p = order[j]; int r = max(g.query_ge(hi[p]), loc.query_gt(hi[p])) + 1; rank[p] = r; loc.update(lo[p], r); }
        for (size_t j = s; j < e; ++j) { int p = order[j]; g.update(lo[p], rank[p]); }
        s = e;
    }
    return rank;
}
// order candidates by OPPL layers, inside a layer by (distance, id); `papf=false` => by distance only
static vector<int> oppl_order(const vector<int>& ids, const vector<double>& dist, const vector<double>& lo, const vector<double>& hi, bool papf) {
    size_t m = ids.size(); vector<int> order(m); iota(order.begin(), order.end(), 0);
    if (!papf) { sort(order.begin(), order.end(), [&](int a, int b) { return dist[a] != dist[b] ? dist[a] < dist[b] : ids[a] < ids[b]; }); }
    else {
        vector<double> sim(m); for (size_t i = 0; i < m; ++i) sim[i] = 1.0 / (1.0 + dist[i]);
        vector<int> rank = oppl_ranks(ids, sim, lo, hi);
        sort(order.begin(), order.end(), [&](int a, int b) { if (rank[a] != rank[b]) return rank[a] < rank[b]; if (dist[a] != dist[b]) return dist[a] < dist[b]; return ids[a] < ids[b]; });
    }
    vector<int> out(m); for (size_t i = 0; i < m; ++i) out[i] = ids[order[i]]; return out;
}

// ----------------------------------------------------------------------------- PCA rotation + early-abandoning distance
extern "C" { void sgemm_(const char*, const char*, const int*, const int*, const int*, const float*, const float*, const int*, const float*, const int*, const float*, float*, const int*);
             void ssyev_(const char*, const char*, const int*, float*, const int*, float*, float*, const int*, int*); }
// row-major C(m x n) = A(m x k) * B(k x n)
static void rm_sgemm(int m, int n, int k, const float* A, const float* B, float* C) { float one = 1.f, zero = 0.f; sgemm_("N", "N", &n, &m, &k, &one, B, &n, A, &k, &zero, C, &n); }
static const int EA_BLOCK = 64;
// squared L2 with block-wise early abandoning: after each 64-dim block the remaining distance is bounded below by (|q_suffix| - |x_suffix|)^2
static inline float dist_ea(const float* q, const float* x, int d, const float* qn, const float* xn, int nb, float thr) {
    { float t = qn[0] - xn[0]; if (t * t >= thr) return INFINITY; }
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) { int s0 = b * EA_BLOCK, e0 = min(d, s0 + EA_BLOCK); acc += l2sq(q + s0, x + s0, e0 - s0);
        if (b + 1 < nb) { float t = qn[b + 1] - xn[b + 1]; if (acc + t * t >= thr) return INFINITY; } }
    return acc; }
static inline float l2sq_u8(const uint8_t* a, const uint8_t* b, int d) {
    int i = 0; int32_t res = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    __m512i acc = _mm512_setzero_si512();
    for (; i + 32 <= d; i += 32) { __m512i x = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(a + i))); __m512i y = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(b + i)));
        __m512i df = _mm512_sub_epi16(x, y); acc = _mm512_add_epi32(acc, _mm512_madd_epi16(df, df)); }
    res = _mm512_reduce_add_epi32(acc);
#endif
    for (; i < d; ++i) { int t = (int)a[i] - (int)b[i]; res += t * t; }
    return (float)res; }
static void suffix_norms(const float* x, int d, int nb, float* out) { double acc = 0; for (int b = nb - 1; b >= 0; --b) { int s0 = b * EA_BLOCK, e0 = min(d, s0 + EA_BLOCK); for (int i = s0; i < e0; ++i) acc += (double)x[i] * x[i]; out[b] = (float)sqrt(acc); } }

// ----------------------------------------------------------------------------- index
struct Index {
    int n = 0, d = 0, K = 0; int64_t L = 0;
    vector<float> cent; vector<int64_t> post_off; vector<uint32_t> post_ids; vector<int64_t> csize;
    vector<int64_t> lc_ptr; vector<int32_t> lc_cluster, lc_count;   // label -> (cluster, count)
    vector<int64_t> label_count;                                    // global label counts
    vector<int32_t> graph_of_label, rare_seed, default_entries;
    int G = 0; vector<uint32_t> g_off; vector<uint32_t> g_nbr;      // g_off: G x (K+1)
    // cluster-local label postings: for cluster c, labels cl_ulab[cl_uoff[c]..cl_uoff[c+1]) (sorted) and for the j-th of them
    // the member ids cl_mem[cl_run[j]..cl_run[j+1]) (sorted). A single-label probe touches only matching members.
    vector<int64_t> cl_uoff; vector<uint32_t> cl_ulab; vector<int64_t> cl_run; vector<uint32_t> cl_mem; bool has_local = false;
    double n_avg = 0;
    vector<float> radius; double avg_deg = 20; vector<float> rb; bool has_rb = false; vector<uint32_t> first_pos; bool pca = false; int nb = 0; vector<float> rot_t, rmu, sn; bool u8 = false; vector<uint8_t> rb8;   // u8: cluster-ordered copy kept as uint8 (exact for byte-valued datasets), scanned with integer SIMD   // pca: rb/centroids/queries live in the PCA-rotated space, sn = per-slot suffix norms   // rb: vectors in post_ids order (sequential cluster scans); first_pos[v]: v's first slot in rb                      // per-cluster radius (max member distance to centroid), mean graph degree
    // members of cluster c carrying label l (nullptr/0 if none)
    const uint32_t* local_run(int c, uint32_t l, int64_t& len) const {
        const uint32_t* b = &cl_ulab[cl_uoff[c]]; const uint32_t* e = &cl_ulab[cl_uoff[c + 1]]; const uint32_t* p = lower_bound(b, e, l);
        if (p == e || *p != l) { len = 0; return nullptr; } int64_t j = cl_uoff[c] + (p - b); len = cl_run[j + 1] - cl_run[j]; return &cl_mem[cl_run[j]]; }
    const uint32_t* nbrs(int g, int c, int& deg) const { const uint32_t* o = &g_off[(size_t)g * (K + 1)]; deg = (int)(o[c + 1] - o[c]); return &g_nbr[o[c]]; }
    void intervals(const int32_t* counts_dense, int c, double& lo, double& hi) const {
        double sz = (double)csize[c]; double freq = sz > 0 ? counts_dense[c] / sz : 0.0; double scale = min(1.0, sz / max(n_avg, 1.0)); lo = scale * scale * freq; hi = scale * freq; }
};

// adjacency with bounded capacity (2M+1), neighbours kept sorted ascending (as the reference)
struct Adj { int K, cap; vector<int> rows; vector<int> deg;
    Adj(int K_, int M) : K(K_), cap(2 * M + 1), rows((size_t)K_ * (2 * M + 1), -1), deg(K_, 0) {}
    const int* get(int c, int& dg) const { dg = deg[c]; return &rows[(size_t)c * cap]; }
    void replace(int c, vector<int> v) { v.erase(remove(v.begin(), v.end(), c), v.end()); sort(v.begin(), v.end()); v.erase(unique(v.begin(), v.end()), v.end());
        if ((int)v.size() > cap) die("adjacency capacity exceeded"); int* r = &rows[(size_t)c * cap]; fill(r, r + cap, -1); copy(v.begin(), v.end(), r); deg[c] = (int)v.size(); }
    void union_update(int c, const vector<int>& add) { int dg; const int* r = get(c, dg); vector<int> v(r, r + dg); v.insert(v.end(), add.begin(), add.end()); replace(c, v); }
};

struct GraphBuildCfg { int M = 20, efc = 200; bool papf = true; bool lcsi = true; };

static vector<int> select_neighbors(const Index& ix, const int32_t* cnt, int target, const vector<int>& cands, int budget, bool papf) {
    vector<int> u(cands); u.erase(remove(u.begin(), u.end(), target), u.end()); sort(u.begin(), u.end()); u.erase(unique(u.begin(), u.end()), u.end());
    if (u.empty() || budget <= 0) return {};
    const float* t = &ix.cent[(size_t)target * ix.d]; vector<double> dist(u.size()), lo(u.size()), hi(u.size());
    for (size_t i = 0; i < u.size(); ++i) { dist[i] = sqrt((double)l2sq(t, &ix.cent[(size_t)u[i] * ix.d], ix.d)); ix.intervals(cnt, u[i], lo[i], hi[i]); }
    vector<int> ord = oppl_order(u, dist, lo, hi, papf); if ((int)ord.size() > budget) ord.resize(budget); return ord;
}
static vector<int> construction_walk(const Index& ix, const Adj& adj, int target, const vector<int>& entries, int budget, vector<int>& pushed_epoch, int epoch) {
    typedef pair<double, int> P; priority_queue<P, vector<P>, greater<P>> q; const float* t = &ix.cent[(size_t)target * ix.d];
    auto push = [&](int c) { if (c >= 0 && c < target && pushed_epoch[c] != epoch) { pushed_epoch[c] = epoch; q.push(P(sqrt((double)l2sq(t, &ix.cent[(size_t)c * ix.d], ix.d)), c)); } };
    for (int e : entries) push(e); if (q.empty()) push(0);
    vector<int> order; vector<char> visited; // visited tracked by pop (each node pushed once)
    while (!q.empty() && (int)order.size() < budget) { int c = q.top().second; q.pop(); order.push_back(c); int dg; const int* nb = adj.get(c, dg); for (int i = 0; i < dg; ++i) push(nb[i]); }
    return order;
}
static void build_one_graph(const Index& ix, const int32_t* cnt, int rare_seed, const GraphBuildCfg& cfg, vector<uint32_t>& off, vector<uint32_t>& nbr) {
    Adj adj(ix.K, cfg.M); vector<int> pushed(ix.K, -1);
    for (int c = 1; c < ix.K; ++c) {
        vector<int> entries; if (cfg.lcsi && rare_seed >= 0 && rare_seed < c) entries.push_back(rare_seed);
        for (int e : ix.default_entries) if (e < c) entries.push_back(e);
        vector<int> cands = construction_walk(ix, adj, c, entries, min(cfg.efc, c), pushed, c);
        vector<int> sel = select_neighbors(ix, cnt, c, cands, cfg.M, cfg.papf);
        adj.union_update(c, sel);
        for (int nb : sel) { adj.union_update(nb, {c}); if (adj.deg[nb] > cfg.M) { int dg; const int* r = adj.get(nb, dg); adj.replace(nb, select_neighbors(ix, cnt, nb, vector<int>(r, r + dg), cfg.M, cfg.papf)); } }
        if (adj.deg[c] > cfg.M) { int dg; const int* r = adj.get(c, dg); adj.replace(c, select_neighbors(ix, cnt, c, vector<int>(r, r + dg), cfg.M, cfg.papf)); }
    }
    off.assign(ix.K + 1, 0); nbr.clear();
    for (int c = 0; c < ix.K; ++c) { int dg; const int* r = adj.get(c, dg); for (int i = 0; i < dg; ++i) nbr.push_back((uint32_t)r[i]); off[c + 1] = (uint32_t)nbr.size(); }
}

static void build_local_postings(Index& ix, const CSR& labels) {
    // keys (cluster, label, vector id) sorted -> runs
    size_t total = 0; for (int c = 0; c < ix.K; ++c) for (int64_t j = ix.post_off[c]; j < ix.post_off[c + 1]; ++j) { uint32_t v = ix.post_ids[j]; total += labels.ptr[v + 1] - labels.ptr[v]; }
    vector<uint64_t> keys; keys.reserve(total); // (cluster:20 bits | label:22 bits | id:22 bits) does not fit for big inputs -> use two-level sort instead
    ix.cl_uoff.assign(ix.K + 1, 0); ix.cl_ulab.clear(); ix.cl_run.clear(); ix.cl_mem.clear(); ix.cl_mem.reserve(total); ix.cl_run.push_back(0);
    vector<pair<uint32_t, uint32_t>> buf;
    for (int c = 0; c < ix.K; ++c) {
        buf.clear();
        for (int64_t j = ix.post_off[c]; j < ix.post_off[c + 1]; ++j) { uint32_t v = ix.post_ids[j]; for (int64_t t = labels.ptr[v]; t < labels.ptr[v + 1]; ++t) buf.emplace_back(labels.idx[t], (uint32_t)(j - ix.post_off[c])); }  // (label, position in cluster)
        sort(buf.begin(), buf.end());
        size_t i = 0; while (i < buf.size()) { uint32_t l = buf[i].first; ix.cl_ulab.push_back(l); while (i < buf.size() && buf[i].first == l) { ix.cl_mem.push_back(buf[i].second); ++i; } ix.cl_run.push_back((int64_t)ix.cl_mem.size()); }
        ix.cl_uoff[c + 1] = (int64_t)ix.cl_ulab.size();
    }
    ix.has_local = true;
}
static void save_index(const Index& ix, const string& dir, const string& meta_extra) {
    mkdir(dir.c_str(), 0755);
    write_raw(dir + "/centroids.f32", ix.cent); write_raw(dir + "/post_off.i64", ix.post_off); write_raw(dir + "/post_ids.u32", ix.post_ids);
    write_raw(dir + "/csize.i64", ix.csize); write_raw(dir + "/lc_ptr.i64", ix.lc_ptr); write_raw(dir + "/lc_cluster.i32", ix.lc_cluster); write_raw(dir + "/lc_count.i32", ix.lc_count);
    write_raw(dir + "/graph_of_label.i32", ix.graph_of_label); write_raw(dir + "/rare_seed.i32", ix.rare_seed); write_raw(dir + "/default_entries.i32", ix.default_entries);
    write_raw(dir + "/g_off.u32", ix.g_off); write_raw(dir + "/g_nbr.u32", ix.g_nbr);
    if (ix.has_local) { write_raw(dir + "/cl_uoff.i64", ix.cl_uoff); write_raw(dir + "/cl_ulab.u32", ix.cl_ulab); write_raw(dir + "/cl_run.i64", ix.cl_run); write_raw(dir + "/cl_mem.u32", ix.cl_mem); }
    size_t bytes = 0; const char* files[] = {"centroids.f32", "post_off.i64", "post_ids.u32", "csize.i64", "lc_ptr.i64", "lc_cluster.i32", "lc_count.i32", "graph_of_label.i32", "rare_seed.i32", "default_entries.i32", "g_off.u32", "g_nbr.u32", "cl_uoff.i64", "cl_ulab.u32", "cl_run.i64", "cl_mem.u32"};
    string per; for (const char* f : files) { struct stat st; if (stat((dir + "/" + f).c_str(), &st) != 0) continue; bytes += st.st_size; per += string(per.empty() ? "" : ", ") + "\"" + f + "\": " + to_string((long long)st.st_size); }
    ofstream m(dir + "/meta.json"); m << "{\"n\": " << ix.n << ", \"d\": " << ix.d << ", \"K\": " << ix.K << ", \"L\": " << ix.L << ", \"G\": " << ix.G
      << ", \"cl_mem_pos\": " << (ix.has_local ? "true" : "false") << ", \"index_bytes_excluding_base_vectors_and_base_labels\": " << bytes << ", \"graph_neighbors\": " << ix.g_nbr.size() << ", \"files\": {" << per << "}" << meta_extra << "}\n";
}
static Index load_index(const string& dir, const string& data_dir) {
    Index ix; ifstream m(dir + "/meta.json"); if (!m) die("no meta.json in " + dir); string js((istreambuf_iterator<char>(m)), istreambuf_iterator<char>());
    auto geti = [&](const string& k) { size_t p = js.find("\"" + k + "\": "); if (p == string::npos) die("meta key " + k); return stoll(js.substr(p + k.size() + 4)); };
    ix.n = (int)geti("n"); ix.d = (int)geti("d"); ix.K = (int)geti("K"); ix.L = geti("L"); ix.G = (int)geti("G");
    ix.cent = read_raw<float>(dir + "/centroids.f32"); ix.post_off = read_raw<int64_t>(dir + "/post_off.i64"); ix.post_ids = read_raw<uint32_t>(dir + "/post_ids.u32");
    ix.csize = read_raw<int64_t>(dir + "/csize.i64"); ix.lc_ptr = read_raw<int64_t>(dir + "/lc_ptr.i64"); ix.lc_cluster = read_raw<int32_t>(dir + "/lc_cluster.i32"); ix.lc_count = read_raw<int32_t>(dir + "/lc_count.i32");
    ix.graph_of_label = read_raw<int32_t>(dir + "/graph_of_label.i32"); ix.rare_seed = read_raw<int32_t>(dir + "/rare_seed.i32"); ix.default_entries = read_raw<int32_t>(dir + "/default_entries.i32");
    ix.g_off = read_raw<uint32_t>(dir + "/g_off.u32"); ix.g_nbr = read_raw<uint32_t>(dir + "/g_nbr.u32");
    { struct stat st; if (stat((dir + "/cl_mem.u32").c_str(), &st) == 0 && js.find("\"cl_mem_pos\": true") != string::npos) { ix.cl_uoff = read_raw<int64_t>(dir + "/cl_uoff.i64"); ix.cl_ulab = read_raw<uint32_t>(dir + "/cl_ulab.u32"); ix.cl_run = read_raw<int64_t>(dir + "/cl_run.i64"); ix.cl_mem = read_raw<uint32_t>(dir + "/cl_mem.u32"); ix.has_local = true; } }
    ix.n_avg = (double)accumulate(ix.csize.begin(), ix.csize.end(), (int64_t)0) / max(1, ix.K);
    ix.label_count.assign(ix.L, 0); for (int64_t l = 0; l < ix.L; ++l) for (int64_t j = ix.lc_ptr[l]; j < ix.lc_ptr[l + 1]; ++j) ix.label_count[l] += ix.lc_count[j];
    (void)data_dir; return ix;
}

// ----------------------------------------------------------------------------- build
static int cmd_build(map<string, string>& a) {
    string lc = arg(a, "lc", ""), data = arg(a, "data", ""), out = arg(a, "out", ""); if (lc.empty() || data.empty() || out.empty()) die("build needs --lc --data --out");
    GraphBuildCfg cfg; cfg.M = stoi(arg(a, "M", "20")); cfg.efc = stoi(arg(a, "efc", "200")); cfg.papf = arg(a, "no_papf", "0") == "0"; cfg.lcsi = arg(a, "no_lcsi", "0") == "0";
    double tau = stod(arg(a, "tau", "0.01")); int entry_count = stoi(arg(a, "entries", "3")); int threads = stoi(arg(a, "threads", "32"));
    string graph_rule = arg(a, "graphs", "frequent"); // frequent: labels with support >= tau ; all: every label with count>0 ; top:N
    Index ix; FBin base = mmap_fbin(data + "/base.fbin"); ix.n = base.n; ix.d = base.d;
    ix.cent = read_raw<float>(lc + "/centroids.f32"); ix.K = (int)(ix.cent.size() / ix.d);
    ix.post_off = read_raw<int64_t>(lc + "/post_off.i64"); ix.post_ids = read_raw<uint32_t>(lc + "/post_ids.u32"); ix.csize = read_raw<int64_t>(lc + "/csize.i64");
    ix.lc_ptr = read_raw<int64_t>(lc + "/lc_ptr.i64"); ix.lc_cluster = read_raw<int32_t>(lc + "/lc_cluster.i32"); ix.lc_count = read_raw<int32_t>(lc + "/lc_count.i32");
    ix.L = (int64_t)ix.lc_ptr.size() - 1; ix.n_avg = (double)accumulate(ix.csize.begin(), ix.csize.end(), (int64_t)0) / ix.K;
    CSR labels = read_csr(data + "/base_labels.csr"); if (labels.n != ix.n) die("label rows != base rows");
    ix.label_count.assign(ix.L, 0); for (uint32_t l : labels.idx) ix.label_count[l]++;
    // default entries: largest clusters
    vector<int> ordc(ix.K); iota(ordc.begin(), ordc.end(), 0); sort(ordc.begin(), ordc.end(), [&](int x, int y) { return ix.csize[x] != ix.csize[y] ? ix.csize[x] > ix.csize[y] : x < y; });
    for (int i = 0; i < min(entry_count, ix.K); ++i) ix.default_entries.push_back(ordc[i]);
    // rare seeds and graph assignment
    ix.rare_seed.assign(ix.L, -1); ix.graph_of_label.assign(ix.L, -1); vector<int64_t> graph_labels;
    int64_t topN = graph_rule.rfind("top:", 0) == 0 ? stoll(graph_rule.substr(4)) : -1;
    vector<int64_t> byc(ix.L); iota(byc.begin(), byc.end(), 0); sort(byc.begin(), byc.end(), [&](int64_t x, int64_t y) { return ix.label_count[x] != ix.label_count[y] ? ix.label_count[x] > ix.label_count[y] : x < y; });
    for (int64_t r = 0; r < ix.L; ++r) { int64_t l = byc[r]; double sup = (double)ix.label_count[l] / ix.n; if (ix.label_count[l] == 0) continue;
        if (sup < tau) { int best = -1, bc = 0; for (int64_t j = ix.lc_ptr[l]; j < ix.lc_ptr[l + 1]; ++j) if (ix.lc_count[j] > bc || (ix.lc_count[j] == bc && ix.lc_cluster[j] < best)) { bc = ix.lc_count[j]; best = ix.lc_cluster[j]; } if (bc > 0) ix.rare_seed[l] = best; }
        bool g = graph_rule == "all" || (graph_rule == "frequent" && sup >= tau) || (topN >= 0 && r < topN);
        if (g) { ix.graph_of_label[l] = (int)graph_labels.size(); graph_labels.push_back(l); } }
    ix.G = (int)graph_labels.size(); fprintf(stderr, "build: n=%d d=%d K=%d L=%lld graphs=%d (rule %s) M=%d efc=%d papf=%d lcsi=%d threads=%d\n", ix.n, ix.d, ix.K, (long long)ix.L, ix.G, graph_rule.c_str(), cfg.M, cfg.efc, (int)cfg.papf, (int)cfg.lcsi, threads);
    auto t0 = Clock::now(); vector<vector<uint32_t>> offs(ix.G), nbrs(ix.G); int done = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int g = 0; g < ix.G; ++g) {
        int64_t l = graph_labels[g]; vector<int32_t> cnt(ix.K, 0); for (int64_t j = ix.lc_ptr[l]; j < ix.lc_ptr[l + 1]; ++j) cnt[ix.lc_cluster[j]] = ix.lc_count[j];
        build_one_graph(ix, cnt.data(), ix.rare_seed[l], cfg, offs[g], nbrs[g]);
        #pragma omp critical
        { if (++done % 10 == 0 || done == ix.G) fprintf(stderr, "  graphs %d/%d  %.1fs\n", done, ix.G, chrono::duration<double>(Clock::now() - t0).count()); }
    }
    ix.g_off.assign((size_t)ix.G * (ix.K + 1), 0); size_t cur = 0;
    for (int g = 0; g < ix.G; ++g) { for (int c = 0; c <= ix.K; ++c) ix.g_off[(size_t)g * (ix.K + 1) + c] = (uint32_t)(cur + offs[g][c]); ix.g_nbr.insert(ix.g_nbr.end(), nbrs[g].begin(), nbrs[g].end()); cur += nbrs[g].size(); }
    build_local_postings(ix, labels);
    double secs = chrono::duration<double>(Clock::now() - t0).count();
    string extra = ", \"graph_build_seconds\": " + to_string(secs) + ", \"M\": " + to_string(cfg.M) + ", \"efc\": " + to_string(cfg.efc) + ", \"tau\": " + to_string(tau) + ", \"papf\": " + (cfg.papf ? "true" : "false") + ", \"lcsi\": " + (cfg.lcsi ? "true" : "false") + ", \"graph_rule\": \"" + graph_rule + "\", \"threads\": " + to_string(threads);
    save_index(ix, out, extra); fprintf(stderr, "build done in %.1fs, neighbours=%zu\n", secs, ix.g_nbr.size()); return 0;
}

// ----------------------------------------------------------------------------- pca (rotation written next to the graph index)
static int cmd_pca(map<string, string>& a) {
    string data = arg(a, "data", ""), out = arg(a, "out", ""); if (data.empty() || out.empty()) die("pca needs --data --out");
    int S = stoi(arg(a, "sample", "200000")); FBin base = mmap_fbin(data + "/base.fbin"); int n = base.n, d = base.d; S = min(S, n); int stride = max(1, n / S); S = n / stride;
    vector<float> mu(d, 0.f); vector<double> acc(d, 0.0); for (int i = 0; i < S; ++i) { const float* x = base.data + (size_t)i * stride * d; for (int k = 0; k < d; ++k) acc[k] += x[k]; } for (int k = 0; k < d; ++k) mu[k] = (float)(acc[k] / S);
    vector<float> X((size_t)S * d); for (int i = 0; i < S; ++i) { const float* x = base.data + (size_t)i * stride * d; for (int k = 0; k < d; ++k) X[(size_t)i * d + k] = x[k] - mu[k]; }
    vector<float> cov((size_t)d * d); { float one = 1.f / S, zero = 0.f; sgemm_("N", "T", &d, &d, &S, &one, X.data(), &d, X.data(), &d, &zero, cov.data(), &d); }
    vector<float> w(d); int lwork = -1, info = 0; float wq; ssyev_("V", "U", &d, cov.data(), &d, w.data(), &wq, &lwork, &info); lwork = (int)wq; vector<float> work(lwork); ssyev_("V", "U", &d, cov.data(), &d, w.data(), work.data(), &lwork, &info); if (info != 0) die("ssyev failed");
    vector<float> R((size_t)d * d); for (int i = 0; i < d; ++i) for (int k = 0; k < d; ++k) R[(size_t)i * d + k] = cov[(size_t)(d - 1 - i) * d + k];  // row i = i-th principal axis (variance descending)
    double tot = 0, top = 0; for (int i = 0; i < d; ++i) tot += max(0.f, w[i]); for (int i = 0; i < min(d, EA_BLOCK); ++i) top += max(0.f, w[d - 1 - i]);
    write_raw(out + "/rot.f32", R); write_raw(out + "/mean.f32", mu);
    fprintf(stderr, "pca: n=%d d=%d sample=%d  variance in the first %d components: %.1f%%\n", n, d, S, min(d, EA_BLOCK), 100.0 * top / max(tot, 1e-30)); return 0;
}
// ----------------------------------------------------------------------------- search
struct Scratch { vector<int> pushed; int epoch = 0; vector<int> seen; int seen_epoch = 0; vector<int> vseen; int vepoch = 0; vector<uint64_t> bits, bits2; Scratch(int K, int n) : pushed(K, -1), seen(K, -1), vseen(n, -1) {} };
struct Stats { long long dist = 0, label_checks = 0, centroids = 0, prefilter = 0, skipped = 0; };
struct SearchCfg { int ef = 128, nprobe = 32, k = 10; bool msr = true; bool lcsi = true; bool papf = true; bool nearest = false; bool oppl_single = false; long long prefilter_max = 0; double prefilter_auto = 0; bool bound = true; bool reorder = true; long long max_codes = 0; bool msr_prod = false; bool msr_rarest = false; double msr_stop = 0; bool msr_route = false; bool msr_rank = false; bool msr_walk = false; bool msr_esc = false; bool msr_seedall = false; int msr_stop_mode = 0; bool msr_hybrid = false; };
// v13 MSR routing (--msr_mode route): walk only the graph of the minimal-support (rarest) predicate; every visited cluster gets the conjunction bound s_c = min_j share_j(c);
//   clusters with s_c = 0 are never probed; --msr_stop th stops probing once the accumulated bound sum_c n_c s_c reaches th*k with a full heap (msr_stop_mode 1: accumulate the matches actually scanned instead);
//   --msr_walk 1: clusters with s_c = 0 are expanded only when the frontier runs dry; --msr_esc 1: when the rarest graph leaves the heap short (or the bound budget unmet), continue with the next predicate's graph;
//   --msr_rank 1: OPPL order of the visited clusters by (distance, bound interval) instead of walk order; --msr_seed 1: rare seeds of every queried value are entry points
//   msr_stop: MSR-guided early termination, stop probing once the estimated matches in the probed clusters reach msr_stop*k (0 = off)  // msr_rarest: no aggregation across predicates, walk only the rarest value's graph  // msr_prod: rank by the product of the per-label shares instead of their minimum  // max_codes: candidate budget (vectors scored per query, 0 = unlimited), like Faiss IVF max_codes
struct LabelInv { vector<int64_t> ptr; vector<uint32_t> ids; vector<vector<uint64_t>> bm; int64_t words = 0; };  // bm[l]: bitmap for frequent labels (empty otherwise)

static void walk(const Index& ix, const float* q, int64_t label, const SearchCfg& cfg, Scratch& sc, vector<int>& order, vector<double>& odist, Stats& st) {
    int g = ix.graph_of_label[label]; order.clear(); odist.clear(); ++sc.epoch; int ep = sc.epoch;
    typedef pair<double, int> P; static thread_local vector<P> pq; pq.clear();
    auto push = [&](int c) { if (c >= 0 && c < ix.K && sc.pushed[c] != ep) { sc.pushed[c] = ep; pq.push_back(P(sqrt((double)l2sq(q, &ix.cent[(size_t)c * ix.d], ix.d)), c)); push_heap(pq.begin(), pq.end(), greater<P>()); st.dist++; } };
    if (g < 0) { // label without a graph (rare): every cluster holding the label, ordered by OPPL layers over
                 // (centroid similarity, support interval of the label in the cluster); the LCSI rare seed goes first
        static thread_local vector<int> ids; static thread_local vector<double> dist, lo, hi; ids.clear(); dist.clear(); lo.clear(); hi.clear();
        for (int64_t j = ix.lc_ptr[label]; j < ix.lc_ptr[label + 1]; ++j) { int c = ix.lc_cluster[j]; double sz = (double)ix.csize[c]; double freq = sz > 0 ? ix.lc_count[j] / sz : 0.0; double scale = min(1.0, sz / max(ix.n_avg, 1.0));
            ids.push_back(c); dist.push_back(sqrt((double)l2sq(q, &ix.cent[(size_t)c * ix.d], ix.d))); lo.push_back(scale * scale * freq); hi.push_back(scale * freq); st.dist++; }
        if (ids.empty()) { int c = ix.default_entries.empty() ? 0 : ix.default_entries[0]; order.push_back(c); odist.push_back(sqrt((double)l2sq(q, &ix.cent[(size_t)c * ix.d], ix.d))); return; }
        vector<int> ord = oppl_order(ids, dist, lo, hi, cfg.papf);
        int seed = (cfg.lcsi ? ix.rare_seed[label] : -1);
        if (seed >= 0) { order.push_back(seed); odist.push_back(0.0); }
        for (int c : ord) if (c != seed) { order.push_back(c); odist.push_back(dist[find(ids.begin(), ids.end(), c) - ids.begin()]); }
        st.centroids += order.size(); return;
    }
    if (cfg.lcsi && ix.rare_seed[label] >= 0) push(ix.rare_seed[label]);
    for (int e : ix.default_entries) push(e); if (pq.empty()) push(0);
    while (!pq.empty() && (int)order.size() < cfg.ef) { pop_heap(pq.begin(), pq.end(), greater<P>()); P t = pq.back(); pq.pop_back(); order.push_back(t.second); odist.push_back(t.first); int dg; const uint32_t* nb = ix.nbrs(g, t.second, dg); for (int i = 0; i < dg; ++i) push((int)nb[i]); }
    st.centroids += order.size();
    if (cfg.nearest) { vector<int> idx(order.size()); iota(idx.begin(), idx.end(), 0); sort(idx.begin(), idx.end(), [&](int x, int y) { return odist[x] < odist[y]; }); vector<int> o2; vector<double> d2; for (int i : idx) { o2.push_back(order[i]); d2.push_back(odist[i]); } order.swap(o2); odist.swap(d2); }
}
static inline bool has_label(const CSR& labels, uint32_t v, uint32_t l) { const uint32_t* b = &labels.idx[labels.ptr[v]]; const uint32_t* e = &labels.idx[labels.ptr[v + 1]]; return binary_search(b, e, l); }

// ---- MSR routing (v13): the minimal-support predicate picks the graph; the conjunction bound of a cluster prunes it, stops the scan and triggers escalation
static inline double conj_share(const Index& ix, int c, const uint32_t* qlab, int nql, bool prod) {
    double sz = (double)ix.csize[c]; if (sz <= 0) return 0.0; double sup = 1.0;
    for (int i = 0; i < nql; ++i) { int64_t l = qlab[i]; const int32_t* b = &ix.lc_cluster[ix.lc_ptr[l]]; const int32_t* e = &ix.lc_cluster[ix.lc_ptr[l + 1]]; const int32_t* p = lower_bound(b, e, c);
        double cnt = (p != e && *p == c) ? ix.lc_count[ix.lc_ptr[l] + (p - b)] : 0.0; double sh = cnt / sz; sup = prod ? sup * sh : min(sup, sh); if (sup <= 0) return 0.0; }
    return sup;
}
static void walk_route(const Index& ix, const float* q, int64_t label, const uint32_t* qlab, int nql, const SearchCfg& cfg, Scratch& sc, vector<int>& order, vector<double>& odist, Stats& st, vector<double>& supv, const vector<int>& seeds) {
    int g = ix.graph_of_label[label];
    if (g < 0) { walk(ix, q, label, cfg, sc, order, odist, st); for (int c : order) supv[c] = conj_share(ix, c, qlab, nql, cfg.msr_prod); return; }
    order.clear(); odist.clear(); ++sc.epoch; int ep = sc.epoch;
    typedef pair<double, int> P; static thread_local vector<P> pq; pq.clear(); static thread_local vector<int> held; held.clear();
    auto push = [&](int c) { if (c >= 0 && c < ix.K && sc.pushed[c] != ep) { sc.pushed[c] = ep; pq.push_back(P(sqrt((double)l2sq(q, &ix.cent[(size_t)c * ix.d], ix.d)), c)); push_heap(pq.begin(), pq.end(), greater<P>()); st.dist++; } };
    auto expand = [&](int c) { int dg; const uint32_t* nb = ix.nbrs(g, c, dg); for (int i = 0; i < dg; ++i) push((int)nb[i]); };
    for (int s : seeds) push(s); for (int e : ix.default_entries) push(e); if (pq.empty()) push(0);
    while ((int)order.size() < cfg.ef) {
        if (pq.empty()) { if (held.empty()) break; for (int c : held) expand(c); held.clear(); if (pq.empty()) break; }
        pop_heap(pq.begin(), pq.end(), greater<P>()); P t = pq.back(); pq.pop_back(); int c = t.second;
        double sup = conj_share(ix, c, qlab, nql, cfg.msr_prod); supv[c] = sup;
        if (cfg.msr_walk && sup <= 0) { held.push_back(c); continue; }  // guided walk: a cluster that cannot hold a result is expanded only when the frontier runs dry
        order.push_back(c); odist.push_back(t.first); expand(c);
    }
    st.centroids += order.size();
}
// candidate clusters for predicate r (index into qlab); clusters probed earlier in this query (sc.seen == sc.seen_epoch) and clusters with a zero bound are left out
static void route_cand(const Index& ix, const float* q, const uint32_t* qlab, int nql, int r, const SearchCfg& cfg, Scratch& sc, vector<int>& order, vector<double>& odist, Stats& st, vector<double>& supv, vector<int>& cand) {
    vector<int> seeds; if (cfg.lcsi) { if (cfg.msr_seedall) { for (int i = 0; i < nql; ++i) if (ix.rare_seed[qlab[i]] >= 0) seeds.push_back(ix.rare_seed[qlab[i]]); } else if (ix.rare_seed[qlab[r]] >= 0) seeds.push_back(ix.rare_seed[qlab[r]]); }
    walk_route(ix, q, qlab[r], qlab, nql, cfg, sc, order, odist, st, supv, seeds);
    int seed = cfg.lcsi ? ix.rare_seed[qlab[r]] : -1; if (seed >= 0) supv[seed] = conj_share(ix, seed, qlab, nql, cfg.msr_prod);
    cand.clear(); auto ok = [&](int c) { return c != seed && supv[c] > 0 && sc.seen[c] != sc.seen_epoch; };
    if (seed >= 0 && supv[seed] > 0 && sc.seen[seed] != sc.seen_epoch) cand.push_back(seed);
    if (cfg.msr_rank) { vector<double> lo(order.size()), hi(order.size()); for (size_t j = 0; j < order.size(); ++j) { int c = order[j]; double sz = (double)ix.csize[c]; double scale = min(1.0, sz / max(ix.n_avg, 1.0)); lo[j] = scale * scale * supv[c]; hi[j] = scale * supv[c]; }
        vector<int> ord = oppl_order(order, odist, lo, hi, true); for (int c : ord) if (ok(c) && (int)cand.size() < cfg.nprobe) cand.push_back(c); }
    else for (int c : order) if (ok(c) && (int)cand.size() < cfg.nprobe) cand.push_back(c);
}

struct Hit { float d; uint32_t id; bool operator<(const Hit& o) const { return d != o.d ? d < o.d : id < o.id; } };
static void search_one(const Index& ix, const FBin& base, const CSR& labels, const LabelInv* inv, const float* q, const float* qn, const uint8_t* q8, const uint32_t* qlab, int nql, const SearchCfg& cfg, Scratch& sc, vector<Hit>& out, Stats& st) {
    static thread_local vector<int> cand; cand.clear(); // ordered cluster list
    static thread_local vector<double> supv; if ((int)supv.size() < ix.K) supv.assign(ix.K, 0.0); // MSR support of each candidate cluster
    static thread_local vector<int> pord; pord.clear(); // route mode: predicate indices by ascending global support
    auto vecof = [&](uint32_t v) { return ix.has_rb ? &ix.rb[(size_t)ix.first_pos[v] * ix.d] : base.data + (size_t)v * ix.d; }; auto snof = [&](uint32_t v) { return ix.pca ? &ix.sn[(size_t)ix.first_pos[v] * ix.nb] : (const float*)nullptr; };
    static thread_local vector<Hit> heap; heap.clear(); auto hpush = [&](Hit h) { heap.push_back(h); push_heap(heap.begin(), heap.end()); }; auto hpop = [&]() { pop_heap(heap.begin(), heap.end()); heap.pop_back(); };
    auto dist_of = [&](const float* vec, const float* xn) { float thr = (int)heap.size() == cfg.k ? heap.front().d : INFINITY; return ix.pca ? dist_ea(q, vec, ix.d, qn, xn, ix.nb, thr) : l2sq(q, vec, ix.d); };
    auto dist8 = [&](size_t slot) { return l2sq_u8(q8, &ix.rb8[slot * (size_t)ix.d], ix.d); };  // uint8 path: slot = position in the cluster-ordered copy
    if (inv && (cfg.prefilter_max > 0 || cfg.prefilter_auto > 0)) { // exact path: scan (one label) or intersect (conjunction) the global postings
        int r = 0; for (int i = 1; i < nql; ++i) if (inv->ptr[qlab[i] + 1] - inv->ptr[qlab[i]] < inv->ptr[qlab[r] + 1] - inv->ptr[qlab[r]]) r = i;
        int64_t cntr = inv->ptr[qlab[r] + 1] - inv->ptr[qlab[r]];
        bool fixed = cfg.prefilter_max > 0 && cntr <= cfg.prefilter_max;
        // cost rule (in distance-computation units): cluster path = centroid distances along the walks + members scanned (id scans cost 1/alpha of a distance)
        double alpha = max(1.0, ix.d / 32.0), wc = 0; bool consider = fixed;
        if (!fixed && cfg.prefilter_auto > 0) { wc = (double)nql * cfg.ef * ix.avg_deg + (double)cfg.nprobe * ix.n_avg * ((double)cntr / max(1, ix.n)) / alpha; consider = (double)cntr / alpha <= 50.0 * cfg.prefilter_auto * wc; }
        if (consider) {
            const uint32_t* cb = &inv->ids[inv->ptr[qlab[r]]]; const uint32_t* ce = &inv->ids[inv->ptr[qlab[r] + 1]];
            static thread_local vector<uint32_t> cur, nxt; cur.clear(); nxt.clear();
            bool all_bm = true; for (int i = 0; i < nql; ++i) if (inv->bm[qlab[i]].empty()) all_bm = false;
            if (nql > 1 && all_bm && cntr > 8 * inv->words) { // every label has a bitmap and the rarest list is long: AND the bitmaps, then enumerate
                static thread_local vector<uint64_t> acc; acc.assign(inv->bm[qlab[0]].begin(), inv->bm[qlab[0]].end());
                for (int i = 1; i < nql; ++i) { const vector<uint64_t>& b = inv->bm[qlab[i]]; for (int64_t w = 0; w < inv->words; ++w) acc[w] &= b[w]; }
                for (int64_t w = 0; w < inv->words; ++w) { uint64_t x = acc[w]; while (x) { int t = __builtin_ctzll(x); cur.push_back((uint32_t)(w * 64 + t)); x &= x - 1; } }
                st.label_checks += cur.size(); cb = cur.data(); ce = cur.data() + cur.size(); }
            else if (nql > 1) { // sorted-list intersection, rarest list first; a frequent label with a bitmap is tested bit-wise, others by galloping/merge
                cur.assign(cb, ce); static thread_local vector<int> ord; ord.clear(); for (int i = 0; i < nql; ++i) if (i != r) ord.push_back(i);
                sort(ord.begin(), ord.end(), [&](int x, int y) { return inv->ptr[qlab[x] + 1] - inv->ptr[qlab[x]] < inv->ptr[qlab[y] + 1] - inv->ptr[qlab[y]]; });
                for (int i : ord) { const uint32_t* b = &inv->ids[inv->ptr[qlab[i]]]; const uint32_t* e = &inv->ids[inv->ptr[qlab[i] + 1]]; nxt.clear();
                    if (!inv->bm[qlab[i]].empty()) { const vector<uint64_t>& bmv = inv->bm[qlab[i]]; for (uint32_t v : cur) if (bmv[v >> 6] >> (v & 63) & 1ull) nxt.push_back(v); }
                    else if ((size_t)(e - b) > 8 * cur.size()) { const uint32_t* p = b; for (uint32_t v : cur) { size_t step = 1; while (p + step < e && *(p + step) < v) { p += step; step <<= 1; } p = lower_bound(p, min(p + step + 1, e), v); if (p == e) break; if (*p == v) nxt.push_back(v); } }
                    else { const uint32_t* p = b; for (uint32_t v : cur) { while (p < e && *p < v) ++p; if (p == e) break; if (*p == v) nxt.push_back(v); } }
                    cur.swap(nxt); st.label_checks += cur.size(); if (cur.empty()) break; }
                cb = cur.data(); ce = cur.data() + cur.size(); }
            int64_t m = ce - cb; bool use = fixed;
            if (!fixed) { double we = (double)m + (double)cntr / alpha; double found = (double)cfg.nprobe * ix.n_avg * ((double)m / max(1, ix.n)); wc += found;
                // exact if it is cheaper, or if the cluster path is starved (fewer than 4k matching members expected in the probed clusters)
                use = we <= cfg.prefilter_auto * wc || found < 4.0 * cfg.k; }
            if (use) { out.clear(); st.prefilter++; long long ecap = cfg.max_codes > 0 ? cfg.max_codes : LLONG_MAX, ecodes = 0;
                for (const uint32_t* p = cb; p < ce && ecodes < ecap; ++p, ++ecodes) { uint32_t v = *p; if (p + 8 < ce) __builtin_prefetch(vecof(p[8]));
                    float dd = ix.u8 ? dist8(ix.first_pos[v]) : dist_of(vecof(v), snof(v)); st.dist++; if (dd == INFINITY) continue; if ((int)heap.size() < cfg.k) hpush({dd, v}); else if (dd < heap.front().d || (dd == heap.front().d && v < heap.front().id)) { hpop(); hpush({dd, v}); } }
                while (!heap.empty()) { out.push_back(heap.front()); hpop(); } reverse(out.begin(), out.end()); return; } } }
    static thread_local vector<int> order; static thread_local vector<double> odist; order.clear(); odist.clear();
    if (nql == 1) { walk(ix, q, qlab[0], cfg, sc, order, odist, st);
        if (cfg.oppl_single && ix.graph_of_label[qlab[0]] >= 0 && !order.empty()) { // support-aware (OPPL) ordering of the visited centroids, rare seed kept first
            int64_t l = qlab[0]; vector<double> lo(order.size()), hi(order.size());
            for (size_t j = 0; j < order.size(); ++j) { int c = order[j]; const int32_t* b = &ix.lc_cluster[ix.lc_ptr[l]]; const int32_t* e = &ix.lc_cluster[ix.lc_ptr[l + 1]]; const int32_t* pp = lower_bound(b, e, c);
                double cnt = (pp != e && *pp == c) ? ix.lc_count[ix.lc_ptr[l] + (pp - b)] : 0.0; double sz = (double)ix.csize[c]; double freq = sz > 0 ? cnt / sz : 0.0; double scale = min(1.0, sz / max(ix.n_avg, 1.0)); lo[j] = scale * scale * freq; hi[j] = scale * freq; }
            vector<int> ord = oppl_order(order, odist, lo, hi, cfg.papf); int seed = cfg.lcsi ? ix.rare_seed[l] : -1; cand.clear();
            if (seed >= 0) cand.push_back(seed);  // LCSI: the rare-seed cluster is always probed first
            for (int c : ord) if (c != seed && (int)cand.size() < cfg.nprobe) cand.push_back(c);
        } else { int seed = cfg.lcsi ? ix.rare_seed[qlab[0]] : -1; cand.clear(); if (seed >= 0) cand.push_back(seed);
            for (int c : order) if (c != seed && (int)cand.size() < cfg.nprobe) cand.push_back(c); } }
    else if (cfg.msr_rarest) { // w/o MSR: no aggregation across predicates; walk only the graph of the rarest queried value
        int r0 = 0; for (int i = 1; i < nql; ++i) if (ix.label_count[qlab[i]] < ix.label_count[qlab[r0]]) r0 = i;
        walk(ix, q, qlab[r0], cfg, sc, order, odist, st); cand.clear(); int seed = cfg.lcsi ? ix.rare_seed[qlab[r0]] : -1; if (seed >= 0) cand.push_back(seed);
        for (int c : order) if (c != seed && (int)cand.size() < cfg.nprobe) cand.push_back(c);
    }
    else if (cfg.msr_route && !(cfg.msr_hybrid && [&] { int r0 = 0; for (int i = 1; i < nql; ++i) if (ix.label_count[qlab[i]] < ix.label_count[qlab[r0]]) r0 = i; return ix.graph_of_label[qlab[r0]] < 0; }())) { // MSR routing (v13); v14 hybrid: a rarest value without a graph uses the merged min-support ranking below: predicates in ascending global support; the rarest one's graph is walked first
        for (int i = 0; i < nql; ++i) pord.push_back(i); sort(pord.begin(), pord.end(), [&](int x, int y) { return ix.label_count[qlab[x]] != ix.label_count[qlab[y]] ? ix.label_count[qlab[x]] < ix.label_count[qlab[y]] : x < y; });
        ++sc.seen_epoch; route_cand(ix, q, qlab, nql, pord[0], cfg, sc, order, odist, st, supv, cand);
    }
    else {
        ++sc.seen_epoch; int ep = sc.seen_epoch; static thread_local vector<int> uni; static thread_local vector<double> ud; uni.clear(); ud.clear();
        for (int i = 0; i < nql; ++i) { walk(ix, q, qlab[i], cfg, sc, order, odist, st); for (size_t j = 0; j < order.size(); ++j) if (sc.seen[order[j]] != ep) { sc.seen[order[j]] = ep; uni.push_back(order[j]); ud.push_back(odist[j]); } }
        if (cfg.msr) { // minimum marginal support (upper bound on the conjunction share) -> OPPL ordering
            vector<double> lo(uni.size()), hi(uni.size());
            for (size_t j = 0; j < uni.size(); ++j) { int c = uni[j]; double sz = (double)ix.csize[c]; double sup = 1.0;
                for (int i = 0; i < nql; ++i) { int64_t l = qlab[i]; const int32_t* b = &ix.lc_cluster[ix.lc_ptr[l]]; const int32_t* e = &ix.lc_cluster[ix.lc_ptr[l + 1]]; const int32_t* p = lower_bound(b, e, c);
                    double cnt = (p != e && *p == c) ? ix.lc_count[ix.lc_ptr[l] + (p - b)] : 0.0; { double sh_ = sz > 0 ? cnt / sz : 0.0; sup = cfg.msr_prod ? sup * sh_ : min(sup, sh_); } }
                if (sz <= 0) sup = 0; double scale = min(1.0, sz / max(ix.n_avg, 1.0)); lo[j] = scale * scale * sup; hi[j] = scale * sup; supv[c] = sup; }
            cand = oppl_order(uni, ud, lo, hi, true);
        } else { vector<int> idx(uni.size()); iota(idx.begin(), idx.end(), 0); sort(idx.begin(), idx.end(), [&](int x, int y) { return ud[x] < ud[y]; }); for (int i : idx) cand.push_back(uni[i]); }
        if (cfg.lcsi) { vector<int> front; for (int i = 0; i < nql; ++i) { int sd = ix.rare_seed[qlab[i]]; if (sd >= 0 && find(front.begin(), front.end(), sd) == front.end()) front.push_back(sd); }
            if (!front.empty()) { vector<int> merged(front); for (int c : cand) if (find(front.begin(), front.end(), c) == front.end()) merged.push_back(c); cand.swap(merged); } }
        if ((int)cand.size() > cfg.nprobe) cand.resize(cfg.nprobe);
    }
    // scan: cluster-local label postings give exactly the members carrying the rarest query label; remaining labels are
    // checked on the member's label list (predicate before vector). Falls back to full-cluster checks without local postings.
    out.clear(); heap.clear(); // max-heap on distance => front is worst
    ++sc.vepoch; int vep = sc.vepoch; // a vector listed in several probed clusters (duplicated entries) is scored once
#ifdef DEDUPE_CHECK
    static thread_local std::set<uint32_t> dbg_seen; dbg_seen.clear(); static thread_local long long dbg_bad = 0, dbg_skip = 0;
#endif
    long long cap = cfg.max_codes > 0 ? cfg.max_codes : LLONG_MAX, codes = 0;
    auto consider = [&](uint32_t v, const float* vec, const float* xn, size_t slot) {
#ifndef NO_DEDUPE
        if (sc.vseen[v] == vep) {
#ifdef DEDUPE_CHECK
            dbg_skip++; if (!dbg_seen.count(v)) { dbg_bad++; fprintf(stderr, "BAD SKIP v=%u vep=%d vseen=%d thread=%d\n", v, vep, sc.vseen[v], omp_get_thread_num()); }
#endif
            return; }
        sc.vseen[v] = vep;
#ifdef DEDUPE_CHECK
        dbg_seen.insert(v);
#endif
#endif
        codes++; float dd = ix.u8 ? dist8(slot) : dist_of(vec, xn); st.dist++; if (dd == INFINITY) return;
        if ((int)heap.size() < cfg.k) hpush({dd, v}); else if (dd < heap.front().d || (dd == heap.front().d && v < heap.front().id)) { hpop(); hpush({dd, v}); } };
    int rl = 0; if (nql > 1) for (int i = 1; i < nql; ++i) if (ix.label_count[qlab[i]] < ix.label_count[qlab[rl]]) rl = i;
    double est = 0; bool use_stop = cfg.msr_stop > 0 && nql > 1 && ((cfg.msr && !cfg.msr_rarest) || cfg.msr_route);
    auto scan_cands = [&]() {
    for (int c : cand) { if (codes >= cap) break;
        if (use_stop && (int)heap.size() == cfg.k && est >= cfg.msr_stop * cfg.k) break;
        if (cfg.msr_route) sc.seen[c] = sc.seen_epoch;  // probed: escalation never offers this cluster again
        if (cfg.bound && (int)heap.size() == cfg.k) { // cluster lower bound: no member can be closer than d(q, centroid) - radius
            double dc = sqrt((double)l2sq(q, &ix.cent[(size_t)c * ix.d], ix.d)) - ix.radius[c]; st.dist++; if (dc > 0 && dc * dc >= heap.front().d) { st.skipped++; continue; } }
        long long codes0 = codes;
        if (ix.has_local) { int64_t len; const uint32_t* run = ix.local_run(c, qlab[rl], len); if (len == 0) continue; const uint32_t* mem = &ix.post_ids[ix.post_off[c]];
            const float* rbc = ix.has_rb ? &ix.rb[(size_t)ix.post_off[c] * ix.d] : nullptr; auto vp = [&](uint32_t pos) { return rbc ? rbc + (size_t)pos * ix.d : base.data + (size_t)mem[pos] * ix.d; }; auto xp = [&](uint32_t pos) { return ix.pca ? &ix.sn[(size_t)(ix.post_off[c] + pos) * ix.nb] : (const float*)nullptr; };
            if (nql == 1) { for (int64_t t = 0; t < len && codes < cap; ++t) { if (t + 4 < len) __builtin_prefetch(vp(run[t + 4])); consider(mem[run[t]], vp(run[t]), xp(run[t]), (size_t)ix.post_off[c] + run[t]); } }
            else { // conjunction inside the cluster: AND of per-label position bitsets (sequential runs, no per-vector label lookups)
                int64_t s_c = ix.post_off[c + 1] - ix.post_off[c]; size_t words = (size_t)((s_c + 63) / 64); if (sc.bits.size() < words) { sc.bits.assign(words, 0); sc.bits2.assign(words, 0); }
                bool first = true, ok = true;
                for (int i = 0; i < nql && ok; ++i) { if (i == rl) continue; int64_t li; const uint32_t* ri = ix.local_run(c, qlab[i], li); if (li == 0) { ok = false; break; }
                    if (first) { for (int64_t t = 0; t < li; ++t) sc.bits[ri[t] >> 6] |= 1ull << (ri[t] & 63); first = false; }
                    else { for (int64_t t = 0; t < li; ++t) sc.bits2[ri[t] >> 6] |= 1ull << (ri[t] & 63); for (size_t w = 0; w < words; ++w) { sc.bits[w] &= sc.bits2[w]; sc.bits2[w] = 0; } } }
                if (ok) { st.label_checks += len; for (int64_t t = 0; t < len && codes < cap; ++t) { uint32_t pos = run[t]; if (!(sc.bits[pos >> 6] >> (pos & 63) & 1ull)) continue; if (t + 4 < len) __builtin_prefetch(vp(run[t + 4])); consider(mem[pos], vp(pos), xp(pos), (size_t)ix.post_off[c] + pos); } }
                if (!first) fill(sc.bits.begin(), sc.bits.begin() + words, 0ull); } }
        else { const uint32_t* b = &ix.post_ids[ix.post_off[c]]; const uint32_t* e = &ix.post_ids[ix.post_off[c + 1]];
            for (const uint32_t* p = b; p < e && codes < cap; ++p) { uint32_t v = *p; st.label_checks++; bool ok = true; for (int i = 0; i < nql && ok; ++i) ok = has_label(labels, v, qlab[i]); if (!ok) continue;
                if (p + 4 < e) __builtin_prefetch(vecof(p[4])); consider(v, vecof(v), snof(v), (size_t)ix.first_pos[v]); } }
        if (use_stop) est += cfg.msr_stop_mode == 1 ? (double)(codes - codes0) : supv[c] * (double)ix.csize[c]; }
    };
    scan_cands();
    if (cfg.msr_route && cfg.msr_esc) for (size_t pi = 1; pi < pord.size(); ++pi) { // escalation: next predicate's graph while the heap is short or the bound budget is unmet
        if (!((int)heap.size() < cfg.k || (use_stop && est < cfg.msr_stop * cfg.k))) break;
        route_cand(ix, q, qlab, nql, pord[pi], cfg, sc, order, odist, st, supv, cand); if (!cand.empty()) scan_cands(); }
    while (!heap.empty()) { out.push_back(heap.front()); hpop(); } reverse(out.begin(), out.end());
}

static int cmd_search(map<string, string>& a) {
    string idx = arg(a, "index", ""), data = arg(a, "data", ""), qf = arg(a, "queries", ""), ql = arg(a, "qlabels", ""), gtf = arg(a, "gt", ""), outp = arg(a, "out", "");
    if (idx.empty() || data.empty() || qf.empty() || ql.empty() || gtf.empty()) die("search needs --index --data --queries --qlabels --gt [--out]");
    vector<int> efs = int_list(arg(a, "ef", "64,128,256")), nps = int_list(arg(a, "nprobe", "4,8,16,32,64,128")), mcs = int_list(arg(a, "max_codes", "0")); vector<double> ths; { stringstream ss(arg(a, "msr_stop", "0")); string t; while (getline(ss, t, ',')) if (!t.empty()) ths.push_back(stod(t)); }
    int threads = stoi(arg(a, "threads", "8")), reps = stoi(arg(a, "reps", "3")), k = stoi(arg(a, "k", "10"));
    SearchCfg base_cfg; base_cfg.k = k; base_cfg.prefilter_max = stoll(arg(a, "prefilter_max", "0")); base_cfg.msr = arg(a, "no_msr", "0") == "0"; base_cfg.papf = arg(a, "no_papf", "0") == "0"; base_cfg.oppl_single = arg(a, "order", "walk") == "oppl"; base_cfg.lcsi = arg(a, "no_lcsi", "0") == "0"; base_cfg.nearest = arg(a, "nearest", "0") != "0"; base_cfg.prefilter_auto = stod(arg(a, "prefilter_auto", "0")); base_cfg.bound = arg(a, "no_bound", "0") == "0"; base_cfg.reorder = arg(a, "no_reorder", "0") == "0"; base_cfg.msr_prod = arg(a, "msr_mode", "min") == "prod"; base_cfg.msr_rarest = arg(a, "msr_mode", "min") == "rarest"; base_cfg.msr_route = arg(a, "msr_mode", "min") == "route"; base_cfg.msr_rank = arg(a, "msr_rank", "0") != "0"; base_cfg.msr_walk = arg(a, "msr_walk", "0") != "0"; base_cfg.msr_esc = arg(a, "msr_esc", "0") != "0"; base_cfg.msr_seedall = arg(a, "msr_seed", "0") != "0"; base_cfg.msr_stop_mode = stoi(arg(a, "msr_stop_mode", "0")); base_cfg.msr_hybrid = arg(a, "msr_hybrid", "0") != "0"; bool want_pca = arg(a, "no_pca", "0") == "0"; bool want_u8 = arg(a, "u8", "0") != "0"; if (want_u8) want_pca = false; double bm_min = stod(arg(a, "bitmap_min_frac", "0.01"));
    string tag = arg(a, "tag", "LANGER"), dataset = arg(a, "dataset", ""), workload = arg(a, "workload", "");
    Index ix = load_index(idx, data); FBin base = mmap_fbin(data + "/base.fbin"); CSR labels = read_csr(data + "/base_labels.csr");
    if (base.n != ix.n || base.d != ix.d) die("base/index mismatch");
    if (!ix.has_local) { fprintf(stderr, "building cluster-local postings at load\n"); build_local_postings(ix, labels); }
    ix.avg_deg = ix.G > 0 ? (double)ix.g_nbr.size() / ((double)ix.G * ix.K) : 20.0;
    ix.radius.assign(ix.K, 0.f); if (base_cfg.bound) { auto t0r = Clock::now();
        #pragma omp parallel for schedule(dynamic, 64) num_threads(max(threads, 16))
        for (int c = 0; c < ix.K; ++c) { float mx = 0; const float* cc = &ix.cent[(size_t)c * ix.d]; for (int64_t j = ix.post_off[c]; j < ix.post_off[c + 1]; ++j) { float dd = l2sq(base.data + (size_t)ix.post_ids[j] * ix.d, cc, ix.d); if (dd > mx) mx = dd; } ix.radius[c] = sqrt(mx); }
        fprintf(stderr, "cluster radii computed in %.1fs (avg graph degree %.1f)\n", chrono::duration<double>(Clock::now() - t0r).count(), ix.avg_deg); }
    if (base_cfg.reorder) { auto t0b = Clock::now(); size_t E = ix.post_ids.size(); ix.rb.resize(E * (size_t)ix.d);
        #pragma omp parallel for schedule(static) num_threads(max(threads, 16))
        for (int64_t j = 0; j < (int64_t)E; ++j) memcpy(&ix.rb[(size_t)j * ix.d], base.data + (size_t)ix.post_ids[j] * ix.d, sizeof(float) * ix.d);
        ix.first_pos.assign(ix.n, UINT32_MAX); for (size_t j = 0; j < E; ++j) { uint32_t v = ix.post_ids[j]; if (ix.first_pos[v] == UINT32_MAX) ix.first_pos[v] = (uint32_t)j; }
        ix.has_rb = true; fprintf(stderr, "cluster-contiguous vector copy: %.2f GB in %.1fs (search no longer touches the original base order)\n", E * (double)ix.d * 4 / 1e9, chrono::duration<double>(Clock::now() - t0b).count()); }
    if (want_u8 && ix.has_rb) { size_t E = ix.post_ids.size(); ix.rb8.assign(E * (size_t)ix.d, 0); long long bad = 0;
        #pragma omp parallel for schedule(static) num_threads(max(threads, 16)) reduction(+:bad)
        for (int64_t j = 0; j < (int64_t)E * ix.d; ++j) { float v = ix.rb[j]; if (v < 0.f || v > 255.f || v != (float)(int)v) bad++; ix.rb8[j] = (uint8_t)v; }
        if (bad) die("--u8 needs byte-valued vectors (found non-integer or out-of-range values)"); ix.u8 = true; vector<float>().swap(ix.rb); ix.has_rb = true;
        fprintf(stderr, "uint8 cluster-ordered copy: %.2f GB (float copy released)\n", E * (double)ix.d / 1e9); }
    { struct stat strot; if (want_pca && ix.has_rb && stat((idx + "/rot.f32").c_str(), &strot) == 0) { auto t0p = Clock::now(); int d = ix.d; vector<float> R = read_raw<float>(idx + "/rot.f32"); vector<float> mu = read_raw<float>(idx + "/mean.f32"); if ((int)R.size() != d * d || (int)mu.size() != d) die("rot/mean size");
        ix.rot_t.assign((size_t)d * d, 0.f); for (int i = 0; i < d; ++i) for (int k = 0; k < d; ++k) ix.rot_t[(size_t)k * d + i] = R[(size_t)i * d + k]; ix.rmu.assign(d, 0.f); for (int i = 0; i < d; ++i) { double s2 = 0; for (int k = 0; k < d; ++k) s2 += (double)R[(size_t)i * d + k] * mu[k]; ix.rmu[i] = (float)s2; }
        auto rotate_rows = [&](float* X, int64_t m) { const int64_t CH = 262144; vector<float> tmp((size_t)min<int64_t>(CH, m) * d); for (int64_t s0 = 0; s0 < m; s0 += CH) { int mm = (int)min<int64_t>(CH, m - s0); rm_sgemm(mm, d, d, X + (size_t)s0 * d, ix.rot_t.data(), tmp.data()); for (int64_t r = 0; r < mm; ++r) for (int k = 0; k < d; ++k) X[((size_t)s0 + r) * d + k] = tmp[(size_t)r * d + k] - ix.rmu[k]; } };
        rotate_rows(ix.cent.data(), ix.K); rotate_rows(ix.rb.data(), (int64_t)ix.post_ids.size());
        ix.nb = (d + EA_BLOCK - 1) / EA_BLOCK; size_t E = ix.post_ids.size(); ix.sn.assign(E * (size_t)ix.nb, 0.f);
        #pragma omp parallel for schedule(static) num_threads(max(threads, 16))
        for (int64_t j = 0; j < (int64_t)E; ++j) suffix_norms(&ix.rb[(size_t)j * d], d, ix.nb, &ix.sn[(size_t)j * ix.nb]);
        ix.pca = true; fprintf(stderr, "PCA rotation applied (%d blocks of %d dims, suffix norms %.1f MB) in %.1fs\n", ix.nb, EA_BLOCK, E * (double)ix.nb * 4 / 1e6, chrono::duration<double>(Clock::now() - t0p).count()); } }
    FBin Q = mmap_fbin(qf); CSR qlab = read_csr(ql); if (qlab.n != Q.n) die("query labels != queries");
    vector<float> Qr, Qn; const float* qdata = Q.data; vector<uint8_t> Q8; if (ix.u8) { Q8.resize((size_t)Q.n * Q.d); for (size_t t = 0; t < Q8.size(); ++t) { float v = Q.data[t]; Q8[t] = (uint8_t)max(0.f, min(255.f, roundf(v))); } }
    if (ix.pca) { int d = ix.d; Qr.resize((size_t)Q.n * d); rm_sgemm(Q.n, d, d, Q.data, ix.rot_t.data(), Qr.data()); for (int i = 0; i < Q.n; ++i) for (int k = 0; k < d; ++k) Qr[(size_t)i * d + k] -= ix.rmu[k]; Qn.resize((size_t)Q.n * ix.nb); for (int i = 0; i < Q.n; ++i) suffix_norms(&Qr[(size_t)i * d], d, ix.nb, &Qn[(size_t)i * ix.nb]); qdata = Qr.data(); }
    vector<int32_t> gt; { ifstream f(gtf, ios::binary); int nq, kk; f.read((char*)&nq, 4); f.read((char*)&kk, 4); if (nq != Q.n) die("gt nq mismatch"); gt.resize((size_t)nq * kk); f.read((char*)gt.data(), gt.size() * 4); if (kk < k) die("gt k < k"); 
        if (kk != k) { vector<int32_t> g2((size_t)nq * k); for (int i = 0; i < nq; ++i) copy(&gt[(size_t)i * kk], &gt[(size_t)i * kk + k], &g2[(size_t)i * k]); gt.swap(g2); } }
    LabelInv inv; LabelInv* invp = nullptr;
    if (base_cfg.prefilter_max > 0 || base_cfg.prefilter_auto > 0) { inv.ptr.assign(ix.L + 1, 0); for (uint32_t x : labels.idx) inv.ptr[x + 1]++; for (int64_t l = 0; l < ix.L; ++l) inv.ptr[l + 1] += inv.ptr[l]; inv.ids.resize(labels.idx.size());
        vector<int64_t> pos(inv.ptr.begin(), inv.ptr.end() - 1); for (int i = 0; i < ix.n; ++i) for (int64_t j = labels.ptr[i]; j < labels.ptr[i + 1]; ++j) inv.ids[pos[labels.idx[j]]++] = i; invp = &inv;
        inv.words = (ix.n + 63) / 64; inv.bm.assign(ix.L, {}); int nbm = 0; for (int64_t l = 0; l < ix.L; ++l) if (inv.ptr[l + 1] - inv.ptr[l] >= bm_min * ix.n) { inv.bm[l].assign(inv.words, 0); for (int64_t j = inv.ptr[l]; j < inv.ptr[l + 1]; ++j) inv.bm[l][inv.ids[j] >> 6] |= 1ull << (inv.ids[j] & 63); nbm++; }
        fprintf(stderr, "label bitmaps: %d labels with >= %.2f%% of the vectors (%.1f MB)\n", nbm, bm_min * 100, nbm * inv.words * 8 / 1e6); }
    FILE* fo = outp.empty() ? stdout : fopen(outp.c_str(), "a"); if (!fo) die("cannot open out");
    vector<Scratch> scratch; for (int t = 0; t < threads; ++t) scratch.emplace_back(ix.K, ix.n);
    // warm-up pass touches base pages and graphs
    fprintf(stderr, "search: %s %s n=%d K=%d G=%d queries=%d threads=%d\n", dataset.c_str(), workload.c_str(), ix.n, ix.K, ix.G, Q.n, threads);
    for (int ef : efs) for (int np : nps) for (int mc : mcs) for (double th : ths) {
        SearchCfg cfg = base_cfg; cfg.ef = ef; cfg.nprobe = np; cfg.max_codes = mc; cfg.msr_stop = th; vector<vector<Hit>> res(Q.n); vector<double> times; Stats tot;
        for (int r = 0; r < reps + 1; ++r) {
            vector<Stats> st(threads); auto t0 = Clock::now();
            #pragma omp parallel for schedule(dynamic, 4) num_threads(threads)
            for (int i = 0; i < Q.n; ++i) { int t = omp_get_thread_num(); search_one(ix, base, labels, invp, qdata + (size_t)i * Q.d, ix.pca ? &Qn[(size_t)i * ix.nb] : nullptr, ix.u8 ? &Q8[(size_t)i * Q.d] : nullptr, &qlab.idx[qlab.ptr[i]], (int)(qlab.ptr[i + 1] - qlab.ptr[i]), cfg, scratch[t], res[i], st[t]); }
            double s = chrono::duration<double>(Clock::now() - t0).count(); if (r > 0) times.push_back(s); tot = Stats(); for (auto& x : st) { tot.dist += x.dist; tot.label_checks += x.label_checks; tot.centroids += x.centroids; tot.prefilter += x.prefilter; tot.skipped += x.skipped; }
        }
        double rec = 0; int valid_q = 0;
        for (int i = 0; i < Q.n; ++i) { int gv = 0, hit = 0; for (int j = 0; j < k; ++j) if (gt[(size_t)i * k + j] >= 0) gv++; if (gv == 0) continue; valid_q++;
            for (int j = 0; j < k; ++j) { int32_t g = gt[(size_t)i * k + j]; if (g < 0) continue; for (auto& h : res[i]) if ((int32_t)h.id == g) { hit++; break; } } rec += (double)hit / gv; }
        rec /= max(1, valid_q); sort(times.begin(), times.end()); double med = times[times.size() / 2];
        fprintf(fo, "{\"method\": \"%s\", \"dataset\": \"%s\", \"workload\": \"%s\", \"ef\": %d, \"nprobe\": %d, \"max_codes\": %d, \"msr_stop\": %g, \"k\": %d, \"recall\": %.6f, \"qps\": %.3f, \"median_wall_s\": %.6f, \"wall_s_all\": [", tag.c_str(), dataset.c_str(), workload.c_str(), ef, np, mc, th, k, rec, Q.n / med, med);
        for (size_t i = 0; i < times.size(); ++i) fprintf(fo, "%s%.6f", i ? "," : "", times[i]);
        fprintf(fo, "], \"threads\": %d, \"reps\": %d, \"n_queries\": %d, \"valid_queries\": %d, \"avg_dist_computations\": %.1f, \"avg_label_checks\": %.1f, \"avg_centroids_visited\": %.1f, \"msr\": %s, \"lcsi\": %s, \"nearest_order\": %s, \"prefilter_max\": %lld, \"prefilter_fraction\": %.4f, \"prefilter_auto\": %g, \"bound\": %s, \"clusters_skipped\": %.1f, \"pca\": %s, \"u8\": %s, \"order\": \"%s\", \"msr_mode\": \"%s\", \"msr_rank\": %d, \"msr_walk\": %d, \"msr_esc\": %d, \"msr_seed\": %d, \"msr_stop_mode\": %d}\n",
                threads, reps, Q.n, valid_q, (double)tot.dist / Q.n, (double)tot.label_checks / Q.n, (double)tot.centroids / Q.n, cfg.msr ? "true" : "false", cfg.lcsi ? "true" : "false", cfg.nearest ? "true" : "false", cfg.prefilter_max, (double)tot.prefilter / Q.n, cfg.prefilter_auto, cfg.bound ? "true" : "false", (double)tot.skipped / Q.n, ix.pca ? "true" : "false", ix.u8 ? "true" : "false", cfg.oppl_single ? "oppl" : "walk",
                !cfg.msr ? "nomsr" : cfg.msr_route ? "route" : cfg.msr_rarest ? "rarest" : cfg.msr_prod ? "prod" : "min", (int)cfg.msr_rank, (int)cfg.msr_walk, (int)cfg.msr_esc, (int)cfg.msr_seedall, cfg.msr_stop_mode);
        fflush(fo); fprintf(stderr, "  ef=%d nprobe=%d max_codes=%d recall=%.4f qps=%.1f\n", ef, np, mc, rec, Q.n / med);
    }
    if (fo != stdout) fclose(fo); return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: langer build|search --key value ...\n"); return 1; }
    map<string, string> a = parse_args(argc, argv); string cmd = argv[1];
    if (cmd == "build") return cmd_build(a); if (cmd == "search") return cmd_search(a); if (cmd == "pca") return cmd_pca(a); die("unknown command " + cmd); return 1;
}
