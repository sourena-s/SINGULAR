#include "singular/cluster.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <random>

namespace singular {

namespace {

struct WGraph {
  int64_t n = 0;
  std::vector<int64_t> ptr;
  std::vector<int32_t> adj;   // no self-loops
  std::vector<double> w;
  std::vector<double> self;   // self-loop weight
  std::vector<double> k;      // strength (row sum incl. self-loop)
  double two_m = 0;
};

// Symmetrised (A + A^T) / 2 view of a CSR graph.
WGraph from_csr(const CsrMatrix& A) {
  if (A.nrows != A.ncols) throw Error("clustering: graph must be square");
  CsrMatrix At = A.transpose();
  WGraph g;
  g.n = A.nrows;
  g.ptr.assign((size_t)g.n + 1, 0);
  g.self.assign((size_t)g.n, 0.0);
  g.k.assign((size_t)g.n, 0.0);
  for (int64_t i = 0; i < g.n; ++i) {
    int64_t a = A.indptr[(size_t)i], ae = A.indptr[(size_t)i + 1];
    int64_t b = At.indptr[(size_t)i], be = At.indptr[(size_t)i + 1];
    while (a < ae || b < be) {
      int32_t ja = a < ae ? A.indices[(size_t)a] : INT32_MAX;
      int32_t jb = b < be ? At.indices[(size_t)b] : INT32_MAX;
      double v;
      int32_t j;
      if (ja == jb) {
        j = ja;
        v = 0.5 * ((double)A.data[(size_t)a++] + At.data[(size_t)b++]);
      } else if (ja < jb) {
        j = ja;
        v = 0.5 * A.data[(size_t)a++];
      } else {
        j = jb;
        v = 0.5 * At.data[(size_t)b++];
      }
      if (v == 0) continue;
      if (j == i) {
        g.self[(size_t)i] += v;
      } else {
        g.adj.push_back(j);
        g.w.push_back(v);
      }
      g.k[(size_t)i] += v;
    }
    g.ptr[(size_t)i + 1] = (int64_t)g.adj.size();
  }
  for (double x : g.k) g.two_m += x;
  return g;
}

int32_t renumber(std::vector<int32_t>& c) {
  std::vector<int32_t> map(c.size() + 1, -1);
  int32_t nc = 0;
  for (auto& x : c) {
    if (map[(size_t)x] < 0) map[(size_t)x] = nc++;
    x = map[(size_t)x];
  }
  return nc;
}

WGraph aggregate(const WGraph& g, const std::vector<int32_t>& comm, int32_t nc) {
  WGraph h;
  h.n = nc;
  h.ptr.assign((size_t)nc + 1, 0);
  h.self.assign((size_t)nc, 0.0);
  h.k.assign((size_t)nc, 0.0);
  h.two_m = g.two_m;
  std::vector<std::vector<int64_t>> members((size_t)nc);
  for (int64_t v = 0; v < g.n; ++v) {
    members[(size_t)comm[(size_t)v]].push_back(v);
    h.k[(size_t)comm[(size_t)v]] += g.k[(size_t)v];
    h.self[(size_t)comm[(size_t)v]] += g.self[(size_t)v];
  }
  std::vector<double> acc((size_t)nc, 0.0);
  std::vector<int32_t> touched;
  for (int32_t c = 0; c < nc; ++c) {
    touched.clear();
    for (int64_t v : members[(size_t)c])
      for (int64_t p = g.ptr[(size_t)v]; p < g.ptr[(size_t)v + 1]; ++p) {
        int32_t d = comm[(size_t)g.adj[(size_t)p]];
        if (d == c) {
          h.self[(size_t)c] += g.w[(size_t)p];
          continue;
        }
        if (acc[(size_t)d] == 0) touched.push_back(d);
        acc[(size_t)d] += g.w[(size_t)p];
      }
    std::sort(touched.begin(), touched.end());
    for (int32_t d : touched) {
      h.adj.push_back(d);
      h.w.push_back(acc[(size_t)d]);
      acc[(size_t)d] = 0;
    }
    h.ptr[(size_t)c + 1] = (int64_t)h.adj.size();
  }
  return h;
}

// Louvain local moving; returns true if any node moved.
bool louvain_move(const WGraph& g, std::vector<int32_t>& comm, double gamma, std::mt19937_64& rng) {
  std::vector<double> tot((size_t)g.n, 0.0), wc((size_t)g.n, 0.0);
  for (int64_t v = 0; v < g.n; ++v) tot[(size_t)comm[(size_t)v]] += g.k[(size_t)v];
  std::vector<int64_t> order((size_t)g.n);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int32_t> touched;
  bool any = false;
  for (int pass = 0; pass < 1000; ++pass) {
    int64_t moves = 0;
    for (int64_t v : order) {
      const int32_t old = comm[(size_t)v];
      const double kv = g.k[(size_t)v];
      touched.clear();
      for (int64_t p = g.ptr[(size_t)v]; p < g.ptr[(size_t)v + 1]; ++p) {
        int32_t c = comm[(size_t)g.adj[(size_t)p]];
        if (wc[(size_t)c] == 0) touched.push_back(c);
        wc[(size_t)c] += g.w[(size_t)p];
      }
      tot[(size_t)old] -= kv;
      int32_t best = old;
      double best_gain = wc[(size_t)old] - gamma * kv * tot[(size_t)old] / g.two_m;
      for (int32_t c : touched) {
        double gain = wc[(size_t)c] - gamma * kv * tot[(size_t)c] / g.two_m;
        if (gain > best_gain + 1e-12) {
          best_gain = gain;
          best = c;
        }
      }
      for (int32_t c : touched) wc[(size_t)c] = 0;
      tot[(size_t)best] += kv;
      if (best != old) {
        comm[(size_t)v] = best;
        ++moves;
      }
    }
    if (moves == 0) break;
    any = true;
  }
  return any;
}

// Leiden fast local moving (queue based).
void leiden_move_fast(const WGraph& g, std::vector<int32_t>& comm, double gamma, std::mt19937_64& rng) {
  const int64_t n = g.n;
  std::vector<double> tot((size_t)n, 0.0), wc((size_t)n, 0.0);
  std::vector<int64_t> size((size_t)n, 0);
  for (int64_t v = 0; v < n; ++v) {
    tot[(size_t)comm[(size_t)v]] += g.k[(size_t)v];
    size[(size_t)comm[(size_t)v]]++;
  }
  std::vector<int32_t> empty;
  for (int64_t c = n - 1; c >= 0; --c)
    if (size[(size_t)c] == 0) empty.push_back((int32_t)c);
  std::vector<int64_t> order((size_t)n);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  std::deque<int64_t> queue(order.begin(), order.end());
  std::vector<char> inq((size_t)n, 1);
  std::vector<int32_t> touched;
  while (!queue.empty()) {
    const int64_t v = queue.front();
    queue.pop_front();
    inq[(size_t)v] = 0;
    const int32_t old = comm[(size_t)v];
    const double kv = g.k[(size_t)v];
    touched.clear();
    for (int64_t p = g.ptr[(size_t)v]; p < g.ptr[(size_t)v + 1]; ++p) {
      int32_t c = comm[(size_t)g.adj[(size_t)p]];
      if (wc[(size_t)c] == 0) touched.push_back(c);
      wc[(size_t)c] += g.w[(size_t)p];
    }
    tot[(size_t)old] -= kv;
    size[(size_t)old]--;
    if (size[(size_t)old] == 0) empty.push_back(old);
    int32_t best = old;
    double best_gain = wc[(size_t)old] - gamma * kv * tot[(size_t)old] / g.two_m;
    for (int32_t c : touched) {
      double gain = wc[(size_t)c] - gamma * kv * tot[(size_t)c] / g.two_m;
      if (gain > best_gain + 1e-12) {
        best_gain = gain;
        best = c;
      }
    }
    if (best_gain < -1e-12 && !empty.empty()) best = empty.back();  // empty community: gain 0
    for (int32_t c : touched) wc[(size_t)c] = 0;
    if (size[(size_t)best] == 0) {
      auto itx = std::find(empty.begin(), empty.end(), best);
      if (itx != empty.end()) empty.erase(itx);
    }
    tot[(size_t)best] += kv;
    size[(size_t)best]++;
    comm[(size_t)v] = best;
    if (best != old) {
      for (int64_t p = g.ptr[(size_t)v]; p < g.ptr[(size_t)v + 1]; ++p) {
        int32_t u = g.adj[(size_t)p];
        if (comm[(size_t)u] != best && !inq[(size_t)u]) {
          inq[(size_t)u] = 1;
          queue.push_back(u);
        }
      }
    }
  }
}

// Leiden refinement: merge nodes within each community of `comm` into well-connected subcommunities.
std::vector<int32_t> leiden_refine(const WGraph& g, const std::vector<int32_t>& comm, double gamma, double theta,
                                   std::mt19937_64& rng) {
  const int64_t n = g.n;
  std::vector<int32_t> ref((size_t)n);
  std::iota(ref.begin(), ref.end(), 0);
  int32_t ncomm = 0;
  for (int32_t c : comm) ncomm = std::max(ncomm, c + 1);
  std::vector<std::vector<int64_t>> members((size_t)ncomm);
  for (int64_t v = 0; v < n; ++v) members[(size_t)comm[(size_t)v]].push_back(v);
  std::vector<double> tot((size_t)n), ext((size_t)n), ev((size_t)n), wc((size_t)n, 0.0);
  std::vector<int64_t> csize((size_t)n, 1);
  std::vector<int32_t> touched;
  std::vector<double> probs;
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (auto& S : members) {
    if (S.size() <= 1) continue;
    double KS = 0;
    for (int64_t v : S) {
      double e = 0;
      for (int64_t p = g.ptr[(size_t)v]; p < g.ptr[(size_t)v + 1]; ++p)
        if (comm[(size_t)g.adj[(size_t)p]] == comm[(size_t)v]) e += g.w[(size_t)p];
      ev[(size_t)v] = e;
      ext[(size_t)v] = e;
      tot[(size_t)v] = g.k[(size_t)v];
      csize[(size_t)v] = 1;
      KS += g.k[(size_t)v];
    }
    std::vector<int64_t> order = S;
    std::shuffle(order.begin(), order.end(), rng);
    for (int64_t v : order) {
      const double kv = g.k[(size_t)v];
      if (ev[(size_t)v] < gamma * kv * (KS - kv) / g.two_m) continue;  // v not well connected
      if (csize[(size_t)ref[(size_t)v]] != 1) continue;                  // v already merged
      touched.clear();
      for (int64_t p = g.ptr[(size_t)v]; p < g.ptr[(size_t)v + 1]; ++p) {
        int32_t u = g.adj[(size_t)p];
        if (comm[(size_t)u] != comm[(size_t)v]) continue;
        int32_t c = ref[(size_t)u];
        if (wc[(size_t)c] == 0) touched.push_back(c);
        wc[(size_t)c] += g.w[(size_t)p];
      }
      const int32_t own = ref[(size_t)v];
      tot[(size_t)own] -= kv;
      csize[(size_t)own] = 0;
      // Candidates: own (now empty, gain 0) and well-connected neighbouring subcommunities.
      std::vector<int32_t> cand{own};
      probs.assign(1, 0.0);
      double gmax = 0.0;
      for (int32_t c : touched) {
        if (c == own) continue;
        if (ext[(size_t)c] < gamma * tot[(size_t)c] * (KS - tot[(size_t)c]) / g.two_m) continue;
        double gain = wc[(size_t)c] - gamma * kv * tot[(size_t)c] / g.two_m;
        if (gain < 0) continue;
        cand.push_back(c);
        probs.push_back(gain);
        gmax = std::max(gmax, gain);
      }
      double sum = 0;
      for (auto& pr : probs) {
        pr = std::exp((pr - gmax) / theta);
        sum += pr;
      }
      double r = U(rng) * sum, acc = 0;
      int32_t chosen = cand.back();
      for (size_t t = 0; t < cand.size(); ++t) {
        acc += probs[t];
        if (acc >= r) {
          chosen = cand[t];
          break;
        }
      }
      const double wv = chosen == own ? 0.0 : wc[(size_t)chosen];
      for (int32_t c : touched) wc[(size_t)c] = 0;
      ref[(size_t)v] = chosen;
      tot[(size_t)chosen] += kv;
      csize[(size_t)chosen] += 1;
      if (chosen == own)
        ext[(size_t)own] = ev[(size_t)v];
      else
        ext[(size_t)chosen] = ext[(size_t)chosen] + ev[(size_t)v] - 2.0 * wv;
    }
  }
  return ref;
}

double quality(const WGraph& g, const std::vector<int32_t>& comm, double gamma) {
  int32_t nc = 0;
  for (int32_t c : comm) nc = std::max(nc, c + 1);
  std::vector<double> in((size_t)nc, 0.0), tot((size_t)nc, 0.0);
  for (int64_t v = 0; v < g.n; ++v) {
    int32_t c = comm[(size_t)v];
    tot[(size_t)c] += g.k[(size_t)v];
    in[(size_t)c] += g.self[(size_t)v];
    for (int64_t p = g.ptr[(size_t)v]; p < g.ptr[(size_t)v + 1]; ++p)
      if (comm[(size_t)g.adj[(size_t)p]] == c) in[(size_t)c] += g.w[(size_t)p];
  }
  double q = 0;
  for (int32_t c = 0; c < nc; ++c) q += in[(size_t)c] - gamma * tot[(size_t)c] * tot[(size_t)c] / g.two_m;
  return g.two_m > 0 ? q / g.two_m : 0.0;
}

// Relabel so that "0" is the largest cluster (ties: first appearance).
void order_by_size(std::vector<int32_t>& c) {
  int32_t nc = renumber(c);
  std::vector<int64_t> sz((size_t)nc, 0);
  for (int32_t x : c) sz[(size_t)x]++;
  std::vector<int32_t> ord((size_t)nc);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) { return sz[(size_t)a] > sz[(size_t)b]; });
  std::vector<int32_t> rank((size_t)nc);
  for (int32_t r = 0; r < nc; ++r) rank[(size_t)ord[(size_t)r]] = r;
  for (auto& x : c) x = rank[(size_t)x];
}

}  // namespace

double modularity(const CsrMatrix& graph, const std::vector<int32_t>& membership, double resolution) {
  return quality(from_csr(graph), membership, resolution);
}

std::vector<int32_t> louvain(const CsrMatrix& graph, double resolution, uint64_t seed, double* q) {
  WGraph g0 = from_csr(graph);
  std::mt19937_64 rng(seed ^ 0x10c4a1ull);
  std::vector<int32_t> member((size_t)g0.n);
  std::iota(member.begin(), member.end(), 0);
  WGraph g = g0;
  for (int level = 0; level < 100; ++level) {
    std::vector<int32_t> comm((size_t)g.n);
    std::iota(comm.begin(), comm.end(), 0);
    bool moved = louvain_move(g, comm, resolution, rng);
    int32_t nc = renumber(comm);
    for (auto& m : member) m = comm[(size_t)m];
    if (!moved || nc == g.n) break;
    g = aggregate(g, comm, nc);
  }
  order_by_size(member);
  if (q) *q = quality(g0, member, resolution);
  return member;
}

std::vector<int32_t> leiden(const CsrMatrix& graph, double resolution, int n_iterations, uint64_t seed, double* q) {
  WGraph g0 = from_csr(graph);
  std::mt19937_64 rng(seed ^ 0x1e1de4ull);
  const double theta = 0.01;
  std::vector<int32_t> member((size_t)g0.n);
  std::iota(member.begin(), member.end(), 0);
  double prev_q = -1e300;
  for (int iter = 0; n_iterations < 0 || iter < n_iterations; ++iter) {
    // One full Leiden run starting from `member`.
    WGraph g = g0;
    std::vector<int32_t> part = member;  // partition of the current graph's nodes
    renumber(part);
    std::vector<int32_t> node_of((size_t)g0.n);  // original node -> current aggregate node
    std::iota(node_of.begin(), node_of.end(), 0);
    for (int level = 0; level < 100; ++level) {
      leiden_move_fast(g, part, resolution, rng);
      int32_t np = renumber(part);
      if (np == g.n) break;  // every community is a single node: done
      std::vector<int32_t> ref = leiden_refine(g, part, resolution, theta, rng);
      int32_t nr = renumber(ref);
      // Initial partition of the aggregate graph: community (in `part`) of each refined community.
      std::vector<int32_t> agg_part((size_t)nr);
      for (int64_t v = 0; v < g.n; ++v) agg_part[(size_t)ref[(size_t)v]] = part[(size_t)v];
      for (auto& x : node_of) x = ref[(size_t)x];
      g = aggregate(g, ref, nr);
      part = std::move(agg_part);
    }
    std::vector<int32_t> next((size_t)g0.n);
    for (int64_t v = 0; v < g0.n; ++v) next[(size_t)v] = part[(size_t)node_of[(size_t)v]];
    renumber(next);
    double qq = quality(g0, next, resolution);
    bool stable = qq <= prev_q + 1e-12;
    if (qq >= prev_q) {
      member = next;
      prev_q = qq;
    }
    if (n_iterations < 0 && stable) break;
  }
  order_by_size(member);
  if (q) *q = quality(g0, member, resolution);
  return member;
}

void cluster(Dataset& ds, const ClusterOptions& opt, Context& ctx) {
  auto it = ds.obsp.find(opt.graph);
  if (it == ds.obsp.end()) throw Error("cluster: obsp['" + opt.graph + "'] not found (run neighbors first)");
  const std::string key = opt.key_added.empty() ? opt.algorithm : opt.key_added;
  std::vector<int32_t> best;
  double best_q = -1e300;
  ctx.run_cpu(opt.algorithm, [&] {
    for (int s = 0; s < std::max(1, opt.n_starts); ++s) {
      double q = 0;
      uint64_t seed = ctx.seed + (uint64_t)s * 7919;
      std::vector<int32_t> lab;
      if (opt.algorithm == "leiden")
        lab = leiden(it->second, opt.resolution, opt.n_iterations, seed, &q);
      else if (opt.algorithm == "louvain")
        lab = louvain(it->second, opt.resolution, seed, &q);
      else
        throw Error("cluster: unknown algorithm '" + opt.algorithm + "'");
      if (q > best_q) {
        best_q = q;
        best = lab;
      }
    }
  });
  ds.obs.set_labels(key, best);
  ds.uns[key + "_modularity"] = {best_q};
  int32_t nc = 0;
  for (int32_t x : best) nc = std::max(nc, x + 1);
  ctx.log(opt.algorithm + ": " + std::to_string(nc) + " clusters (resolution " + std::to_string(opt.resolution) +
          ", modularity " + std::to_string(best_q) + ")");
}

}  // namespace singular
