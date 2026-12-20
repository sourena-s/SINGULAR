#include "linalg/small.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace singular {
namespace linalg {

bool cholesky(std::vector<double>& A, int n) {
  for (int j = 0; j < n; ++j) {
    double d = A[(size_t)j * n + j];
    for (int k = 0; k < j; ++k) d -= A[(size_t)j * n + k] * A[(size_t)j * n + k];
    if (!(d > 0)) return false;
    d = std::sqrt(d);
    A[(size_t)j * n + j] = d;
    for (int i = j + 1; i < n; ++i) {
      double s = A[(size_t)i * n + j];
      for (int k = 0; k < j; ++k) s -= A[(size_t)i * n + k] * A[(size_t)j * n + k];
      A[(size_t)i * n + j] = s / d;
    }
  }
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) A[(size_t)i * n + j] = 0;
  return true;
}

void lower_inverse(std::vector<double>& L, int n) {
  std::vector<double> X((size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) {
    X[(size_t)i * n + i] = 1.0 / L[(size_t)i * n + i];
    for (int j = 0; j < i; ++j) {
      double s = 0;
      for (int k = j; k < i; ++k) s += L[(size_t)i * n + k] * X[(size_t)k * n + j];
      X[(size_t)i * n + j] = -s / L[(size_t)i * n + i];
    }
  }
  L.swap(X);
}

bool invert(std::vector<double>& A, int n) {
  std::vector<double> I((size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) I[(size_t)i * n + i] = 1.0;
  for (int c = 0; c < n; ++c) {
    int piv = c;
    for (int r = c + 1; r < n; ++r)
      if (std::fabs(A[(size_t)r * n + c]) > std::fabs(A[(size_t)piv * n + c])) piv = r;
    if (std::fabs(A[(size_t)piv * n + c]) < 1e-300) return false;
    if (piv != c)
      for (int j = 0; j < n; ++j) {
        std::swap(A[(size_t)piv * n + j], A[(size_t)c * n + j]);
        std::swap(I[(size_t)piv * n + j], I[(size_t)c * n + j]);
      }
    double d = A[(size_t)c * n + c];
    for (int j = 0; j < n; ++j) {
      A[(size_t)c * n + j] /= d;
      I[(size_t)c * n + j] /= d;
    }
    for (int r = 0; r < n; ++r) {
      if (r == c) continue;
      double f = A[(size_t)r * n + c];
      if (f == 0) continue;
      for (int j = 0; j < n; ++j) {
        A[(size_t)r * n + j] -= f * A[(size_t)c * n + j];
        I[(size_t)r * n + j] -= f * I[(size_t)c * n + j];
      }
    }
  }
  A.swap(I);
  return true;
}

void sym_eig(std::vector<double> A, int n, std::vector<double>& w, std::vector<double>& V) {
  V.assign((size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) V[(size_t)i * n + i] = 1.0;
  auto a = [&](int i, int j) -> double& { return A[(size_t)i * n + j]; };
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0, diag = 0;
    for (int i = 0; i < n; ++i) {
      diag += a(i, i) * a(i, i);
      for (int j = i + 1; j < n; ++j) off += a(i, j) * a(i, j);
    }
    if (off <= 1e-30 * (diag + 1e-300)) break;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        double apq = a(p, q);
        if (std::fabs(apq) < 1e-300) continue;
        double app = a(p, p), aqq = a(q, q);
        double theta = (aqq - app) / (2 * apq);
        double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          double akp = a(k, p), akq = a(k, q);
          a(k, p) = c * akp - s * akq;
          a(k, q) = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          double apk = a(p, k), aqk = a(q, k);
          a(p, k) = c * apk - s * aqk;
          a(q, k) = s * apk + c * aqk;
        }
        for (int k = 0; k < n; ++k) {
          double vkp = V[(size_t)k * n + p], vkq = V[(size_t)k * n + q];
          V[(size_t)k * n + p] = c * vkp - s * vkq;
          V[(size_t)k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int x, int y) { return a(x, x) > a(y, y); });
  w.resize(n);
  std::vector<double> Vs((size_t)n * n);
  for (int j = 0; j < n; ++j) {
    w[j] = a(order[j], order[j]);
    for (int i = 0; i < n; ++i) Vs[(size_t)i * n + j] = V[(size_t)i * n + order[j]];
  }
  V.swap(Vs);
}

}  // namespace linalg
}  // namespace singular

#include <random>

namespace singular {
namespace linalg {

void tridiag_eig(std::vector<double> d, std::vector<double> e, int m, std::vector<double>& w, std::vector<double>& Z) {
  Z.assign((size_t)m * m, 0.0);
  for (int i = 0; i < m; ++i) Z[(size_t)i * m + i] = 1.0;
  e.resize((size_t)m, 0.0);
  e[(size_t)m - 1] = 0.0;
  for (int l = 0; l < m; ++l) {
    int iter = 0, mm;
    do {
      for (mm = l; mm < m - 1; ++mm) {
        double dd = std::fabs(d[(size_t)mm]) + std::fabs(d[(size_t)mm + 1]);
        if (std::fabs(e[(size_t)mm]) <= 1e-15 * dd) break;
      }
      if (mm != l) {
        if (iter++ == 200) break;
        double g = (d[(size_t)l + 1] - d[(size_t)l]) / (2.0 * e[(size_t)l]);
        double r = std::hypot(g, 1.0);
        g = d[(size_t)mm] - d[(size_t)l] + e[(size_t)l] / (g + (g >= 0 ? std::fabs(r) : -std::fabs(r)));
        double s = 1.0, c = 1.0, p = 0.0;
        int i;
        for (i = mm - 1; i >= l; --i) {
          double f = s * e[(size_t)i], b = c * e[(size_t)i];
          r = std::hypot(f, g);
          e[(size_t)i + 1] = r;
          if (r == 0.0) {
            d[(size_t)i + 1] -= p;
            e[(size_t)mm] = 0.0;
            break;
          }
          s = f / r;
          c = g / r;
          g = d[(size_t)i + 1] - p;
          r = (d[(size_t)i] - g) * s + 2.0 * c * b;
          p = s * r;
          d[(size_t)i + 1] = g + p;
          g = c * r - b;
          for (int k = 0; k < m; ++k) {
            double zf = Z[(size_t)k * m + i + 1];
            Z[(size_t)k * m + i + 1] = s * Z[(size_t)k * m + i] + c * zf;
            Z[(size_t)k * m + i] = c * Z[(size_t)k * m + i] - s * zf;
          }
        }
        if (r == 0.0 && i >= l) continue;
        d[(size_t)l] -= p;
        e[(size_t)l] = g;
        e[(size_t)mm] = 0.0;
      }
    } while (mm != l);
  }
  std::vector<int> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return d[(size_t)a] > d[(size_t)b]; });
  w.resize((size_t)m);
  std::vector<double> Zs((size_t)m * m);
  for (int j = 0; j < m; ++j) {
    w[(size_t)j] = d[(size_t)order[(size_t)j]];
    for (int i = 0; i < m; ++i) Zs[(size_t)i * m + j] = Z[(size_t)i * m + order[(size_t)j]];
  }
  Z.swap(Zs);
}

void lanczos_topk(int64_t N, int k, const std::function<void(const double*, double*)>& matvec, uint64_t seed,
                  std::vector<double>& w_out, std::vector<double>& U, double tol, int64_t max_dim) {
  k = (int)std::min<int64_t>(k, N);
  std::mt19937_64 rng(seed ^ 0x1a2c3e5ull);
  std::normal_distribution<double> nd;
  std::vector<std::vector<double>> V;
  std::vector<double> alpha, beta;  // beta[j] couples v_j and v_{j+1}
  std::vector<double> w((size_t)N), v((size_t)N);
  auto random_orth = [&](std::vector<double>& x) {
    for (auto& t : x) t = nd(rng);
    for (int pass = 0; pass < 2; ++pass)
      for (auto& q : V) {
        double dot = 0;
        for (int64_t i = 0; i < N; ++i) dot += q[(size_t)i] * x[(size_t)i];
        for (int64_t i = 0; i < N; ++i) x[(size_t)i] -= dot * q[(size_t)i];
      }
    double nr = 0;
    for (double t : x) nr += t * t;
    nr = std::sqrt(nr);
    for (auto& t : x) t /= nr;
  };
  random_orth(v);
  V.push_back(v);
  const int64_t cap = max_dim > 0 ? std::min<int64_t>(N, std::max<int64_t>(max_dim, k + 1)) : N;
  int64_t target = std::min<int64_t>(cap, std::max<int64_t>(2 * k + 20, k + 60));
  std::vector<double> theta, Z;
  for (;;) {
    while ((int64_t)alpha.size() < target) {
      const size_t j = alpha.size();
      matvec(V[j].data(), w.data());
      double a = 0;
      for (int64_t i = 0; i < N; ++i) a += V[j][(size_t)i] * w[(size_t)i];
      alpha.push_back(a);
      // Full reorthogonalisation (classical Gram-Schmidt, twice).
      const int64_t nv = (int64_t)V.size();
      for (int pass = 0; pass < 2; ++pass) {
        std::vector<double> h((size_t)nv, 0.0);
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < nv; ++q) {
          double s = 0;
          for (int64_t i = 0; i < N; ++i) s += V[(size_t)q][(size_t)i] * w[(size_t)i];
          h[(size_t)q] = s;
        }
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) {
          double s = 0;
          for (int64_t q = 0; q < nv; ++q) s += V[(size_t)q][(size_t)i] * h[(size_t)q];
          w[(size_t)i] -= s;
        }
      }
      double b = 0;
      for (double t : w) b += t * t;
      b = std::sqrt(b);
      if ((int64_t)V.size() >= N) {
        beta.push_back(0.0);
        break;
      }
      if (b < 1e-12 * std::max(1.0, std::fabs(alpha[0]))) {  // invariant subspace: restart
        beta.push_back(0.0);
        random_orth(v);
      } else {
        beta.push_back(b);
        for (int64_t i = 0; i < N; ++i) v[(size_t)i] = w[(size_t)i] / b;
      }
      V.push_back(v);
    }
    const int m = (int)alpha.size();
    std::vector<double> e(beta.begin(), beta.begin() + std::max(0, m - 1));
    tridiag_eig(alpha, e, m, theta, Z);
    const double bm = beta.empty() ? 0.0 : beta[(size_t)m - 1];
    bool ok = true;
    for (int i = 0; i < std::min(k, m); ++i)
      if (std::fabs(bm * Z[(size_t)(m - 1) * m + i]) > tol * std::max(std::fabs(theta[0]), 1e-300)) ok = false;
    if (ok || m >= cap) break;
    target = std::min<int64_t>(cap, m + std::max(k, 40));
  }
  const int m = (int)alpha.size();
  w_out.assign(theta.begin(), theta.begin() + k);
  U.assign((size_t)(N * k), 0.0);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < N; ++i)
    for (int c = 0; c < k; ++c) {
      double s = 0;
      for (int q = 0; q < m; ++q) s += V[(size_t)q][(size_t)i] * Z[(size_t)q * m + c];
      U[(size_t)(i * k + c)] = s;
    }
}

}  // namespace linalg
}  // namespace singular
