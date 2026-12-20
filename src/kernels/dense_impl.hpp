#pragma once
// Dense per-gene kernels: regress_out + scale (ScaleData), and analytic Pearson
// residuals (Lause et al. 2021; scanpy's normalize_pearson_residuals and
// highly_variable_genes(flavor="pearson_residuals")).
#include <algorithm>
#include <cmath>

#include "backend.hpp"
#include "kernels/common.hpp"

namespace singular {
namespace kern {

template <class Exec>
void regress_scale(Exec& ex, float* Y_host, int64_t n, int64_t g, const float* design_host, int p,
                   const backend::ScaleParams& sp, float* mean_out, float* sd_out) {
  DBuf<float, Exec> Yb(ex, Y_host, (size_t)(n * g));
  float* Y = Yb.get();
  if (p > 0) {
    DBuf<float, Exec> X(ex, design_host, (size_t)n * p), XtX(ex, (size_t)p * p), XtY(ex, (size_t)p * g),
        Bc(ex, (size_t)p * g), Inv(ex, (size_t)p * p);
    ex.gemm(true, false, p, p, n, 1.f, X.get(), p, X.get(), p, 0.f, XtX.get(), p);
    std::vector<float> h = XtX.to_host();
    std::vector<double> A(h.begin(), h.end());
    if (!linalg::invert(A, p)) throw Error("regress_out: singular design matrix");
    std::vector<float> invf(A.begin(), A.end());
    Inv.upload(invf);
    ex.gemm(true, false, p, g, n, 1.f, X.get(), p, Y, g, 0.f, XtY.get(), g);
    ex.gemm(false, false, p, g, p, 1.f, Inv.get(), p, XtY.get(), g, 0.f, Bc.get(), g);
    ex.gemm(false, false, n, g, p, -1.f, X.get(), p, Bc.get(), g, 1.f, Y, g);
  }
  DBuf<float, Exec> mean(ex, (size_t)g), sd(ex, (size_t)g);
  float* mu = mean.get();
  float* sdv = sd.get();
  column_moments(ex, Y, n, g, mu, sdv);
  const bool center = sp.center, scale = sp.scale, lower = sp.clip_lower;
  const float mx = sp.max_value;
  ex.for_each(n * g, [=] SG_HD(int64_t i) {
    const int64_t j = i % g;
    float v = Y[i];
    if (center) v -= mu[j];
    if (scale) {
      float s = sdv[j];
      v /= (s > 0.f ? s : 1.f);
    }
    if (mx > 0.f) {
      if (v > mx) v = mx;
      if (lower && v < -mx) v = -mx;
    }
    Y[i] = v;
  });
  Yb.download(Y_host, (size_t)(n * g));
  mean.download(mean_out, (size_t)g);
  sd.download(sd_out, (size_t)g);
}

// Device copy of a CSR matrix (genes x cells for the Pearson kernels).
template <class Exec>
struct DCsr {
  DBuf<int64_t, Exec> indptr;
  DBuf<int32_t, Exec> indices;
  DBuf<float, Exec> data;
  DCsr(Exec& ex, const CsrMatrix& m) : indptr(ex, m.indptr), indices(ex, m.indices), data(ex, m.data) {}
};

template <class Exec>
void pearson_residual_var(Exec& ex, const CsrMatrix& gc, const double* cell_tot_h, const double* gene_tot_h,
                          double total, double theta, double clip, double* var_out) {
  const int64_t G = gc.nrows, n = gc.ncols;
  DCsr<Exec> M(ex, gc);
  DBuf<double, Exec> ct(ex, cell_tot_h, (size_t)n), gt(ex, gene_tot_h, (size_t)G), out(ex, (size_t)G);
  const int64_t* ip = M.indptr.get();
  const int32_t* ix = M.indices.get();
  const float* dv = M.data.get();
  const double* ctd = ct.get();
  const double* gtd = gt.get();
  double* o = out.get();
  const float th = (float)theta, cl = (float)clip;
  const double tot = total;
  ex.for_each_dyn(G, [=] SG_HD(int64_t g) {
    const float pg = (float)(gtd[g] / tot);
    if (!(pg > 0.f)) {
      o[g] = 0.0;
      return;
    }
    int64_t p = ip[g];
    const int64_t e = ip[g + 1];
    double s = 0, ss = 0;
    for (int64_t c = 0; c < n; ++c) {
      const float mu = (float)ctd[c] * pg;
      float x = 0.f;
      if (p < e && ix[p] == c) {
        x = dv[p];
        ++p;
      }
      float r = (x - mu) / sqrtf(mu + mu * mu / th);
      r = clampf(r, -cl, cl);
      s += r;
      ss += (double)r * r;
    }
    const double m = s / (double)n;
    o[g] = ss / (double)n - m * m;
  });
  out.download(var_out, (size_t)G);
}

template <class Exec>
void pearson_residuals(Exec& ex, const CsrMatrix& gc, const std::vector<int64_t>& genes, const double* cell_tot_h,
                       const double* gene_tot_h, double total, double theta, double clip, float* out_h) {
  const int64_t n = gc.ncols, Gs = (int64_t)genes.size();
  DCsr<Exec> M(ex, gc);
  DBuf<int64_t, Exec> gsel(ex, genes);
  DBuf<double, Exec> ct(ex, cell_tot_h, (size_t)n), gt(ex, gene_tot_h, (size_t)gc.nrows);
  DBuf<float, Exec> out(ex, (size_t)(n * Gs));
  const int64_t* ip = M.indptr.get();
  const int32_t* ix = M.indices.get();
  const float* dv = M.data.get();
  const int64_t* gs = gsel.get();
  const double* ctd = ct.get();
  const double* gtd = gt.get();
  float* o = out.get();
  const float th = (float)theta, cl = (float)clip;
  const double tot = total;
  ex.for_each_dyn(Gs, [=] SG_HD(int64_t j) {
    const int64_t g = gs[j];
    const float pg = (float)(gtd[g] / tot);
    int64_t p = ip[g];
    const int64_t e = ip[g + 1];
    for (int64_t c = 0; c < n; ++c) {
      const float mu = (float)ctd[c] * pg;
      float x = 0.f;
      if (p < e && ix[p] == c) {
        x = dv[p];
        ++p;
      }
      float r = mu > 0.f ? (x - mu) / sqrtf(mu + mu * mu / th) : 0.f;
      o[c * Gs + j] = clampf(r, -cl, cl);
    }
  });
  out.download(out_h, (size_t)(n * Gs));
}

}  // namespace kern
}  // namespace singular
