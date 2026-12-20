#pragma once
// Small dense linear algebra in double precision on the host (k x k systems inside
// PCA, Harmony and regression). Row-major storage.
#include <cstdint>
#include <functional>
#include <vector>

namespace singular {
namespace linalg {

// In-place lower Cholesky factor (A = L L^T); upper triangle zeroed. False if not SPD.
bool cholesky(std::vector<double>& A, int n);
// Inverse of a lower-triangular matrix (in place).
void lower_inverse(std::vector<double>& L, int n);
// Inverse of a general matrix via Gauss-Jordan with partial pivoting. False if singular.
bool invert(std::vector<double>& A, int n);
// Symmetric eigen-decomposition (cyclic Jacobi). Eigenvalues descending; V columns are eigenvectors.
void sym_eig(std::vector<double> A, int n, std::vector<double>& w, std::vector<double>& V);
// Eigen-decomposition of a symmetric tridiagonal matrix (diagonal d, off-diagonal e[0..m-2]),
// implicit QL. Eigenvalues descending; Z (m x m, row-major) columns are eigenvectors.
void tridiag_eig(std::vector<double> d, std::vector<double> e, int m, std::vector<double>& w, std::vector<double>& Z);
// Top-k eigenpairs of a symmetric positive semi-definite operator of dimension N given by
// matvec(x, y): y = A x. Lanczos with full reorthogonalisation, extended until the top k
// Ritz pairs converge (relative residual < tol). U is N x k row-major.
void lanczos_topk(int64_t N, int k, const std::function<void(const double*, double*)>& matvec, uint64_t seed,
                  std::vector<double>& w, std::vector<double>& U, double tol = 1e-9, int64_t max_dim = 0);

}  // namespace linalg
}  // namespace singular
