#pragma once
// Owning buffer in the memory space of an execution policy (host for CpuExec, device for CudaExec).
#include <cstddef>
#include <utility>
#include <vector>

namespace singular {

template <class T, class Exec>
class DBuf {
 public:
  DBuf() = default;
  DBuf(Exec& ex, size_t n) : ex_(&ex), n_(n) { p_ = static_cast<T*>(ex.alloc_bytes(n * sizeof(T))); }
  DBuf(Exec& ex, const std::vector<T>& host) : DBuf(ex, host.size()) { upload(host.data(), host.size()); }
  DBuf(Exec& ex, const T* host, size_t n) : DBuf(ex, n) { upload(host, n); }
  ~DBuf() { release(); }
  DBuf(const DBuf&) = delete;
  DBuf& operator=(const DBuf&) = delete;
  DBuf(DBuf&& o) noexcept : ex_(o.ex_), p_(o.p_), n_(o.n_) {
    o.p_ = nullptr;
    o.n_ = 0;
  }
  DBuf& operator=(DBuf&& o) noexcept {
    if (this != &o) {
      release();
      ex_ = o.ex_;
      p_ = o.p_;
      n_ = o.n_;
      o.p_ = nullptr;
      o.n_ = 0;
    }
    return *this;
  }

  T* get() const { return p_; }
  size_t size() const { return n_; }
  void upload(const T* h, size_t cnt) { ex_->h2d(p_, h, cnt * sizeof(T)); }
  void upload(const std::vector<T>& h) { upload(h.data(), h.size()); }
  void download(T* h, size_t cnt) const { ex_->d2h(h, p_, cnt * sizeof(T)); }
  std::vector<T> to_host() const {
    std::vector<T> h(n_);
    download(h.data(), n_);
    return h;
  }
  void zero() { ex_->zero(p_, n_ * sizeof(T)); }

 private:
  void release() {
    if (p_ && ex_) ex_->free_bytes(p_);
    p_ = nullptr;
  }
  Exec* ex_ = nullptr;
  T* p_ = nullptr;
  size_t n_ = 0;
};

}  // namespace singular
