#pragma once
// Expert-granular residency of file-mapped expert banks (--moe-mapped-experts).
//
// The page cache evicts 4 KiB pages one by one, so under a memory cap a hot set of mapped experts decays into experts
// with holes, and every later miss becomes many small reads (measured on Qwen3.8-Flash-Next: 41 KiB requests, 8k IOPS,
// ~320 MB/s from an NVMe that streams GB/s). This keeps the mapped experts' resident bytes under a budget the kernel
// never has to enforce: each routed expert range is queued whole (MADV_WILLNEED) and moved to the front of an LRU, and
// the coldest whole ranges are dropped (MADV_PAGEOUT) once the budget is exceeded. Misses then read one contiguous
// range per expert role. Only ranges inside registered mapped banks are tracked: anonymous banks (layers copied into
// RAM) are never dropped.
//
// Dropping a range takes two calls: MADV_DONTNEED unmaps it from this process, then POSIX_FADV_DONTNEED drops the now
// unmapped pages from the page cache. (MADV_PAGEOUT alone does not work: it reclaims only pages mapped in this
// process's page tables, and pages that MADV_WILLNEED read ahead are cached but not mapped.)

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace freetoken::cpu_moe {

class MappedLru {
 public:
  static MappedLru& get() {
    static MappedLru inst;
    return inst;
  }

  // A file-mapped bank [p, p + n): its ranges become tracked; readahead on faults is turned off (MADV_RANDOM), since
  // every range is read whole on purpose and fault read-around would pull in neighbours the LRU does not account.
  // `fd` is open on the bank's file and `file_off` is the file offset of byte p; the LRU drops ranges through it.
  void register_bank(uintptr_t p, size_t n, int fd, int64_t file_off) {
    std::lock_guard<std::mutex> lk(mu_);
    banks_.push_back({p, p + n, fd, file_off});
    enabled_.store(budget_ > 0, std::memory_order_release);
    const uintptr_t a = p & ~(page() - 1);
    (void)madvise(reinterpret_cast<void*>(a), p + n - a, MADV_RANDOM);
  }

  void set_budget(int64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    budget_ = bytes;
    enabled_.store(!banks_.empty() && budget_ > 0, std::memory_order_release);
    evict_locked(0);
  }

  bool enabled() const { return enabled_.load(std::memory_order_acquire); }

  // One routed expert role's rows [p, p + n): queue its reads and mark it most recently used.
  void touch(const void* p, size_t n) {
    if (!enabled()) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    const uintptr_t a = lo & ~(page() - 1);
    const uintptr_t b = (lo + n + page() - 1) & ~(page() - 1);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!tracked_locked(lo)) return;
      auto it = map_.find(a);
      if (it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        if (it->second->second < (b - a)) {
          bytes_ += static_cast<int64_t>((b - a) - it->second->second);
          it->second->second = b - a;
          evict_locked(a);
          queue(a, b, nullptr);
          return;
        }
      } else {
        lru_.emplace_front(a, b - a);
        map_.emplace(a, lru_.begin());
        bytes_ += static_cast<int64_t>(b - a);
        ++misses_;
        evict_locked(a);
        queue(a, b, nullptr);
        return;
      }
    }
    // a hit the kernel trimmed anyway (other page cache in the cgroup pushed it out): re-queue only the windows with
    // holes, so the faults that follow wait on whole-window reads instead of reading single pages
    thread_local std::vector<unsigned char> vec;
    vec.resize((b - a) / page());
    if (mincore(reinterpret_cast<void*>(a), b - a, vec.data()) != 0) return;
    if (std::all_of(vec.begin(), vec.end(), [](unsigned char v) { return (v & 1) != 0; })) return;
    ++repairs_;
    queue(a, b, vec.data());
  }

  // touch() for rows[i] of a bank with the given row bytes (prefill copies)
  void touch_rows(uintptr_t base, int64_t row_bytes, const int64_t* rows, int64_t n) {
    for (int64_t i = 0; i < n; ++i) touch(reinterpret_cast<const void*>(base + rows[i] * row_bytes), static_cast<size_t>(row_bytes));
  }

  std::vector<int64_t> stats() {
    std::lock_guard<std::mutex> lk(mu_);
    return {hits_, misses_, evictions_, bytes_, budget_, static_cast<int64_t>(lru_.size()), repairs_.load()};
  }

 private:
  static uintptr_t page() {
    static const uintptr_t pg = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    return pg;
  }

  // The kernel caps one MADV_WILLNEED at the device's readahead window (force_page_cache_ra: max(io_pages, ra_pages),
  // 128 KiB on common NVMe), so the range is queued window by window; each call returns once its reads are submitted.
  // With `resident` (mincore of [a, b)), windows already fully cached are skipped.
  static void queue(uintptr_t a, uintptr_t b, const unsigned char* resident) {
    const uintptr_t pages_per_chunk = kWillneedChunk / page();
    for (uintptr_t c = a; c < b; c += kWillneedChunk) {
      const uintptr_t n = std::min<uintptr_t>(kWillneedChunk, b - c);
      if (resident != nullptr) {
        const unsigned char* v = resident + (c - a) / page();
        if (std::all_of(v, v + std::min<uintptr_t>(pages_per_chunk, n / page()), [](unsigned char x) { return (x & 1) != 0; })) continue;
      }
      (void)madvise(reinterpret_cast<void*>(c), n, MADV_WILLNEED);
    }
  }

  struct Bank {
    uintptr_t lo, hi;
    int fd;
    int64_t file_off;  // of lo
  };

  bool tracked_locked(uintptr_t p) const { return bank_of(p) != nullptr; }

  // the bank whose bytes (or, for a range start rounded down to a page, whose first page) contain p
  const Bank* bank_of(uintptr_t p) const {
    for (const auto& b : banks_)
      if (p >= (b.lo & ~(page() - 1)) && p < b.hi) return &b;
    return nullptr;
  }

  void drop(uintptr_t a, size_t n) const {
    (void)madvise(reinterpret_cast<void*>(a), n, MADV_DONTNEED);
    if (const Bank* b = bank_of(a)) {
      const int64_t off = b->file_off - static_cast<int64_t>(b->lo - a);
      (void)posix_fadvise(b->fd, std::max<int64_t>(0, off), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
    }
  }

  // drop the coldest ranges until under budget; never the range just added (keep)
  void evict_locked(uintptr_t keep) {
    while (bytes_ > budget_ && !lru_.empty()) {
      const auto [a, n] = lru_.back();
      if (a == keep) break;
      drop(a, n);
      bytes_ -= static_cast<int64_t>(n);
      map_.erase(a);
      lru_.pop_back();
      ++evictions_;
    }
  }

  static constexpr uintptr_t kWillneedChunk = 128 << 10;
  std::atomic<bool> enabled_{false};
  std::mutex mu_;
  std::vector<Bank> banks_;
  std::list<std::pair<uintptr_t, size_t>> lru_;
  std::unordered_map<uintptr_t, std::list<std::pair<uintptr_t, size_t>>::iterator> map_;
  int64_t bytes_ = 0, budget_ = 0, hits_ = 0, misses_ = 0, evictions_ = 0;
  std::atomic<int64_t> repairs_{0};
};

}  // namespace freetoken::cpu_moe
