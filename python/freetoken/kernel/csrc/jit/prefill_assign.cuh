// Added by William Martin (2026) for ruskinfer (Apache-2.0).
// One launch per MoE layer of a short prompt: which of its experts are cached, which the CPU computes, which are fetched and
// into which slots, and every route rewritten to match. ensure_experts_prefill in moe/offload_kernels.py describes the rules
// and implements them with tensor ops too; both give the same result (tests/moe/test_prefill_assign.py).
#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

struct PrefillAssignParams {
    int32_t* ids;            // [routes] in: experts; out: slots, -1 for a CPU route (0 with clamp)
    const float* weights;    // [routes], or null: no CPU share
    float* gpu_weights;      // [routes]
    int32_t* cpu_ids;        // [routes]
    int32_t* slot_row;       // [num_experts] this layer's row of slot_for_id
    int32_t* slot_for_id;    // [layers * num_experts]
    int32_t* id_of_slot;     // [num_slots]
    int64_t* usage;          // [num_slots]
    int64_t* step;
    int32_t* evict_slots;    // [>= num_experts]
    int32_t* src_indices;    // [>= num_experts]
    int64_t* num_indices;
    float* popularity;       // [num_experts], or null
    const int32_t* early_experts;  // [num_early] fetched ahead of this layer
    const int32_t* early_slots;    // [num_early]
    int64_t routes, tokens, layer, num_experts, num_slots, position, num_early;
    int64_t expert_cost, token_cost, gpu_cost;  // in 1/1024 of one expert's fetch
    int64_t reserved;        // usage of the slots no eviction may take
    int64_t clamp;
};

// kExperts: shared-memory room, at least num_experts
template <int kExperts>
__global__ void prefill_assign_kernel(const PrefillAssignParams p) {
    __shared__ int tokens[kExperts];
    __shared__ int slot[kExperts];      // where the GPU finds the expert, or -1
    __shared__ int state[kExperts];     // 0 not routed or cached, 1 fetched, 2 on the CPU
    __shared__ int fetched[kExperts];   // the fetched experts in id order
    __shared__ int before[kThreads];    // per thread: slots older than the cut; then the slots it takes
    __shared__ int equal[kThreads];     // per thread: slots exactly at the cut
    __shared__ int missing, fetches, below;
    __shared__ unsigned long long best;

    const int t = threadIdx.x;
    const int E = static_cast<int>(p.num_experts);
    const int64_t hold = p.reserved * 2;  // this layer's hits while the victims are picked

    for (int e = t; e < E; e += kThreads) {
        tokens[e] = 0;
        slot[e] = p.slot_row[e];
        state[e] = 0;
    }
    if (t == 0) missing = fetches = 0, best = ~0ull;
    __syncthreads();
    for (int64_t r = t; r < p.routes; r += kThreads) atomicAdd(&tokens[p.ids[r]], 1);
    for (int64_t i = t; i < p.num_early; i += kThreads) slot[p.early_experts[i]] = p.early_slots[i];
    __syncthreads();
    if (p.popularity != nullptr)
        for (int e = t; e < E; e += kThreads)
            p.popularity[e] = p.popularity[e] * 0.9f + static_cast<float>(tokens[e]) / static_cast<float>(p.tokens);
    int mine = 0;
    for (int e = t; e < E; e += kThreads)
        if (tokens[e] > 0 && slot[e] < 0) state[e] = 1, ++mine;
    if (mine) atomicAdd(&missing, mine);
    __syncthreads();

    // The CPU takes the missing experts with the fewest tokens (ties to the lower id), as many as finish soonest.
    if (p.weights != nullptr) {
        const auto key = [&](int e) { return static_cast<int64_t>(tokens[e]) * kExperts + e; };
        for (int e = t; e < E; e += kThreads) {
            if (state[e] == 0) continue;
            int64_t cost = 0;
            int rank = 0;  // experts the CPU has if e is its last
            for (int f = 0; f < E; ++f) {
                if (state[f] == 0 || key(f) > key(e)) continue;
                cost += p.expert_cost + p.token_cost * (tokens[f] - 1);
                ++rank;
            }
            const int64_t rest = (static_cast<int64_t>(missing) - rank) * 1024 + p.gpu_cost;
            const int64_t slower = cost > rest ? cost : rest;
            atomicMin(&best, static_cast<unsigned long long>(slower) << 16 | static_cast<unsigned long long>(rank));
        }
        __syncthreads();
        const bool worth = static_cast<int64_t>(best >> 16) < static_cast<int64_t>(missing) * 1024 + p.gpu_cost;
        const int take = worth && missing > 0 ? static_cast<int>(best & 0xffff) : 0;
        for (int e = t; e < E; e += kThreads) {
            if (state[e] == 0) continue;
            int rank = 0;
            for (int f = 0; f < E; ++f) rank += state[f] != 0 && key(f) < key(e);
            fetched[e] = rank < take ? 2 : 1;
        }
        __syncthreads();
        for (int e = t; e < E; e += kThreads)
            if (state[e] != 0) state[e] = fetched[e];
        __syncthreads();
    }
    mine = 0;
    for (int e = t; e < E; e += kThreads) {
        if (state[e] != 1) continue;
        int at = 0;
        for (int f = 0; f < e; ++f) at += state[f] == 1;
        fetched[at] = e;
        ++mine;
    }
    if (mine) atomicAdd(&fetches, mine);

    // A hit becomes as recent as the step before this prompt, and is no victim now.
    const int64_t step = *p.step + 1;
    const int64_t first = step - p.position;
    __syncthreads();
    for (int e = t; e < E; e += kThreads) {
        if (tokens[e] == 0 || p.slot_row[e] < 0) continue;
        const int s = p.slot_row[e];
        if (p.usage[s] < p.reserved) p.usage[s] = hold + (p.usage[s] > first - 1 ? p.usage[s] : first - 1);
    }
    __syncthreads();

    // Victims: the `fetches` slots with the lowest age, ties to the lowest slot. Empty slots have age 0 and those this
    // prompt filled age 1; the others were last used in step 1 or later.
    const volatile int64_t* usage = p.usage;
    const int64_t s0 = p.num_slots * t / kThreads, s1 = p.num_slots * (t + 1) / kThreads;
    const auto age = [&](int64_t s) -> int64_t {
        const int64_t u = usage[s];
        return u >= p.reserved ? INT64_MAX : u == 0 ? 0 : u >= first ? 1 : u + 1;
    };
    int64_t lo = 0, hi = step;  // the cut: the lowest age with at least `fetches` slots at or below it
    bool probe_one = true;  // usually enough after the first layer
    while (lo < hi) {
        const int64_t mid = probe_one && hi > 1 ? 1 : (lo + hi) / 2;
        probe_one = false;
        if (t == 0) below = 0;
        __syncthreads();
        int n = 0;
        for (int64_t s = s0; s < s1; ++s) n += age(s) <= mid;
        if (n) atomicAdd(&below, n);
        __syncthreads();
        if (below >= fetches) hi = mid; else lo = mid + 1;
        __syncthreads();
    }
    int older = 0, at_cut = 0;
    for (int64_t s = s0; s < s1; ++s) {
        const int64_t a = age(s);
        older += a < lo;
        at_cut += a == lo;
    }
    before[t] = older;
    equal[t] = at_cut;
    __syncthreads();
    int all_older = 0, equal_at = 0, older_at = 0;
    for (int i = 0; i < kThreads; ++i) {
        all_older += before[i];
        if (i < t) older_at += before[i], equal_at += equal[i];
    }
    const int equal_room = fetches - all_older;  // slots at the cut that are taken, the lowest ones
    int out = older_at + (equal_at < equal_room ? equal_at : equal_room);
    __syncthreads();
    for (int64_t s = s0; s < s1; ++s) {
        const int64_t a = age(s);
        if (a > lo || (a == lo && equal_at++ >= equal_room)) continue;
        p.evict_slots[out++] = static_cast<int32_t>(s);
    }
    __syncthreads();
    const volatile int32_t* victims = p.evict_slots;
    for (int i = t; i < fetches; i += kThreads) {
        const int old = p.id_of_slot[victims[i]];
        if (old >= 0) p.slot_for_id[old] = -1;
    }
    __syncthreads();
    for (int i = t; i < fetches; i += kThreads) {
        const int s = victims[i], e = fetched[i];
        p.src_indices[i] = e;
        p.id_of_slot[s] = static_cast<int32_t>(p.layer * p.num_experts + e);
        p.usage[s] = step;
        p.slot_row[e] = s;
        slot[e] = s;
    }
    __syncthreads();
    for (int64_t s = s0; s < s1; ++s)
        if (usage[s] >= hold) p.usage[s] = usage[s] - hold;
    if (t == 0) {
        *p.step = step;
        *p.num_indices = fetches;
    }
    for (int64_t r = t; r < p.routes; r += kThreads) {
        const int e = p.ids[r];
        const bool cpu = state[e] == 2;
        p.ids[r] = cpu ? (p.clamp ? 0 : -1) : slot[e];
        if (p.weights != nullptr) {
            p.gpu_weights[r] = cpu ? 0.0f : p.weights[r];
            p.cpu_ids[r] = cpu ? e : -1;
        }
    }
}

}  // namespace

template <int kExperts>
struct PrefillAssign {
    // `params`: a CPU int64 tensor with the fields of PrefillAssignParams in order; `device` names the GPU
    static void run(tvm::ffi::TensorView params, tvm::ffi::TensorView device) {
        using namespace host;
        auto cpu = SymbolicDevice{};
        auto gpu = SymbolicDevice{};
        auto fields = SymbolicSize{"fields"};
        auto dtype = SymbolicDType{};
        auto any = SymbolicDType{};
        TensorMatcher({fields}).with_dtype<int64_t>(dtype).with_device<kDLCPU>(cpu).verify(params);
        TensorMatcher({1}).with_dtype<int64_t>(any).with_device<kDLCUDA, kDLROCM>(gpu).verify(device);
        static_assert(sizeof(PrefillAssignParams) == 27 * sizeof(int64_t));
        RuntimeCheck(fields.unwrap() == 27, "prefill_assign expects 27 fields");
        const auto p = *static_cast<const PrefillAssignParams*>(params.data_ptr());
        LaunchKernel(1, kThreads, gpu.unwrap())(prefill_assign_kernel<kExperts>, p);
    }
};
