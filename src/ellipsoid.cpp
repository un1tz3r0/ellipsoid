// ellipsoid: text in, oriented Gaussian out. Standard library only.
//
//   g++-14 -std=c++23 -O3 -march=native -ffast-math -fno-finite-math-only -pthread ellipsoid.cpp -o ellipsoid
//
//   ellipsoid check                                  verify every gradient against finite differences
//   ellipsoid train  corpus.txt model.bin [options]  passages in corpus.txt are separated by blank lines
//   ellipsoid eval   heldout.txt model.bin
//   ellipsoid index  corpus.txt model.bin index.bin
//   ellipsoid search model.bin index.bin "query"
//
// train and eval also accept a .tsv of labeled ambiguity from make_pairs.py. Add -DAXES=0 for a diagonal-only build.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <print>
#include <queue>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rv = std::views;

constexpr int Dim = 64;        // dimensions of the latent space
#ifndef AXES
#define AXES 4
#endif
constexpr int Axes = AXES;     // learned directions per embedding, on top of the diagonal
constexpr int MaxTokens = 64;  // context length

struct Config {
    int vocab = 8192, width = 192, layers = 2, heads = 6, pool_heads = 4;
    int hidden() const { return width * 8 / 3; }
};

// ───────────────────────────── threads ─────────────────────────────

class Pool {
    std::mutex mutex;
    std::condition_variable_any wake;
    std::condition_variable done;
    const std::function<void(int)>* job = nullptr;
    std::atomic<int> next = 0;
    int count = 0, active = 0;
    std::uint64_t round = 0;
    std::vector<std::jthread> workers;

    void drain() { for (int i; (i = next.fetch_add(1)) < count;) (*job)(i); }

    void work(std::stop_token stop) {
        for (std::uint64_t seen = 0;;) {
            std::unique_lock lock(mutex);
            if (!wake.wait(lock, stop, [&] { return round != seen; })) return;
            seen = round;
            lock.unlock();
            drain();
            lock.lock();
            if (--active == 0) done.notify_one();
        }
    }

public:
    explicit Pool(int threads) {
        for (int i = 1; i < threads; ++i) workers.emplace_back([this](std::stop_token s) { work(s); });
    }
    int size() const { return int(workers.size()) + 1; }

    void run(int n, const std::function<void(int)>& f) {
        {
            std::lock_guard lock(mutex);
            job = &f, count = n, next = 0, active = int(workers.size()), ++round;
        }
        wake.notify_all();
        drain();
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return active == 0; });
    }
};

// ───────────────────────────── kernels ─────────────────────────────

#if defined(__AVX512F__)
constexpr int VectorBytes = 64, TileRows = 14;
#elif defined(__AVX__)
constexpr int VectorBytes = 32, TileRows = 6;
#else
constexpr int VectorBytes = 16, TileRows = 6;
#endif

template <class T> struct Simd {
    typedef T type __attribute__((vector_size(VectorBytes)));
    static constexpr int lanes = VectorBytes / sizeof(T);
};
template <class T> constexpr int TileCols = 2 * Simd<T>::lanes;

template <class T> struct Strided {
    const T* data;
    int row_step, col_step = 1;
    Strided t() const { return {data, col_step, row_step}; }
    T operator[](int i, int j) const { return data[std::ptrdiff_t(i) * row_step + std::ptrdiff_t(j) * col_step]; }
};

template <class T> void multiply_tile(int depth, const T* a, const T* b, T* out) {
    using V = Simd<T>::type;
    V sum[TileRows][2]{};
    for (int p = 0; p < depth; ++p, a += TileRows, b += TileCols<T>) {
        V lo, hi;
        std::memcpy(&lo, b, sizeof lo);
        std::memcpy(&hi, b + Simd<T>::lanes, sizeof hi);
#pragma GCC unroll 16
        for (int i = 0; i < TileRows; ++i) sum[i][0] += a[i] * lo, sum[i][1] += a[i] * hi;
    }
    std::memcpy(out, sum, sizeof sum);
}

// c[m×n] += a[m×k] · b[k×n]. Packing makes transposes free, so this is the only matrix product we need.
template <class T> void multiply(int m, int n, int k, Strided<T> a, Strided<T> b, T* c, int c_step) {
    constexpr int NR = TileCols<T>, Depth = 256;
    thread_local std::vector<T> pack_a, pack_b;
    const int panels = (n + NR - 1) / NR;
    for (int p0 = 0; p0 < k; p0 += Depth) {
        const int depth = std::min(Depth, k - p0);
        pack_a.resize(std::size_t(depth) * TileRows);
        pack_b.resize(std::size_t(depth) * NR * panels);
        for (int q = 0; q < panels; ++q)
            for (int p = 0; p < depth; ++p)
                for (int j = 0; j < NR; ++j)
                    pack_b[(std::size_t(q) * depth + p) * NR + j] = q * NR + j < n ? b[p0 + p, q * NR + j] : T(0);
        for (int i0 = 0; i0 < m; i0 += TileRows) {
            const int rows = std::min(TileRows, m - i0);
            for (int p = 0; p < depth; ++p)
                for (int i = 0; i < TileRows; ++i) pack_a[p * TileRows + i] = i < rows ? a[i0 + i, p0 + p] : T(0);
            for (int q = 0; q < panels; ++q) {
                alignas(64) T tile[TileRows * NR];
                multiply_tile(depth, pack_a.data(), &pack_b[std::size_t(q) * depth * NR], tile);
                const int cols = std::min(NR, n - q * NR);
                for (int i = 0; i < rows; ++i) {
                    T* row = c + std::ptrdiff_t(i0 + i) * c_step + q * NR;
                    for (int j = 0; j < cols; ++j) row[j] += tile[i * NR + j];
                }
            }
        }
    }
}

template <class T> T dot(const T* a, const T* b, int n) {
    T sum = 0;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

template <class T> void add_scaled(T* y, T s, const T* x, int n) {
    for (int i = 0; i < n; ++i) y[i] += s * x[i];
}

// Branch-free so loops over it vectorize; relative error below 5e-7 in float.
template <class T> T fast_exp(T x) {
    if constexpr (std::same_as<T, float>) {
        x = std::min(std::max(x, -87.f), 88.f);
        const float n = std::floor(x * 1.44269504f + .5f);
        const float r = x - n * .693147181f;
        const float p = 1.f + r * (1.f + r * (.5f + r * (.166666667f + r * (4.16666667e-2f + r * (8.33333333e-3f + r * 1.38888889e-3f)))));
        return p * std::bit_cast<float>((int(n) + 127) << 23);
    } else return std::exp(x);
}
template <class T> T sigmoid(T x) { return 1 / (1 + fast_exp(-x)); }
template <class T> T softplus(T x) { return std::max(x, T(0)) + std::log1p(std::exp(-std::abs(x))); }

// ───────────────────────────── autodiff ─────────────────────────────

template <class T> struct Mat {
    T* value;
    T* grad;
    int rows, cols;
    T* v(int i) const { return value + std::ptrdiff_t(i) * cols; }
    T* g(int i) const { return grad + std::ptrdiff_t(i) * cols; }
    std::size_t size() const { return std::size_t(rows) * cols; }
};

// Operations run eagerly and leave a closure behind; backward() replays the closures in reverse.
// With recording off, for inference, there are no closures and no gradient storage.
template <class T> class Tape {
    struct Block { std::unique_ptr<T[]> data; std::size_t size; };
    std::vector<Block> blocks;
    std::size_t used = 0;
    std::vector<std::function<void()>> steps;

public:
    bool recording = true;

    T* alloc(std::size_t n) {
        n = (n + 15) & ~std::size_t(15);
        if (blocks.empty() || used + n > blocks.back().size) {
            const std::size_t size = std::max<std::size_t>(n, 1 << 20);
            blocks.push_back({std::make_unique_for_overwrite<T[]>(size), size});
            used = 0;
        }
        T* p = blocks.back().data.get() + std::exchange(used, used + n);
        std::fill_n(p, n, T(0));
        return p;
    }
    Mat<T> mat(int rows, int cols) {
        const std::size_t n = std::size_t(rows) * cols;
        T* value = alloc(n);
        return {value, recording ? alloc(n) : nullptr, rows, cols};
    }
    template <class F> void on_backward(F&& f) { if (recording) steps.emplace_back(std::forward<F>(f)); }
    void backward() { for (auto& step : steps | rv::reverse) step(); }
    void clear() {
        steps.clear();
        used = 0;
        if (blocks.size() > 1) {  // settle into one block large enough for the whole graph
            std::size_t total = 0;
            for (auto& b : blocks) total += b.size;
            blocks.clear();
            blocks.push_back({std::make_unique_for_overwrite<T[]>(total), total});
        }
    }
};

// A batch is ragged: all sequences laid end to end, with ends[i-1]..ends[i] marking sequence i.
// Position-wise operations never notice, and there is no padding to mask or to pay for.
struct Ragged {
    std::span<const int> ids, ends;
    int count() const { return int(ends.size()); }
    int begin(int i) const { return i ? ends[i - 1] : 0; }
};

namespace op {

template <class T> Mat<T> embed(Tape<T>& tape, Mat<T> table, std::span<const int> ids) {
    auto y = tape.mat(int(ids.size()), table.cols);
    for (int i = 0; i < y.rows; ++i) std::copy_n(table.v(ids[i]), y.cols, y.v(i));
    tape.on_backward([=] { for (int i = 0; i < y.rows; ++i) add_scaled(table.g(ids[i]), T(1), y.g(i), y.cols); });
    return y;
}

template <class T> Mat<T> linear(Tape<T>& tape, Mat<T> x, Mat<T> w) {
    auto y = tape.mat(x.rows, w.cols);
    multiply<T>(x.rows, w.cols, w.rows, {x.value, x.cols}, {w.value, w.cols}, y.value, y.cols);
    tape.on_backward([=] {
        multiply<T>(x.rows, w.rows, w.cols, {y.grad, y.cols}, Strided<T>{w.value, w.cols}.t(), x.grad, x.cols);
        multiply<T>(w.rows, w.cols, x.rows, Strided<T>{x.value, x.cols}.t(), {y.grad, y.cols}, w.grad, w.cols);
    });
    return y;
}

template <class T> Mat<T> add(Tape<T>& tape, Mat<T> a, Mat<T> b) {
    auto y = tape.mat(a.rows, a.cols);
    for (std::size_t i = 0; i < y.size(); ++i) y.value[i] = a.value[i] + b.value[i];
    tape.on_backward([=] { for (std::size_t i = 0; i < y.size(); ++i) a.grad[i] += y.grad[i], b.grad[i] += y.grad[i]; });
    return y;
}

template <class T> Mat<T> shift(Tape<T>& tape, Mat<T> x, Mat<T> bias) {
    auto y = tape.mat(x.rows, x.cols);
    for (int i = 0; i < y.rows; ++i)
        for (int j = 0; j < y.cols; ++j) y.v(i)[j] = x.v(i)[j] + bias.value[j];
    tape.on_backward([=] {
        for (int i = 0; i < y.rows; ++i) add_scaled(x.g(i), T(1), y.g(i), y.cols), add_scaled(bias.grad, T(1), y.g(i), y.cols);
    });
    return y;
}

template <class T> Mat<T> rms_norm(Tape<T>& tape, Mat<T> x, Mat<T> gain) {
    auto y = tape.mat(x.rows, x.cols);
    T* scale = tape.alloc(x.rows);
    for (int i = 0; i < x.rows; ++i) {
        scale[i] = 1 / std::sqrt(dot(x.v(i), x.v(i), x.cols) / x.cols + T(1e-6));
        for (int j = 0; j < x.cols; ++j) y.v(i)[j] = x.v(i)[j] * scale[i] * gain.value[j];
    }
    tape.on_backward([=] {
        for (int i = 0; i < x.rows; ++i) {
            const T *v = x.v(i), *dy = y.g(i);
            const T s = scale[i], along = dot(y.v(i), dy, x.cols) * s * s / x.cols;
            for (int j = 0; j < x.cols; ++j) {
                x.g(i)[j] += s * gain.value[j] * dy[j] - along * v[j];
                gain.grad[j] += s * v[j] * dy[j];
            }
        }
    });
    return y;
}

// [a | b] -> a ⊙ silu(b)
template <class T> Mat<T> gated(Tape<T>& tape, Mat<T> x) {
    const int n = x.cols / 2;
    auto y = tape.mat(x.rows, n);
    T* gate = tape.alloc(y.size());
    for (int i = 0; i < y.rows; ++i) {
        const T *a = x.v(i), *b = a + n;
        T *s = gate + std::ptrdiff_t(i) * n, *out = y.v(i);
        for (int j = 0; j < n; ++j) s[j] = sigmoid(b[j]), out[j] = a[j] * b[j] * s[j];
    }
    tape.on_backward([=] {
        for (int i = 0; i < y.rows; ++i) {
            const T *a = x.v(i), *b = a + n, *s = gate + std::ptrdiff_t(i) * n, *dy = y.g(i);
            T *da = x.g(i), *db = da + n;
            for (int j = 0; j < n; ++j) {
                da[j] += dy[j] * b[j] * s[j];
                db[j] += dy[j] * a[j] * s[j] * (1 + b[j] * (1 - s[j]));
            }
        }
    });
    return y;
}

// Rotary positions: rotate each (even, odd) channel pair by an angle proportional to the token's position.
template <class T> struct Rotary {
    int half;
    std::vector<T> cosine, sine;
    explicit Rotary(int head_width) : half(head_width / 2) {
        for (int p = 0; p < MaxTokens; ++p)
            for (int j = 0; j < half; ++j) {
                const double angle = p * std::pow(1000., -double(j) / half);
                cosine.push_back(T(std::cos(angle))), sine.push_back(T(std::sin(angle)));
            }
    }
    void accumulate(int position, int direction, const T* in, T* out) const {
        const T *c = &cosine[position * half], *s = &sine[position * half];
        const T sign = T(direction);
        for (int j = 0; j < half; ++j) {
            out[j] += c[j] * in[j] - sign * s[j] * in[half + j];
            out[half + j] += sign * s[j] * in[j] + c[j] * in[half + j];
        }
    }
};

// x holds [q | k | v]. Every sequence attends only to itself, in both directions.
template <class T> Mat<T> attention(Tape<T>& tape, Mat<T> x, Ragged batch, int heads, const Rotary<T>& rotary) {
    const int width = x.cols / 3, h = width / heads;
    const T scale = 1 / std::sqrt(T(h));
    auto y = tape.mat(x.rows, width), qk = tape.mat(x.rows, 2 * width);

    auto rotate = [=, &rotary](const T* from, int from_cols, T* to, int to_cols, int direction) {
        for (int s = 0; s < batch.count(); ++s)
            for (int i = batch.begin(s); i < batch.ends[s]; ++i)
                for (int j = 0; j < 2 * width; j += h)
                    rotary.accumulate(i - batch.begin(s), direction, from + std::ptrdiff_t(i) * from_cols + j, to + std::ptrdiff_t(i) * to_cols + j);
    };
    auto each_head = [=](auto&& f) {
        std::ptrdiff_t at = 0;
        for (int s = 0; s < batch.count(); ++s) {
            const int first = batch.begin(s), n = batch.ends[s] - first;
            for (int k = 0; k < heads; ++k, at += n * n) f(first, n, k * h, at);
        }
    };

    std::size_t cells = 0;
    for (int s = 0; s < batch.count(); ++s) cells += std::size_t(heads) * (batch.ends[s] - batch.begin(s)) * (batch.ends[s] - batch.begin(s));
    T* weights = tape.alloc(cells);

    rotate(x.value, x.cols, qk.value, qk.cols, 1);
    each_head([&](int first, int n, int col, std::ptrdiff_t at) {
        T* w = weights + at;
        const T *q = qk.v(first) + col, *k = q + width, *v = x.v(first) + 2 * width + col;
        multiply<T>(n, n, h, {q, qk.cols}, Strided<T>{k, qk.cols}.t(), w, n);
        for (int i = 0; i < n; ++i) {
            T* row = w + i * n;
            const T top = *std::max_element(row, row + n);
            T sum = 0;
            for (int j = 0; j < n; ++j) sum += row[j] = fast_exp((row[j] - top) * scale);
            for (int j = 0; j < n; ++j) row[j] /= sum;
        }
        multiply<T>(n, h, n, {w, n}, {v, x.cols}, y.v(first) + col, width);
    });

    tape.on_backward([=] {
        std::vector<T> dw;
        each_head([&](int first, int n, int col, std::ptrdiff_t at) {
            const T *w = weights + at, *dy = y.g(first) + col;
            const T *q = qk.v(first) + col, *k = q + width, *v = x.v(first) + 2 * width + col;
            T *dq = qk.g(first) + col, *dk = dq + width, *dv = x.g(first) + 2 * width + col;
            dw.assign(std::size_t(n) * n, T(0));
            multiply<T>(n, n, h, {dy, width}, Strided<T>{v, x.cols}.t(), dw.data(), n);
            for (int i = 0; i < n; ++i) {
                T* row = &dw[i * n];
                const T mean = dot(row, w + i * n, n);
                for (int j = 0; j < n; ++j) row[j] = (row[j] - mean) * w[i * n + j] * scale;
            }
            multiply<T>(n, h, n, {dw.data(), n}, {k, qk.cols}, dq, qk.cols);
            multiply<T>(n, h, n, Strided<T>{dw.data(), n}.t(), {q, qk.cols}, dk, qk.cols);
            multiply<T>(n, h, n, Strided<T>{w, n}.t(), {dy, width}, dv, x.cols);
        });
        rotate(qk.grad, qk.cols, x.grad, x.cols, -1);
    });
    return y;
}

// Attention pooling with an extra slot of score 0 and value 0. The weights sum to e/(1+e), where e is the
// accumulated evidence, so a sequence with little to say is pulled toward the origin like a posterior toward its prior.
template <class T> Mat<T> pool(Tape<T>& tape, Mat<T> x, Mat<T> score, Ragged batch) {
    const int heads = score.cols, h = x.cols / heads;
    auto y = tape.mat(batch.count(), x.cols);
    auto weight = tape.mat(x.rows, heads);
    for (int s = 0; s < batch.count(); ++s)
        for (int k = 0; k < heads; ++k) {
            T top = 0;
            for (int i = batch.begin(s); i < batch.ends[s]; ++i) top = std::max(top, score.v(i)[k]);
            T sum = fast_exp(-top);
            for (int i = batch.begin(s); i < batch.ends[s]; ++i) sum += weight.v(i)[k] = fast_exp(score.v(i)[k] - top);
            for (int i = batch.begin(s); i < batch.ends[s]; ++i)
                add_scaled(y.v(s) + k * h, weight.v(i)[k] /= sum, x.v(i) + k * h, h);
        }
    tape.on_backward([=] {
        for (int s = 0; s < batch.count(); ++s)
            for (int k = 0; k < heads; ++k) {
                const T* dy = y.g(s) + k * h;
                T mean = 0;
                for (int i = batch.begin(s); i < batch.ends[s]; ++i) {
                    add_scaled(x.g(i) + k * h, weight.v(i)[k], dy, h);
                    mean += weight.v(i)[k] * (weight.g(i)[k] = dot(x.v(i) + k * h, dy, h));
                }
                for (int i = batch.begin(s); i < batch.ends[s]; ++i) score.g(i)[k] += weight.v(i)[k] * (weight.g(i)[k] - mean);
            }
    });
    return y;
}

}  // namespace op

// ───────────────────────────── gaussians ─────────────────────────────

template <class T> using Row = std::array<T, Dim>;

template <class T> struct NoAxes { Row<T>& operator[](int) const { std::unreachable(); } };  // a zero-length std::array still takes space

// N(mean, diag + Σ axis·axisᵀ)
template <class T> struct Gaussian {
    Row<T> mean{}, diag{};
    [[no_unique_address]] std::conditional_t<Axes != 0, std::array<Row<T>, Axes>, NoAxes<T>> axes{};

    static constexpr int Raw = Dim * (2 + Axes);
    static constexpr T Floor = T(1e-3);

    static Gaussian decode(const T* raw) {
        Gaussian z;
        std::memcpy(static_cast<void*>(&z), raw, sizeof z);
        for (T& d : z.diag) d = Floor + softplus(d);
        return z;
    }
    // Pull a gradient on the distribution back onto the raw network output.
    void encode_grad(const T* raw, T* raw_grad) const {
        std::memcpy(raw_grad, this, sizeof *this);
        for (int i = 0; i < Dim; ++i) raw_grad[Dim + i] *= sigmoid(raw[Dim + i]);
    }
    std::array<const T*, Axes> basis() const {
        std::array<const T*, Axes> b{};
        for (int r = 0; r < Axes; ++r) b[r] = axes[r].data();
        return b;
    }
    Gaussian& operator+=(const Gaussian& o) {
        add_scaled(reinterpret_cast<T*>(this), T(1), reinterpret_cast<const T*>(&o), Raw);
        return *this;
    }
};
static_assert(sizeof(Gaussian<float>) == Gaussian<float>::Raw * sizeof(float));

// S = diag + Σ uᵣuᵣᵀ, inverted through a K×K Cholesky factor (Woodbury): S⁻¹ = A - FᵀF, with A = 1/diag.
template <class T, int K> class LowRank {
    std::array<const T*, K> u;
    std::array<std::array<T, K>, K> chol{};
    Row<T> a;
    std::array<Row<T>, K> f;

public:
    T logdet = 0;

    LowRank(const Row<T>& diag, std::array<const T*, K> basis) : u(basis) {
        for (int i = 0; i < Dim; ++i) a[i] = 1 / diag[i];
        for (int i = 0; i < Dim; i += 8) {  // one log per eight factors; logs would otherwise dominate
            T product = 1;
            for (int j = i; j < std::min(i + 8, Dim); ++j) product *= diag[j];
            logdet += std::log(product);
        }
        for (int r = 0; r < K; ++r) {
            for (int i = 0; i < Dim; ++i) f[r][i] = a[i] * u[r][i];
            for (int s = 0; s < r; ++s) {
                T m = dot(f[r].data(), u[s], Dim);
                for (int t = 0; t < s; ++t) m -= chol[r][t] * chol[s][t];
                chol[r][s] = m / chol[s][s];
            }
            chol[r][r] = std::sqrt(1 + dot(f[r].data(), u[r], Dim) - dot(chol[r].data(), chol[r].data(), r));
        }
        for (int r = 0; r < K; ++r) {
            for (int s = 0; s < r; ++s) add_scaled(f[r].data(), -chol[r][s], f[s].data(), Dim);
            for (T& x : f[r]) x /= chol[r][r];
            logdet += 2 * std::log(chol[r][r]);
        }
    }
    Row<T> solve(const Row<T>& x) const {
        Row<T> y;
        for (int i = 0; i < Dim; ++i) y[i] = a[i] * x[i];
        for (int r = 0; r < K; ++r) add_scaled(y.data(), -dot(f[r].data(), x.data(), Dim), f[r].data(), Dim);
        return y;
    }
    T quadratic(const Row<T>& x) const {
        T q = 0;
        for (int i = 0; i < Dim; ++i) q += a[i] * x[i] * x[i];
        for (int r = 0; r < K; ++r) { const T p = dot(f[r].data(), x.data(), Dim); q -= p * p; }
        return q;
    }
    Row<T> inverse_diagonal() const {
        Row<T> y = a;
        for (int r = 0; r < K; ++r)
            for (int i = 0; i < Dim; ++i) y[i] -= f[r][i] * f[r][i];
        return y;
    }
    std::array<Row<T>, K> solve_basis() const {  // S⁻¹U = L⁻ᵀF
        auto y = f;
        for (int r = K; r-- > 0;) {
            for (int s = r + 1; s < K; ++s) add_scaled(y[r].data(), -chol[s][r], y[s].data(), Dim);
            for (T& x : y[r]) x /= chol[r][r];
        }
        return y;
    }
};

template <class T> LowRank<T, 2 * Axes> sum_covariance(const Gaussian<T>& p, const Gaussian<T>& q) {
    Row<T> diag;
    for (int i = 0; i < Dim; ++i) diag[i] = p.diag[i] + q.diag[i];
    std::array<const T*, 2 * Axes> basis{};
    std::ranges::copy(p.basis(), basis.begin());
    std::ranges::copy(q.basis(), basis.begin() + Axes);
    return {diag, basis};
}

template <class T> Row<T> difference(const Row<T>& a, const Row<T>& b) {
    Row<T> d;
    for (int i = 0; i < Dim; ++i) d[i] = a[i] - b[i];
    return d;
}

constexpr double Log2Pi = 1.8378770664093453;

// log ∫ p(z) q(z) dz = log N(μp - μq; 0, Σp + Σq): the log density of both texts meaning the same point.
template <class T> T log_overlap(const Gaussian<T>& p, const Gaussian<T>& q) {
    const auto s = sum_covariance(p, q);
    return T(-.5) * (s.quadratic(difference(p.mean, q.mean)) + s.logdet + T(Dim * Log2Pi));
}

// dp, dq += weight · ∇ log_overlap, from ∂/∂S = ½(ttᵀ - S⁻¹) with t = S⁻¹(μp - μq).
template <class T> void log_overlap_grad(const Gaussian<T>& p, const Gaussian<T>& q, T weight, Gaussian<T>& dp, Gaussian<T>& dq) {
    const auto s = sum_covariance(p, q);
    const auto t = s.solve(difference(p.mean, q.mean));
    const auto inv = s.inverse_diagonal();
    const auto su = s.solve_basis();
    for (int i = 0; i < Dim; ++i) {
        const T d = weight * T(.5) * (t[i] * t[i] - inv[i]);
        dp.mean[i] -= weight * t[i], dq.mean[i] += weight * t[i];
        dp.diag[i] += d, dq.diag[i] += d;
    }
    auto axes = [&](const Gaussian<T>& z, Gaussian<T>& dz, int offset) {
        for (int r = 0; r < Axes; ++r) {
            add_scaled(dz.axes[r].data(), weight * dot(t.data(), z.axes[r].data(), Dim), t.data(), Dim);
            add_scaled(dz.axes[r].data(), -weight, su[offset + r].data(), Dim);
        }
    };
    axes(p, dp, 0), axes(q, dq, Axes);
}

// KL(z ‖ N(0, I)); dz += weight · gradient
template <class T> T prior_divergence(const Gaussian<T>& z, T weight, Gaussian<T>& dz) {
    const LowRank<T, Axes> s(z.diag, z.basis());
    const auto inv = s.inverse_diagonal();
    const auto su = s.solve_basis();
    T kl = -s.logdet - Dim;
    for (int i = 0; i < Dim; ++i) {
        kl += z.diag[i] + z.mean[i] * z.mean[i];
        dz.mean[i] += weight * z.mean[i];
        dz.diag[i] += weight * T(.5) * (1 - inv[i]);
    }
    for (int r = 0; r < Axes; ++r)
        for (int i = 0; i < Dim; ++i) {
            kl += z.axes[r][i] * z.axes[r][i];
            dz.axes[r][i] += weight * (z.axes[r][i] - su[r][i]);
        }
    return kl / 2;
}

template <class T> T entropy(const Gaussian<T>& z) {
    return T(.5) * (LowRank<T, Axes>(z.diag, z.basis()).logdet + T(Dim * (1 + Log2Pi)));
}

struct Principal { float variance; Row<float> direction; };

// Principal axes of the full covariance, widest first (cyclic Jacobi).
std::vector<Principal> principal_axes(const Gaussian<float>& z) {
    std::vector<std::array<double, Dim>> m(Dim), v(Dim);
    for (int i = 0; i < Dim; ++i) {
        for (int j = 0; j < Dim; ++j)
            for (int r = 0; r < Axes; ++r) m[i][j] += double(z.axes[r][i]) * z.axes[r][j];
        m[i][i] += z.diag[i], v[i][i] = 1;
    }
    for (int sweep = 0; sweep < 12; ++sweep)
        for (int p = 0; p < Dim; ++p)
            for (int q = p + 1; q < Dim; ++q) {
                if (std::abs(m[p][q]) < 1e-12) continue;
                const double theta = (m[q][q] - m[p][p]) / (2 * m[p][q]);
                const double t = std::copysign(1 / (std::abs(theta) + std::hypot(theta, 1.)), theta), c = 1 / std::hypot(t, 1.), s = t * c;
                auto turn = [=](double& x, double& y) { const double a = c * x - s * y; y = s * x + c * y, x = a; };
                for (int k = 0; k < Dim; ++k) turn(m[k][p], m[k][q]);
                for (int k = 0; k < Dim; ++k) turn(m[p][k], m[q][k]), turn(v[p][k], v[q][k]);
            }
    std::vector<Principal> axes(Dim);
    for (int i = 0; i < Dim; ++i) {
        axes[i].variance = float(m[i][i]);
        std::ranges::copy(v[i] | rv::transform([](double x) { return float(x); }), axes[i].direction.begin());
    }
    std::ranges::sort(axes, std::greater{}, &Principal::variance);
    return axes;
}

// ───────────────────────────── loss ─────────────────────────────

struct Report { double loss = 0, nce = 0, kl = 0, accuracy = 0; };

// z holds N left crops followed by their N right crops. Symmetric InfoNCE over log_overlap plus a weak prior.
template <class T> Report contrast(Pool& pool, std::span<const Gaussian<T>> z, T beta, std::span<Gaussian<T>> grad) {
    constexpr int Chunks = 16;  // fixed, so the summation order and the result do not depend on the thread count
    const int n = int(z.size() / 2);
    const auto left = z.first(n), right = z.last(n);
    std::vector<T> score(std::size_t(n) * n), weight(score.size());

    pool.run(n, [&](int i) { for (int j = 0; j < n; ++j) score[i * n + j] = log_overlap(left[i], right[j]); });

    Report report;
    auto cross_entropy = [&](int line, int step, int stride) {
        T top = score[line * stride];
        int best = 0;
        for (int j = 1; j < n; ++j)
            if (const T s = score[line * stride + j * step]; s > top) top = s, best = j;
        T sum = 0;
        for (int j = 0; j < n; ++j) sum += std::exp(score[line * stride + j * step] - top);
        for (int j = 0; j < n; ++j) weight[line * stride + j * step] += std::exp(score[line * stride + j * step] - top) / sum / (2 * n);
        weight[line * stride + line * step] -= T(1) / (2 * n);
        report.nce += double(top + std::log(sum) - score[line * stride + line * step]) / (2 * n);
        report.accuracy += double(best == line) / (2 * n);
    };
    for (int i = 0; i < n; ++i) cross_entropy(i, 1, n), cross_entropy(i, n, 1);

    std::vector<std::vector<Gaussian<T>>> partial(Chunks);
    pool.run(Chunks, [&](int c) {
        partial[c].resize(n);
        for (int i = n * c / Chunks; i < n * (c + 1) / Chunks; ++i)
            for (int j = 0; j < n; ++j)
                if (const T w = weight[i * n + j]; std::abs(w) > std::numeric_limits<T>::epsilon() / 100) log_overlap_grad(left[i], right[j], w, grad[i], partial[c][j]);
    });
    std::vector<T> kl(2 * n);
    pool.run(2 * n, [&](int i) {
        if (i >= n) for (auto& p : partial) grad[i] += p[i - n];
        kl[i] = prior_divergence(z[i], beta / (2 * n), grad[i]);
    });
    report.kl = double(std::accumulate(kl.begin(), kl.end(), T(0))) / (2 * n);
    report.loss = report.nce + beta * report.kl;
    return report;
}

// ───────────────────────────── encoder ─────────────────────────────

struct Slot { std::size_t at; int rows, cols; float deviation, rate; };

class Encoder {
    struct Layer { Slot norm1, qkv, project, norm2, up, down; };
    Slot table, final_norm, score, head_up, head_down, head_bias;
    std::vector<Layer> layers;

    Slot slot(int rows, int cols, float deviation, float rate = 1) {
        slots.push_back({size, rows, cols, deviation, rate});
        size += std::size_t(rows) * cols;
        return slots.back();
    }

public:
    static constexpr float Hidden = .05f;  // blocks learn slower than the embedding table, or they drown out the lexical signal
    Config config;
    std::vector<Slot> slots;
    std::size_t size = 0;

    explicit Encoder(Config c) : config(c) {
        const int w = c.width;
        auto fan_in = [](int n) { return 1 / std::sqrt(float(n)); };
        constexpr float residual = 5e-4f;  // start as a purely lexical model and let context grow in
        table = slot(c.vocab, w, .01f);
        for (int i = 0; i < c.layers; ++i)
            layers.push_back({slot(1, w, 0, Hidden), slot(w, 3 * w, fan_in(w), Hidden), slot(w, w, residual * fan_in(w), Hidden),
                              slot(1, w, 0, Hidden), slot(w, 2 * c.hidden(), fan_in(w), Hidden), slot(c.hidden(), w, residual * fan_in(c.hidden()), Hidden)});
        final_norm = slot(1, w, 0);
        score = slot(w, c.pool_heads, .1f * fan_in(w));
        head_up = slot(w, 2 * w, 2 * fan_in(w));
        head_down = slot(w, Gaussian<float>::Raw, .5f * fan_in(w));
        head_bias = slot(1, Gaussian<float>::Raw, 0);
    }

    template <class T> std::vector<T> initial(std::uint64_t seed) const {
        std::mt19937_64 rng(seed);
        std::vector<T> values(size);
        for (const Slot& s : slots) {
            std::normal_distribution<double> normal(0, s.deviation);
            for (std::size_t i = 0; i < std::size_t(s.rows) * s.cols; ++i) values[s.at + i] = s.deviation ? T(normal(rng)) : T(s.at != head_bias.at);
        }
        return values;
    }

    template <class T> Mat<T> forward(Tape<T>& tape, const T* values, T* grads, Ragged batch) const {
        static thread_local std::map<int, op::Rotary<T>> rotaries;
        const int h = config.width / config.heads;
        const auto& rotary = rotaries.try_emplace(h, h).first->second;
        auto use = [&](const Slot& s) { return Mat<T>{const_cast<T*>(values) + s.at, grads ? grads + s.at : nullptr, s.rows, s.cols}; };

        auto x = op::embed(tape, use(table), batch.ids);
        for (const Layer& l : layers) {
            auto a = op::attention(tape, op::linear(tape, op::rms_norm(tape, x, use(l.norm1)), use(l.qkv)), batch, config.heads, rotary);
            x = op::add(tape, x, op::linear(tape, a, use(l.project)));
            auto f = op::gated(tape, op::linear(tape, op::rms_norm(tape, x, use(l.norm2)), use(l.up)));
            x = op::add(tape, x, op::linear(tape, f, use(l.down)));
        }
        x = op::rms_norm(tape, x, use(final_norm));
        x = op::pool(tape, x, op::linear(tape, x, use(score)), batch);
        x = op::gated(tape, op::linear(tape, x, use(head_up)));
        return op::shift(tape, op::linear(tape, x, use(head_down)), use(head_bias));
    }
};

struct Batch {
    std::vector<int> ids, ends;
    void add(std::span<const int> tokens) {
        ids.insert(ids.end(), tokens.begin(), tokens.end());
        ends.push_back(int(ids.size()));
    }
};

// Splits a batch into fixed shards of whole sequences. Each shard owns a tape and a gradient buffer, so
// threads share nothing until the loss, which is the only place where sequences meet.
template <class T> class Workspace {
    struct Shard { Tape<T> tape; std::vector<T> grad; std::vector<int> ends; Mat<T> out; };
    std::vector<std::unique_ptr<Shard>> shards;
    std::vector<Gaussian<T>> z, dz;

    void forward(Pool& pool, const Encoder& encoder, std::span<const T> values, const Batch& batch, bool training) {
        const int n = int(batch.ends.size());
        z.resize(n);
        while (int(shards.size()) * ShardSize < n) shards.push_back(std::make_unique<Shard>());
        pool.run((n + ShardSize - 1) / ShardSize, [&](int k) {
            Shard& s = *shards[k];
            const int first = k * ShardSize, last = std::min(n, first + ShardSize), base = first ? batch.ends[first - 1] : 0;
            s.tape.clear();
            s.tape.recording = training;
            s.grad.assign(training ? encoder.size : 0, T(0));
            s.ends.clear();
            for (int i = first; i < last; ++i) s.ends.push_back(batch.ends[i] - base);
            s.out = encoder.forward(s.tape, values.data(), training ? s.grad.data() : nullptr, Ragged{std::span(batch.ids).subspan(base, s.ends.back()), s.ends});
            for (int i = first; i < last; ++i) z[i] = Gaussian<T>::decode(s.out.v(i - first));
        });
    }

public:
    static constexpr int ShardSize = 32;

    std::span<const Gaussian<T>> embed(Pool& pool, const Encoder& encoder, std::span<const T> values, const Batch& batch) {
        forward(pool, encoder, values, batch, false);
        return z;
    }

    Report gradient(Pool& pool, const Encoder& encoder, std::span<const T> values, const Batch& batch, T beta, std::span<T> total) {
        forward(pool, encoder, values, batch, true);
        const int n = int(z.size()), count = (n + ShardSize - 1) / ShardSize;
        dz.assign(n, {});
        const Report report = contrast<T>(pool, z, beta, dz);
        pool.run(count, [&](int k) {
            Shard& s = *shards[k];
            for (int i = 0; i < s.out.rows; ++i) dz[k * ShardSize + i].encode_grad(s.out.v(i), s.out.g(i));
            s.tape.backward();
        });
        constexpr std::size_t Piece = 1 << 15;
        pool.run(int((total.size() + Piece - 1) / Piece), [&](int p) {
            const std::size_t at = p * Piece, len = std::min(Piece, total.size() - at);
            std::fill_n(&total[at], len, T(0));
            for (int k = 0; k < count; ++k) add_scaled(&total[at], T(1), &shards[k]->grad[at], int(len));
        });
        return report;
    }
};

// ───────────────────────────── files ─────────────────────────────

class Writer {
    std::filesystem::path path, temporary;
    std::ofstream out;
public:
    explicit Writer(std::filesystem::path p) : path(p), temporary(p += ".tmp"), out(temporary, std::ios::binary) {}
    template <class T> requires std::is_trivially_copyable_v<T> void put(const T& x) { out.write(reinterpret_cast<const char*>(&x), sizeof x); }
    template <std::ranges::contiguous_range R> void put_all(const R& r) {
        put(std::uint64_t(std::ranges::size(r)));
        out.write(reinterpret_cast<const char*>(std::ranges::data(r)), std::streamsize(std::ranges::size(r) * sizeof(*std::ranges::data(r))));
    }
    void commit() {  // rename is atomic, so an interrupted save never destroys the previous file
        out.close();
        if (!out) throw std::runtime_error("cannot write " + path.string());
        std::filesystem::rename(temporary, path);
    }
};

class Reader {
    std::ifstream in;
    std::uint64_t left;
    void read(void* to, std::uint64_t bytes) {
        if (bytes > left || !in.read(static_cast<char*>(to), std::streamsize(bytes))) throw std::runtime_error("truncated or corrupt file");
        left -= bytes;
    }
public:
    explicit Reader(const std::filesystem::path& p) : in(p, std::ios::binary) {
        if (!in) throw std::runtime_error("cannot open " + p.string());
        left = std::filesystem::file_size(p);
    }
    template <class T> T get() { T x; read(&x, sizeof x); return x; }
    template <class C> C get_all() {
        const auto n = get<std::uint64_t>();
        if (n > left / sizeof(typename C::value_type)) throw std::runtime_error("truncated or corrupt file");
        C c(n, typename C::value_type{});
        read(c.data(), n * sizeof(typename C::value_type));
        return c;
    }
    void expect(std::uint64_t magic, const char* what) { if (get<std::uint64_t>() != magic) throw std::runtime_error(std::string("not a compatible ") + what); }
};

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

// ───────────────────────────── tokenizer ─────────────────────────────

// Byte-level BPE. Ids 0-255 are bytes and id 256+i is the i-th merge, so any input can be encoded.
class Tokenizer {
    using Pair = std::array<int, 2>;
    struct Hash { std::size_t operator()(Pair p) const { return (std::uint64_t(p[0]) << 32 | std::uint32_t(p[1])) * 0x9E3779B97F4A7C15u >> 16; } };
    std::vector<Pair> merges;
    std::unordered_map<Pair, int, Hash> ids;
    std::unordered_map<std::string, std::vector<int>> cache;

    static std::string normalize(std::string_view text) {
        std::string out = " ";
        for (char c : text) {
            if (c >= '\t' && c <= '\r') c = ' ';
            if (c != ' ' || out.back() != ' ') out += c >= 'A' && c <= 'Z' ? char(c + 32) : c;
        }
        if (out.back() == ' ') out.pop_back();
        return out;
    }
    // A word is an optional leading space plus a run of letters, digits or punctuation.
    static void each_word(std::string_view s, auto&& f) {
        auto kind = [](unsigned char c) { return c >= '0' && c <= '9' ? 1 : (c >= 'a' && c <= 'z') || c >= 128 ? 2 : 3; };
        for (std::size_t i = 0; i < s.size();) {
            std::size_t j = i + (s[i] == ' ');
            const int k = j < s.size() ? kind(s[j]) : 0;
            while (j < s.size() && s[j] != ' ' && kind(s[j]) == k) ++j;
            f(s.substr(i, j - i));
            i = j;
        }
    }
    static std::vector<int> bytes(std::string_view s) { return s | rv::transform([](char c) { return int(static_cast<unsigned char>(c)); }) | std::ranges::to<std::vector>(); }
    static void merge(std::vector<int>& w, Pair p, int id) {
        std::size_t out = 0;
        for (std::size_t i = 0; i < w.size(); ++out)
            if (i + 1 < w.size() && w[i] == p[0] && w[i + 1] == p[1]) w[out] = id, i += 2;
            else w[out] = w[i++];
        w.resize(out);
    }

    void expand(int id, std::string& out) const {
        if (id < 256) out += char(id);
        else expand(merges[id - 256][0], out), expand(merges[id - 256][1], out);
    }

public:
    explicit Tokenizer(std::vector<Pair> m) : merges(std::move(m)) {
        for (int i = 0; i < int(merges.size()); ++i) ids[merges[i]] = 256 + i;
    }
    int vocab() const { return 256 + int(merges.size()); }
    const std::vector<Pair>& table() const { return merges; }

    static Tokenizer train(std::string_view text, int vocab) {
        struct Word { std::vector<int> symbols; std::int64_t count; };
        std::map<std::string, std::int64_t, std::less<>> tally;
        each_word(normalize(text), [&](std::string_view w) {
            if (auto it = tally.find(w); it != tally.end()) ++it->second;
            else tally.emplace(w, 1);
        });
        std::vector<Word> words;
        for (auto& [w, n] : tally) words.push_back({bytes(w), n});

        std::unordered_map<Pair, std::int64_t, Hash> count;
        std::unordered_map<Pair, std::vector<int>, Hash> where;
        std::priority_queue<std::pair<std::int64_t, Pair>> heap;
        auto tally_pairs = [&](int w, int sign, auto&& touched) {
            const auto& s = words[w].symbols;
            for (std::size_t i = 0; i + 1 < s.size(); ++i) {
                const Pair p{s[i], s[i + 1]};
                count[p] += sign * words[w].count;
                if (sign > 0) where[p].push_back(w);
                touched(p);
            }
        };
        for (int w = 0; w < int(words.size()); ++w) tally_pairs(w, 1, [](Pair) {});
        for (auto& [p, n] : count) heap.push({n, p});

        std::vector<Pair> merges;
        while (int(merges.size()) < vocab - 256 && !heap.empty()) {
            const auto [n, p] = heap.top();
            heap.pop();
            if (n < 2) break;
            if (count[p] != n) continue;  // stale entry; the current count was pushed when it changed
            const int id = 256 + int(merges.size());
            merges.push_back(p);
            auto affected = std::move(where[p]);
            std::ranges::sort(affected);
            affected.erase(std::ranges::unique(affected).begin(), affected.end());
            std::unordered_set<Pair, Hash> changed;
            auto touch = [&](Pair q) { changed.insert(q); };
            for (int w : affected) {
                tally_pairs(w, -1, touch);
                merge(words[w].symbols, p, id);
                tally_pairs(w, 1, touch);
            }
            for (Pair q : changed) heap.push({count[q], q});
        }
        return Tokenizer(std::move(merges));
    }

    std::vector<int> encode(std::string_view text) {
        std::vector<int> out;
        each_word(normalize(text), [&](std::string_view word) {
            auto it = cache.find(std::string(word));
            if (it == cache.end()) {
                auto w = bytes(word);
                for (;;) {
                    int best = std::numeric_limits<int>::max();
                    for (std::size_t i = 0; i + 1 < w.size(); ++i)
                        if (auto m = ids.find({w[i], w[i + 1]}); m != ids.end()) best = std::min(best, m->second);
                    if (best == std::numeric_limits<int>::max()) break;
                    merge(w, merges[best - 256], best);
                }
                if (cache.size() > 1 << 18) cache.clear();
                it = cache.emplace(word, std::move(w)).first;
            }
            out.insert(out.end(), it->second.begin(), it->second.end());
        });
        return out;
    }

    std::string decode(std::span<const int> tokens) const {
        std::string out;
        for (int t : tokens) expand(t, out);
        return out.starts_with(' ') ? out.substr(1) : out;
    }
};

// ───────────────────────────── corpus ─────────────────────────────

class Corpus {
    std::vector<int> tokens;
    std::vector<std::size_t> starts{0};
    static constexpr int MinCrop = 3, Reach = 3 * MaxTokens;

    Corpus() = default;
    void append(std::span<const int> passage) {
        tokens.insert(tokens.end(), passage.begin(), passage.end());
        starts.push_back(tokens.size());
    }

public:
    Corpus(std::string_view text, Tokenizer& tokenizer) {
        auto flush = [&](std::string_view passage) {
            const auto t = tokenizer.encode(passage);
            if (int(t.size()) < 2 * MinCrop) return;
            append(t);
        };
        std::size_t begin = 0;
        for (std::size_t line = 0; line < text.size();) {
            const std::size_t end = std::min(text.find('\n', line), text.size());
            if (text.substr(line, end - line).find_first_not_of(" \t\r") == text.npos) flush(text.substr(begin, line - begin)), begin = end;
            line = end + 1;
        }
        flush(text.substr(std::min(begin, text.size())));
    }
    void shuffle(std::uint64_t seed) {
        std::vector<int> order(passages());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::shuffle(order, std::mt19937_64(seed));
        Corpus mixed;
        for (int p : order) mixed.append(passage(p));
        *this = std::move(mixed);
    }
    int passages() const { return int(starts.size()) - 1; }
    std::size_t size() const { return tokens.size(); }
    std::span<const int> passage(int i) const { return std::span(tokens).subspan(starts[i], starts[i + 1] - starts[i]); }

    // n distinct passages from [first, last), chosen in proportion to length, each cut into two disjoint crops.
    // Crop lengths are log-uniform, so the model sees everything from three-token fragments to full contexts.
    Batch sample(int n, int first, int last, std::mt19937_64& rng) const {
        if (last - first < n) throw std::runtime_error("corpus has fewer passages than the batch needs");
        auto uniform = [&](int lo, int hi) { return std::uniform_int_distribution(lo, hi)(rng); };
        auto length = [&](int room) {
            const double hi = std::min(room, MaxTokens);
            return std::clamp(int(MinCrop * std::pow((hi + 1) / MinCrop, std::uniform_real_distribution(0., 1.)(rng))), MinCrop, int(hi));
        };
        std::unordered_set<int> seen;
        std::vector<std::span<const int>> left, right;
        std::uniform_int_distribution<std::size_t> anywhere(starts[first], starts[last] - 1);
        for (int misses = 0; int(left.size()) < n;) {
            int p = int(std::ranges::upper_bound(starts, anywhere(rng)) - starts.begin()) - 1;
            if (misses > 20 * n) p = uniform(first, last - 1);
            if (!seen.insert(p).second) { ++misses; continue; }
            auto text = passage(p);
            if (int(text.size()) > Reach) text = text.subspan(uniform(0, int(text.size()) - Reach), Reach);
            const int size = int(text.size()), a = length(size - MinCrop), b = length(size - a);
            const int gap = uniform(0, size - a - b), at = uniform(0, size - a - b - gap);
            auto x = text.subspan(at, a), y = text.subspan(at + a + gap, b);
            if (uniform(0, 1)) std::swap(x, y);
            left.push_back(x), right.push_back(y);
        }
        Batch batch;
        for (auto& side : {left, right})
            for (auto t : side) batch.add(t);
        return batch;
    }
};

// Labeled ambiguity: each item has vague queries (sense 0) and passages that each fit exactly one of its senses.
// The last passage of every sense is held out, so evaluation asks what a known name can mean using unseen text.
class Senses {
    using Text = std::vector<int>;
    struct Item { std::vector<Text> queries; std::vector<std::vector<Text>> senses; };
    std::vector<Item> items;

public:
    struct Line { std::string_view item, sense, text; };

    static std::vector<Line> parse(std::string_view file) {
        std::vector<Line> lines;
        for (auto part : file | rv::split('\n')) {
            const std::string_view line(part);
            const auto a = line.find('\t'), b = a == line.npos ? a : line.find('\t', a + 1);
            if (b != line.npos) lines.push_back({line.substr(0, a), line.substr(a + 1, b - a - 1), line.substr(b + 1)});
            else if (!line.empty()) throw std::runtime_error("expected item <tab> sense <tab> text");
        }
        return lines;
    }

    Senses(std::string_view file, Tokenizer& tokenizer) {
        std::map<std::string_view, std::map<std::string_view, std::vector<Text>>> grouped;
        for (const Line& l : parse(file))
            if (Text t = tokenizer.encode(l.text); !t.empty()) {
                if (t.size() > MaxTokens) t.resize(MaxTokens);
                grouped[l.item][l.sense].push_back(std::move(t));
            }
        for (auto& [name, senses] : grouped) {
            Item item;
            for (auto& [sense, texts] : senses)
                if (sense == "0") item.queries = std::move(texts);
                else if (texts.size() >= 3) item.senses.push_back(std::move(texts));
            if (!item.queries.empty() && !item.senses.empty()) items.push_back(std::move(item));
        }
        if (items.empty()) throw std::runtime_error("no item has both a query and a sense with three passages");
    }
    int size() const { return int(items.size()); }

    // One pair per item, because an item's other senses are right answers and must not serve as negatives.
    // Half the training pairs are query and passage; the other half are two passages of one sense, which keeps them narrow.
    // Long passages are cropped at random in training, or a small corpus is memorized instead of learned.
    Batch sample(int n, bool held, std::mt19937_64& rng) const {
        if (size() < n) throw std::runtime_error("fewer items than the batch needs");
        auto any = [&](const auto& v, int count) -> const auto& { return v[std::uniform_int_distribution(0, count - 1)(rng)]; };
        std::vector<int> order(items.size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<const Text*> left, right;
        for (int k = 0; k < n; ++k) {
            std::swap(order[k], order[std::uniform_int_distribution(k, size() - 1)(rng)]);
            const Item& item = items[order[k]];
            const auto& sense = any(item.senses, int(item.senses.size()));
            const int known = int(sense.size()) - 1;
            right.push_back(held ? &sense.back() : &any(sense, known));
            left.push_back(&any(item.queries, int(item.queries.size())));
            if (!held && rng() % 2)
                do left.back() = &any(sense, known); while (left.back() == right.back());
        }
        Batch batch;
        for (auto& side : {left, right})
            for (const Text* t : side) {
                const int size = int(t->size()), length = held ? size : std::uniform_int_distribution(std::min(16, size), size)(rng);
                batch.add(std::span(*t).subspan(std::uniform_int_distribution(0, size - length)(rng), length));
            }
        return batch;
    }

    // Every query of the first n items, then the held-out passage of each of their senses. owner[j] is passage j's item.
    Batch probe(int n, std::vector<int>& query_owner, std::vector<int>& owner) const {
        Batch batch;
        for (int i = 0; i < n; ++i) for (const Text& q : items[i].queries) batch.add(q), query_owner.push_back(i);
        for (int i = 0; i < n; ++i) for (const auto& s : items[i].senses) batch.add(s.back()), owner.push_back(i);
        return batch;
    }
};

bool is_labeled(const std::string& path) { return path.ends_with(".tsv"); }

// ───────────────────────────── model and training ─────────────────────────────

struct Model {
    static constexpr std::uint64_t Magic = 0x31444F5350494C45u ^ (std::uint64_t(Dim) << 40 | std::uint64_t(Axes) << 24 | MaxTokens);
    Tokenizer tokenizer;
    Encoder encoder;
    std::vector<float> weights, first_moment, second_moment;
    int step = 0;

    Model(Tokenizer t, Config c, std::uint64_t seed) : tokenizer(std::move(t)), encoder(c), weights(encoder.initial<float>(seed)), first_moment(encoder.size), second_moment(encoder.size) {}

    void save(const std::string& path) const {
        Writer w(path);
        w.put(Magic), w.put(encoder.config), w.put(step), w.put_all(tokenizer.table());
        w.put_all(weights), w.put_all(first_moment), w.put_all(second_moment);
        w.commit();
    }
    static Model load(const std::string& path) {
        Reader r(path);
        r.expect(Magic, "model");
        const auto config = r.get<Config>();
        const int step = r.get<int>();
        if (config.heads < 1 || config.pool_heads < 1 || config.layers < 0 || config.width < 1 || config.width > 1 << 14 || config.vocab > 1 << 24)
            throw std::runtime_error("corrupt model configuration");
        Model m(Tokenizer(r.get_all<std::vector<std::array<int, 2>>>()), config, 0);
        m.step = step;
        for (auto* v : {&m.weights, &m.first_moment, &m.second_moment})
            if (*v = r.get_all<std::vector<float>>(); v->size() != m.encoder.size) throw std::runtime_error("model weights do not match its configuration");
        return m;
    }
};

class AdamW {
    struct Piece { std::size_t at, size; float rate; bool decay; };
    std::vector<Piece> pieces;
public:
    explicit AdamW(const Encoder& e) {
        constexpr std::size_t Max = 1 << 15;
        for (const Slot& s : e.slots)
            for (std::size_t i = 0, n = std::size_t(s.rows) * s.cols; i < n; i += Max) pieces.push_back({s.at + i, std::min(Max, n - i), s.rate, s.rows > 1});
    }
    double update(Pool& pool, Model& m, std::span<const float> grad, float rate) const {
        constexpr float B1 = .9f, B2 = .98f, Decay = .05f, Clip = 1.f;
        std::vector<double> squares(pieces.size());
        pool.run(int(pieces.size()), [&](int k) { squares[k] = dot(&grad[pieces[k].at], &grad[pieces[k].at], int(pieces[k].size)); });
        const double norm = std::sqrt(std::accumulate(squares.begin(), squares.end(), 0.));
        if (!std::isfinite(norm)) return norm;
        const float scale = float(std::min(1., Clip / (norm + 1e-9)));
        ++m.step;
        const float c1 = 1 / (1 - std::pow(B1, float(m.step))), c2 = 1 / (1 - std::pow(B2, float(m.step)));
        pool.run(int(pieces.size()), [&](int k) {
            const auto [at, size, factor, decay] = pieces[k];
            const float step = rate * factor;
            float *w = &m.weights[at], *m1 = &m.first_moment[at], *m2 = &m.second_moment[at];
            const float* g = &grad[at];
            const float shrink = decay ? 1 - step * Decay : 1;
            for (std::size_t i = 0; i < size; ++i) {
                const float d = g[i] * scale;
                m1[i] = B1 * m1[i] + (1 - B1) * d;
                m2[i] = B2 * m2[i] + (1 - B2) * d * d;
                w[i] = w[i] * shrink - step * (m1[i] * c1) / (std::sqrt(m2[i] * c2) + 1e-8f);
            }
        });
        return norm;
    }
};

struct Options {
    int steps = 8000, batch = 256, warmup = 300, report = 250, threads = int(std::max(1u, std::thread::hardware_concurrency()));
    float rate = 4e-3f, beta = 1e-3f;
    std::uint64_t seed = 1;
    bool resume = false;
    Config config;
};

std::vector<Gaussian<float>> embed_all(Pool& pool, Model& model, const Batch& batch) {
    Workspace<float> workspace;
    const int group = Workspace<float>::ShardSize * pool.size();  // one shard per thread bounds the memory
    std::vector<Gaussian<float>> out;
    for (int first = 0, n = int(batch.ends.size()); first < n; first += group) {
        Batch part;
        for (int i = first; i < std::min(n, first + group); ++i) {
            const int at = i ? batch.ends[i - 1] : 0;
            part.add(std::span(batch.ids).subspan(at, batch.ends[i] - at));
        }
        const auto z = workspace.embed(pool, model.encoder, model.weights, part);
        out.insert(out.end(), z.begin(), z.end());
    }
    return out;
}

void train(const std::string& corpus_path, const std::string& model_path, const Options& o) {
    Pool pool(o.threads);
    const std::string file = read_text(corpus_path);
    std::string text;
    if (is_labeled(corpus_path)) for (const auto& line : Senses::parse(file)) text.append(line.text) += '\n';
    else text = file;
    Model model = [&] {
        if (o.resume) return Model::load(model_path);
        Config c = o.config;
        Tokenizer t = Tokenizer::train(text, c.vocab);
        c.vocab = t.vocab();
        return Model(std::move(t), c, o.seed);
    }();
    std::function<Batch(bool, std::mt19937_64&)> draw;
    if (is_labeled(corpus_path)) {
        auto senses = std::make_shared<const Senses>(file, model.tokenizer);
        std::print("{} ambiguous items", senses->size());
        draw = [=, &o](bool held, std::mt19937_64& rng) { return senses->sample(o.batch, held, rng); };
    } else {
        auto corpus = std::make_shared<Corpus>(text, model.tokenizer);
        corpus->shuffle(0);
        const int all = corpus->passages(), split = all - std::max(o.batch, all / 50);
        std::print("{} passages, {} tokens", all, corpus->size());
        draw = [=, &o](bool held, std::mt19937_64& rng) { return corpus->sample(o.batch, held ? split : 0, held ? all : split, rng); };
    }
    std::println(", vocabulary {}, {:.2f}M parameters, {} axes, {} threads", model.tokenizer.vocab(), model.encoder.size / 1e6, Axes, pool.size());

    std::mt19937_64 held_rng(o.seed);
    const Batch held_batch = draw(true, held_rng);
    const AdamW optimizer(model.encoder);
    Workspace<float> workspace;
    std::vector<float> grad(model.encoder.size);
    Report mean;
    int counted = 0, skipped = 0;
    auto clock = std::chrono::steady_clock::now();

    while (model.step < o.steps) {
        const int step = model.step;
        std::seed_seq seq{o.seed, std::uint64_t(step), std::uint64_t(skipped)};  // a function of the step, so resuming replays the same data
        std::mt19937_64 rng(seq);
        const Batch batch = draw(false, rng);
        const Report r = workspace.gradient(pool, model.encoder, model.weights, batch, o.beta, grad);
        const double progress = double(step) / o.steps;
        const float rate = o.rate * float(std::min(1., (step + 1.) / o.warmup) * (.02 + .98 * .5 * (1 + std::cos(std::numbers::pi * progress))));
        const double norm = optimizer.update(pool, model, grad, rate);
        if (!std::isfinite(norm)) {
            if (++skipped > 20) throw std::runtime_error("training diverged; lower --rate");
            continue;
        }
        mean.nce += r.nce, mean.kl += r.kl, mean.accuracy += r.accuracy, ++counted;

        if (model.step % o.report == 0 || model.step == o.steps) {
            const auto z = embed_all(pool, model, held_batch);
            std::vector<Gaussian<float>> unused(z.size());
            const Report h = contrast<float>(pool, z, 0.f, unused);
            const auto now = std::chrono::steady_clock::now();
            std::println("step {:5}  loss {:.3f}  acc {:.3f}  kl {:5.1f}  |  held-out loss {:.3f}  acc {:.3f}  |  grad {:.2f}  {:.0f} ms/step", model.step,
                         mean.nce / counted, mean.accuracy / counted, mean.kl / counted, h.nce, h.accuracy, norm,
                         std::chrono::duration<double, std::milli>(now - clock).count() / counted);
            std::fflush(stdout);
            model.save(model_path);
            mean = {}, counted = 0, clock = std::chrono::steady_clock::now();
        }
    }
}

// ───────────────────────────── evaluation ─────────────────────────────

double rank_correlation(const std::vector<double>& x, const std::vector<double>& y) {
    auto ranks = [](const std::vector<double>& v) {
        std::vector<int> order(v.size());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::sort(order, {}, [&](int i) { return v[i]; });
        std::vector<double> r(v.size());
        for (std::size_t i = 0, j; i < order.size(); i = j) {
            for (j = i; j < order.size() && v[order[j]] == v[order[i]]; ++j) {}
            for (std::size_t k = i; k < j; ++k) r[order[k]] = double(i + j - 1) / 2;
        }
        return r;
    };
    const auto a = ranks(x), b = ranks(y);
    const double mid = double(x.size() - 1) / 2;
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) ab += (a[i] - mid) * (b[i] - mid), aa += (a[i] - mid) * (a[i] - mid), bb += (b[i] - mid) * (b[i] - mid);
    return ab / std::sqrt(aa * bb);
}

void evaluate(const std::string& corpus_path, const std::string& model_path, const Options& o) {
    Pool pool(o.threads);
    Model model = Model::load(model_path);
    const Corpus corpus(read_text(corpus_path), model.tokenizer);
    const int n = std::min(2000, corpus.passages());
    std::mt19937_64 rng(o.seed);
    const Batch batch = corpus.sample(n, 0, corpus.passages(), rng);
    const auto z = embed_all(pool, model, batch);

    struct Outcome { int rank, mean_rank, length; double spread, confidence; };
    std::vector<Outcome> outcomes(n);
    pool.run(n, [&](int i) {
        std::vector<double> s(n), c(n);
        for (int j = 0; j < n; ++j) {
            const auto &q = z[i].mean, &d = z[n + j].mean;
            s[j] = log_overlap(z[i], z[n + j]);
            c[j] = dot(q.data(), d.data(), Dim) / std::sqrt(dot(q.data(), q.data(), Dim) * dot(d.data(), d.data(), Dim));
        }
        const double top = std::ranges::max(s);
        double sum = 0;
        for (double x : s) sum += std::exp(x - top);
        auto better = [&](const std::vector<double>& v) { return int(std::ranges::count_if(v, [&](double x) { return x > v[i]; })); };
        outcomes[i] = {better(s), better(c), batch.ends[i] - (i ? batch.ends[i - 1] : 0), entropy(z[i]), 1 / sum};
    });

    auto recall = [](auto&& items, int k, int Outcome::*rank) {
        double hit = 0, all = 0;
        for (const Outcome& x : items) hit += x.*rank < k, ++all;
        return all ? 100 * hit / all : 0.;
    };
    std::println("Find the other crop of the same passage among {}", n);
    std::println("  {:<28}  R@1 {:5.1f}%   R@10 {:5.1f}%", "overlap of distributions", recall(outcomes, 1, &Outcome::rank), recall(outcomes, 10, &Outcome::rank));
    std::println("  {:<28}  R@1 {:5.1f}%   R@10 {:5.1f}%", "cosine of the means alone", recall(outcomes, 1, &Outcome::mean_rank), recall(outcomes, 10, &Outcome::mean_rank));

    std::println("\nDoes spread predict failure among queries of similar length?");
    std::println("  {:>8} {:>6} {:>9} {:>24}", "tokens", "count", "entropy", "corr(entropy, rank)");
    for (int lo = 3; lo <= MaxTokens; lo *= 2) {
        std::vector<double> spread, error;
        auto bin = outcomes | rv::filter([=](const Outcome& x) { return x.length >= lo && x.length < 2 * lo; });
        for (const Outcome& x : bin) spread.push_back(x.spread), error.push_back(x.rank);
        if (spread.size() < 20) continue;
        std::println("  {:>3}-{:<4} {:>6} {:>9.1f} {:>24.2f}", lo, std::min(2 * lo - 1, MaxTokens), spread.size(),
                     std::accumulate(spread.begin(), spread.end(), 0.) / double(spread.size()), rank_correlation(spread, error));
    }

    std::println("\nQueries sorted by entropy, tightest first");
    std::ranges::sort(outcomes, {}, &Outcome::spread);
    for (int q = 0; q < 4; ++q) {
        const auto part = std::span(outcomes).subspan(n * q / 4, n * (q + 1) / 4 - n * q / 4);
        std::println("  quartile {}  R@1 {:5.1f}%   R@10 {:5.1f}%", q + 1, recall(part, 1, &Outcome::rank), recall(part, 10, &Outcome::rank));
    }

    std::println("\nCalibration of the top match, no temperature fitted");
    double gap = 0;
    for (int b = 0; b < 5; ++b) {
        double confidence = 0, hits = 0, count = 0;
        for (const Outcome& x : outcomes)
            if (std::min(4, int(x.confidence * 5)) == b) confidence += x.confidence, hits += x.rank == 0, ++count;
        if (!count) continue;
        gap += std::abs(confidence - hits) / n;
        std::println("  claimed {:5.1f}%   actual {:5.1f}%   ({:.0f} queries)", 100 * confidence / count, 100 * hits / count, count);
    }
    std::println("  expected calibration error {:.1f}%", 100 * gap);
}

// How well does a query's distribution cover all the senses it could have?
void evaluate_senses(const std::string& corpus_path, const std::string& model_path, const Options& o) {
    Pool pool(o.threads);
    Model model = Model::load(model_path);
    const Senses senses(read_text(corpus_path), model.tokenizer);
    std::vector<int> query_owner, owner;
    const auto z = embed_all(pool, model, senses.probe(std::min(1000, senses.size()), query_owner, owner));
    const int queries = int(query_owner.size()), passages = int(owner.size());
    const auto passage = std::span(z).subspan(queries);

    struct Outcome { int senses = 0, found = 0; double excess = 0, query = 0; };
    std::vector<Outcome> outcomes(queries);
    pool.run(queries, [&](int q) {
        std::vector<double> s(passages);
        for (int j = 0; j < passages; ++j) s[j] = log_overlap(z[q], passage[j]);
        const double top = std::ranges::max(s);
        double sum = 0;
        for (double x : s) sum += std::exp(x - top);
        Outcome& out = outcomes[q];
        for (int j = 0; j < passages; ++j)
            if (owner[j] == query_owner[q]) {
                ++out.senses, out.excess += top + std::log(sum) - s[j];
                out.found += std::ranges::count_if(s, [&](double x) { return x > s[j]; }) < 10;
            }
        out.excess = out.excess / out.senses - std::log(out.senses);
        out.query = entropy(z[q]);
    });

    double spread = 0;
    for (const auto& p : passage) spread += entropy(p) / passages;
    std::println("{} queries against {} unseen passages, {} axes", queries, passages, Axes);
    std::println("  {:>8} {:>8} {:>16} {:>14} {:>12} {:>14}", "senses", "queries", "senses in top 10", "all in top 10", "excess nats", "query entropy");
    auto row = [&](const std::string& label, auto&& keep) {
        double n = 0, found = 0, total = 0, all = 0, excess = 0, query = 0;
        for (const Outcome& x : outcomes | rv::filter(keep)) ++n, found += x.found, total += x.senses, all += x.found == x.senses, excess += x.excess, query += x.query;
        if (n) std::println("  {:>8} {:>8} {:>15.1f}% {:>13.1f}% {:>12.3f} {:>14.1f}", label, n, 100 * found / total, 100 * all / n, excess / n, query / n);
    };
    for (int k = 1; k <= 8; ++k) row(std::to_string(k), [=](const Outcome& x) { return x.senses == k; });
    row("all", [](const Outcome&) { return true; });
    std::println("  passage entropy {:.1f}; excess is the divergence from an even split over the true senses, so 0 is perfect", spread);
}

// ───────────────────────────── search ─────────────────────────────

struct Index {
    static constexpr std::uint64_t Magic = Model::Magic ^ 0xFFFF;
    std::vector<Gaussian<float>> passages;
    std::vector<std::string> texts;

    void save(const std::string& path) const {
        Writer w(path);
        w.put(Magic), w.put_all(passages);
        for (auto& t : texts) w.put_all(t);
        w.commit();
    }
    static Index load(const std::string& path) {
        Reader r(path);
        r.expect(Magic, "index");
        Index x{r.get_all<std::vector<Gaussian<float>>>(), {}};
        for (std::size_t i = 0; i < x.passages.size(); ++i) x.texts.push_back(r.get_all<std::string>());
        return x;
    }
};

void build_index(const std::string& corpus_path, const std::string& model_path, const std::string& index_path, const Options& o) {
    Pool pool(o.threads);
    Model model = Model::load(model_path);
    const std::string file = read_text(corpus_path);
    Batch batch;
    Index index;
    auto add = [&](std::span<const int> piece) {
        batch.add(piece);
        index.texts.push_back(model.tokenizer.decode(piece));
    };
    auto clip = [](std::span<const int> t) { return t.first(std::min<std::size_t>(t.size(), MaxTokens)); };
    if (is_labeled(corpus_path)) {  // clipped as in training
        for (const auto& line : Senses::parse(file))
            if (const auto t = model.tokenizer.encode(line.text); line.sense != "0" && !t.empty()) add(clip(t));
    } else {
        const Corpus corpus(file, model.tokenizer);
        for (int p = 0; p < corpus.passages(); ++p)
            for (auto t = corpus.passage(p); !t.empty(); t = t.subspan(clip(t).size())) add(clip(t));
    }
    index.passages = embed_all(pool, model, batch);
    index.save(index_path);
    std::println("indexed {} pieces, {:.1f} MB of embeddings", index.texts.size(), double(index.passages.size() * sizeof(Gaussian<float>)) / 1e6);
}

void search(const std::string& model_path, const std::string& index_path, const std::string& query, const Options& o) {
    Pool pool(o.threads);
    Model model = Model::load(model_path);
    const Index index = Index::load(index_path);
    Batch batch;
    const auto tokens = model.tokenizer.encode(query);
    if (tokens.empty() || index.passages.empty()) throw std::runtime_error("nothing to search");
    batch.add(std::span(tokens).first(std::min<std::size_t>(tokens.size(), MaxTokens)));
    const auto q = embed_all(pool, model, batch).front();

    const int n = int(index.passages.size()), shown = std::min(n, 5), near = std::min(n, 100);
    std::vector<float> score(n);
    pool.run((n + 255) / 256, [&](int c) { for (int i = c * 256; i < std::min(n, (c + 1) * 256); ++i) score[i] = log_overlap(q, index.passages[i]); });
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::partial_sort(order, order.begin() + near, std::greater{}, [&](int i) { return score[i]; });
    double sum = 0;
    for (float s : score) sum += std::exp(double(s - score[order[0]]));

    auto clip = [](const std::string& s) { return s.size() > 110 ? s.substr(0, 107) + "..." : s; };
    const auto axes = principal_axes(q);
    std::println("entropy {:.1f} nats, widest axis is {:.1f}x the narrowest\n", entropy(q), std::sqrt(axes.front().variance / axes.back().variance));
    for (int i : order | rv::take(shown)) std::println("  {:5.1f}%  {}", 100 * std::exp(double(score[i] - score[order[0]])) / sum, clip(index.texts[i]));
    for (int a = 0; a < 2; ++a) {  // the ends of the widest axes, among passages that are plausible matches
        auto along = [&](int i) { return dot(difference(index.passages[i].mean, q.mean).data(), axes[a].direction.data(), Dim); };
        std::vector<int> candidates(order.begin(), order.begin() + near);
        std::ranges::sort(candidates, {}, along);
        std::println("\naxis {} (standard deviation {:.2f}) runs from", a + 1, std::sqrt(axes[a].variance));
        for (int i : candidates | rv::take(2)) std::println("  -  {}", clip(index.texts[i]));
        std::println("to");
        for (int i : candidates | rv::reverse | rv::take(2)) std::println("  +  {}", clip(index.texts[i]));
    }
}

// ───────────────────────────── gradient check ─────────────────────────────

// Runs the whole pipeline in double precision and compares every kind of parameter with central differences.
bool check() {
    Pool pool(2);
    const Encoder encoder({.vocab = 50, .width = 24, .layers = 2, .heads = 3, .pool_heads = 2});
    auto weights = encoder.initial<double>(7);
    std::mt19937_64 rng(7);
    for (double& w : weights) w += std::normal_distribution(0., .1)(rng);  // away from the start, where block gradients nearly vanish
    Batch batch;
    for (int i = 0; i < 40; ++i) {
        std::vector<int> t(1 + rng() % 12);
        for (int& x : t) x = int(rng() % 50);
        batch.add(t);
    }
    Workspace<double> workspace;
    std::vector<double> grad(encoder.size), unused(encoder.size);
    workspace.gradient(pool, encoder, weights, batch, .1, grad);
    double worst = 0;
    int tested = 0;
    for (const Slot& s : encoder.slots)
        for (int k = 0; k < 8; ++k, ++tested) {
            const std::size_t i = s.at + rng() % (std::size_t(s.rows) * s.cols);
            const double saved = weights[i], h = 1e-6;
            auto loss = [&](double x) { weights[i] = x; return workspace.gradient(pool, encoder, weights, batch, .1, unused).loss; };
            const double numeric = (loss(saved + h) - loss(saved - h)) / (2 * h);
            weights[i] = saved;
            worst = std::max(worst, std::abs(numeric - grad[i]) / std::max(1e-4, std::abs(numeric) + std::abs(grad[i])));
        }
    std::println("{} gradients checked, worst relative error {:.1e}: {}", tested, worst, worst < 1e-5 ? "ok" : "FAILED");
    return worst < 1e-5;
}

// ───────────────────────────── command line ─────────────────────────────

int main(int argc, char** argv) try {
    Options o;
    const std::map<std::string, std::function<void(const std::string&)>, std::less<>> flags{
        {"--steps", [&](auto& v) { o.steps = std::stoi(v); }},     {"--batch", [&](auto& v) { o.batch = std::stoi(v); }},
        {"--rate", [&](auto& v) { o.rate = std::stof(v); }},       {"--beta", [&](auto& v) { o.beta = std::stof(v); }},
        {"--warmup", [&](auto& v) { o.warmup = std::stoi(v); }},   {"--report", [&](auto& v) { o.report = std::stoi(v); }},
        {"--threads", [&](auto& v) { o.threads = std::stoi(v); }}, {"--seed", [&](auto& v) { o.seed = std::stoull(v); }},
        {"--vocab", [&](auto& v) { o.config.vocab = std::stoi(v); }}, {"--width", [&](auto& v) { o.config.width = std::stoi(v); }},
        {"--layers", [&](auto& v) { o.config.layers = std::stoi(v); }}, {"--heads", [&](auto& v) { o.config.heads = std::stoi(v); }},
    };
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--resume") o.resume = true;
        else if (auto f = flags.find(a); f != flags.end() && i + 1 < argc) f->second(argv[++i]);
        else if (a.starts_with("--")) throw std::runtime_error("unknown or incomplete option " + a);
        else args.push_back(a);
    }
    if (o.batch < 2 || o.threads < 1 || o.report < 1 || o.warmup < 1 || o.config.vocab < 256 || o.config.layers < 0 || o.config.heads < 1 ||
        o.config.width % (2 * o.config.heads) || o.config.width % o.config.pool_heads)
        throw std::runtime_error("invalid options; width must be a multiple of 4 and of twice the head count");

    const std::string command = args.empty() ? "" : args[0];
    if (command == "check" && args.size() == 1) return check() ? 0 : 1;
    if (command == "train" && args.size() == 3) return train(args[1], args[2], o), 0;
    if (command == "eval" && args.size() == 3) return (is_labeled(args[1]) ? evaluate_senses : evaluate)(args[1], args[2], o), 0;
    if (command == "index" && args.size() == 4) return build_index(args[1], args[2], args[3], o), 0;
    if (command == "search" && args.size() == 4) return search(args[1], args[2], args[3], o), 0;
    std::println(stderr, "usage: ellipsoid check\n"
                         "       ellipsoid train  corpus.txt model.bin [--steps N] [--batch N] [--rate X] [--beta X] [--width N] [--layers N] [--heads N]\n"
                         "                        [--vocab N] [--warmup N] [--report N] [--threads N] [--seed N] [--resume]\n"
                         "       ellipsoid eval   heldout.txt model.bin\n"
                         "       ellipsoid index  corpus.txt model.bin index.bin\n"
                         "       ellipsoid search model.bin index.bin \"query\"");
    return 2;
} catch (const std::exception& e) {
    std::println(stderr, "error: {}", e.what());
    return 1;
}
