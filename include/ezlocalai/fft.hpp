#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ezlocalai {

// Self-contained double-precision 1D real-to-complex DFT plan.
// Uses iterative radix-2 Cooley-Tukey FFT for powers of two and Bluestein's
// chirp-z FFT for arbitrary sizes (O(N log N) for any N >= 1).
class RealDftPlan {
public:
    explicit RealDftPlan(size_t size) : size_(size) {
        if (size_ == 0 || size_ > (size_t(1) << 30))
            throw std::invalid_argument("Invalid DFT size");
        if (size_ == 1) return;
        const bool power_of_two = (size_ & (size_ - 1)) == 0;
        if (power_of_two) {
            fft_size_ = size_;
            use_bluestein_ = false;
            init_radix2(fft_size_);
        } else {
            use_bluestein_ = true;
            fft_size_ = 1;
            const size_t min_size = 2 * size_ - 1;
            while (fft_size_ < min_size) fft_size_ <<= 1;
            init_radix2(fft_size_);
            const double pi = std::acos(-1.0);
            chirp_.resize(size_);
            std::vector<std::complex<double>> kernel(fft_size_, {0.0, 0.0});
            const uint64_t two_n = 2 * static_cast<uint64_t>(size_);
            for (size_t k = 0; k < size_; ++k) {
                const uint64_t rem = (static_cast<uint64_t>(k) * static_cast<uint64_t>(k)) % two_n;
                const double angle = pi * static_cast<double>(rem) / static_cast<double>(size_);
                const double c = std::cos(angle);
                const double s = std::sin(angle);
                chirp_[k] = {c, -s};
                kernel[k] = {c, s};
                if (k > 0) kernel[fft_size_ - k] = {c, s};
            }
            fft_inplace(kernel, false);
            bluestein_kernel_ = std::move(kernel);
        }
    }

    size_t size() const noexcept { return size_; }
    size_t bins() const noexcept { return size_ / 2 + 1; }

    // Computes X[k] = sum_{j=0}^{N-1} input[j] * exp(-i * 2*pi*j*k / N) for k in [0, N/2].
    void forward(const double *input, std::vector<std::complex<double>> &output,
                 std::vector<std::complex<double>> &scratch) const {
        const size_t out_bins = bins();
        output.resize(out_bins);
        if (size_ == 1) {
            output[0] = {input[0], 0.0};
            return;
        }
        scratch.resize(fft_size_);
        if (!use_bluestein_) {
            for (size_t i = 0; i < size_; ++i) scratch[i] = {input[i], 0.0};
            fft_inplace(scratch, false);
            for (size_t k = 0; k < out_bins; ++k) output[k] = scratch[k];
            return;
        }
        for (size_t i = 0; i < size_; ++i) scratch[i] = input[i] * chirp_[i];
        for (size_t i = size_; i < fft_size_; ++i) scratch[i] = {0.0, 0.0};
        fft_inplace(scratch, false);
        for (size_t i = 0; i < fft_size_; ++i) scratch[i] *= bluestein_kernel_[i];
        fft_inplace(scratch, true);
        for (size_t k = 0; k < out_bins; ++k) output[k] = scratch[k] * chirp_[k];
    }

private:
    void init_radix2(size_t n) {
        bitrev_.resize(n);
        unsigned bits = 0;
        for (size_t v = n; v > 1; v >>= 1) ++bits;
        for (size_t i = 0; i < n; ++i) {
            size_t r = 0;
            for (unsigned b = 0; b < bits; ++b) {
                if ((i >> b) & 1U) r |= size_t(1) << (bits - 1 - b);
            }
            bitrev_[i] = r;
        }
        const double pi = std::acos(-1.0);
        twiddles_.resize(n / 2);
        for (size_t k = 0; k < n / 2; ++k) {
            const double angle = -2.0 * pi * static_cast<double>(k) / static_cast<double>(n);
            twiddles_[k] = {std::cos(angle), std::sin(angle)};
        }
    }

    void fft_inplace(std::vector<std::complex<double>> &data, bool inverse) const {
        const size_t n = fft_size_;
        for (size_t i = 0; i < n; ++i) {
            const size_t j = bitrev_[i];
            if (i < j) std::swap(data[i], data[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            const size_t half = len >> 1;
            const size_t step = n / len;
            for (size_t base = 0; base < n; base += len) {
                for (size_t k = 0; k < half; ++k) {
                    std::complex<double> w = twiddles_[k * step];
                    if (inverse) w = std::conj(w);
                    const auto u = data[base + k];
                    const auto v = data[base + k + half] * w;
                    data[base + k] = u + v;
                    data[base + k + half] = u - v;
                }
            }
        }
        if (inverse) {
            const double scale = 1.0 / static_cast<double>(n);
            for (auto &value : data) value *= scale;
        }
    }

    size_t size_ = 0;
    size_t fft_size_ = 0;
    bool use_bluestein_ = false;
    std::vector<size_t> bitrev_;
    std::vector<std::complex<double>> twiddles_;
    std::vector<std::complex<double>> chirp_;
    std::vector<std::complex<double>> bluestein_kernel_;
};

} // namespace ezlocalai
