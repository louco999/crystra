#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <Eigen/Core>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nb = nanobind;

namespace newtopas_native {

inline constexpr int kAbiVersion = 1;
inline constexpr int kMaxNativeThreads = 4;

inline constexpr bool kOpenMpEnabled =
#ifdef _OPENMP
    true;
#else
    false;
#endif

inline int raw_omp_max_threads() noexcept {
#ifdef _OPENMP
    const int max_t = omp_get_max_threads();
    return max_t > 0 ? max_t : 1;
#else
    return 1;
#endif
}

inline int clamp_threads(int requested = 0) noexcept {
    const int cap = std::min(kMaxNativeThreads, raw_omp_max_threads());
    if (requested > 0) {
        return std::min(requested, cap);
    }
    return cap;
}

inline void init_omp_thread_cap() noexcept {
#ifdef _OPENMP
    omp_set_dynamic(0);
    const int cap = clamp_threads();
    if (omp_get_max_threads() > cap) {
        omp_set_num_threads(cap);
    }
#endif
    Eigen::setNbThreads(1);
}

template <typename T>
using NbArray1DConst = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
using NbArray1DMut = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
using NbArray2DConst = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
using NbArray2DMut = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
using NbArray3DConst = nb::ndarray<const T, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig> make_numpy_1d(std::size_t n) {
    T* raw = n > 0 ? new T[n]() : new T[1]();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig>(raw, 1, shape, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<2>, nb::c_contig> make_numpy_2d(std::size_t r, std::size_t c) {
    const std::size_t tot = r * c;
    T* raw = tot > 0 ? new T[tot]() : new T[1]();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    std::size_t shape[2] = {r, c};
    return nb::ndarray<nb::numpy, T, nb::ndim<2>, nb::c_contig>(raw, 2, shape, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig> make_numpy_1d_uninit(std::size_t n) {
    T* raw = n > 0 ? new T[n] : new T[1]();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig>(raw, 1, shape, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T, nb::ndim<2>, nb::c_contig> make_numpy_2d_uninit(std::size_t r, std::size_t c) {
    const std::size_t tot = r * c;
    T* raw = tot > 0 ? new T[tot] : new T[1]();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    std::size_t shape[2] = {r, c};
    return nb::ndarray<nb::numpy, T, nb::ndim<2>, nb::c_contig>(raw, 2, shape, owner);
}

inline Eigen::Map<const Eigen::VectorXd> as_eigen_vec(const NbArray1DConst<double>& arr) {
    const auto n = static_cast<Eigen::Index>(arr.shape(0));
    if (n > 0 && arr.data() == nullptr) {
        throw std::invalid_argument("null ndarray data pointer");
    }
    return Eigen::Map<const Eigen::VectorXd>(n > 0 ? arr.data() : nullptr, n);
}

inline Eigen::Map<Eigen::VectorXd> as_eigen_vec_mut(NbArray1DMut<double>& arr) {
    const auto n = static_cast<Eigen::Index>(arr.shape(0));
    if (n > 0 && arr.data() == nullptr) {
        throw std::invalid_argument("null ndarray data pointer");
    }
    return Eigen::Map<Eigen::VectorXd>(n > 0 ? arr.data() : nullptr, n);
}

inline std::string compiler_string() {
#if defined(__clang__)
    return "Clang " + std::to_string(__clang_major__) + "." +
           std::to_string(__clang_minor__) + "." +
           std::to_string(__clang_patchlevel__);
#elif defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." +
           std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "Unknown";
#endif
}

inline std::string eigen_version_string() {
#ifdef EIGEN_VERSION_STRING
    return std::string(EIGEN_VERSION_STRING);
#elif defined(EIGEN_WORLD_VERSION)
    return std::to_string(EIGEN_WORLD_VERSION) + "." +
           std::to_string(EIGEN_MAJOR_VERSION) + "." +
           std::to_string(EIGEN_MINOR_VERSION);
#else
    return "unknown";
#endif
}

}  // namespace newtopas_native
