#pragma once

#include "common.hpp"

#include <cstdint>

namespace newtopas_native {

template <typename T>
using NbArray2DConst = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
using NbArray2DMut = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
using NbArray3DConst = nb::ndarray<const T, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

template <typename T>
using NbArray3DMut = nb::ndarray<T, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

void register_domain_kernels(nb::module_& m_domain);

}  // namespace newtopas_native
