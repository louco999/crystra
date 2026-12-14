#pragma once

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace newtopas_native {

void register_jacobian_kernels(nb::module_& m_solver);

}  // namespace newtopas_native
