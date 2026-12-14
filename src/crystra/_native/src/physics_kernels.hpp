#pragma once

#include "common.hpp"

#include <cstdint>

namespace newtopas_native {

enum class PeakKind : std::int32_t {
    FP = 0,
    PV = 1,
    SPV = 2,
    PVII = 3,
    SPVII = 4,
};

enum class ConvOpKind : std::int32_t {
    AXIAL_CONV = 0,
    CIRCLES_CONV = 1,
    HAT = 2,
    STACKED_HATS = 3,
    ONE_ON_X = 4,
    EXP_CONV_CONST = 5,
    CAPILLARY = 6,
    LPSD = 7,
    GAUSS = 8,
    LOR = 9,
    PRECOMPUTED_KERNEL = 10,
    STACK_PUSH = 11,
    STACK_BRING_2ND = 12,
    STACK_ADD_POP = 13,
    STACK_SCALE_TOP = 14,
    STACK_SET_AREA = 15,
};

enum class BeamMode : std::int32_t {
    PARALLEL = 0,
    DIVERGENT = 1,
    CONVERGENT = 2,
};

enum class WppmShapeKind : std::int32_t {
    CUSTOM = -1,
    SPHERE = 0,
    CUBE = 1,
    OCTAHEDRON = 2,
};

void register_physics_kernels(nb::module_& m_physics);

}  // namespace newtopas_native
