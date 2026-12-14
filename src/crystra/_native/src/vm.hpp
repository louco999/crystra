#pragma once

#include "common.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace newtopas_native {

enum class VmOp : std::int32_t {
    OP_PUSH_CONST = 0,
    OP_LOAD_PRM = 1,
    OP_LOAD_RES_SCALAR = 2,
    OP_LOAD_RES_ARRAY = 3,
    OP_LOAD_CNODE = 4,
    OP_LOAD_LOC = 5,
    OP_STORE_LOC = 6,
    OP_POP = 7,
    OP_ZERO_DX = 8,
    OP_UPLUS = 9,
    OP_NEG = 10,
    OP_NOT = 11,
    OP_TO_BOOL = 12,
    OP_ADD = 13,
    OP_SUB = 14,
    OP_MUL = 15,
    OP_DIV = 16,
    OP_POW = 17,
    OP_LT = 18,
    OP_LE = 19,
    OP_GT = 20,
    OP_GE = 21,
    OP_EQ = 22,
    OP_NE = 23,
    OP_JMP = 24,
    OP_JMP_IF_FALSE = 25,
    OP_DUP_JMP_IF_FALSE = 26,
    OP_DUP_JMP_IF_TRUE = 27,
    OP_LOOP_CHECK = 28,
    OP_CALL_FN = 29,
    OP_RET = 30,
    OP_CALL_CB = 31,

    // 1-arg math builtins
    OP_ABS = 32,
    OP_SQRT = 33,
    OP_EXP = 34,
    OP_LN = 35,
    OP_LOG10 = 36,
    OP_SIN = 37,
    OP_COS = 38,
    OP_TAN = 39,
    OP_ASIN = 40,
    OP_ACOS = 41,
    OP_ATAN = 42,
    OP_SINH = 43,
    OP_COSH = 44,
    OP_TANH = 45,
    OP_FLOOR = 46,
    OP_CEIL = 47,
    OP_ROUND = 48,
    OP_INT = 49,
    OP_SIGN = 50,
    OP_ERF = 51,
    OP_ERFC = 52,
    OP_GAMMA_APPROX = 53,
    OP_GAMMA_LN = 54,
    OP_AB_CYL_CORR = 55,
    OP_AL_CYL_CORR = 56,

    // 2-arg math builtins
    OP_ATAN2 = 57,
    OP_MOD = 58,
    OP_MIN = 59,
    OP_MAX = 60,
    OP_GAMMA_P = 61,
    OP_GAMMA_Q = 62,
    OP_VOIGT_FWHM_GL = 63,
    OP_PV_LOR_FROM_GL = 64,
    OP_VOIGT_IB_GL = 65,

    // 4-arg math builtins
    OP_LN_NORMAL_X_AT_CD = 66,

    // Inline ConstantNode AD-suppression markers
    OP_ENTER_CONST = 67,
    OP_EXIT_CONST = 68,
};

struct PreambleOp {
    std::int32_t is_cnode = 0;
    std::int32_t slot = 0;
    std::int32_t pc_start = 0;
    std::int32_t pc_end = 0;
};

struct FnMeta {
    std::int32_t pc_start = 0;
    std::int32_t pc_end = 0;
    std::int32_t n_args = 0;
    std::int32_t n_locals = 0;
};

struct SlInst {
    VmOp op = VmOp::OP_PUSH_CONST;
    std::int32_t arg = 0;
    std::uint8_t dst = 0;
    std::uint8_t s1 = 0;
    std::uint8_t s2 = 0;
    bool is_inv = false;
};

struct SlBatchPlan {
    static constexpr int kMaxRegs = 64;
    static constexpr int kChunk = 16;
    std::vector<SlInst> inv_insts;
    std::vector<SlInst> var_insts;
    std::uint8_t out_reg = 0;
    int n_regs = 0;
    bool out_is_inv = false;
};

struct VmProgram {
    std::vector<std::int32_t> code;  // pairs: (op, arg)
    std::vector<double> const_pool;
    std::int32_t main_pc_start = 0;
    std::int32_t main_pc_end = 0;
    std::vector<PreambleOp> preamble;
    std::vector<FnMeta> funcs;
    std::int32_t n_base_prms = 0;
    std::int32_t n_total_prms = 0;
    std::int32_t n_consts = 0;
    std::int32_t n_locals = 0;
    std::int32_t n_res_scalars = 0;
    std::int32_t n_res_arrays = 0;
    std::int32_t n_cbs = 0;
    std::vector<std::int32_t> dep_active_indices;
    bool has_callbacks = false;
    mutable std::mutex sl_cache_mtx;
    mutable std::size_t cached_sl_narr = static_cast<std::size_t>(-1);
    mutable std::shared_ptr<const SlBatchPlan> cached_sl_plan;
};

void register_vm_kernels(nb::module_& m_vm);

}  // namespace newtopas_native
