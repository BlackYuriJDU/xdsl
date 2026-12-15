import math as pymath
from collections.abc import Callable
from math import exp, sqrt

from xdsl.dialects import math
from xdsl.dialects.builtin import AnyFloat, FloatAttr
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    PythonValues,
    impl,
    register_impls,
)


@register_impls
class MathFunctions(InterpreterFunctions):
    @impl(math.ExpOp)
    def run_exp(
        self, interpreter: Interpreter, op: math.ExpOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(exp(arg.value.data), op.result.type),)

    @impl(math.SqrtOp)
    def run_sqrt(
        self, interpreter: Interpreter, op: math.SqrtOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(sqrt(arg.value.data), op.result.type),)

    @impl(math.LogOp)
    def run_log(
        self, interpreter: Interpreter, op: math.LogOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        from math import log

        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(log(arg.value.data), op.result.type),)

    @impl(math.Exp2Op)
    def run_exp2(
        self, interpreter: Interpreter, op: math.Exp2Op, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_exp2(arg.value.data), op.result.type),)

    @impl(math.ExpM1Op)
    def run_expm1(
        self, interpreter: Interpreter, op: math.ExpM1Op, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_expm1(arg.value.data), op.result.type),)

    @impl(math.Log2Op)
    def run_log2(
        self, interpreter: Interpreter, op: math.Log2Op, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_log2(arg.value.data), op.result.type),)

    @impl(math.Log10Op)
    def run_log10(
        self, interpreter: Interpreter, op: math.Log10Op, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_log10(arg.value.data), op.result.type),)

    @impl(math.Log1pOp)
    def run_log1p(
        self, interpreter: Interpreter, op: math.Log1pOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_log1p(arg.value.data), op.result.type),)

    @impl(math.CbrtOp)
    def run_cbrt(
        self, interpreter: Interpreter, op: math.CbrtOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_cbrt(arg.value.data), op.result.type),)

    @impl(math.RsqrtOp)
    def run_rsqrt(
        self, interpreter: Interpreter, op: math.RsqrtOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_rsqrt(arg.value.data), op.result.type),)


# Python's math functions raise where libm returns an infinity or NaN. These
# give the libm results: an overflow is +inf, a pole is -inf (or ±inf for
# rsqrt), and an operand outside the domain gives NaN.


def _exp2(value: float) -> float:
    try:
        return pymath.exp2(value)
    except OverflowError:
        return pymath.inf


def _expm1(value: float) -> float:
    try:
        return pymath.expm1(value)
    except OverflowError:
        return pymath.inf


def _logarithm(log: Callable[[float], float], value: float, pole: float) -> float:
    if value == pole:
        return -pymath.inf
    return log(value) if value > pole else pymath.nan


def _log2(value: float) -> float:
    return _logarithm(pymath.log2, value, 0.0)


def _log10(value: float) -> float:
    return _logarithm(pymath.log10, value, 0.0)


def _log1p(value: float) -> float:
    return _logarithm(pymath.log1p, value, -1.0)


def _cbrt(value: float) -> float:
    return pymath.cbrt(value)


def _rsqrt(value: float) -> float:
    if value == 0.0:
        # 1 / sqrt(±0) is ±inf.
        return pymath.copysign(pymath.inf, value)
    return 1.0 / pymath.sqrt(value) if value > 0.0 else pymath.nan
