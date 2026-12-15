import math as pymath
from math import exp, sqrt

from xdsl.dialects import math
from xdsl.dialects.builtin import AnyFloat, FloatAttr, IntegerType
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    PythonValues,
    impl,
    register_impls,
)
from xdsl.utils.comparisons import to_signed
from xdsl.utils.hints import isa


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

    @impl(math.AbsFOp)
    def run_absf(
        self, interpreter: Interpreter, op: math.AbsFOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(pymath.fabs(arg.value.data), op.result.type),)

    @impl(math.CopySignOp)
    def run_copysign(
        self, interpreter: Interpreter, op: math.CopySignOp, args: PythonValues
    ) -> PythonValues:
        lhs, rhs = args
        assert isinstance(op.result.type, AnyFloat)
        return (
            FloatAttr(pymath.copysign(lhs.value.data, rhs.value.data), op.result.type),
        )

    @impl(math.PowFOp)
    def run_powf(
        self, interpreter: Interpreter, op: math.PowFOp, args: PythonValues
    ) -> PythonValues:
        lhs, rhs = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_pow(lhs.value.data, rhs.value.data), op.result.type),)

    @impl(math.FPowIOp)
    def run_fpowi(
        self, interpreter: Interpreter, op: math.FPowIOp, args: PythonValues
    ) -> PythonValues:
        lhs, rhs = args
        assert isinstance(op.result.type, AnyFloat)
        assert isa(op.rhs.type, IntegerType)
        power = to_signed(rhs.value.data, op.rhs.type.width.data)
        return (FloatAttr(_pow(lhs.value.data, float(power)), op.result.type),)

    @impl(math.ErfOp)
    def run_erf(
        self, interpreter: Interpreter, op: math.ErfOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(pymath.erf(arg.value.data), op.result.type),)


def _pow(base: float, exponent: float) -> float:
    """
    `base` to the power `exponent`, as C's pow gives it. Python's math.pow follows
    the same rules for special values, but raises where C returns an infinity
    (a pole or an overflow) or NaN (a negative base and a non-integer exponent).
    """
    try:
        return pymath.pow(base, exponent)
    except ValueError:
        if base == 0.0:
            # pow(±0, y) for y < 0 is a pole: -inf only for -0 and an odd integer y.
            negative = pymath.copysign(1.0, base) < 0 and _is_odd_integer(exponent)
            return -pymath.inf if negative else pymath.inf
        return pymath.nan
    except OverflowError:
        negative = base < 0 and _is_odd_integer(exponent)
        return -pymath.inf if negative else pymath.inf


def _is_odd_integer(value: float) -> bool:
    return pymath.isfinite(value) and value.is_integer() and value % 2 == 1
