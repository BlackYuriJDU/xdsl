import math as pymath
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

    @impl(math.SinhOp)
    def run_sinh(
        self, interpreter: Interpreter, op: math.SinhOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_sinh(arg.value.data), op.result.type),)

    @impl(math.CoshOp)
    def run_cosh(
        self, interpreter: Interpreter, op: math.CoshOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_cosh(arg.value.data), op.result.type),)

    @impl(math.TanhOp)
    def run_tanh(
        self, interpreter: Interpreter, op: math.TanhOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_tanh(arg.value.data), op.result.type),)

    @impl(math.AsinhOp)
    def run_asinh(
        self, interpreter: Interpreter, op: math.AsinhOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_asinh(arg.value.data), op.result.type),)

    @impl(math.AcoshOp)
    def run_acosh(
        self, interpreter: Interpreter, op: math.AcoshOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_acosh(arg.value.data), op.result.type),)

    @impl(math.AtanhOp)
    def run_atanh(
        self, interpreter: Interpreter, op: math.AtanhOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_atanh(arg.value.data), op.result.type),)


# Python's math functions raise where libm returns an infinity or NaN. These
# give the libm results: an overflow is an infinity of the result's sign, and
# an operand outside the domain gives NaN.


def _sinh(value: float) -> float:
    try:
        return pymath.sinh(value)
    except OverflowError:
        return pymath.copysign(pymath.inf, value)


def _cosh(value: float) -> float:
    try:
        return pymath.cosh(value)
    except OverflowError:
        return pymath.inf


def _tanh(value: float) -> float:
    return pymath.tanh(value)


def _asinh(value: float) -> float:
    return pymath.asinh(value)


def _acosh(value: float) -> float:
    # acosh(x) for x < 1 is NaN.
    return pymath.acosh(value) if value >= 1.0 else pymath.nan


def _atanh(value: float) -> float:
    # atanh(±1) is ±inf (a pole), and NaN outside [-1, 1].
    if abs(value) == 1.0:
        return pymath.copysign(pymath.inf, value)
    return pymath.atanh(value) if abs(value) < 1.0 else pymath.nan
