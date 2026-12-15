from math import exp, sqrt

from xdsl.dialects import math
from xdsl.dialects.builtin import AnyFloat, FloatAttr, IndexType, IntegerType
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    PythonValues,
    impl,
    register_impls,
)
from xdsl.interpreters.builtin import scalar_attr
from xdsl.ir import Attribute
from xdsl.utils.comparisons import to_signed, to_unsigned
from xdsl.utils.exceptions import InterpretationError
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

    @impl(math.AbsIOp)
    def run_absi(
        self, interpreter: Interpreter, op: math.AbsIOp, args: PythonValues
    ) -> PythonValues:
        bitwidth = _int_bitwidth(interpreter, op.result.type)
        value = to_signed(args[0].value.data, bitwidth)
        # The minimum signed value is its own absolute value: the result wraps.
        return (scalar_attr(abs(value), op.result.type, interpreter.index_bitwidth),)

    @impl(math.CountLeadingZerosOp)
    def run_ctlz(
        self,
        interpreter: Interpreter,
        op: math.CountLeadingZerosOp,
        args: PythonValues,
    ) -> PythonValues:
        bitwidth = _int_bitwidth(interpreter, op.result.type)
        value = to_unsigned(args[0].value.data, bitwidth)
        return (
            scalar_attr(
                bitwidth - value.bit_length(),
                op.result.type,
                interpreter.index_bitwidth,
            ),
        )

    @impl(math.CountTrailingZerosOp)
    def run_cttz(
        self,
        interpreter: Interpreter,
        op: math.CountTrailingZerosOp,
        args: PythonValues,
    ) -> PythonValues:
        bitwidth = _int_bitwidth(interpreter, op.result.type)
        value = to_unsigned(args[0].value.data, bitwidth)
        # The lowest set bit is value & -value; zero has none and counts all bits.
        zeros = (value & -value).bit_length() - 1 if value else bitwidth
        return (scalar_attr(zeros, op.result.type, interpreter.index_bitwidth),)

    @impl(math.CtPopOp)
    def run_ctpop(
        self, interpreter: Interpreter, op: math.CtPopOp, args: PythonValues
    ) -> PythonValues:
        bitwidth = _int_bitwidth(interpreter, op.result.type)
        value = to_unsigned(args[0].value.data, bitwidth)
        return (
            scalar_attr(
                bin(value).count("1"), op.result.type, interpreter.index_bitwidth
            ),
        )

    @impl(math.IPowIOp)
    def run_ipowi(
        self, interpreter: Interpreter, op: math.IPowIOp, args: PythonValues
    ) -> PythonValues:
        bitwidth = _int_bitwidth(interpreter, op.result.type)
        base = to_signed(args[0].value.data, bitwidth)
        power = to_signed(args[1].value.data, bitwidth)
        if power >= 0:
            # Wraps modulo 2^bitwidth, as repeated multiplication does.
            result = pow(base, power, 1 << bitwidth)
        elif base == 0:
            raise InterpretationError("math.ipowi: zero to a negative power")
        elif base == 1:
            result = 1
        elif base == -1:
            result = -1 if power % 2 else 1
        else:
            # The reciprocal of any other base truncates to zero.
            result = 0
        return (scalar_attr(result, op.result.type, interpreter.index_bitwidth),)


def _int_bitwidth(interpreter: Interpreter, typ: Attribute) -> int:
    if isa(typ, IntegerType):
        return typ.width.data
    if isinstance(typ, IndexType):
        return interpreter.index_bitwidth
    raise InterpretationError(f"unexpected integer type {typ}")
