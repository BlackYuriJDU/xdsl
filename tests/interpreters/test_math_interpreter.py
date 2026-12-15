from math import exp, log, sqrt

import pytest

from xdsl.dialects import test
from xdsl.dialects.builtin import (
    FloatAttr,
    IndexType,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    f64,
    i8,
    i32,
)
from xdsl.dialects.math import (
    AbsIOp,
    CountLeadingZerosOp,
    CountTrailingZerosOp,
    CtPopOp,
    ExpOp,
    IPowIOp,
    LogOp,
    SqrtOp,
)
from xdsl.interpreter import Interpreter
from xdsl.interpreters.math import MathFunctions
from xdsl.utils.exceptions import InterpretationError


@pytest.fixture
def operand_op() -> test.TestOp:
    return test.TestOp(result_types=[f64])


@pytest.fixture
def interpreter() -> Interpreter:
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(MathFunctions())
    return interpreter


@pytest.mark.parametrize("value", [0.0, 1.0, -1.0, 2.5, 0.25])
def test_exp(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    op = ExpOp(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(exp(value), f64)


@pytest.mark.parametrize("value", [0.0, 1.0, 4.0, 2.25])
def test_sqrt(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    op = SqrtOp(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(sqrt(value), f64)


@pytest.mark.parametrize("value", [1.0, 2.718281828, 10.0, 0.5])
def test_log(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    op = LogOp(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(log(value), f64)


def _run_integer(
    interpreter: Interpreter,
    op_type: type[AbsIOp | CountLeadingZerosOp | CountTrailingZerosOp | CtPopOp],
    value: int,
    value_type: IntegerType,
) -> IntegerAttr:
    op = op_type(test.TestOp(result_types=[value_type]))
    (ret,) = interpreter.run_op(op, (IntegerAttr(value, value_type),))
    return ret


@pytest.mark.parametrize(
    "value, expected",
    [(5, 5), (-5, 5), (0, 0), (-128, -128), (127, 127)],
)
def test_absi(interpreter: Interpreter, value: int, expected: int):
    assert _run_integer(interpreter, AbsIOp, value, i8) == IntegerAttr(expected, i8)


@pytest.mark.parametrize(
    "op_type, value, expected",
    [
        (CountLeadingZerosOp, 0, 8),
        (CountLeadingZerosOp, 1, 7),
        (CountLeadingZerosOp, 0x10, 3),
        (CountLeadingZerosOp, -1, 0),
        (CountTrailingZerosOp, 0, 8),
        (CountTrailingZerosOp, 1, 0),
        (CountTrailingZerosOp, 0x28, 3),
        (CountTrailingZerosOp, -128, 7),
        (CtPopOp, 0, 0),
        (CtPopOp, 0x2D, 4),
        (CtPopOp, -1, 8),
        (CtPopOp, -128, 1),
    ],
)
def test_bit_counts(
    interpreter: Interpreter,
    op_type: type[CountLeadingZerosOp | CountTrailingZerosOp | CtPopOp],
    value: int,
    expected: int,
):
    assert _run_integer(interpreter, op_type, value, i8) == IntegerAttr(expected, i8)


def test_bit_counts_of_index(interpreter: Interpreter):
    op = CountLeadingZerosOp(test.TestOp(result_types=[IndexType()]))

    (ret,) = interpreter.run_op(op, (IntegerAttr(1, IndexType()),))

    assert ret.value.data == interpreter.index_bitwidth - 1


@pytest.mark.parametrize(
    "base, power, expected",
    [
        (2, 10, 1024),
        (-3, 3, -27),
        (7, 0, 1),
        (0, 0, 1),
        # Wraps modulo 2^32.
        (2, 31, -(2**31)),
        (3, 40, 3**40 % 2**32),
        # Negative powers: only 1 and -1 have a non-zero result.
        (1, -5, 1),
        (-1, -3, -1),
        (-1, -4, 1),
        (2, -1, 0),
        (-5, -2, 0),
    ],
)
def test_ipowi(interpreter: Interpreter, base: int, power: int, expected: int):
    operand = test.TestOp(result_types=[i32])
    op = IPowIOp(operand, operand)

    (ret,) = interpreter.run_op(op, (IntegerAttr(base, i32), IntegerAttr(power, i32)))

    assert ret == IntegerAttr(expected, i32)


def test_ipowi_zero_to_a_negative_power(interpreter: Interpreter):
    operand = test.TestOp(result_types=[i32])
    op = IPowIOp(operand, operand)

    with pytest.raises(InterpretationError, match="zero to a negative power"):
        interpreter.run_op(op, (IntegerAttr(0, i32), IntegerAttr(-1, i32)))
