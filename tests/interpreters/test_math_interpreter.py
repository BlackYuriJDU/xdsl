import math as pymath
from math import exp, inf, isnan, log, nan, sqrt

import pytest

from xdsl.dialects import test
from xdsl.dialects.builtin import FloatAttr, IntegerAttr, ModuleOp, f64, i32
from xdsl.dialects.math import (
    AbsFOp,
    CopySignOp,
    ErfOp,
    ExpOp,
    FPowIOp,
    LogOp,
    PowFOp,
    SqrtOp,
)
from xdsl.interpreter import Interpreter
from xdsl.interpreters.math import MathFunctions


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


@pytest.mark.parametrize("value", [2.5, -2.5, -0.0, -inf])
def test_absf(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    (ret,) = interpreter.run_op(AbsFOp(operand_op), (FloatAttr(value, f64),))

    assert ret == FloatAttr(abs(value), f64)
    assert pymath.copysign(1.0, ret.value.data) == 1.0


@pytest.mark.parametrize(
    "lhs, rhs, expected",
    [(2.0, -1.0, -2.0), (-2.0, 3.0, 2.0), (0.0, -0.0, -0.0), (-inf, 0.0, inf)],
)
def test_copysign(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    lhs: float,
    rhs: float,
    expected: float,
):
    op = CopySignOp(operand_op, operand_op)

    (ret,) = interpreter.run_op(op, (FloatAttr(lhs, f64), FloatAttr(rhs, f64)))

    assert ret == FloatAttr(expected, f64)
    assert pymath.copysign(1.0, ret.value.data) == pymath.copysign(1.0, expected)


@pytest.mark.parametrize(
    "lhs, rhs, expected",
    [
        (2.0, 10.0, 1024.0),
        (4.0, 0.5, 2.0),
        (2.0, -2.0, 0.25),
        (-2.0, 3.0, -8.0),
        (nan, 0.0, 1.0),
        (1.0, nan, 1.0),
        # A pole: ±inf, negative only for -0 and an odd integer power.
        (0.0, -1.0, inf),
        (-0.0, -1.0, -inf),
        (-0.0, -2.0, inf),
        # An overflow, negative only for a negative base and an odd integer power.
        (10.0, 400.0, inf),
        (-10.0, 401.0, -inf),
        (-10.0, 400.0, inf),
    ],
)
def test_powf(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    lhs: float,
    rhs: float,
    expected: float,
):
    op = PowFOp(operand_op, operand_op)

    (ret,) = interpreter.run_op(op, (FloatAttr(lhs, f64), FloatAttr(rhs, f64)))

    assert ret == FloatAttr(expected, f64)


def test_powf_negative_base_and_fractional_power_is_nan(
    interpreter: Interpreter, operand_op: test.TestOp
):
    op = PowFOp(operand_op, operand_op)

    (ret,) = interpreter.run_op(op, (FloatAttr(-8.0, f64), FloatAttr(1 / 3, f64)))

    assert isnan(ret.value.data)


@pytest.mark.parametrize(
    "base, power, expected",
    [(2.0, 10, 1024.0), (2.0, -2, 0.25), (-3.0, 3, -27.0), (-0.0, -1, -inf)],
)
def test_fpowi(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    base: float,
    power: int,
    expected: float,
):
    power_op = test.TestOp(result_types=[i32])
    op = FPowIOp(operand_op, power_op)

    (ret,) = interpreter.run_op(op, (FloatAttr(base, f64), IntegerAttr(power, i32)))

    assert ret == FloatAttr(expected, f64)


@pytest.mark.parametrize("value", [0.0, 0.5, -0.5, 3.0, inf, -inf])
def test_erf(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    (ret,) = interpreter.run_op(ErfOp(operand_op), (FloatAttr(value, f64),))

    assert ret == FloatAttr(pymath.erf(value), f64)
