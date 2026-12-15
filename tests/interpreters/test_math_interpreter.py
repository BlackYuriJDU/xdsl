import math as pymath
from collections.abc import Callable
from math import exp, inf, isnan, log, nan, sqrt

import pytest

from xdsl.dialects import test
from xdsl.dialects.builtin import FloatAttr, ModuleOp, f64
from xdsl.dialects.math import (
    AcoshOp,
    AsinhOp,
    AtanhOp,
    CoshOp,
    ExpOp,
    LogOp,
    SinhOp,
    SqrtOp,
    TanhOp,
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


HYPERBOLIC = [
    (SinhOp, pymath.sinh),
    (CoshOp, pymath.cosh),
    (TanhOp, pymath.tanh),
    (AsinhOp, pymath.asinh),
    (AtanhOp, pymath.atanh),
]


@pytest.mark.parametrize("op_type, function", HYPERBOLIC)
@pytest.mark.parametrize("value", [0.0, 0.5, -0.5, 0.25])
def test_hyperbolic(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[SinhOp | CoshOp | TanhOp | AsinhOp | AtanhOp],
    function: Callable[[float], float],
    value: float,
):
    op = op_type(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(function(value), f64)


@pytest.mark.parametrize("value", [1.0, 1.5, 10.0])
def test_acosh(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    (ret,) = interpreter.run_op(AcoshOp(operand_op), (FloatAttr(value, f64),))

    assert ret == FloatAttr(pymath.acosh(value), f64)


@pytest.mark.parametrize(
    "op_type, value, expected",
    [
        (SinhOp, 1000.0, inf),
        (SinhOp, -1000.0, -inf),
        (CoshOp, -1000.0, inf),
        (TanhOp, inf, 1.0),
        (AsinhOp, -inf, -inf),
        (AtanhOp, 1.0, inf),
        (AtanhOp, -1.0, -inf),
    ],
)
def test_hyperbolic_limits(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[SinhOp | CoshOp | TanhOp | AsinhOp | AtanhOp],
    value: float,
    expected: float,
):
    (ret,) = interpreter.run_op(op_type(operand_op), (FloatAttr(value, f64),))

    assert ret == FloatAttr(expected, f64)


@pytest.mark.parametrize(
    "op_type, value",
    [(AcoshOp, 0.5), (AcoshOp, -inf), (AtanhOp, 1.5), (AtanhOp, -2.0), (SinhOp, nan)],
)
def test_hyperbolic_outside_domain_is_nan(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[SinhOp | AcoshOp | AtanhOp],
    value: float,
):
    (ret,) = interpreter.run_op(op_type(operand_op), (FloatAttr(value, f64),))

    assert isnan(ret.value.data)
