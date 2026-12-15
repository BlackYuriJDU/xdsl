import math as pymath
from collections.abc import Callable
from math import exp, inf, isnan, log, nan, sqrt

import pytest

from xdsl.dialects import test
from xdsl.dialects.builtin import FloatAttr, ModuleOp, f64
from xdsl.dialects.math import (
    CbrtOp,
    Exp2Op,
    ExpM1Op,
    ExpOp,
    Log1pOp,
    Log2Op,
    Log10Op,
    LogOp,
    RsqrtOp,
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


def _rsqrt(value: float) -> float:
    return 1.0 / pymath.sqrt(value)


EXPONENTIAL_AND_LOGARITHMIC = [
    (Exp2Op, pymath.exp2),
    (ExpM1Op, pymath.expm1),
    (Log2Op, pymath.log2),
    (Log10Op, pymath.log10),
    (Log1pOp, pymath.log1p),
    (CbrtOp, pymath.cbrt),
    (RsqrtOp, _rsqrt),
]


@pytest.mark.parametrize("op_type, function", EXPONENTIAL_AND_LOGARITHMIC)
@pytest.mark.parametrize("value", [0.25, 1.0, 2.0, 10.0, 1e-10])
def test_exponential_and_logarithmic(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[Exp2Op | ExpM1Op | Log2Op | Log10Op | Log1pOp | CbrtOp | RsqrtOp],
    function: Callable[[float], float],
    value: float,
):
    op = op_type(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(function(value), f64)


@pytest.mark.parametrize(
    "op_type, value, expected",
    [
        (Exp2Op, 2000.0, inf),
        (Exp2Op, -inf, 0.0),
        (ExpM1Op, 2000.0, inf),
        (ExpM1Op, -inf, -1.0),
        (Log2Op, 0.0, -inf),
        (Log10Op, -0.0, -inf),
        (Log1pOp, -1.0, -inf),
        (Log2Op, inf, inf),
        (CbrtOp, -8.0, -2.0),
        (RsqrtOp, 0.0, inf),
        (RsqrtOp, -0.0, -inf),
        (RsqrtOp, inf, 0.0),
    ],
)
def test_exponential_and_logarithmic_limits(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[Exp2Op | ExpM1Op | Log2Op | Log10Op | Log1pOp | CbrtOp | RsqrtOp],
    value: float,
    expected: float,
):
    (ret,) = interpreter.run_op(op_type(operand_op), (FloatAttr(value, f64),))

    assert ret == FloatAttr(expected, f64)


@pytest.mark.parametrize(
    "op_type, value",
    [
        (Log2Op, -1.0),
        (Log10Op, -inf),
        (Log1pOp, -2.0),
        (RsqrtOp, -4.0),
        (Exp2Op, nan),
        (Log2Op, nan),
    ],
)
def test_exponential_and_logarithmic_outside_domain_is_nan(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[Exp2Op | Log2Op | Log10Op | Log1pOp | RsqrtOp],
    value: float,
):
    (ret,) = interpreter.run_op(op_type(operand_op), (FloatAttr(value, f64),))

    assert isnan(ret.value.data)
