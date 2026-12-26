from ..ir import Fn, Op, Reduction

ADDS = (Op.ADD, Op.WADD)
DEEPEST = 128
EXTREMES = {Fn.MAXIMUM: Reduction.MAX, Fn.MINIMUM: Reduction.MIN}
JOINS = {Reduction.SUM: Op.ADD, Reduction.PROD: Op.MUL}
NEUTRAL = {Reduction.SUM: 0, Reduction.PROD: 1}
SUBTRACTS = (Op.SUB, Op.WSUB)
