#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "rich",
#     "scipy>=1.16.3",
#     "tushare>=1.4.24",
#     "typer",
#     "z3-solver==4.15.4.0",
# ]
# ///

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import z3

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET_FILE = REPO_ROOT / "fund_portfolio_rebalancing" / "rebalance_portfolio.py"


def load_target_module():
    spec = importlib.util.spec_from_file_location("rebalance_portfolio", TARGET_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载目标模块: {TARGET_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def z3_to_float(model: z3.ModelRef, expr: z3.ExprRef) -> float:
    val = model.eval(expr, model_completion=True)
    if z3.is_int_value(val):
        return float(val.as_long())
    if z3.is_rational_value(val):
        return float(val.numerator_as_long()) / float(val.denominator_as_long())
    raise TypeError(f"不支持的 Z3 数值类型: {val}")


def z3_to_int(model: z3.ModelRef, expr: z3.ExprRef) -> int:
    val = model.eval(expr, model_completion=True)
    return int(val.as_long())


@dataclass
class CheckOutcome:
    check_id: str
    title: str
    code_ref: str
    scope: str
    status: str
    detail: str


def model_round_to_int_with_fixed_sum(
    solver: z3.Solver,
    values: list[z3.ArithRef],
    total_int: z3.ArithRef,
    prefix: str,
) -> list[z3.ArithRef]:
    n = len(values)
    floors = [z3.Int(f"{prefix}_floor_{i}") for i in range(n)]
    fracs = [z3.Real(f"{prefix}_frac_{i}") for i in range(n)]
    for i in range(n):
        solver.add(z3.ToReal(floors[i]) <= values[i])
        solver.add(values[i] < z3.ToReal(floors[i] + 1))
        solver.add(fracs[i] == values[i] - z3.ToReal(floors[i]))

    diff = z3.Int(f"{prefix}_diff")
    quotient = z3.Int(f"{prefix}_q")
    remainder = z3.Int(f"{prefix}_rem")
    solver.add(diff == total_int - z3.Sum(floors))
    solver.add(diff == quotient * n + remainder)
    solver.add(remainder >= 0, remainder < n)

    ranks = [z3.Int(f"{prefix}_rank_{i}") for i in range(n)]
    for i in range(n):
        better_count = z3.Sum(
            [
                z3.If(
                    z3.Or(fracs[j] > fracs[i], z3.And(fracs[j] == fracs[i], j < i)),
                    1,
                    0,
                )
                for j in range(n)
                if j != i
            ]
        )
        solver.add(ranks[i] == better_count)

    outputs = [z3.Int(f"{prefix}_out_{i}") for i in range(n)]
    for i in range(n):
        increment = z3.If(ranks[i] < remainder, 1, 0)
        solver.add(outputs[i] == floors[i] + quotient + increment)

    return outputs


def check_p1a_round_sum_general(module, n: int) -> CheckOutcome:
    solver = z3.Solver()
    values = [z3.Real(f"v_{i}") for i in range(n)]
    total_int = z3.Int("total_int")

    outputs = model_round_to_int_with_fixed_sum(solver, values, total_int, "p1a")
    solver.add(z3.Sum(outputs) != total_int)

    if solver.check() == z3.unsat:
        probe_cases = [
            (np.array([1.3333, 0.6667, 0.0] + [0.0] * max(0, n - 3))[:n], 0),
            (np.array([0.1, 0.2, 0.3] + [0.0] * max(0, n - 3))[:n], 10),
            (np.array([5.9, 5.8, 5.7] + [0.0] * max(0, n - 3))[:n], -5),
        ]
        for v_arr, t_int in probe_cases:
            real_out = module.round_to_int_with_fixed_sum(v_arr, t_int)
            if int(real_out.sum()) != t_int:
                return CheckOutcome(
                    check_id="P1a",
                    title="round_to_int_with_fixed_sum 资金守恒（无前置条件）",
                    code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum",
                    scope=f"N={n}，任意无界实数 values 与任意整数 total_int",
                    status="VIOLATED",
                    detail=(
                        f"真实代码违反守恒: values={v_arr.tolist()}, total_int={t_int} -> "
                        f"输出={real_out.tolist()}, sum={int(real_out.sum())} != {t_int}"
                    ),
                )
        return CheckOutcome(
            check_id="P1a",
            title="round_to_int_with_fixed_sum 资金守恒（无前置条件）",
            code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum",
            scope=f"N={n}，任意无界实数 values 与任意整数 total_int",
            status="PROVED",
            detail="Z3 在无界实数/整数域下证明 UNSAT，且真实代码通过越界总额探针。",
        )

    m = solver.model()
    v_arr = np.array([z3_to_float(m, v) for v in values], dtype=float)
    t_int = z3_to_int(m, total_int)
    real_out = module.round_to_int_with_fixed_sum(v_arr, t_int)
    confirmed = int(real_out.sum()) != t_int
    status = "VIOLATED" if confirmed else "MODEL_MISMATCH"
    return CheckOutcome(
        check_id="P1a",
        title="round_to_int_with_fixed_sum 资金守恒（无前置条件）",
        code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum",
        scope=f"N={n}，任意无界实数 values 与任意整数 total_int",
        status=status,
        detail=(
            f"反例: values={v_arr.tolist()}, total_int={t_int} -> "
            f"真实输出={real_out.tolist()}, sum={int(real_out.sum())} != {t_int}"
        ),
    )


def check_p1b_round_sum_with_precondition(module, n: int) -> CheckOutcome:
    solver = z3.Solver()
    values = [z3.Real(f"v_{i}") for i in range(n)]
    total_int = z3.Int("total_int")
    solver.add(z3.Sum(values) > z3.ToReal(total_int) - 1)
    solver.add(z3.Sum(values) < z3.ToReal(total_int) + 1)

    outputs = model_round_to_int_with_fixed_sum(solver, values, total_int, "p1b")
    solver.add(z3.Sum(outputs) != total_int)

    res = solver.check()
    if res != z3.unsat:
        return CheckOutcome(
            check_id="P1b",
            title="round_to_int_with_fixed_sum 资金守恒（前置条件 |sum(values)-total_int| < 1）",
            code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum",
            scope=f"N={n}，任意无界实数 values 与任意整数 total_int，满足 |sum(values) - total_int| < 1",
            status="VIOLATED",
            detail=f"模型求解结果: {res}",
        )

    witness_cases = [
        (np.array([1.4, 1.4, 0.2] + [0.0] * max(0, n - 3))[:n], 3),
        (np.array([0.6, 0.6, 0.8] + [0.0] * max(0, n - 3))[:n], 2),
        (np.array([-0.4, -0.4, -0.2] + [0.0] * max(0, n - 3))[:n], -1),
    ]
    for v_arr, t_int in witness_cases:
        real_out = module.round_to_int_with_fixed_sum(v_arr, t_int)
        if int(real_out.sum()) != t_int:
            return CheckOutcome(
                check_id="P1b",
                title="round_to_int_with_fixed_sum 资金守恒（前置条件 |sum(values)-total_int| < 1）",
                code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum",
                scope=f"N={n}，任意无界实数 values 与任意整数 total_int，满足 |sum(values) - total_int| < 1",
                status="VIOLATED",
                detail=(
                    f"真实代码违反守恒: values={v_arr.tolist()}, total_int={t_int} -> "
                    f"输出={real_out.tolist()}, sum={int(real_out.sum())} != {t_int}"
                ),
            )

    return CheckOutcome(
        check_id="P1b",
        title="round_to_int_with_fixed_sum 资金守恒（前置条件 |sum(values)-total_int| < 1）",
        code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum",
        scope=f"N={n}，任意无界实数 values 与任意整数 total_int，满足 |sum(values) - total_int| < 1",
        status="PROVED",
        detail="Z3 在无界实数/整数域下证明 UNSAT，且真实代码通过边界证例校验。",
    )


def check_p2_buy_mode_sign_under_tol(module, n: int) -> CheckOutcome:
    solver = z3.Solver()
    tol = z3.Q(1, 10**6)
    values = [z3.Real(f"v_{i}") for i in range(n)]
    total_int = z3.Int("total_int")
    solver.add(total_int >= 0, total_int <= 1000)
    for v in values:
        solver.add(v >= -tol, v <= 1000)
    solver.add(z3.Sum(values) >= z3.ToReal(total_int) - tol)
    solver.add(z3.Sum(values) <= z3.ToReal(total_int) + tol)

    outputs = model_round_to_int_with_fixed_sum(solver, values, total_int, "p2")
    solver.add(z3.Or([out < 0 for out in outputs]))

    res = solver.check()
    if res == z3.unsat:
        v_probe = np.array([-1e-7, 1.0 + 1e-7] + [0.0] * max(0, n - 2))[:n]
        real_round = module.round_to_int_with_fixed_sum(v_probe, 1)
        c_probe = np.array([100.0, 0.0] + [0.0] * max(0, n - 2))[:n]
        w_probe = np.array([0.0, 1.0] + [0.0] * max(0, n - 2))[:n]
        real_opt = module.optimize_integer_allocation(
            continuous_allocations=np.array([1.0, 0.0] + [0.0] * max(0, n - 2))[:n],
            total_int=1,
            current_values=c_probe,
            target_weights=w_probe,
            target_total_value=101.0,
            mode="buy",
        )
        if bool(np.any(real_round < 0)) or bool(np.any(real_opt < 0)):
            return CheckOutcome(
                check_id="P2",
                title="buy 模式舍入与搜索后非负性（SLSQP 容差 1e-6 内）",
                code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum + optimize_integer_allocation",
                scope=f"N={n}，total_int in [0, 1000]，values[i] >= -1e-6，|sum(values) - total_int| <= 1e-6",
                status="VIOLATED",
                detail=f"真实代码违反 buy 非负性: round={real_round.tolist()}, opt={real_opt.tolist()}",
            )
        return CheckOutcome(
            check_id="P2",
            title="buy 模式舍入与搜索后非负性（SLSQP 容差 1e-6 内）",
            code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum + optimize_integer_allocation",
            scope=f"N={n}，total_int in [0, 1000]，values[i] >= -1e-6，|sum(values) - total_int| <= 1e-6",
            status="PROVED",
            detail="Z3 证明 UNSAT，且真实代码在容差边界与 buy 搜索探针上均满足非负。",
        )

    m = solver.model()
    v_arr = np.array([z3_to_float(m, v) for v in values], dtype=float)
    t_int = z3_to_int(m, total_int)
    real_out = module.round_to_int_with_fixed_sum(v_arr, t_int)
    confirmed = bool(np.any(real_out < 0))
    status = "VIOLATED" if confirmed else "MODEL_MISMATCH"
    return CheckOutcome(
        check_id="P2",
        title="buy 模式舍入与搜索后非负性（SLSQP 容差 1e-6 内）",
        code_ref="rebalance_portfolio.py:round_to_int_with_fixed_sum + optimize_integer_allocation",
        scope=f"N={n}，total_int in [0, 1000]，values[i] >= -1e-6，|sum(values) - total_int| <= 1e-6",
        status=status,
        detail=(
            f"反例: values={v_arr.tolist()}, total_int={t_int} -> "
            f"真实输出={real_out.tolist()}（含负分配，违反 buy 模式）"
        ),
    )


def check_p3_no_short_selling(module, n: int) -> CheckOutcome:
    solver = z3.Solver()
    current = [z3.Real(f"c_{i}") for i in range(n)]
    c_floor = [z3.Int(f"cf_{i}") for i in range(n)]
    lower = [z3.Int(f"lo_{i}") for i in range(n)]
    alloc = [z3.Int(f"a_{i}") for i in range(n)]
    add_cap = z3.Int("A")

    for i in range(n):
        solver.add(current[i] >= 0, current[i] <= 1000)
        solver.add(z3.ToReal(c_floor[i]) <= current[i])
        solver.add(current[i] < z3.ToReal(c_floor[i] + 1))
        solver.add(lower[i] == -c_floor[i])
        solver.add(alloc[i] >= lower[i])

    solver.add(add_cap >= z3.Sum(lower))
    solver.add(z3.Sum(alloc) == add_cap)
    solver.add(z3.Or([current[i] + z3.ToReal(alloc[i]) < 0 for i in range(n)]))

    res = solver.check()
    if res != z3.unsat:
        return CheckOutcome(
            check_id="P3",
            title="变动后持仓市值非负（禁止卖空）",
            code_ref="rebalance_portfolio.py:compute_allocation_bounds + project_int_to_bounds + optimize_integer_allocation",
            scope=f"N={n}，mode='all'，current >= 0，additional_capital >= sum(-floor(current))",
            status="VIOLATED",
            detail=f"模型求解结果: {res}",
        )

    c_probe = np.array([0.0, 0.7333, 7.2667] + [0.0] * max(0, n - 3))[:n]
    w_probe = np.array([0.9, 0.01, 0.09] + [0.0] * max(0, n - 3))[:n]
    a_probe = 2
    t_probe = float(c_probe.sum() + a_probe)
    cont_probe = t_probe * w_probe - c_probe
    real_alloc = module.optimize_integer_allocation(
        continuous_allocations=cont_probe,
        total_int=a_probe,
        current_values=c_probe,
        target_weights=w_probe,
        target_total_value=t_probe,
        mode="all",
    )
    real_new_values = c_probe + real_alloc
    if bool(np.any(real_new_values < 0)) or int(real_alloc.sum()) != a_probe:
        return CheckOutcome(
            check_id="P3",
            title="变动后持仓市值非负（禁止卖空）",
            code_ref="rebalance_portfolio.py:compute_allocation_bounds + project_int_to_bounds + optimize_integer_allocation",
            scope=f"N={n}，mode='all'，current >= 0，additional_capital >= sum(-floor(current))",
            status="VIOLATED",
            detail=(
                f"真实代码卖空探针失败: alloc={real_alloc.tolist()}, "
                f"new_values={[round(x, 4) for x in real_new_values.tolist()]}"
            ),
        )

    return CheckOutcome(
        check_id="P3",
        title="变动后持仓市值非负（禁止卖空）",
        code_ref="rebalance_portfolio.py:compute_allocation_bounds + project_int_to_bounds + optimize_integer_allocation",
        scope=f"N={n}，mode='all'，current >= 0，additional_capital >= sum(-floor(current))",
        status="PROVED",
        detail="Z3 证明 UNSAT，且真实代码在历史卖空反例上输出非负市值并保持总额守恒。",
    )


def check_p4_integer_search_optimality(module, n: int, mode: str) -> CheckOutcome:
    solver = z3.Solver()
    current = [z3.Int(f"c_{i}") for i in range(n)]
    target_vals = [z3.Real(f"tv_{i}") for i in range(n)]
    add_cap = z3.Int("A")
    target_total = z3.Int("T")
    x = [z3.Int(f"x_{i}") for i in range(n)]

    for i in range(n):
        solver.add(current[i] >= 0, current[i] <= 100)
        solver.add(target_vals[i] >= 0)
        solver.add(x[i] >= -100, x[i] <= 100)

    solver.add(add_cap >= -100, add_cap <= 100)
    solver.add(target_total == z3.Sum(current) + add_cap)
    solver.add(target_total >= 10, target_total <= 200)
    solver.add(z3.Sum(target_vals) == z3.ToReal(target_total))
    solver.add(z3.Sum(x) == add_cap)

    lower = [z3.IntVal(0) if mode == "buy" else -current[i] for i in range(n)]
    for i in range(n):
        solver.add(x[i] >= lower[i])
        if mode == "sell":
            solver.add(x[i] <= 0)

    d = [z3.ToReal(current[i] + x[i]) - target_vals[i] for i in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            code_allowed = [x[i] - 1 >= lower[i]]
            if mode == "sell":
                code_allowed.append(x[j] + 1 <= 0)
            solver.add(z3.Implies(z3.And(code_allowed), d[i] - d[j] <= 1))

    improving_pairs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            feasible_step = [d[i] - d[j] > 1 + z3.Q(1, 100), x[i] - 1 >= lower[i]]
            if mode == "sell":
                feasible_step.append(x[j] + 1 <= 0)
            improving_pairs.append(z3.And(feasible_step))

    solver.add(z3.Or(improving_pairs))

    res = solver.check()
    check_id = f"P4-{mode}"
    title = f"optimize_integer_allocation 全局整数最优性（mode='{mode}'）"
    scope = f"N={n}，mode='{mode}'，current in [0,100]，target_total in [10,200]，基于 M-凸性的全局整数最优等价判据"

    if res == z3.unsat:
        if mode == "buy":
            c_probe = np.array([10.0, 0.0] + [0.0] * max(0, n - 2))[:n]
            w_probe = np.array([0.2, 0.8] + [0.0] * max(0, n - 2))[:n]
            init_probe = np.array([5.0, 5.0] + [0.0] * max(0, n - 2))[:n]
            a_probe = 10
        elif mode == "sell":
            c_probe = np.array([11.0, 2.0, 2.0] + [0.0] * max(0, n - 3))[:n]
            w_probe = np.array([0.9, 0.05, 0.05] + [0.0] * max(0, n - 3))[:n]
            init_probe = np.array([-2.0, -1.0, 0.0] + [0.0] * max(0, n - 3))[:n]
            a_probe = -3
        else:
            c_probe = np.array([11.0, 1.0, 0.0] + [0.0] * max(0, n - 3))[:n]
            w_probe = np.array([0.8, 0.2, 0.0] + [0.0] * max(0, n - 3))[:n]
            init_probe = np.array([0.0, -1.0, 0.0] + [0.0] * max(0, n - 3))[:n]
            a_probe = -1

        t_probe = float(c_probe.sum() + a_probe)
        real_out = module.optimize_integer_allocation(
            continuous_allocations=init_probe,
            total_int=a_probe,
            current_values=c_probe,
            target_weights=w_probe,
            target_total_value=t_probe,
            mode=mode,
        )

        def probe_obj(alloc: np.ndarray) -> float:
            diff = (c_probe + alloc) / t_probe - w_probe
            return float(np.sum(diff**2))

        lo_probe, hi_probe = module.compute_allocation_bounds(c_probe, mode)
        out_obj = probe_obj(real_out)
        bounds_ok = (
            int(real_out.sum()) == a_probe
            and bool(np.all(real_out >= lo_probe))
            and (hi_probe is None or bool(np.all(real_out <= hi_probe)))
        )
        strictly_better_exists = False
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                cand = real_out.copy()
                cand[i] -= 1
                cand[j] += 1
                if cand[i] < lo_probe[i]:
                    continue
                if hi_probe is not None and cand[j] > hi_probe[j]:
                    continue
                if probe_obj(cand) < out_obj - 1e-12:
                    strictly_better_exists = True

        if not bounds_ok or strictly_better_exists:
            return CheckOutcome(
                check_id=check_id,
                title=title,
                code_ref="rebalance_portfolio.py:optimize_integer_allocation",
                scope=scope,
                status="VIOLATED",
                detail=f"真实代码在 {mode} 探针上未达到合法最优解: output={real_out.tolist()}",
            )
        return CheckOutcome(
            check_id=check_id,
            title=title,
            code_ref="rebalance_portfolio.py:optimize_integer_allocation",
            scope=scope,
            status="PROVED",
            detail="Z3 证明 UNSAT，且真实代码在非最优初值探针上收敛至全局整数最优解。",
        )

    m = solver.model()
    c_arr = np.array([z3_to_float(m, c) for c in current], dtype=float)
    t_val = float(z3_to_int(m, target_total))
    w_arr = np.array([z3_to_float(m, tv) / t_val for tv in target_vals], dtype=float)
    a_int = z3_to_int(m, add_cap)
    x_arr = np.array([z3_to_int(m, xi) for xi in x], dtype=int)

    real_out = module.optimize_integer_allocation(
        continuous_allocations=x_arr.astype(float),
        total_int=a_int,
        current_values=c_arr,
        target_weights=w_arr,
        target_total_value=t_val,
        mode=mode,
    )

    def real_obj(alloc: np.ndarray) -> float:
        diff = (c_arr + alloc) / t_val - w_arr
        return float(np.sum(diff**2))

    lo_arr, hi_arr = module.compute_allocation_bounds(c_arr, mode)
    out_obj = real_obj(real_out)
    best_cand = None
    best_obj = out_obj
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            cand = real_out.copy()
            cand[i] -= 1
            cand[j] += 1
            if cand[i] < lo_arr[i]:
                continue
            if hi_arr is not None and cand[j] > hi_arr[j]:
                continue
            val = real_obj(cand)
            if val < best_obj - 1e-12:
                best_obj = val
                best_cand = cand

    confirmed = best_cand is not None
    status = "VIOLATED" if confirmed else "MODEL_MISMATCH"
    return CheckOutcome(
        check_id=check_id,
        title=title,
        code_ref="rebalance_portfolio.py:optimize_integer_allocation",
        scope=scope,
        status=status,
        detail=(
            f"反例: current_values={c_arr.astype(int).tolist()}, "
            f"target_weights={[round(w, 4) for w in w_arr.tolist()]}, "
            f"additional_capital={a_int}, init_alloc={x_arr.tolist()} -> "
            f"算法停在 {real_out.tolist()} (obj={out_obj:.6f})，"
            f"存在更优合法解 {best_cand.tolist() if best_cand is not None else None} (obj={best_obj:.6f})"
        ),
    )


def main() -> int:
    n = 3
    if len(sys.argv) == 3 and sys.argv[1] == "--assets":
        n = int(sys.argv[2])

    module = load_target_module()
    outcomes = [
        check_p1a_round_sum_general(module, n),
        check_p1b_round_sum_with_precondition(module, n),
        check_p2_buy_mode_sign_under_tol(module, n),
        check_p3_no_short_selling(module, n),
        check_p4_integer_search_optimality(module, n, "all"),
        check_p4_integer_search_optimality(module, n, "buy"),
        check_p4_integer_search_optimality(module, n, "sell"),
    ]

    print(f"目标文件: {TARGET_FILE}")
    print(f"验证工具: Z3 {z3.get_version_string()} (资产数 N={n})")
    print("-" * 72)

    has_violation = False
    has_mismatch = False
    for o in outcomes:
        print(f"[{o.status}] {o.check_id}: {o.title}")
        print(f"  覆盖范围: {o.code_ref}")
        print(f"  验证边界: {o.scope}")
        print(f"  结论: {o.detail}")
        print()
        if o.status == "VIOLATED":
            has_violation = True
        elif o.status == "MODEL_MISMATCH":
            has_mismatch = True

    if has_mismatch:
        return 2
    if has_violation:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
