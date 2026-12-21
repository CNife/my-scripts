---
name: verify-rebalance-portfolio
description: 对 fund_portfolio_rebalancing/rebalance_portfolio.py 的整数资金分配与再平衡约束运行 Z3 SMT 形式化验证。当修改 rebalance_portfolio.py 中的 compute_optimal_allocation、optimize_integer_allocation 或 round_to_int_with_fixed_sum，或审查该脚本的资金守恒、交易模式约束、非负持仓与最优性时使用。
---

# verify-rebalance-portfolio

使用 Z3 SMT 求解器（`z3-solver==4.15.4.0`）对 `fund_portfolio_rebalancing/rebalance_portfolio.py` 的核心整数分配逻辑进行符号化形式化验证，并在发现反例时自动调用真实 Python 函数复现。

## 覆盖范围与同步记录

- **同步基线提交（sync commit）**：`571b66f`
- **覆盖文件**：`fund_portfolio_rebalancing/rebalance_portfolio.py`
- **覆盖函数**：
  - `compute_allocation_bounds`
  - `project_int_to_bounds`
  - `round_to_int_with_fixed_sum`
  - `optimize_integer_allocation`
  - `compute_optimal_allocation`（盒约束、可行性校验与整数化部分）

在修改上述文件前，先检查自基线提交以来是否有变动：

```bash
git diff 571b66f..HEAD -- fund_portfolio_rebalancing/rebalance_portfolio.py
```

若改动触及上述三个函数中的任意一个，必须运行本验证；只有在确认 `scripts/verify.py` 中的 Z3 模型与新代码逐行语义一致后，才可将上方的 `sync commit` 更新为最新提交哈希。

## 验证的性质

| 编号 | 承诺 | 违例危害 | 当前基线状态 |
|------|------|----------|--------------|
| P1a | `round_to_int_with_fixed_sum` 对任意非空实数向量与任意整数总额均满足 `sum(output) == total_int` | 实际分配总额偏离预设追加资金 | `PROVED` |
| P1b | 当 `\|sum(values) - total_int\| < 1` 时，`round_to_int_with_fixed_sum` 恒满足 `sum(output) == total_int` | 正常连续解舍入后资金不守恒 | `PROVED` |
| P2 | `mode="buy"` 下，连续解在容差 `1e-6` 内时，舍入与搜索输出恒满足 `all >= 0` | 只买不卖模式下产生卖出指令 | `PROVED` |
| P3 | `mode="all"` 下，非负持仓与合法追加资金经分配后各资产新市值恒 `>= 0` | 卖出超过现有持仓（基金卖空） | `PROVED` |
| P4-all | `mode="all"` 下，`optimize_integer_allocation` 停机点为全局整数最优解 | 停留在次优权重分配，放大跟踪误差 | `PROVED` |
| P4-buy | `mode="buy"` 下，`optimize_integer_allocation` 停机点为全局整数最优解 | 只买模式下未能收敛到最优整数分配 | `PROVED` |
| P4-sell | `mode="sell"` 下，`optimize_integer_allocation` 停机点为全局整数最优解 | 只卖模式下未能收敛到最优整数分配 | `PROVED` |

## 运行方式

```bash
uv run --script skills/verify-rebalance-portfolio/scripts/verify.py
```

默认验证资产数 `N=3`（约 0.4 秒），可通过 `--assets` 指定其他资产数：

```bash
uv run --script skills/verify-rebalance-portfolio/scripts/verify.py --assets 4
```

退出码说明：
- `0`：全部性质通过（`PROVED`）
- `1`：存在真实代码违例（`VIOLATED`）
- `2`：存在模型与代码语义不一致（`MODEL_MISMATCH`）

## 区分真实缺陷与建模误差

1. **`VIOLATED`**：Z3 构造的反例已直接代入 `fund_portfolio_rebalancing/rebalance_portfolio.py` 真实函数运行并确认触发违例，属于真实代码缺陷（或当前代码尚未修复的已知基线发现）。
2. **`MODEL_MISMATCH`**：Z3 在模型上找到反例，但真实函数输出未复现该违例。说明 `scripts/verify.py` 中的 Z3 约束与 `rebalance_portfolio.py` 当前实现存在偏差，需对照代码逐行修正模型。
3. **`PROVED` 转 `VIOLATED`（真实代码探针失败）**：当 `rebalance_portfolio.py` 被改坏但未更新 Z3 模型时，脚本中的真实代码探针会直接报错并输出 `VIOLATED`。

## 有意修改算法时的更新流程

1. 对照改动后的 `round_to_int_with_fixed_sum`、`optimize_integer_allocation` 和 `compute_optimal_allocation`，同步更新 `skills/verify-rebalance-portfolio/scripts/verify.py` 中对应的 Z3 约束（例如移除 `x[i] != 0` 守卫、增加 `current[i] + alloc[i] >= 0` 下界或前置条件校验）。
2. 重新运行 `uv run --script skills/verify-rebalance-portfolio/scripts/verify.py`，确认零 `MODEL_MISMATCH` 且预期性质转为 `PROVED`。
3. 在 `SKILL.md` 中更新上表基线状态与 `sync commit`。

## 验证边界与未覆盖范围

- **已覆盖**：`N=3`（可参数化）下，实数/整数域精确线性算术（LIRA）对舍入守恒、容差非负性、非负持仓、基于 M-凸性的全局整数最优性的符号穷尽检验。
- **未覆盖**：
  - `scipy.optimize.minimize(..., method="SLSQP")` 在具体 IEEE-754 浮点硬件上的迭代收敛性、非光滑约束 `np.min`/`-np.max` 导致的求解失败或局部极值；
  - `main()` 中的 CLI 参数校验（如 `mode="buy"` 配负 `additional_cash`、`target_total <= 0`、负 `--current-values`）；
  - `get_fund_latest_nav()` 的 Tushare 网络调用与份额换算精度。
