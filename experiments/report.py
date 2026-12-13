"""Generate a standalone Markdown report from an audited measurement directory."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from math import comb
from pathlib import Path

from .shared import BASE

GEN = {"legacy": "旧路由", "cycle": "简单平衡环", "indexed": "平衡图索引"}
REPAIR = {
    "degree_first_repair": "度优先",
    "simple_star_repair": "星形重建",
    "cut_repair": "割证明与任务构造",
}
HARDEN = {"structure": "按结构选图", "greedy": "增边", "exchange": "增边与换边"}
TASKS = {"fast_low_error": "快协调", "balanced": "均衡", "robust": "高鲁棒"}


def table(labels, rows):
    def make(values):
        return "| " + " | ".join("—" if v is None else str(v) for v in values) + " |"

    return "\n".join(
        [
            make(labels),
            make(["---"] + ["---:"] * (len(labels) - 1)),
            *(make(r) for r in rows),
        ]
    )


def report(folder):
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for key, checksum in s["raw_sha256"].items():
        if sha256((folder / (key + ".json")).read_bytes()).hexdigest() != checksum:
            raise ValueError(
                "Raw data changed. Run experiments.audit before reporting."
            )
    run = json.loads((folder / "generation.json").read_text(encoding="utf-8"))
    env = run["environment"]
    plan = run["plan"]
    sections = [
        "# 配对测量与反例",
        "按 `experiments/plan.json` 和 `experiments/hardening.py` 执行。使用 `python -m experiments.audit` 从原始记录重新核对统计。本表由 `python -m experiments.report` 生成。",
        f"生成环境为 {env['system']} {env['arch']}，Python {env['python']}。"
        + "、".join(f"{k} {v}" for k, v in env["packages"].items())
        + "。"
        + "，".join(f"`{k}={v}`" for k, v in env["threads"].items())
        + "。各次实验的环境随各自的原始 JSON 保存。",
    ]
    add = sections.append
    g = s["generation"]
    add("## 1　相同候选上限、相同严格评价上限")
    add(
        "任务为快协调。每个条件使用相同的 "
        + str(len(plan["seeds"]))
        + " 个种子，编号 "
        + "、".join(map(str, plan["seeds"]))
        + "。每个种子循环调整方法顺序。一次运行交齐目标数量 K 张互异达标图才算交齐。不同运行间允许重复。"
    )
    add(
        table(
            ["四层节点数", "边数", "目标 K", "候选上限", "严格上限"],
            [
                (
                    " / ".join(map(str, c["roles"])),
                    "、".join(map(str, c["edges"])),
                    c["target"],
                    c["cap"],
                    c["target"],
                )
                for c in plan["conditions"]
            ],
        )
    )
    rows = []
    for k, name in GEN.items():
        x = g["overall"][k]
        rows.append(
            (
                name,
                f"{x['complete']}/{x['runs']}",
                f"{x['qualified']}/{x['targets']}",
                x["evaluations"],
                x["distinct"],
                x["all_bounds"],
            )
        )
    add(
        table(
            ["方法", "交齐次数", "达标输出", "严格评价", "互异达标图", "同时达到三界"],
            rows,
        )
    )
    add(
        "互异按含角色标签的完整拓扑 ID 统计。三界指单边保持率达到通用上界、时间达到 ln(50) 且误差能量达到 1/2。最后一列按输出次数计，跨种子有重复。"
    )
    add("### 每个条件的交付质量")
    add("每格依次为交齐次数、达标输出数、去重后的标号图数、同时达到三界的输出数。")

    def counts(x):
        return " / ".join(
            str(x[k]) for k in ("complete", "qualified", "distinct", "all_bounds")
        )

    add(
        table(
            ["节点 / 边", *GEN.values()],
            [
                (f"{c['n']} / {c['m']}", *(counts(c["methods"][m]) for m in GEN))
                for c in g["conditions"]
            ],
        )
    )
    add("### 函数调用耗时，单位 ms")
    add(
        "取每条件各次调用的中位数，方括号为最小值至最大值。包含内部候选生成与严格评价，排除 Python 导入、事后审计和文件写出。"
    )

    def interval(x):
        return f"{x['median_ms']:,.2f} [{x['min_ms']:,.2f}, {x['max_ms']:,.2f}]"

    add(
        table(
            ["节点 / 边", *GEN.values()],
            [
                (f"{c['n']} / {c['m']}", *(interval(c["methods"][m]) for m in GEN))
                for c in g["conditions"]
            ],
        )
    )
    add(
        "21 节点 50 边的旧路由有两次组件分支等待。时间差包含分支调度开销。10 节点 15 与 17 边时，简单环未全部交齐，不能单看耗时比较交付能力。"
    )
    f = s["families"]
    add("### 固定根与角色后的结构多样性")
    add(
        "把同一角色内的非根节点重新编号后可完全重合的图归为一类。每批按该规则去重再累加，得到批内结构数之和。跨批再去重，得到全体结构数。结构交齐要求同一批有 K 个不同的达标结构。"
    )
    summary = []
    for key, name in {**GEN, "families": "结构去重"}.items():
        v = f["overall"][key]
        n = v["all_bounds"] if key == "families" else g["overall"][key]["all_bounds"]
        summary.append(
            (
                name,
                v["qualified"],
                v["labelled"],
                v["classes"],
                v["per_batch"],
                f"{v['complete']}/{v['runs']}",
                n,
            )
        )
    add(
        table(
            [
                "方法",
                "达标次数",
                "不同标号图",
                "全体结构数",
                "批内结构数之和",
                "结构交齐",
                "同时达到三界",
            ],
            summary,
        )
    )
    add(
        "新增模式使用相同条件、种子和严格评价上限，在平衡广播类内直接解码每种结构的一张代表图。跨种子可以重复。不同目标有不同代价，表中仅比较输出质量。上面的计时表没有包含此模式。"
    )
    add(
        table(
            [
                "节点 / 边",
                "达标结构容量",
                "最高档结构数",
                "最高档标号图",
                "旧路由结构数",
                "标号索引结构数",
                "去重模式结构数",
            ],
            [
                (
                    f"{r['n']} / {r['m']}",
                    f"{int(r['capacity']):,}",
                    r["first_level"]["families"],
                    f"{int(r['first_level']['labels']):,}",
                    *(
                        r["methods"][k]["classes"]
                        for k in ("legacy", "indexed", "families")
                    ),
                )
                for r in f["conditions"]
            ],
        )
    )
    add(
        "最高档在最大覆盖下最小化双边割数。层内结构数由 Burnside 引理独立复算。10 节点 17 边时，最高档 3 张标号图只对应一种结构。结构去重模式只取其中 1 张，再从下一档补 3 张。"
    )
    capacity = s["capacity"]
    add("### 已知目标数量时，哪些边数可行？")
    add(
        f"对每种任务，遍历 OBS 1–6 个节点、其他三层各 1–5 个节点形成的全部 750 种配置。目标为固定边数下至少 {capacity['target']} 种互不同构的达标平衡广播图。每种配置从根广播边数枚举至所有层内弧均存在。不连续指两个可行边数间至少夹一个不可行边数。"
    )
    add(
        table(
            [
                "任务",
                "预算点数",
                "可行点数",
                "至少一种边数可行的配置",
                "可行边数不连续的配置",
            ],
            [
                (
                    TASKS[t],
                    r["budgets"],
                    r["feasible_budgets"],
                    r["feasible_configurations"],
                    r["non_contiguous"],
                )
                for t, r in capacity["by_task"].items()
            ],
        )
    )
    add(
        "此表是结构类内的精确计数，未对每个预算点各生成一批样本。结构上限不能用于排除其他类型的图。"
    )
    h = s["outages"]
    add("## 2　单删与双删")
    add(
        f"对历史 504 条严格记录按标签去重后，{h['distinct']} 张图共核对 {h['pairs']:,} 个无序边对。发现 {h['minimal']:,} 组最小双边割，两条边单独删除均安全，同时删除则失联。每张图都使用逐组合 BFS 作参照。"
    )
    add(
        table(
            [
                "压力图节点 / 边",
                "双删组合",
                "逐组 BFS / ms",
                "位并行 / ms",
                "中位耗时比",
            ],
            [
                (
                    f"{x['n']} / {x['m']}",
                    f"{comb(x['m'], 2):,}",
                    f"{x['bfs_ms']:.4f}",
                    f"{x['bits_ms']:.4f}",
                    f"{x['speedup']:.1f}×",
                )
                for x in h["timings"]
            ],
        )
    )
    add(
        "压力计时每种规模使用一张确定性合成图、五次交替测量，取中位数。仅统计结构分析时间，未计矩阵运算。"
    )
    r = s["recovery"]
    add("## 3　综合重构")
    add(
        "原 Step88 的 15 个固定输入，每方法每场景严格评价 8 个候选。前两列成本为恢复根可达的最低已观测改动数之和。三项任务按至少一个候选通过对应门槛计，允许使用不同的图。"
    )
    rows = []
    for k, name in REPAIR.items():
        x = r["methods"][k]
        rows.append(
            (
                name,
                x["total"],
                x["root_total"],
                *(f"{x['task_hits'][t]}/{x['count']}" for t in TASKS),
                x["evaluations"],
                f"{x['median_ms']:.2f}",
            )
        )
    add(
        table(
            [
                "方法",
                "总改动",
                "其中根失效",
                *TASKS.values(),
                "严格评价",
                "耗时中位 / ms",
            ],
            rows,
        )
    )
    costs = r["costs"]
    improved = sum(v["cut_repair"] < v["degree_first_repair"] for v in costs.values())
    zero = sum(v["cut_repair"] == 0 for v in costs.values())
    add(
        f"割证明覆盖 {r['roots_checked']} 个可行根。每个根另用最小树形图求解。与度优先相比，{improved} 个场景下降。{zero} 个场景原工作图仍可达，无需改边。"
    )
    add(
        table(
            ["场景", *REPAIR.values()],
            [(k, *(v[m] for m in REPAIR)) for k, v in sorted(costs.items())],
        )
    )
    x = r["numerics"]
    add(
        f"额外数值核验覆盖 {x['count']} 个已评候选。{x['tail']['contraction']} 个可直接使用收缩性，{x['tail']['semigroup']} 个使用半群尾部检验。原时间上界处的范数残差超过 10⁻⁶ 的有 {x['original_residual_over_1e_minus_6']} 个。独立包围区间最宽 {x['max_interval']:.2g}，原上界与新下界相差最多 {x['max_upper_gap']:.7f}，最近时间门槛相距 {x['min_threshold_distance']:.7f}。共 {x['count'] * len(TASKS):,} 个任务判断，变化 {x['changed_task_decisions']} 个。"
    )
    add("## 4　高鲁棒专项")
    add(
        "每方法每场景最多评价 8 次，改动上限 16 条，首次通过全部高鲁棒门槛即停止。只按结构选图时使用各根的结构曲线和固定根次序。增边使用逆矩阵秩一更新，换边在此基础上再作至多三轮局部搜索。"
    )
    for label, name in (("historical", "历史场景"), ("synthetic", "合成场景")):
        block = s["hardening"][label]
        p = block["proofs"]
        add("### " + name)
        add(
            f"共 {p['roots']} 个可行根、{p['budgets']} 个合并候选根后的可达预算点。单根曲线中有 {p['degree']} 点由入度与必经边界证明，另有 {p.get('by_exhaustion', 0)} 点由独立枚举验证。全部场景的高鲁棒改动数下界之和为 {p['lower']}。"
        )
        rows = []
        for k, method in HARDEN.items():
            x = block["methods"][k]
            rows.append(
                (
                    method,
                    f"{x['qualified']}/{x['cases']}",
                    x["certified"],
                    x["total"],
                    x["max_gap"],
                    x["evaluations"],
                    f"{x['median_ms']:.2f}",
                )
            )
        add(
            table(
                [
                    "方法",
                    "三项达标",
                    "已证成本最优",
                    "总改动",
                    "距下界最大值",
                    "严格评价",
                    "耗时中位 / ms",
                ],
                rows,
            )
        )
        add(
            table(
                ["场景", "必要下界", *HARDEN.values()],
                [
                    (k, x["lower"], *(x[v] for v in HARDEN))
                    for k, x in sorted(block["cases"].items())
                ],
            )
        )
    add(
        "破折号表示预算内未找到达标图。未交齐的组不汇总成本。合成组来自 5 种角色配置与 2 个密度的 10 个底图，每图设置 3 类相关故障。与已知历史输入分别统计。"
    )
    x = s["sweep"]
    add("## 5　跨规模开发网格")
    add(
        f"共 {x['cases']} 个条件，单种子 121399，每次候选上限 4、严格评价上限 3、目标 3 张。使用平衡核心与接收端后，交齐数从 {x['before']} 到 {x['counts']['complete']}，新增交齐 {x['improved']}，退回未交齐 {x['regressed']}。"
    )
    for label, items in (
        ("任务", [(TASKS[k], x["by_task"][k]) for k in TASKS]),
        ("节点数", sorted(x["by_n"].items(), key=lambda p: int(p[0]))),
    ):
        add(
            table(
                [label, "交齐", "R₁ 必要界排除", "四点图库不足", "其余未交齐"],
                [
                    (
                        k,
                        *(
                            d.get(j, 0)
                            for j in (
                                "complete",
                                "ruled_out",
                                "catalogue_short",
                                "unresolved",
                            )
                        ),
                    )
                    for k, d in items
                ],
            )
        )
    add(
        "四节点只有一种角色分配，使用 21 张图的全表检查对应任务下是否存在三张不同的图。以上为固定输入上的工程对照。保持率衡量均匀删边下的可达性，收敛时间使用单位增益连续模型。"
    )
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE / "benchmarks")
    parser.add_argument("--output", type=Path, default=BASE / "docs" / "Benchmarks.md")
    args = parser.parse_args()
    text = report(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(args.output)
