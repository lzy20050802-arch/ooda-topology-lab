# Topology Lab · 分层有向图的生成、失效分析与重构

给定四类固定角色、通信边数和计算预算，生成一组达标图。切断任意一条或两条边，定位失联节点，再求恢复根可达所需的最少改动。

[English](README.en.md) · [离线实验台](Workbench.html) · [配对结果](docs/Benchmarks.md) · [复现实验](docs/Reproduce.md) · [原大创十项子成果](docs/Portfolio.md)

![Topology Lab 的 21 节点 50 边生成视图](docs/workbench.png)

## 三分钟体验

下载仓库并解压，双击根目录 **Workbench.html**。页面内置实验数据、断边计算和最少改边求解，不需要联网或安装 Python。

1. 在 **拓扑生成** 选择 10 节点、17 边。前三张图同时达到三个指标界，第 4 张仍满足任务。点击节点可以单独检查关联边。再点 **结构去重**，同一批从 2 种结构变成 4 种。
2. 切到 21 节点、50 边，点击 **在这张图上模拟断边**。页面会选出两条单独删除都安全的边。恢复其中一条，再重新选择边对，观察失联节点的变化。点击 **计算最少改边**。
3. 在 **故障重构** 打开 14 节点根失效。比较三个新根的最低改动数 5、3、5，点击“查看证明”。再点 **高鲁棒专项**，将预算从 7 调到 8，查看为什么 8 次改动刚好足够。
4. 在 **实验对照** 查看完整分母、不同基线、失败条件与复现命令。Python 本地模式还能提交新角色配置和自定义故障。

## 三个可独立使用的模块

| 模块 | 主要方法 | 本轮可复核结果 |
| --- | --- | --- |
| [按预算生成](docs/Generation.md) | 平衡图计数、按编号解码、双边割排序、[同构去重](docs/Families.md) | 质量优先时 174/180 次达到三界。要求单批结构不同，旧路由 16/36 次交齐，去重模式 36/36 次交齐 |
| [失效分析](docs/Outages.md) | 位并行可达性、最小双边割、独立时间上界验证 | 196 张历史图共 102,605 组双边删除，和逐组遍历一致 |
| [故障重构](docs/Recovery.md) | 强连通分量、割下界、逆序复原、整数规划 | 15 个场景的最低可达改动数合计 12，度优先 78。26 个根均与独立树形图算法吻合 |

## 换个编号算一张新图吗？

固定根和角色，在同一层里交换非根节点编号后可以完全重合的图，视为同一种结构。36 次配对使用相同的严格评价上限。两种模式的选择取决于任务要的是结构多样性，还是更多达到三个理论界的输出。详见[分层同构计数和独立验证](docs/Families.md)。

| 模式 | 交齐 K 张达标图 | 交齐 K 种达标结构 | 跨批不同结构 | 达到三界的输出 |
| --- | ---: | ---: | ---: | ---: |
| 旧路由 | 36/36 | 16/36 | 54 | 132/180 |
| 质量优先 | 36/36 | 16/36 | 67 | 174/180 |
| 结构去重 | 36/36 | 36/36 | 79 | 162/180 |

## 反推生成预算

点击 **预算试算**，然后点 **试试 8 种结构的例子**。10 个节点按 3、3、2、2 分层，快协调任务要求 8 种不同结构。17 条边只有 7 类，15 条边却能给出 8 类。这个配置的平衡广播类中，15 是唯一可行的边数。页面支持 750 种角色配置、3 种任务的离线计算。运行本地服务后，可以直接从试算结果生成图。

## 故障重构只有 7 次改动，够不够？

在 14 节点根失效案例中，恢复可达只用改 3 条边。高鲁棒任务同时要求单删保持率至少 80%、收敛时间至多 6、最坏误差能量至多 1。最多改 7 条时，所有候选根中的最高保持率为 **18/23，约 78.26%**。改 8 条能达到 **20/24，约 83.33%**，严格计算得到 T = 4.6416、J = 0.7828（四舍五入）。因此 8 条是三项同时达标的最低成本。

[高鲁棒专项](docs/Hardening.md) 将 8 次严格评价集中于一个任务。对 15 个历史场景与另 30 个合成场景，全部找到达标图。两组中分别有 6 个和 12 个达到可证明的最低成本。其余方案距结构下界至多 5 次改动。

![按改边预算比较单边保持率](docs/curve.png)

**生成质量。** 10 节点、15 边时，简单平衡环在 6 次运行中均未交齐，新方法全部交齐。21 节点、50 边时三者都能交齐，函数调用耗时中位数为新方法 62.62 ms、简单平衡环 76.26 ms、旧路由 39.61 s。旧路由会等待两个组件构造分支。计时范围与全部对照见[逐组结果](docs/Benchmarks.md)。

## 本地运行

在仓库根目录使用 Python 3.13，建议新建虚拟环境。[Windows、Linux 和 macOS 安装步骤](docs/Reproduce.md)

```bash
python -m pip install -r requirements.txt
python -m topolab studio --open
```

也可直接调用 CLI。输出文件需使用新文件名。第二条命令直接读第一条的输出。

```bash
python -m topolab generate --roles 6 5 5 5 --edges 50 --target 6 --cap 24 --seed 121300 -o outputs/library.json
python -m topolab analyze outputs/library.json --index 0
python -m topolab capacity --roles 3 3 2 2 --target 8
python -m topolab families --roles 3 3 2 2 --edges 15 --target 8
python -m topolab recover --scenario S88_N14_C185_root
python -m topolab harden --scenario S88_N14_C185_root --max-cost 16 --budget 8
python -m topolab recover --input examples/nested.json
python -m topolab scenarios
```

```python
from topolab.generation import generate
from topolab.outages import analyze
from topolab.recovery import recover, scenarios

batch = generate([3, 3, 2, 2], 17, target=4, seed=121300)
row = batch["strict_rows"][3]
report = analyze(batch["roles"], row["edges"])
print(report["single_safe"], report["pair_safe"])  # 15, 97
print(recover(scenarios()["S88_N14_C185_root"])["minimum_cost"])  # 3
```

## 验证和代码导航

```bash
python -m experiments.audit
python verify.py
python -m pytest -q
```

- [topolab](topolab) 是新版算法与 CLI。[studio](studio) 是无外部资源依赖的网页源码。[experiments](experiments) 是配对试验、全量遍历对照与审计程序。
- [benchmarks](benchmarks) 保留本次生成、重构、失效与扩展试验逐条结果。[汇总](benchmarks/summary.json) 由审计程序计算。
- [ooda_topology](ooda_topology) 提供原模型、严格评价和参考算法。[模型约定](docs/Model.md) 解释边方向、单边保持率、最坏收敛时间与误差能量。
- [原发布页](ResearchSnapshot.md) 和 [原回放页](Explorer.html) 保留早期版本的结论和运行入口。原数据与本次重测分别统计。

## 适用范围

模型为固定角色、单位权的抽象有向图。R₁ 与 R₂ 是均匀删除一条或两条边的结构保持率。T 和 J 针对连续时间一致性模型。实测样本来自已知条件上的工程对照，实际通信质量需要网络实验。综合重构给出可达成本证明和候选内任务排名。高鲁棒专项仅在达标成本和必要下界吻合时标记为已证最优。

本项目源于大学生创新训练项目的同一个原型。研究代码和数据未附开放授权协议。
