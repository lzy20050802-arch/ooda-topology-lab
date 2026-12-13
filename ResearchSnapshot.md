# OODA Topology Lab

**在角色、边数和计算预算都固定时，怎样找到足够多张满足任务要求的有向通信图？**

[English summary](docs/English.md) · [十项子成果](docs/Portfolio.md) · [数学推导](docs/Model.md) · [数据与复现范围](docs/Evidence.md) · [离线演示](Explorer.html)

给定 10 个节点、15 条边，要求返回 4 张图。简单平衡环在 6 个种子下每次只找到 1 张，自适应路由每次都找到 4 张。把边数改成 13，两者每次都找齐。这个差别说明，**比较生成器时，需要同时给出边预算和任务门槛。**

![三个方法在六种条件下找齐 K 张达标图的次数](docs/routes.svg)

图中每格表示一次运行达到目标数量。数据来自 [M109.5g 配对记录](data/replication.json)，条件已知，种子为 110100–110105。10 节点每次目标 4 张，21 节点每次目标 6 张。任务要求为 $R_1\ge0.35$、$T\le4.2$、$J\le0.65$。

| 方法 | 达标输出 / 目标槽位 | 找齐 K 张的运行 | 实际严格评价数 |
| --- | ---: | ---: | ---: |
| 简单平衡环 | 156 / 180 | 24 / 36 | 180 |
| 高级构造单独使用 | 108 / 180 | 24 / 36 | 144 |
| 自适应路由 | **180 / 180** | **36 / 36** | 180 |

**关键反例**　21 节点、50 条边下，高级构造没有返回候选。路由靠简单方法救援才找齐，原实验平均 active 时间约 34.68 秒，直接用简单法约 0.16 秒。两个方法在全部三个 21 节点条件中都找齐了图。优势集中在 10 节点的两个条件。这组结果无法推出新场景成功概率或普遍速度优势。[分条件原表](data/routes.csv)

## 快速体验

下载仓库并解压，在浏览器中打开根目录的 **Explorer.html**，无需联网。切换方法、边预算和种子，查看有向图、指标、边表、完整 ID 以及未产生候选的运行。页面回放封存数据。要重新生成，请在仓库根目录运行以下命令。

### Windows PowerShell · Python 3.13

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe lab.py route --nodes 10 --edges 15
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe -m pytest -q
```

### Linux / macOS · Python 3.13

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lab.py route --nodes 10 --edges 15
python verify.py
python -m pytest -q
```

默认种子 110100。第一条路由示例应返回 `advanced_fallback`、`target_k_reached` 和 4 条达标记录。计时取决于机器。Windows 下未激活虚拟环境时，请把下文的 `python` 换成 `.\.venv\Scripts\python.exe`。

## 四个可以直接运行的实验

| 问题 | 命令 |
| --- | --- |
| 七节点前沿中哪些图只需六条边？ | `python lab.py query7 --edges 6 --limit 2` |
| 自定义角色数量，严格评价最多四张 | `python lab.py generate --roles 2 2 2 2 --edges 10 --task fast_low_error --strict 4 --cap 12` |
| 观察结构证书直接满足任务的分支 | `python lab.py route --nodes 21 --edges 35` |
| 根节点失效后，谁能接替？ | `python repair.py root` |

- `generate` 使用 Step92 服务 1.0.1。四个正整数依次表示观察、研判、决策、行动，总数 4–20。候选上限至少比严格预算大 2。区分已找到、必要界排除和预算内未找到。
- `route` 使用 Step110 演示接口。10 节点配置 (3,3,2,2) 支持 13、15、17 边及三种任务。21 节点配置 (6,5,5,5) 支持 25、35、50 边及快协调。高级分支的两个来源各有 15 秒等待预算，超时路径随环境变化。
- 两个入口都支持 `--seed` 和 `--output result.json`，拒绝覆盖已有文件。任务名和阈值见 [tasks.json](data/tasks.json)。现场运行与归档统计分开。
- `repair.py` 的 `edge`、`follower`、`root`、`extinction` 分别演示断边、非根节点失效、根接替和必需角色消失。合成案例仅用于演示。

## 研究边界

4–6 节点提供 218,789 行指标投影。7 节点提供当前前沿导出及配置表。8 节点的 19 张图只在预先冻结的 2,100 个候选中非支配。更大规模按给定条件和预算报告。所有指标属于固定角色、单位权有向图模型。UDP 和 ns-3 为网络层补充实验，尚无实飞结论。

仓库提供运行时源码、选定历史模块、结果表与独立核验脚本。完整历史工作目录、训练全集、原论文和行政材料不在此版本内。原实验记录保留原值。研究代码及数据未附开放授权许可。
