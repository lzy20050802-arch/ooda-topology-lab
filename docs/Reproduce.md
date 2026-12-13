# 从一张图开始复现

[首页](../README.md) · [实验结果](Benchmarks.md) · [模型](Model.md)

## 安装

双击 [Workbench.html](../Workbench.html) 可以离线阅读、切换实验、删除边和计算最少改动。下载后在本地打开，GitHub 文件预览页不会执行网页脚本。

要计算新输入，在仓库根目录开终端。依赖版本见 [requirements.txt](../requirements.txt)。以下命令假设 `python` 对应 Python 3.13，先用 `python --version` 确认。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m topolab studio --open
```

下文的 `python` 可以换成 `.\.venv\Scripts\python.exe`。用 Ctrl+C 结束本地服务。

**Linux / macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m topolab studio --open
```

默认监听本机 `127.0.0.1:8765`。端口占用时指定 `--port 0` 自动选端口。只需终端时省略 `--open`。

## 一次完整试验

```bash
python -m topolab generate --roles 3 3 2 2 --edges 17 --seed 121300 --target 4 --cap 8 --strict 4 -o outputs/set.json
python -m topolab analyze outputs/set.json --index 3 -o outputs/risk.json
python -m topolab recover --input examples/nested.json --budget 4
python -m topolab tradeoff --scenario S88_N14_C185_root --max-cost 7
python -m topolab harden --scenario S88_N14_C185_root --max-cost 16 --budget 8
```

第一步返回四张达标图。第二步选下标 3 的图，17 条边中 15 条可单独删除，136 种双删中 97 种仍全图可达。第三步是独立的嵌套割例，恢复可达的最少改动为 3。最后两步使用同一个 14 节点根失效场景。第四步的最后一个预算点给出上限 18/23，第五步应返回最低达标成本 8 和 `certified_minimum=true`。

也可以在断边页面点击“计算最少改边”，下载 `fault.json`。把文件放在仓库根目录，运行 `python -m topolab recover --input fault.json` 重新进行严格评价。

想反查需要多少条边时，运行下面两条命令。第一条会得到唯一可行边数 15，第二条构造 8 种不同结构并逐一严格评价。

```bash
python -m topolab capacity --roles 3 3 2 2 --target 8
python -m topolab families --roles 3 3 2 2 --edges 15 --target 8 -o outputs/eight.json
```

## 输入、输出和限制

| 接口 | 输入 | 主要输出 |
| --- | --- | --- |
| `generate` | 四个正整数角色数，合计 4–72。指定边数、任务和种子。目标 K 为 1–64，候选上限与评价上限分别为 1–128 | `plan` 给出结构容量。`strict_rows` 保留所有已评图，按 `task_qualified` 筛选达标图。计数较大的字段保留为十进制字符串 |
| `capacity` | 四层角色数量、任务和所需结构数。每层非根节点至多 5，目标数量 1–64 | 返回全部预算的结构与标号容量、可行边数列表和最少边数 |
| `families` | 与 generate 相同的角色数、边数、任务、种子和目标数量。每层非根节点至多 5 个 | 每个结构一张代表图，附 `family_id`、标号图重数和同档容量。见[同构去重](Families.md) |
| `analyze` | [原图](../examples/diamond.json) 或完整生成结果，`--index` 从 0 开始。`--examples` 指定最小割样例上限 | 单删及双删安全组合数、逐节点失联次数、每条边参与的最小双边割数、最坏 T 和 J |
| `recover` | `--scenario` 加已登记 ID，或 `--input` 加 [自定义场景](../examples/nested.json)。可同时断多条边或多个节点，旧协议将两类故障分开 | 所有可行根的最少改动证明、已评边表、增删明细、任务筛选和候选内前沿 |
| `tradeoff` | 同 recover，存活节点至多 32，改动上限 0–96 | 每个根的单删保持率曲线、具体新增边、桥和全根上界 |
| `harden` | 同 recover，存活节点至多 32，改动上限 0–32，严格评价上限 1–16 | 高鲁棒达标图、可证明的成本下界、差距与最优标记。三种模式为 structure、greedy、exchange |
| `scenarios` | 无 | 15 个历史场景的 ID、故障类型和可行根 |

输入边 `["OBS1","ORI1"]` 从左指向右。标签从 1 开始。原图须根可达。四个角色前缀依次是 OBS、ORI、DEC、ACT。任务名和门槛来自 [tasks.json](../data/tasks.json)。CLI 的 `-o` 拒绝覆盖已有文件，输入路径 `-` 表示标准输入。

`generate` 支持 `--checkpoint outputs/job.json`。用相同候选配置和种子再次调用可续算，例如先给 `--strict 2` 再给 `--strict 4`。不要把检查点和输出设为同一文件。检查点会绑定候选序列、任务与目标数量。120 秒为严格评价之间检查的软时限。

本地网页限制为 32 个节点、256 条边，生成最多 12 张。API 只收 JSON。`POST /api/generate` 接收 `roles, edges, target, cap, strict, task, seed`，后五项可省略。`POST /api/families` 只需角色数和边数，可选 `target, task, seed`。`POST /api/analyze` 接收 `{"graph": ...}` 和可选 `index`。`POST /api/recover` 接收 `{"scenario": ...}`，场景值为 ID 或故障对象。`POST /api/tradeoff` 和 `POST /api/harden` 也接收场景，网页端最多改 16 条边、专项最多评价 8 张图。大规模试验建议用命令行。

## 证据与重测

```bash
python verify.py
python -m experiments.audit
python -m pytest -q
```

`verify.py` 检查发布哈希和历史数据。`experiments.audit` 从新版记录重算统计，验证结构、数值和割下界。它不重新计时。若修改了源码，原始文件哈希或实验源哈希可能不再匹配。原包应先保存一份。

从头计时和生成新表请运行以下命令。把所有重测都写到独立目录，保留发布记录。

```bash
python -m experiments.generation --out outputs/bench
python -m experiments.outages --out outputs/bench
python -m experiments.recovery --out outputs/bench
python -m experiments.sweep --out outputs/bench
python -m experiments.hardening --out outputs/bench
python -m experiments.families --out outputs/bench
python -m experiments.audit --input outputs/bench --write
python -m experiments.report --input outputs/bench --output outputs/report.md
```

生成、重构、高鲁棒专项和扩展网格逐单元保存，重复执行同一命令可复用兼容且通过哈希校验的单元。中断后无需重新等待已完成的高成本条件。修改协议或实验源码后请选择新输出目录。需要缩短演练时，生成、失效、综合重构和专项支持 `--quick`，小样本仅作冒烟测试，不能生成正式汇总。

## 网页开发

运行 `python -m studio.build` 可从保存的实验记录重建网页。`python -m studio.build --refresh-cases` 还会重算两个合成例。可选浏览器测试使用 Node.js、Playwright 和 Chromium。先让 Node 能加载 `playwright`，再运行 `python -m studio.check_live`。Windows 上使用已安装的 Edge 可先设置 `$env:EDGE='1'`。测试启动临时回环服务并在退出时关闭。

代码检查可安装 [requirements-dev.txt](../requirements-dev.txt) 后运行 `python -m ruff check .`。发布脚本的用法见 [维护说明](Maintenance.md)。
