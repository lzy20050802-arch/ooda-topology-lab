# 历史快照的核验与数据来源

本文说明原始快照。新版三项实验见[对照结果](Benchmarks.md)与[复现说明](Reproduce.md)。

[首页](../README.md) · [成果目录](Portfolio.md)

## 从发布包复核

1. 按首页安装依赖，运行 `python verify.py`。它检查清单、归档数据来源哈希、小规模行数和当前前沿标签，并对 Step92 冻结批次的 4,416 条成员记录从边表重算删边保持率、按原 T/J 复判任务，然后重建 1,104 个方法运行结果。
2. 对 M109.5g 的 504 条实际严格记录，独立重建矩阵并检查 R₁、最大能量特征值和在记录 T 处的奇异值。绝对容差分别为 1e-10、1e-7、1e-6。最后一项是阈值残差检查，无法单独证明不存在更晚越界。完整求解逻辑见 [settling.py](../ooda_topology/metrics/settling.py)。
3. 运行 `python -m pytest -q`。测试还覆盖 4–6 节点全部 170 个配置与预算组合，检查环分配可行性和存量表中联合达界情况是否一致。对照测试见 [环分配测试](../tests/test_step109_certified_cycle_dp.py)。
4. `python showcase.py` 从归档数据重建离线网页和首页图。原样验证请先于文件改动执行。发布包按字节校验，编辑、换行转换或替换任何已收录文件都会触发不一致。SHA-256 用于完整性对照，不能替代署名或第三方认证。

## 表的粒度

| 数据 | 行的含义与使用限制 |
| --- | --- |
| [exact456](../data/exact456.parquet) | Step57 原表 primary_exact_4_7 仅取 n≤6、六个字段。没有边表，不支持由此重建全部原图。 |
| [七节点配置](../data/pareto7.parquet) / [签名](../data/signatures7.csv) | 按完整 topology_id 核对配置表全局标记和 CSV。9 组按原表定义，保留浮点近似差异。历史版本的其他统计未混入。 |
| [候选](../data/cohort8.csv) / [前沿标记](../data/front8.csv) | 每表 2,100 行，以 candidate_id 连接。后者是含标记的整表，筛选 is_candidate_cohort_pareto 后才是 19 行。 |
| [案例](../data/discovery_cases.parquet) / [配对](../data/matched_pairs.parquet) | 一个案例可对应多条匹配，不能把配对条数当成独立图数。 |
| [历史对照](../data/history) | Step60–61 包含跨规模及故障。70–79 包含任务路由、外部方法适配、生成与排名、强基线、内存与跨边数比较。83、86、87、90、91 涵盖外部对照、简单构造、冷启动、负载与任务边界。不同协议、超体积参考点和运行预算分开读。 |
| [任务成员](../data/members.csv) / [运行](../data/tasks.csv) | 仅用 frozen_validation 汇报 Step92。按 n、config、m、seed、task、method 分组，任一成员达标即成功。known_regression 单列。 |
| [组件](../data/components.json) | 从通过归档哈希校验的组件库抽取 development_bank_4_6，含 141 条。无数据组件由代码构造。 |
| [路由记录](../data/replication.json) | records 下按条件和种子配对。methods 下的 strict_rows 可能为空。180 为每方法的目标槽位总数。成功输出允许跨运行重复。 |
| [故障样例](../data/fault_sample.parquet) | Step80 预登记候选表前 96 行，仅供污染列拒绝测试。历史审计 JSON 描述原批次，不代表在本包复跑了整批。 |
| [网络测量](../results/step85_m85_2_ns3_experiment_v1/ns3_measurements.parquet) | 可从测量表重算分析，C++ 文件供阅读。未在本次打包中重新编译或运行 ns-3。 |

[来源索引](../data/provenance.json) 记录直接复制表的原相对路径与哈希。含 matched_manifest_sha256 的项目还与原归档清单逐项比对。投影、样本和新生成文件由根目录 SHA256SUMS 覆盖。

## 改动与限制

研究源码位于 ooda_topology。部分历史批处理函数引用未捆绑的全量数据和协议，公开运行入口以首页为准。本版本提取 Step110 现场逻辑及 Step109 组件函数，改为读取相对路径，先接收子进程数据再等待退出，以避免大批量数据填满管道。超时时间、候选生成、排序和阈值保持原设置。现场运行可能受调度和依赖版本影响，不能并入预注册样本。

新增 CLI、故障例、独立核验、网页、图和测试。Windows Python 3.13 为本地验证环境，GitHub Actions 配置另在 Linux 执行，远端运行状态需以实际构建为准。项目没有附带论文录用、独创性、专利或实机验证声明。
