# 维护和发布

[首页](../README.md) · [安装与复现](Reproduce.md) · [开发记录](exec-plans/completed/portfolio.md)

## 哪些文件是实验依据

- `data/provenance.json` 记录历史表的来源和哈希。`verify.py` 以导出的数据重新核对原始对照、任务与模型。`data/scenarios.json` 只保留场景输入，重构从故障和剩余边出发。
- `experiments/plan.json` 声明配对条件，`experiments/hardening.py` 定义专项的 15 个历史输入和 30 个合成输入。`benchmarks/` 保存完整实验和汇总。`experiments.audit` 先核对参与计算的文件哈希，再重算统计。`experiments.check_hardening` 对入度界未闭合的已发布案例另做小规模组合枚举。
- `docs/Benchmarks.md` 和 `Workbench.html` 由已保存的测量生成。修改网页请编辑 `studio/` 下的源文件，再重建。`ResearchSnapshot.md`、`Explorer.html` 与 `results/` 保存原版演示和数据。新版实测与旧版结果分开列示。

## 日常修改

在 Python 3.13 环境中安装 `requirements-dev.txt`。计时时将 BLAS 线程数固定为 1。修改算法后使用[独立目录重测](Reproduce.md)，比较达标数、成本、候选多样性与耗时。不要用某个新版本的哈希替换旧版本测量中的哈希。

仅改动页面或文档时，可按下面顺序检查。

```bash
python -m studio.build
python -m experiments.report
python -m ruff check .
python -m experiments.audit
python tools/release.py --refresh
python -m pytest -q
python tools/release.py
```

`pytest` 包含原快照验证、完整清单校验、回归、算法对照、API 和页面生成一致性。可选浏览器测试另见[说明](Reproduce.md)。CI 为 Windows 和 Linux 配置同一条复核路径。

## 生成源码包

```bash
python tools/release.py --zip ../ooda-topology-lab-v2.0.0.zip
```

脚本只从声明的目录和仓库根文件构造发布内容，不包含虚拟环境、缓存、临时实验目录、Git 元数据或上级目录。它检查仓库内 Markdown 相对路径、逐文件 SHA-256 和写出后的逐字节回读。ZIP 统一使用固定时间和文件权限，压缩字节仍可能随 zlib 版本而变化。输出同名 `.zip.sha256` 便于传输核对。已有文件需另取名称。

发布到代码托管平台时以仓库根目录为项目根，保留 `.github` 与 `.gitattributes`。后者避免自动更改换行符。`SHA256SUMS` 校验除自身外的项目文件。新增根文件或扩展名需要同步更新 [tools/release.py](../tools/release.py)。发布包未附许可协议。对外公开范围和授权由权利人确定。
