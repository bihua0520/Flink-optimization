# 单节点 Flink 窗口聚合实验复现

本目录包含 Word 报告、课程要求、实验源码、原始出租车数据、DuckDB 参考结果、逐轮测量记录和 Z3 证明。运行入口为 `reproduce.sh`。

## 一键运行

在 WSL2 Ubuntu 或 x86-64 Linux 的终端进入本目录，执行：

```bash
bash reproduce.sh
```

完整运行采用报告中的轮次和随机种子，包含软件预聚合与 CPU 配额、Java AVX2、原生 AVX-512、CUDA、三个阶段归因实验和 39 项 Z3 检查。脚本启动专用 Flink 容器，从原始 Parquet 生成输入并校验 SHA-256，编译 Java、C++ 和 CUDA，对每次 Flink 作业逐组核对 DuckDB 结果，最后写出 `reproduction.json`。

```bash
bash reproduce.sh --smoke                    # 全量输入，减少轮次，覆盖所有设备路径
bash reproduce.sh --cpu-only                 # 在无 CUDA 的机器上运行 CPU 部分和 Z3
bash reproduce.sh --output-root ~/my-runs     # 选择新运行目录的父目录
```

## 前置环境

- x86-64 Linux 或启用了 Docker 集成的 WSL2，具备 Bash、Python 3.10+、curl 和采用 cgroup v2 的 Docker。给单个实验容器预留 4 GiB 内存和至少 4 个逻辑 CPU。
- CPU 对照需要 AVX2。完整复现还需要 AVX-512F/BW 和可在容器中访问的 NVIDIA GPU。原实验使用 RTX 5080，CUDA 12.8，默认编译目标为 `sm_120`。其他支持的 NVIDIA 架构可通过 `TAXI_CUDA_ARCH` 指定。CPU 模式会按 AVX-512 可用性运行原生对照。
- 首次运行时，Docker 自动准备 Flink 1.20.6、JDK 17、C++/CUDA 工具链及 Python 依赖。首次拉取与构建需要连通相应镜像仓库和包源。若宿主 Python 已能导入 DuckDB 1.4.4 和 Z3 4.13.3，或匹配版本已存于 `${XDG_CACHE_HOME:-$HOME/.cache}/flink-taxi-reproduction/python`，入口直接使用该环境。准备好的兼容镜像可通过 `TAXI_FLINK_IMAGE`、`TAXI_NATIVE_IMAGE`、`TAXI_CUDA_IMAGE`、`TAXI_PYTHON_IMAGE` 指定。

性能值会随 CPU、GPU、虚拟化和系统负载变化，正确性由固定的行数、分组和 SHA-256 校验。

## 目录与数据

| 位置 | 内容 |
| --- | --- |
| `report.pdf` | 实验报告 |
| `Dockerfile`、`experiment/build_all.sh` | 单节点运行环境和统一编译入口 |
| `experiment/src/`、`experiment/gpu/`、`experiment/simd/` | Flink 作业、CUDA 和 CPU SIMD 实现 |
| `experiment/data/` | 原始 Parquet、两份 DuckDB 参考输出及元数据，合计 55.4 MB |
| `experiment/results/` | 报告使用的正式数据和阶段归因补测数据 |
| `experiment/formal/` | 证明脚本、适用范围、39 项求解结果和输入条件记录 |

脚本每次在 `~/flink-taxi-runs/` 下创建新目录。该运行目录的 `experiment/data/` 保存 66.9 MB 的规范化输入 CSV、四个分片和参考输出，`experiment/build/` 保存编译结果，`results/` 保存逐轮结果、保留的作业输出、日志及校验汇总。历史测量和生成后的新测量各有自己的路径。

在 `results/reproduction.json` 中查看 `status` 和本次运行的各项结果入口。全量数据应有 2,964,606 条有效记录、203,180 个分组。`results/formal/proof-results.txt` 应包含 39 行 `UNSAT`，其含义与证明前提详见 `experiment/formal/README.md`。
