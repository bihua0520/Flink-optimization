# Flink 窗口聚合形式化验证

验证针对本实验的有界文件回放。输入为按时间排序的规范化 CSV，时间从 2024 年 1 月 1 日 00:00 到 2 月 1 日 00:00（纽约时间，左闭右开）。每条记录有一个毫秒时间戳、一个 1 至 265 的上车区域和一个有符号 64 位分币金额。预聚合与基线使用相同的 15 分钟事件时间窗口，等到输入结束再结算。

| 模型 | Z3 检查项 | 已验证的性质 |
| --- | ---: | --- |
| [Flink 软件预聚合](verify_aggregation.py) | 9 | 窗口边界正确，小计仍归入原窗口，逐条累加与先分片汇总再合并等价。在每组正负金额分别有界的条件下，任意中间合并都在 `long` 范围内。 |
| [CUDA 预聚合](verify_cuda.py) | 9 | 记录起始字节属于唯一的 64 字节处理区间，稠密分组下标能还原为原分组键，双字累加的进位和符号处理正确，在原子更新完成后可以精确判断总额能否转换为 `long`。 |
| [AVX-512BW 和 SSSE3 扫描](verify_simd.py) | 21 | 分隔符掩码与标量扫描一致，按顺序消费掩码，整块与末尾的索引有界，13 位十进制时间戳与标量逐位解析一致。 |

Z3 4.13.3 先检查每项前提可满足，再寻找满足前提且违反结论的赋值。39 项均返回 `UNSAT`。见 [求解记录](proof-results.txt)。

## 源码对应关系和证明前提

- [TaxiWindowJob.java](../src/TaxiWindowJob.java) 的 `WindowCombiningReader` 依赖窗口有序。模型对任意固定分组键验证空小计、加入一条记录、交换两个小计的步骤，由归纳得到有限分片的合并等价性。同值的重复记录按各自出现次数计入。模型假定读取器完整读取分片、每个小计进入其作业分组一次，并在有界输入结束时结算。`Totals.add` 的每一步均可视为合并不相交的记录子集。
- [taxi_gpu.cu](../gpu/taxi_gpu.cu) 的 `aggregate_csv` 按记录起点分配线程，模型采用合法行解析单调前进到下一行或 EOF 的语义。`add_fare` 的低字原子加按同地址序列化建模，对每次进位计算高字增量。高字增量可以重排，模型在流同步后比较最终值。分组编号和反解对应 `aggregate_csv` 与 `make_output`。
- [taxi_simd.cpp](../simd/taxi_simd.cpp) 的 `VectorSeparators::next` 与 `decimal_13` 按源码中的向量指令语义建模。整块掩码与标量游标之间的关系通过初始状态及步进条件论证，尾块接续标量扫描。模型包含快路径的 16 字节加载条件和 13 个有效字符的位置。其他数字字段的通用解析沿用基准实测的全量输出校验。

证明范围是上述算法和局部索引模型。Flink 运行时调度、故障恢复、JNI 集成、编译后的机器码和 CUDA 内存模型均在本次形式化验证范围之外。作业整体输出另有 DuckDB 对照结果。见 [CUDA 实验](../results/taxi-gpu/session-1/summary.json)及 [AVX-512 实验](../results/taxi-avx512/session-2/summary.json)。

## 实验输入检查

[输入检查脚本](check_input.py) 逐字节比较四个分片拼接后的内容与原 CSV，并检查 CSV 格式、时间顺序、字段范围和清单的 SHA-256。它按组分别累计正票价和负票价绝对值，由此得到覆盖所有记录子集和任意累加顺序的上下界。

实测通过全部 2,964,606 条记录，四个分片合计 66,858,458 字节。203,180 个分组中，单组最大记录数为 263，任一组正票价总额最多 1,615,250 分，负票价总额的绝对值最多 160,000 分。见 [输入检查记录](input-results.json)。

## 复现

以下命令从作业根目录执行。前三个证明脚本只需 Python 和 Z3，不读数据文件，可在没有 Flink 或 GPU 的机器上运行。最后一个命令使用 WSL 中已有的回放数据，也可将 `--data-dir` 改为本机对应目录。

```sh
python3 -m pip install z3-solver==4.13.3.0
python3 -B experiment/formal/verify_aggregation.py
python3 -B experiment/formal/verify_cuda.py
python3 -B experiment/formal/verify_simd.py
python3 -B experiment/formal/check_input.py --data-dir /home/bihua/flink-workspace/experiment/data
```
