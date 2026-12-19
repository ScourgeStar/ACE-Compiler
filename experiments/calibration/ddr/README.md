# 主机 DDR 读路径与缓存对照

在 `13950hx` 的 `~/workspace/ACE-Compiler` 目录使用相邻的 gem5.fast 和 GCC 静态工具链。输出目录须为新目录。

```bash
work="$(mktemp -d "$PWD/build/ddr.XXXXXXXX")"
python3 -B experiments/calibration/ddr/run.py --out "$work/run"
```

[保留结果](result.json)来自两次独立运行，JSON 逐字节相同。原始记录在 `build/calibrate.HCvo1HnS/ddr/check/`，每个子目录保留 config.ini、stats.txt、summary.json 和客体输出。

| 主机侧 | DDR4-2400 | DDR5-4400 |
|---|---:|---:|
| 两通道总宽度 | 2 × 64 bit | 2 × 32 bit |
| 每 rank 的 bank / bank group 数 | 16 / 4 | 32 / 8 |
| 模型读峰值 GB/s | 38.4154 | 35.2423 |
| 4 MiB 顺序读，实际读突发 GB/s | 15.1444 | 14.6870 |
| 上项占模型读峰值 | 39.42% | 41.67% |
| 顺序读，应用有效 GB/s | 1.8929 | 1.8360 |
| 依赖链 16 KiB，周期/次 | 3.005 | 3.004 |
| 依赖链 256 KiB，周期/次 | 16.000 | 16.001 |
| 依赖链 4 MiB，周期/次 | 147.637 | 147.189 |
| 依赖链 4 MiB，ns/次 | 73.8186 | 73.5945 |

## 配置与测量

- 复用[主框架 O3 驱动](../../exp2_pipeline_modes/se_exp2_pipeline_o3.py)，2 GHz 单核，L1D 32 KiB 8 路，L2 512 KiB 16 路，预取器关闭。均为 2 GiB、四通道、每通道双 rank、按 64 B 交织。主机仅用前两通道，后两通道空闲。DDR5 保留寻址式 PIM 配置，DDR4 关闭 PIM，两者均检查 PIM 提交为零。DDR4 [配置入口](ddr4_se.py)仅在该次模拟内将每颗器件容量缩至 16 MiB，DDR5 沿用框架的 64 MiB。缩容保留原始时序。
- [客体](host_read.c)的表在编译时生成，使用线性同余全周期排列，每行一条 8 B 读取。先预热一次，再在 WORKBEGIN 与 WORKEND 之间执行 65,536 次读取并核对和。顺序流有八个独立累加器，依赖链用上次读值作为下一次偏移。小表反复遍历。每次访问时间包含核心、缓存、TLB、地址依赖及循环开销，DRAM 平均服务时长另用各通道 totMemAccLat 之和除以读突发总数。
- 只读首个 ROI 统计块，核对 simTicks、finalTick、周期数和起止标记。物理读量按 `dram.readBursts × 64 B`，包含指令等附带流量。另记 `bytesRead::total` 和 `bytesReadWrQ`，写队列转发不会产生读突发。缓存对照允许不足 1% 的附带流量或边界偏差。
- 十进制峰值按两个主机通道的 `2 × 64 B / tBURST`，tBURST 分别取 3332 和 3632 ps。与标称速率换算值的微小偏差来自时钟量化。有效带宽仅计 524,288 B 负载。该单核读流未证明控制器饱和。缓存工作集和读流结果用于 gem5 内部一致性核验，尚无真实硬件数据拟合。
