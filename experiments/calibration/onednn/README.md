# oneDNN 单线程 BF16 GEMM 对照

在 `13950hx` 的 `~/workspace/ACE-Compiler` 使用 [run.sh](run.sh)。脚本读取 `scripts/env_13950hx.sh` 的本地 oneDNN 3.14 静态库和 Intel SDE。只接收一个新输出目录。

```bash
work="$(mktemp -d "$PWD/build/onednn.XXXXXXXX")"
taskset -c 16 bash experiments/calibration/onednn/run.sh "$work/run"
taskset -c 2 bash experiments/calibration/onednn/run.sh "$work/control"
sha256sum "$work/run/output.bin"
```

[保留结果](result.json)与实验机 `build/calibrate.HCvo1HnS/suite/onednn/` 以及固定 CPU 16 的两次独立构建相同。[CPU 2 对照](cpu2.json)也独立构建两次。两种绑定方式全部输出逐位相同。

## 数值路径

[驱动](matmul.c)计算无偏置的 C = XW，X 为 64 × 3584，W 为 3584 × 512。两个输入按行主序构造为 BF16。公式按有符号整数计算分子。

```text
X[m,k] = ((m*7 + k*3) % 13 - 6) / 16
W[k,n] = ((n*5 + k*11) % 17 - 8) / 16
```

oneDNN 选择权重格式并在计数开始前重排。输出 `output.bin` 为行主序、小端 FP32，无文件头，共 131,072 字节。[独立参考](verify.py)利用输入沿行和列分别以 13 和 17 为周期重复的性质，计算 221 个不同位置的精确整数内积，再除以 256，与全部 32,768 个输出逐位对照。任一部分和的分子绝对值至多 3584 × 6 × 8，小于 FP32 可精确表示的整数范围。实测零差异，输出 SHA-256 为 `dad970dff3de2cae33e6553fee12d81cc474dda900e441b259c170e688e46532`。

## 动态指令口径

设置 `OMP_NUM_THREADS=1`、`OMP_THREAD_LIMIT=1`、`OMP_DYNAMIC=FALSE`、`ONEDNN_MAX_CPU_ISA=AVX10_2_ACE`。先预热一次，用 NaN 覆盖目标缓冲区，再在 SSC 标记 111 和 222 之间调用一次 execute 与 wait。计入库调用与同步，排除初次 JIT、权重预重排、预热、输出写盘和校验。

解析 `roi.mix` 中唯一的动态指令汇总块，避免重复累加函数级统计。SDE 10.13.1 下的 `brg_matmul:avx10_2_ace` 在两种绑定方式下均执行 229,376 条 TOP2BF16PS，每条执行 16 × 16 × 2 个 MAC，正好覆盖一遍矩阵乘。其余动态指令数随宿主绑核变化。

| 实验机逻辑 CPU | 主机报告的 L2 共享范围 | 总指令 | TILEMOVROW |
|---|---|---:|---:|
| 2 | 2–3，2 MiB | 1,159,713 | 16,384 |
| 16 | 16–19，4 MiB | 1,325,697 | 32,768 |

两组各自复现。不同 CPU 的缓存和拓扑信息可能影响库的分块选择，尚未隔离其原因。计数不能换算为 gem5 周期或硬件耗时。
