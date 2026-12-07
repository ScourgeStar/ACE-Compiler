# BF16 smoke 功能基线

2026 年 12 月 6 日 14:57（北京时间）在 `13950hx_Tailscale` 上运行。输入为 `M=16, N=64, K=128`，含 128/256 个非零 64 B 权重块，稀疏率为 50%。检查器逐元素比较 ACE 输出和 FP32 参考，绝对误差阈值为 `1e-5`。

| 环境 | 本次实际版本 | 结果 |
| --- | --- | --- |
| LLVM `llc` | `24.0.0git`，DEBUG build | ACE 目标编译成功，生成的汇编通过指令检查 |
| Intel SDE | `10.13.1 external (0)` | `-future-ag`，最大绝对误差 `0.00000000` |
| gem5 | `26.0.0.0`，`gem5.fast` 构建于 2026-11-29 21:06:05 | `--scope whole --cpu o3`，最大绝对误差 `0.00000000`，guest 退出码 0 |

### 复跑

测试源码取自 ACE-Compiler 的 `aef0319f639116e1a3fc4c4afde3c98688ecf796`，再应用本目录中的 [source.patch](source.patch)。该补丁保存了运行时尚未提交的 smoke 修复。将补丁放到远端，在以下命令中填入它的绝对路径。

```bash
repo=~/workspace/ACE-Compiler
patch=/absolute/path/to/source.patch
run_dir="$(mktemp -d /tmp/ace-bf16-smoke-repro.XXXXXX)"
git -C "$repo" archive aef0319f639116e1a3fc4c4afde3c98688ecf796 | tar -x -C "$run_dir"
(
    cd "$run_dir"
    git apply "$patch" &&
        bash scripts/run_smoke_sde_gem5.sh --with-gem5
)
```

- [smoke.log](smoke.log) 保留完整标准输出与标准错误、启动时间及整体退出码。
- [toolchain.log](toolchain.log) 保留工具版本、实际二进制和配置路径，以及补丁、工具、配置和 ELF 的 SHA-256。LLVM 安装快照缺少可核实的源码提交，使用本次 `llc` 的 SHA-256 标识。
- [interval.json](interval.json) 保留 gem5 运行设置与 guest 退出状态。本次采用整程序功能检查，ROI 性能需另行测量。
