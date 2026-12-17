# 192.168.9.21 整机掉电事件证据

机器：8× NVIDIA H200 NVL（600W 上限/卡）、Kylin V11、内核 6.6.0-32.7、
BIOS 7.00.29、BMC 固件 3.12、10 个 PSU（PSU1..PSU10 状态均 ok）。

## 1. 事件列表

| # | 时间 | 当时负载 | 现象 | SEL 指纹 |
|---|---|---|---|---|
| 1 | 2026-12-14 17:57:22 | 8 卡 zero3_offload 启动（编译/加载模型） | 失联 | `S4/S5 soft-off` |
| 2 | 2026-12-15 14:07:23→29 | 8 卡，启动 ~4 分钟 | 失联 | `soft-off` → `Voltage #0x27 Transition to Non-recoverable` → `G3: mechanical off` |
| 3 | 2026-12-15 15:04:30→36 | 8 卡，启动 ~4 分钟 | 失联 | 同上 |
| 4 | 2026-12-15 15:20:34→40 | 8 卡，权重已上卡（26.4GB/卡，GPU util 0%，~100W/卡） | 失联 | 同上 |
| 5 | 2026-12-16 21:08:19→22 | 8 卡 SP/FLA 网格（ctx 131072~393216，75~140GB/卡） | 失联 | 8 个网卡 link Deasserted → `Voltage #0x27` → `G3: mechanical off` |
| 6 | 2026-12-17 12:40 左右 | 8 卡 FLA 网格（SP=4×DP=2 @131072） | 失联 | 待读（机器未起时无法取 SEL） |
| 7 | 2026-12-17 17:28 左右 | **4 卡** FLA 网格（SP=4 @131072） | 失联 | 待读 |

备注：12/15 15:20 之后到 12/16 21:08 之间，同一台机器用 8 卡跑过多次
（含 ctx=155648 满显存 50 步 / 约 1 小时的压测、ctx 262144/786432 的运行）都正常，
说明**不是确定性复现，而是间歇性掉电**，且与总功耗不呈线性关系（4 卡也掉）。

## 2. 非内核问题的证据

| 检查 | 结果 |
|---|---|
| kdump | enabled、`crashkernel=512M`、`kexec_crash_loaded=1`（已 armed） |
| `/var/crash` | 空（无 vmcore） |
| `/sys/fs/pstore` | 空 |
| `dmesg`（开机后） | 无 Xid / NVRM 错误、无 MCE、无 PCIe AER |
| GPU ECC | 8 卡 `Correctable=0 / Uncorrectable=0`；Remapped Rows 全 0 |
| 温度 | Inlet 17℃、CPU 48/52℃、GPU 70~77℃（满载），无 thermal trip |
| 内核 taint | 仅 nvidia 外部模块（0x3000），正常 |

结论：所有事件都发生在**主机层掉电**（BMC 记录 `G3: mechanical off`，且伴随
`Voltage #0x27` 电压轨进入不可恢复状态），不是 kernel panic、不是 GPU 报错。
同一台机器 12/10 还留有 `Processor #0x8b | Uncorrectable machine check exception` +
`hard reset` 的历史，以及多次 `Power Supply AC lost` / `Redundancy Lost`。

## 3. 建议排查项

1. **供电**：10 个 PSU 的输入/冗余状态、机柜 PDU 与空气开关容量、市电质量；
   是否有 PSU 在高负载瞬变时掉出冗余。
2. **主板电压轨 #0x27**（BMC 传感器名）在事件时刻的实测值/保护阈值；
   对应 VRM 是否有告警。
3. **12/10 的 CPU 不可纠正 MCE**：一并排查内存/CPU/主板。
4. 若短期无法修复：把该机限制在单卡/双卡低功耗用途，或迁移到其他机器。

## 4. 已做的缓解（供参考，均未解决问题）

* `nvidia-smi -pl 450/600` 限功耗；
* 降到 4 卡运行（仍掉电）；
* 启用持久化 journald + `hardlockup_panic/softlockup_panic` + `kernel.panic=20`，
  以便万一发生 panic 时能留下 vmcore（目前未触发过）。
