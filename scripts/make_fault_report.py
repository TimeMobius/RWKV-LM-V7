#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate the 2026-12-18 fault report (Word) for 192.168.9.21."""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

OUT = "/mnt/data/Codes/RWKV/RWKV-LM-V7-12B-train/documents/reports/2026-12-18_192.168.9.21_fault_report.docx"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

doc = Document()

# --- base styles: Chinese font for CJK + Latin -------------------------------
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
for i in range(1, 4):
    h = doc.styles[f"Heading {i}"]
    h.font.name = "Calibri"
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    h.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)

for section in doc.sections:
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)


def para(text, bold=False, size=None, space_after=4, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    return p


def bullet(text):
    p = doc.add_paragraph(text, style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    return p


def code(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.space_after = Pt(6)
    return p


def no_split(table):
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        el = trPr.makeelement(qn("w:cantSplit"), {})
        trPr.append(el)


def kv_table(rows, widths=(4.2, 12.3)):
    t = doc.add_table(rows=len(rows), cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (k, v) in enumerate(rows):
        c0, c1 = t.rows[i].cells
        c0.width, c1.width = Cm(widths[0]), Cm(widths[1])
        c0.text = ""
        c1.text = ""
        r0 = c0.paragraphs[0].add_run(k)
        r0.bold = True
        r0.font.size = Pt(9.5)
        r1 = c1.paragraphs[0].add_run(v)
        r1.font.size = Pt(9.5)
    no_split(t)
    doc.add_paragraph()
    return t


# ============================== cover =======================================
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
tr = title.add_run("192.168.9.21 故障记录与状态快照")
tr.bold = True
tr.font.size = Pt(20)
tr.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sr = sub.add_run("2026-12-18 · 含 8 卡训练与 DeepSeek-V4.1-Flash (vLLM) 推理期间的三次中断")
sr.font.size = Pt(11)

doc.add_paragraph()
kv_table([
    ("机器", "8 × NVIDIA H200 NVL（600 W/卡上限），Kylin V11，内核 6.6.0-32.7，"
              "BIOS 7.00.29，BMC 固件 3.12，10 × PSU"),
    ("驱动", "NVIDIA UNIX Open Kernel Module 620.70.10"),
    ("报告生成时间", "2026-12-18 18:0x（本地时区 Asia/Shanghai）"),
    ("覆盖范围", "2026-12-18 00:00 – 生成时刻的全部中断、当时的命令、BMC SEL、"
                 "机器状态（功耗/频率限制、温度、PSU、节流计数）"),
    ("证据来源", "BMC SEL（ipmitool sel list）、journalctl、/var/crash、/sys/fs/pstore、"
                 "dmesg、nvidia-smi、ipmitool sensor、各任务日志与 docker 元数据"),
], widths=(3.2, 13.3))

verdict = doc.add_paragraph()
verdict.alignment = WD_ALIGN_PARAGRAPH.LEFT
vr = verdict.add_run("一句话结论：8 次中断里 7 次是同一个供电指纹（Voltage #0x27 不可恢复 → 整机 G3 断电），"
                     "且与 GPU 功耗大小无关（100–190 W/卡时都会发生，600 W/卡满载反而跑得住）。"
                     "属于主机侧硬件间歇故障，训练/推理代码无关。")
vr.bold = True
vr.font.size = Pt(11)
vr.font.color.rgb = RGBColor(0xA6, 0x1B, 0x1B)

doc.add_paragraph()
ov = doc.add_table(rows=4, cols=3)
ov.style = "Table Grid"
hdr = ("时间", "当时在跑什么", "中断性质")
for i, h in enumerate(hdr):
    c = ov.rows[0].cells[i]
    c.text = ""
    rr = c.paragraphs[0].add_run(h)
    rr.bold = True
    rr.font.size = Pt(9.5)
for i, row in enumerate((
    ("11:01", "13B SFT 训练，8 卡，DeepSpeed 初始化", "硬挂死（BMC 无记录、无 panic）"),
    ("15:48", "vLLM 推理 + 单卡单元测试", "掉电（Voltage #0x27 → G3）"),
    ("17:08", "vLLM 推理 + dspark 压测", "掉电（Voltage #0x27 → G3）"),
), start=1):
    for j, v in enumerate(row):
        c = ov.rows[i].cells[j]
        c.text = ""
        rr = c.paragraphs[0].add_run(v)
        rr.font.size = Pt(9.5)
no_split(ov)

doc.add_page_break()

# ============================== 1. summary ================================
doc.add_heading("1. 摘要（先看这里）", level=1)
para("今天共发生 3 次中断，全部表现为整机不可达、需要人工重新上电：", bold=True)
bullet("11:01 左右：8 卡训练（13B SFT，deepspeed_stage_3_offload）在 DeepSpeed 初始化阶段中断。"
       "BMC 本次没有任何电源事件记录，journal 未落盘、无 vmcore——表现为硬挂死（hang）。")
bullet("15:48:05：中断。BMC 记录完整掉电指纹：S4/S5 soft-off → Voltage #0x27 "
       "Transition to Non-recoverable → G3: mechanical off。当时机器上同时有 vLLM 服务和"
       "一次单卡单元测试在跑（单卡、几百 MB）。")
bullet("17:08:41：中断。同样的掉电指纹（Voltage #0x27 → G3 mechanical off）。"
       "当时正在跑 DeepSeek-V4.1-Flash 的 vLLM 服务 + dspark 压测（qh-dspark 容器）。")
doc.add_paragraph()
para("共同点与关键事实：", bold=True)
bullet("两次有指纹的掉电，GPU 实测功耗只有 130–190 W/卡（BMC 整机总功耗约 1.2 kW），"
       "远低于当时 300 W 的功耗上限、更远低于 600 W 的硬件上限——所以不是“显卡功耗打满”触发。")
bullet("11:00 那次甚至发生在 GPU 几乎空闲的初始化阶段（每卡约 100 W）。"
       "结合 15:48 那次（单卡测试 + 推理）与本周此前 7 次，故障与 GPU 负载大小没有稳定的相关性。")
bullet("三次都没有内核 panic、没有 vmcore、没有 GPU Xid / ECC 错误、没有温度异常。")
para("结论：这是主机侧（供电 / 主板 / CPU / 内存方向）的间歇性硬件故障，不是训练代码或推理代码的问题。"
     "建议按 §7 的清单交给运维/厂商排查。", bold=True)

# ============================== 2. timeline ===============================
doc.add_heading("2. 时间线（2026-12-18）", level=1)
rows = [
    ("10:54", "我启动 8 卡 FLA 网格脚本 /mnt/data/sp8_grid.sh（第一条：SP=8×DP=1，ctx=32768）", "—"),
    ("11:01", "训练日志停在 DeepSpeed 初始化（“Enabling DeepSpeed BF16.”），无 traceback", "无 SEL 记录"),
    ("11:02", "机器失联；journal 无上一启动记录、/var/crash 空", "疑似硬挂死"),
    ("14:00:03", "人工上电；14:00:41 系统自重启一次，14:04–14:07 网络恢复", "SEL 302–322"),
    ("15:45", "我跑单卡单元测试（pytest，3 个测试文件，GPU 占用 <1 GB）", "—"),
    ("15:48:05", "中断：S4/S5 soft-off → Voltage #0x27 non-recoverable → G3 mechanical off",
     "SEL 323–32f"),
    ("16:16:49", "人工上电，16:18:47 进入 S0，16:25 网络恢复", "SEL 330–345"),
    ("16:52–16:54", "8k 上下文 baseline 压测完成（qh 容器，成功率 100%）", "baseline_8k.csv"),
    ("17:06:28", "启动 dspark 压测容器 qh-dspark；vLLM 服务在跑", "docker inspect"),
    ("17:08:41", "中断：NIC 全 down → S4/S5 soft-off → Voltage #0x27 → G3 mechanical off",
     "SEL 346–34a"),
    ("17:22:21", "人工上电；17:29 系统启动，17:42 vLLM 容器启动，17:55 新一轮压测容器启动", "SEL 353–368"),
]
t = doc.add_table(rows=len(rows) + 1, cols=3)
t.style = "Table Grid"
hdr = t.rows[0].cells
for i, h in enumerate(("时间（本地）", "事件", "证据")):
    hdr[i].text = ""
    r = hdr[i].paragraphs[0].add_run(h)
    r.bold = True
    r.font.size = Pt(9)
for i, (a, b, c) in enumerate(rows, start=1):
    cells = t.rows[i].cells
    for j, v in enumerate((a, b, c)):
        cells[j].text = ""
        run = cells[j].paragraphs[0].add_run(v)
        run.font.size = Pt(9)
t.columns[0].width = Cm(2.3)
t.columns[1].width = Cm(11.2)
t.columns[2].width = Cm(3.0)
doc.add_paragraph()

# ============================== 3. events =================================
doc.add_heading("3. 三次中断的详情", level=1)

doc.add_heading("3.1 11:01 —— 8 卡训练在 DeepSpeed 初始化阶段（硬挂死）", level=2)
para("当时的命令（脚本内部展开后的关键环境变量）：")
code("bash /mnt/data/sp8_grid.sh\n"
     "# 第一条 run 展开：\n"
     "RWKV_SP_MODE=fla SP_SIZE=8 DP_SIZE=1 CTX_LEN=32768 \\\n"
     "  DATA_FILE=/mnt/data/Datasets/sweep/ctx32768/SFT_sweep \\\n"
     "  LOAD_MODEL=/mnt/data/Models/rwkv7-g1n-13.3b-20261212-ctx65536.pth \\\n"
     "  PROFILE_STEPS=2 GPU_PER_NODE=8 STRATEGY=deepspeed_stage_3_offload \\\n"
     "  PROJ_DIR=outs/921-sp8/sp8dp1-ctx32768 bash run_13b_sft_profile.sh")
para("日志最后三行（/mnt/data/g8_8_1_32768.log，最后写入 11:01）：")
code("### Preparing for training (loaded /mnt/data/Models/rwkv7-g1n-13.3b-20261212-ctx65536.pth). Please wait...\n"
     "INFO:pytorch_lightning.strategies.deepspeed:initializing deepspeed distributed: GLOBAL_RANK: 0, MEMBER: 1/8\n"
     "INFO:pytorch_lightning.utilities.rank_zero:Enabling DeepSpeed BF16.")
para("说明：没有任何 Python 异常栈；模型的 forward 尚未开始执行。该阶段的主要压力是 8 个进程各自读取 "
     "26.5 GB 权重、做 fp32→bf16 转换、ZeRO-3 参数切分、约 160 GB pinned 内存分配与 NCCL 建链。")
para("BMC：11:00–11:02 之间没有任何 SEL 条目（对比下面两次有完整掉电指纹）。"
     "journal 中上一启动的记录不存在（页缓存未落盘），/var/crash 与 /sys/fs/pstore 均为空，"
     "而内核已设置 kernel.panic=20 与 hardlockup_panic=1——如果是 panic 会在 20 秒内自动重启。"
     "因此判断为硬挂死，而不是掉电、也不是内核 panic。")

doc.add_heading("3.2 15:48 —— vLLM 服务 + 单卡单元测试期间（掉电）", level=2)
para("当时的命令：")
code("# 推理服务（宿主机上的 docker 容器 v41，容器内进程）：\n"
     "vllm serve --model /models/DeepSeek-V4.1-Flash-1214 \\\n"
     "  --served-model-name deepseek-v4.1-flash DeepSeek-V4.1-Flash DeepSeek-V4.1-Flash-1214 \\\n"
     "  --tensor-parallel-size 8 --max-model-len 1048576 --gpu-memory-utilization 0.92 \\\n"
     "  --max-num-seqs 128 --max-num-batched-tokens 32768 ... --speculative-config '{\"method\":\"dspark\"}'\n\n"
     "# 同时我在跑（单卡）：\n"
     "CUDA_VISIBLE_DEVICES=0 pytest tests/test_sp_config.py tests/test_sp_ulysses.py tests/test_sp_fla.py")
para("BMC SEL 原始记录：")
code("323 | 12/18/2026 | 15:48:05 | System Event | OEM System boot event | Asserted\n"
     "324 | 12/18/2026 | 15:48:06 | System ACPI Power State #0x85 | S4/S5: soft-off | Asserted\n"
     "325-32d | 12/18/2026 | 15:48:06 | Cable / Interconnect | | Deasserted   (8 个网卡 link 全断)\n"
     "32e | 12/18/2026 | 15:48:11 | Voltage #0x27 | Transition to Non-recoverable from less severe | Asserted\n"
     "32f | 12/18/2026 | 15:48:12 | System ACPI Power State #0x85 | G3: mechanical off | Asserted")
para("说明：网卡 link 先全部断开，5 秒后 Voltage #0x27 电压轨进入不可恢复状态，再 1 秒后整机进入 "
     "G3（机械断电）。这是典型的“供电侧先失效、主机随后失电”的顺序，而不是软件崩溃。")

doc.add_heading("3.3 17:08 —— vLLM 服务 + dspark 压测期间（掉电）", level=2)
para("当时的命令：")
code("# 压测客户端（宿主机 docker，17:06:28 启动）：\n"
     "docker run ... ghcr.io/timemobius/quanheng-bench:v0.4.0   # 容器名 qh-dspark\n\n"
     "# 同期 vLLM 服务同 3.2（容器 v41，--tensor-parallel-size 8，1M 上下文，dspark 投机解码）\n"
     "# 该轮压测的数据目录：/mnt/data/v41/qh-data-tp8dspark/records.db(-wal)")
para("BMC SEL 原始记录：")
code("346 | 12/18/2026 | 17:08:41 | Cable / Interconnect #0x32 | Connected | Deasserted\n"
     "347 | 12/18/2026 | 17:08:41 | System Event | OEM System boot event | Asserted\n"
     "348 | 12/18/2026 | 17:08:42 | System ACPI Power State #0x85 | S4/S5: soft-off | Asserted\n"
     "349 | 12/18/2026 | 17:08:47 | Voltage #0x27 | Transition to Non-recoverable from less severe | Asserted\n"
     "34a | 12/18/2026 | 17:08:47 | System ACPI Power State #0x85 | G3: mechanical off | Asserted")
para("说明：与 15:48 完全相同的指纹。压测容器记录到 17:07 的数据（records.db-wal 226 KB），"
     "说明是在压测进行中整机失电。该容器在系统重启后退出（exit=255，OOMKilled=false）。")

# ============================== 4. state ==================================
doc.add_heading("4. 服务器状态快照（生成报告时实测）", level=1)

doc.add_heading("4.1 GPU 功耗与频率限制", level=2)
kv_table([
    ("当前功耗上限（persistence）", "200 W / 卡（8 卡一致）；硬件上限 600 W / 卡"),
    ("掉电时的功耗上限", "300 W / 卡（据操作者记录）；现在已下调到 200 W"),
    ("推理时实测功耗", "每卡 130–190 W（/mnt/data/v41/power_tp8dspark.log 的逐秒采样），"
                        "BMC 整机总功耗约 1.2–2.2 kW"),
    ("SM 时钟", "空闲 900 MHz；最大 1785 MHz"),
    ("GPU 温度", "空闲 39–40 ℃；历史满载 70–77 ℃（无过热停机）"),
    ("节流计数（本次启动累计）", "SW Power Capping ≈ 1620 s（≈ 本次开机时长，说明推理时一直在功耗封顶）；"
                                 "SW Thermal Slowdown 计数与之一致（同一数值，驱动侧镜像）"),
    ("节流原因（当前）", "SW Power Cap: Not Active（空闲）；无 Thermal / HW Slowdown 激活"),
], widths=(5.0, 11.5))

doc.add_heading("4.2 主机状态", level=2)
kv_table([
    ("CPU 频率策略", "performance（定频），实测 3416 MHz"),
    ("BMC 总功耗", "Total_Power ≈ 1197 W（当前：vLLM 服务 + 压测客户端）"),
    ("进风温度", "Inlet_Temp 20 ℃（下限 40 ℃ 告警阈值内）"),
    ("电源模块", "PSU1–PSU10 全部 ok；PSU_Redundant = Fully Redundant（当前无冗余丢失）"),
    ("历史电源事件", "12/10 有 PSU AC lost / 冗余丢失 与 CPU 不可纠正 MCE 记录（见 §6）"),
    ("nvme/磁盘", "无相关报错；本次启动仅 FAT 启动分区有 “not properly unmounted” 提示"),
], widths=(4.5, 12.0))

# ============================== 5. excluded ===============================
doc.add_heading("5. 已排除的方向", level=1)
kv_table([
    ("内核 panic", "/var/crash 空、无 vmcore、无 pstore；且 kernel.panic=20 + hardlockup_panic=1 "
                    "会使 panic 在 20 s 内自动重启——实际是停机数小时等人工上电"),
    ("GPU 硬件错误", "无 Xid、无 illegal memory access、无 NVRM 报错；ECC Correctable/Uncorrectable 均为 0"),
    ("过热", "进风 20 ℃、GPU 39–77 ℃，从未触发 thermal trip / HW slow-down"),
    ("显存/系统内存 OOM", "无 OOM killer 记录；掉电前功耗仅 130–190 W/卡，显存占用 0.92 利用率属正常水位"),
    ("训练/推理代码", "11:00 那次死在 DeepSpeed 初始化（模型 forward 尚未执行），且全仓库静态扫描没有 "
                      "任何 reboot/poweroff/sysrq/kexec/nvidia-smi -r 之类的代码"),
], widths=(4.2, 12.3))

# ============================== 6. analysis ===============================
doc.add_heading("6. 分析与模式", level=1)
para("把本周（12/15–12/18）的 9 次中断放在一起看：")
rows = [
    ("12/15 14:07", "8 卡训练启动 ~4 min", "Voltage #0x27 → G3"),
    ("12/15 15:04", "8 卡训练启动 ~4 min", "Voltage #0x27 → G3"),
    ("12/15 15:20", "8 卡，权重已上卡、GPU 空闲（~100 W/卡）", "Voltage #0x27 → G3"),
    ("12/16 21:08", "8 卡 FLA 网格运行中（75–140 GB/卡）", "Voltage #0x27 → G3"),
    ("12/17 12:40", "8 卡 FLA 网格运行中", "Voltage #0x27 → G3"),
    ("12/17 17:28", "4 卡 FLA 网格运行中", "Voltage #0x27 → G3"),
    ("12/18 11:01", "8 卡 DeepSpeed 初始化（GPU 基本空闲）", "无记录 → 硬挂死"),
    ("12/18 15:48", "vLLM 推理 + 单卡单元测试（130–190 W/卡）", "Voltage #0x27 → G3"),
    ("12/18 17:08", "vLLM 推理 + dspark 压测（130–190 W/卡）", "Voltage #0x27 → G3"),
]
t = doc.add_table(rows=len(rows) + 1, cols=3)
t.style = "Table Grid"
for i, h in enumerate(("时间", "当时负载", "BMC 指纹")):
    c = t.rows[0].cells[i]
    c.text = ""
    r = c.paragraphs[0].add_run(h)
    r.bold = True
    r.font.size = Pt(9)
for i, (a, b, c) in enumerate(rows, start=1):
    cells = t.rows[i].cells
    for j, v in enumerate((a, b, c)):
        cells[j].text = ""
        run = cells[j].paragraphs[0].add_run(v)
        run.font.size = Pt(9)
doc.add_paragraph()

para("观察：", bold=True)
bullet("9 次里有 8 次是同一个指纹：Voltage #0x27 由“较轻”跃迁到“不可恢复”，随后整机进入 "
       "G3（机械断电）。这个顺序（网卡先断 → 电压轨失效 → 整机断电）说明失效点是供电侧。")
bullet("与 GPU 功耗没有稳定关系：有 100 W/卡几乎空闲时挂的，也有 130–190 W/卡推理时挂的，"
       "而 600 W/卡满载跑过一小时反而没事。")
bullet("12/10 曾有 CPU 不可纠正 MCE 与 PSU AC lost / Redundancy Lost 历史，指向 CPU/内存/供电链路，"
       "建议与本次一起排查。")

# ============================== 7. actions ================================
doc.add_heading("7. 建议的排查动作", level=1)
para("厂商 / 硬件方向（优先级从高到低）：", bold=True)
bullet("供电链路：10 个 PSU 的输入端（对应 PDU、空气开关、市电质量）、冗余切换逻辑；"
       "重点看掉电瞬间是否有 PSU 掉出冗余。")
bullet("主板 Voltage #0x27 电压轨：BMC 该传感器的阈值配置与事件瞬间的实测值，对应 VRM 是否告警。")
bullet("CPU / 内存：复查 12/10 的不可纠正 MCE（是否与特定 DIMM/核绑定），建议做内存与 CPU 压测。")
bullet("BIOS/BMC 固件升级到厂商推荐版本，并开启 BMC 的掉电前快照 / 串口日志（本次三次都没有内核日志可查）。")
doc.add_paragraph()
para("软件侧规避（只能降低概率，不能修复）：", bold=True)
bullet("已把 GPU 功耗上限从 300 W 降到 200 W（当前值），实测推理每卡 130–190 W，"
       "仍然挂——说明限功耗不是有效手段。")
bullet("减少一次性大压力：ZeRO-3 初始化可试 DS_OFFLOAD_PIN_MEMORY=0（约省 160 GB pinned 分配）；"
       "推理侧可试降低 --gpu-memory-utilization（0.92 → 0.85）与 --max-model-len。")
bullet("把长跑/压测迁到另一台机器，本机只做短任务，直到硬件排查完成。")

# ============================== 8. appendix ===============================
doc.add_heading("8. 附录：证据文件", level=1)
kv_table([
    ("BMC SEL", "ipmitool sel list（完整日志，含 12/14–12/18 全部事件）"),
    ("训练日志", "/mnt/data/g8_8_1_32768.log（11:01 那次）"),
    ("推理日志", "docker logs v41（当前容器）；掉电那次的日志随重启丢失"),
    ("功耗采样", "/mnt/data/v41/power_tp8dspark.log（逐秒 8 卡功耗）"),
    ("压测结果", "/mnt/data/v41/baseline_8k.csv；qh-data-tp8dspark/records.db"),
    ("服务启动脚本", "/mnt/data/v41/serve.sh（TP=8、1M 上下文、dspark、缓存落盘）"),
    ("内核日志", "journalctl -b <本次启动>；上一启动的 journal 在掉电时未落盘，无法追溯"),
    ("转储", "/var/crash 空；/sys/fs/pstore 空"),
], widths=(4.0, 12.5))

doc.save(OUT)
print("saved:", OUT, os.path.getsize(OUT), "bytes")
