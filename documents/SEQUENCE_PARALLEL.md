# 序列并行（Sequence Parallelism，SP）实现与使用说明

本文档说明本仓库为 RWKV-7（`x070`，13.3B SFT）实现的序列并行：两种实现路线、
配置方式、验证结果、性能/显存数据，以及限制。

---

## 1. 动机

8 卡 `deepspeed_stage_3_offload` 时，13.3B 的显存主要由三块组成（每卡）：

| 组成 | 大小 | 是否随 ctx 增长 |
|---|---|---|
| bf16 权重分片 + 优化器（CPU offload） | ~3.3 GB | 否 |
| `grad_cp=1` 下每层被 checkpoint 的层输入 `61 × T×4096×2B` | 与 T 成正比 | ✅ |
| WKV kernel 的 per-chunk 状态 / 中间量 | 与 T 成正比 | ✅ |

实测（8 卡、zero3_offload、micro_bsz=1）：显存 ≈ **3.3 GB + 0.855 GB × (ctx/1024)**，
所以 139.8 GB 的卡在 ctx≈155k 就 OOM（实测 155648 峰值 136.4 GB，163840 起 OOM）。
把序列切到多张卡上是继续加长上下文最直接的路径。

## 2. 为什么不能照搬 Ulysses / Ring

ms-swift 的 `--sequence_parallel_size` 就是 **Ulysses（all-to-all）+ Ring-Attention**
（两者已合并成一套实现，见 [PR #5522](https://github.com/modelscope/ms-swift/pull/5522)、
[PR #5698](https://github.com/modelscope/ms-swift/pull/5698/files)），它叠加在 DeepSpeed 之上。

RWKV 的跨 token 耦合和 softmax attention 不同：**没有 QK^T 矩阵、没有 KV block**，
只有每个 head 一个 `N×N`（N=head_size=64）的递推状态：

```
state_t = f(state_{t-1}, w_t, k_t, v_t, a_t, b_t)
```

因此：

* **Ring-Attention 不适用**：没有 KV block 可以在环上传递。
* **Ulysses 适用**：递推是按 head 独立的，Ulysses 恰好就是“按 head 切分、把全序列
  收拢到拥有该 head 的卡上”。本仓库的实现就是这一条（见 §4）。

## 3. 两种实现（都可运行，默认关闭）

| | `chain`（递推状态交接） | `ulysses`（按 head 交换，推荐/生产用） |
|---|---|---|
| 文件 | `cuda/rwkv7_clampw_v3_sp_*.cu/.cpp`、`src/rwkv7_sp.py`、`src/sp_model.py` | `src/sp_ulysses.py` |
| 调度 | rank0 算完整 chunk → rank1 才开算（**串行**） | 所有 rank 在每层**同时**算自己的 token |
| 跨卡数据 | 每层 1 MiB 递推状态 + 边界 token | 7 次 all-to-all/层（r,w,k,v,neg_kk,kka,g）+ 输出回传 |
| 与 ZeRO-3 | ❌ 空闲 rank 不参与集合通信 → 死锁 | ✅ 所有 rank 同相位，集合通信对齐 |
| 适用 | 单机验证、无 ZeRO 的训练引擎 | 生产训练（zero3_offload） |

实测 2 卡、ctx=32768 时两者数值都与单卡一致（`loss=1.392441`），但 `ulysses`
峰值显存 58.6 GB，`chain` 为 75.3 GB（chain 要常驻 61 层状态与边界负载）。

## 4. Ulysses 实现要点（`src/sp_ulysses.py`）

每个 block：

1. 本 rank 持有 `T/SP` 个 token，本地算 `r, w, k, v, neg_kk, kka, g`（通道混合是
   逐 token 的，不需要通信）。1-token 时移上下文由邻居环传（每层 8 KB，并行，不串行化）。
2. 8 个 **可微 all-to-all**：`(B, T/SP, C) → (B, T, C/SP)`，即“全序列 + 本 rank 的
   head 切片”。注意 `torch.distributed.all_to_all_single` 本身**不可微**，这里用
   `_SeqToHeads` / `_HeadsToSeq` 两个 `torch.autograd.Function` 包装（反向是反方向的
   all-to-all），否则梯度会在交换处断掉（实测会少 6% 的梯度范数）。
3. 用现有 `RWKV7_CLAMPW_CUDA` kernel 对“全序列 × H/SP 个头”跑递推（kernel 本来就是
   按 head 分 block 的），随后接融合的 `ln_x + rkvres + gate`（GroupNorm 本身按 head
   分组，按 head 切片是精确的）。
4. 输出再 all-to-all 回 `(B, T/SP, C)`，之后是 output 线性、残差、FFN（本地）。

数据侧（`src/dataset.py`）：同一 SP 组读**同一个 doc**，按 rank 取自己的 token 切片；
`dp_world = world_size / sp_world`、`dp_rank = rank / sp_world`，所以 SP 组之间仍然是
正常的数据并行。

loss 侧：复用仓库已有的 SFT token 加权机制——每个 rank 只对自己切片内的 mask token
算 CE，`_record_sft_training_loss` 里 all_reduce token 数，反向后再按
`(micro_batches × world) / global_tokens` 缩放梯度。这套机制本来就是按 token 数
归一化的，因此 DP 和 SP 都成立（SP 下各 rank 的梯度求和即整条样本的梯度）。

## 5. 配置（写在启动脚本/命令行里）

`world_size = sp_size × dp_size`，任意因子分解都行（8 卡：1×8、2×4、4×2、8×1；
16 卡：1×16、2×8、4×4、8×2、16×1……）。`sp_size` 必须整除 `world_size`，
`dp_size` 只用于校验（默认由前者推导）。

```bash
# 生产入口（run_13b_sft_profile.sh / run_13b_sft_zero3_offload.sh）
SP_SIZE=4 DP_SIZE=2 CTX_LEN=327680 \
DATA_FILE=/mnt/data/Datasets/sweep/ctx327680/SFT_sweep \
LOAD_MODEL=/mnt/data/Models/rwkv7-g1n-13.3b-20261212-ctx65536.pth \
PROFILE_STEPS=2 GPU_PER_NODE=8 \
PROJ_DIR=outs/921-sp/sp4dp2 \
bash run_13b_sft_profile.sh
```

也可以直接给 `train.py` 传 `--sp_size 4 --dp_size 2`（默认 `--sp_size 1`，即纯 DP，
行为与之前完全一致）。SP>1 时会自动关闭 `RWKV_JIT_ON`（SP 路径是普通 Python）。

网格选择建议：

* 卡间是 NVLink 岛（本机 0-3 与 4-7 各一个岛，跨岛走 CPU/NODE），所以
  `SP_SIZE ≤ 岛内卡数` 可以避免 all-to-all 跨岛；需要更多并行度时用
  `SP_SIZE=4 × DP_SIZE=2` 而不是 `SP=8`。
* 内存不够就增大 `SP_SIZE`（每卡 token 数 = ctx/SP），吞吐优先则减小 `SP_SIZE`。

## 6. 验证结果

| 验证 | 结果 |
|---|---|
| 小模型（2 层/256 维）SP=2 | loss **11.418255**、梯度范数 **1.837919**，与单进程**逐位一致** |
| 小模型 SP=4（chain） | 同上游一致（1e-15 级） |
| 13B SP=2 @ctx32768 | loss **1.392441** 与单卡一致；梯度范数 27.2773 vs 27.2739（0.012%，bf16 归约） |
| 13B SP=2 @ctx65536 | loss **1.6016312837600708** 与单卡一致 |
| 带优化器（CPU Adam）2 步 | 小模型 loss 轨迹完全相同；13B 步后 loss 差 0.05%（bf16 梯度求和所致） |
| 回归测试 | `tests/test_sp_ulysses.py`：8 个布局/网格单测 + 1 个门控 2 卡 smoke；全量 `pytest tests` → **286 passed** |

## 7. 8 卡实测：各网格的上下文上限与速度（zero3_offload，bf16，micro_bsz=1）

> 注意：训练日志里的 `Kt/s` 用的是 `ctx × world_size / dt`，在 SP 下会把同一条样本在
> 各卡上重复计数，**不能**用来横向比较 SP/DP 网格。下表用真实吞吐
> （`ctx × dp / dt`，即每秒处理的样本 token 数）对比。

### 7.1 同 ctx=131072（各 2 步）

| 网格 | 每步 | 真实吞吐 | 每卡 tokens/s | 峰值显存/卡 |
|---|---|---|---|---|
| 纯 DP（SP=1 × DP=8） | 60.35 s | 17.4 k/s | 2.17 k | — |
| SP=8 × DP=1 | 52.99 s | 2.5 k/s | 0.31 k | 64.3 GB |
| **SP=4 × DP=2** | 45.16 s | 5.8 k/s | 0.73 k | 78.1 GB |
| SP=2 × DP=4 | 54.82 s | 9.6 k/s | 1.20 k | 111.5 GB |

单步耗时相近，但一"步"处理的样本数不同（DP8=8 条、SP4×DP2=2 条、SP8=1 条），
所以**吞吐随 SP 增大而下降**，这是拿吞吐换上下文的代价，选网格时按“最小够用的 SP”来选。

### 7.2 各网格的上下文上限（逐档实测）

| 网格 | 实测通过的最大 ctx | 峰值显存 | 每步 | 备注 |
|---|---|---|---|---|
| 纯 DP（SP=1） | 155648（152k） | 136.4 GB | 70.3 s | 262144 起 OOM |
| **SP=8 × DP=1** | **786432（768k）** | 139.8 GB（99.99%） | 261.8 s | 851968 预计 OOM |
| **SP=4 × DP=2** | **368640（360k）** | 137.2 GB（98.1%） | 114.6 s | 393216 OOM |
| **SP=2 × DP=4** | **196608（192k）** | 139.1 GB（99.5%） | 89.3 s | 229376 预计 OOM |

SP=4 在 262144 是 112.2 GB / 86.5 s，在 327680 是 127.5 GB / 104.1 s；
SP=8 在 262144 是 77.6 GB / 93.4 s，在 655360 是 126.8 GB / 229.3 s。

**选型建议**：只要显存够就尽量用小 SP（吞吐高）；确实需要超长上下文再用 `SP=8`
（768k，但吞吐只有纯 DP 的约 1/7）；`SP=4×DP=2` 是 320k~360k 档的平衡点。

## 8. 限制与注意事项

1. **`n_head` 必须能被 `sp_size` 整除**（本模型 n_head=64，所以 1/2/4/8/16/32/64 都可以）。
2. **SP 组内 batch 变成 1 条样本/步**（原来的数据并行度被序列切分吃掉），需要时用
   `accumulate_grad_batches` 补回有效 batch；也正因如此，SP 越大真实吞吐越低（§7.1）。
3. **通信量**：每层 7 次 `T/SP×C` 的 all-to-all + 1 次回传；ctx 越大、SP 越小通信量越大。
   跨 NVLink 岛会明显变慢，优先用岛内 SP + 岛间 DP。
4. `chain` 模式只能在没有 ZeRO-3 的引擎里用（`scripts/sp_train.py`），不要在生产
   zero3_offload 上启用。
5. SP 与 `grad_cp=1` 兼容（`src/sp_ulysses.py` 自己用 `torch.utils.checkpoint` 包 block），
   且 `v_first` 用闭包捕获而不是作为 checkpoint 输入，省掉一半 checkpoint 激活。
6. checkpoint 保存/加载格式不变（参数集合相同），SP 只是改变了前向的数据切分方式。

## 9. 相关文件

| 文件 | 作用 |
|---|---|
| `src/sp_ulysses.py` | Ulysses SP：可微 all-to-all、边界 token 环传、block/model 前向、`install()`、网格校验 |
| `src/sp_model.py` + `src/rwkv7_sp.py` + `cuda/rwkv7_clampw_v3_sp_*` | chain 版 SP（状态交接）与 kernel |
| `scripts/sp_train.py` | 研究用训练引擎（`--sp-mode chain|ulysses`），可与单卡参考逐位对比 |
| `scripts/sp_check_wkv.py` | SP kernel 数值等价检查（单进程/2 卡） |
| `tests/test_sp_ulysses.py` | 布局/网格单测 + 门控 2 卡 smoke |
| `src/dataset.py`、`train.py` | `RWKV_SP_SIZE` 数据切片、`--sp_size/--dp_size` 与模型挂载 |

## 10. 与 ms-swift Ulysses 实现的对照与性能分析

源码位置：`/mnt/data/Codes/ms-swift/swift/sequence_parallel/`（`ulysses.py` 147 行、
`sequence_parallel.py` 740 行、`ring_utils.py`、`zigzag_ring_attn.py`、`utils.py`）。

### 10.1 对照

| 项 | ms-swift | 本仓库 |
|---|---|---|
| 交换 | `single_all_to_all`：5 维 `[B,S/sp,H,D]`，permute 后 all-to-all | 4 维 `[B,S/sp,C]`（head 连续，等价） |
| 可微 | `_SeqAllToAll.backward` = 反向 apply（scatter/gather 下标对调） | `_SeqToHeads.backward = _HeadsToSeq`，同一技巧 |
| 数据 | `prepare_inputs` 把同一 batch pad+split 到 sp_group，labels 先 roll(-1) | dataset 按 rank 切 token（ctx 必须能被 sp*16 整除，未实现 pad） |
| 网格 | `init_device_mesh`：`(data, ring, sequence)` 三维，`sp=gcd(n_head, world)` | `world = sp_size × dp_size`，`dist.new_group` 连续分组，有 `validate_grid` |
| Loss | `per_token_loss_func_sp`（按全局 token 数归一化） | 复用仓库已有的 SFT token 计数 + 梯度重缩放（等价，已数值验证） |
| Ring | 有（`rp` 维 + zigzag） | 无（RWKV 没有 KV block，不适用） |
| 每层集合通信 | 4 次（q/k/v + 输出） | 8 次（r,w,k,v,neg_kk,kka,g + 输出） |

### 10.2 两个实测结论（决定“要不要抄”）

**(a) 把 7 次 all-to-all 融合成 1 次是负优化**（4 卡 SP=4，每层 1.88 GB/rank）：

```
7 次独立 all-to-all : 8.2 ms/层   -> 61 层约 0.50 s/步
1 次融合 all-to-all : 19.5 ms/层  -> 61 层约 1.19 s/步   （多出来的 reshape/permute/contiguous 拷贝）
```

**(b) WKV kernel 的耗时 ∝ T，且与 head 数几乎无关**（单卡，T=131072，fwd+bwd）：

```
H=64  grid=64 blocks : 306.0 ms
H=32  grid=32 blocks : 299.3 ms
H=16  grid=16 blocks : 296.1 ms
H=8   grid= 8 blocks : 293.9 ms
```

原因是 kernel 每个 (batch, head) 一个 block，**块内沿 T 顺序递推**（每 chunk 16 token），
耗时由“顺序深度 T/16”决定；减少 head 数只是让 SM 空转，不减少墙钟时间。

这条对 RWKV 的序列并行是根本性的：Ulysses 让每个 rank 拿着**全序列**跑自己那份 head，
所以 **time-mix 的墙钟时间不随 SP 下降**（反而每个 rank 都付一遍全序列的顺序延迟），
只有 FFN/线性/head 这些逐 token 的部分能按 1/SP 缩小。这就是实测里
“SP=8 在 ctx=262144 是 93.4 s/步，而纯 DP 在 ctx=32768 只要 19.8 s/步”的主因
（两者每 rank 的 token 数相同，但前者 time-mix 的顺序深度是 8 倍）。

### 10.3 可选的优化路线（按收益排序）

1. **把 WKV kernel 改成 chunk 并行 + 前缀扫描**（唯一的大收益）：把 grid 变成
   `(B, H/SP, T/chunk)`，每个 block 算自己 chunk 的局部状态，再用一次 prefix-scan
   合成（RWKV-7 的更新对状态是仿射的，可组合；代价是要传播 N×N 转移矩阵或采用
   FLA 的 chunked 实现）。做完后 time-mix 才能真正按 SP 加速。
2. **换用层并行（PP）而不是序列并行**：每层 time-mix 的墙钟与 head 数无关，所以把
   *层* 切给不同 rank（每个 rank 只有 1/SP 的层）能同时省显存且不损吞吐（有流水气泡）。
   代价是需要 1F1B 调度，当前仓库没有 PP 支持。
3. **实践上选最小的 SP**（已验证）：能放下目标 ctx 即可，SP 越大吞吐损失越大。
4. 工程易用性（可从 ms-swift 借鉴，已记录未实现）：`sp_size` 取 `gcd(n_head, world)`
   自动收敛、序列 pad 到 `sp*16` 的倍数以支持任意 ctx、用 `init_device_mesh` 统一
   `(dp, sp, ring)` 网格管理。

## 11. FLA chunked kernel + Context Parallel（比 Ulysses 更快的路线）

### 11.1 发现

最新版 flash-linear-attention（`/mnt/data/Codes/fla-latest`，v0.6.1）里：

* `fla/ops/rwkv7/chunk.py`：chunked 实现（tensor core matmul），支持 `cp_context`；
* `fla/ops/cp/`：`build_cp_context(cu_seqlens, group)` + 跨 rank 状态扫描
  （`chunk_delta_h`/`cp` 系列），即“chunk 并行 + 前缀扫描”的官方实现。

注意：环境里装的 `fla 0.7`（`rwkv-fla`）**没有** `fla.ops.cp` 和新签名，所以要把
clone 放到 `sys.path`（`RWKV_FLA_PATH`，默认 `/mnt/data/Codes/fla-latest`）。
该版本要求 `transformers>=5.6` 才能导入 `fla.models`，本地 clone 里已把 `fla/__init__.py`
的 models 导入改成可选（ops 不受影响）。

### 11.2 数值映射（实测 ~1 个 bf16 ULP）

```
repo: RWKV7_CLAMPW_CUDA(r, w_raw, k_mod, v, -kk, kk*a)        # w 传的是原始 logits
fla : chunk_rwkv7(r, k_mod, v, a=-kk, b=kk*a, w=W_SCALE*sigmoid(w_raw))  # w 传 log decay
```

注意仓库 kernel 内部才做 `exp(W_SCALE*sigmoid(w))`，所以传给 kernel 的是原始 logits；
FLA 要的是 log decay。

### 11.3 实测（8×H200, zero3_offload, micro_bsz=1, SP=8）

| ctx | Ulysses（head 切分） | **FLA chunked + CP** | 加速 |
|---|---|---|---|
| 262144 | 93.38 s/步，77.6 GB | **64.69 s/步，75.7 GB** | 1.44× |
| 786432 | 261.76 s/步，139.8 GB | **158.41 s/步，137.8 GB** | 1.65× |

loss 与 Ulysses 一致（262144 第二次 step 都是 1.290）。单卡 kernel 对比（T=32768/H=64/
fwd+bwd）：仓库 CUDA kernel 82 ms vs FLA chunked 51 ms（1.59×）；FLA CP 在 4 卡上
T=131072 为 206→61 ms（3.38×）。

### 11.4 用法

```bash
RWKV_SP_MODE=fla RWKV_FLA_PATH=/mnt/data/Codes/fla-latest \
SP_SIZE=8 DP_SIZE=1 CTX_LEN=262144 ... bash run_13b_sft_profile.sh
```

`RWKV_SP_MODE` 默认 `ulysses`（纯本仓库 kernel）；`fla` 走 FLA chunked+CP。

### 11.5 注意事项

1. 需要 FLA 的 clone 在 `sys.path`；环境自带的 `fla 0.7` 不满足。
2. Triton 3.3.1 能用，但 FLA 提示 Hopper 上推荐 >=3.9；首个 step 含 autotune，会慢 2×左右。
3. 数值与仓库 kernel 差 ~1 bf16 ULP（不同归约顺序），loss 层面一致。
4. FLA CP 要求 `B==1`、local 长度是 64 的倍数、`initial_state/output_final_state` 不可用（我们不需要）。
5. 仍受 §10.2(b) 的约束：跨 chunk 的状态链是顺序的，所以 CP 的加速来自
   “每 rank 只算 1/SP 的 chunk + tensor core 内核”，而不是把状态链并行化。

### 11.6 环境配置（fla 0.6.1 已装进 env）

环境里原来的 `rwkv-fla 0.7.202506181413` 没有 `fla.ops.cp`，也没有新版 `chunk_rwkv7`
签名，因此把 clone 的 fla 0.6.1 直接装进环境（不需要 `sys.path` 了）：

```bash
SP=/mnt/data/anaconda3/envs/rwkv-lm-v7/lib/python3.12/site-packages
tar -C $SP -czf /mnt/data/backup/fla-0.7-rwkvfla-20250618.tar.gz fla   # 备份旧版
rsync -a --delete /mnt/data/Codes/fla-latest/fla/ $SP/fla/            # 换成 0.6.1（含本地补丁）
```

* 补丁只有一处：`fla/__init__.py` 里 `fla.models` / `fla.layers` 的导入改成可选，
  这样在 transformers 4.52.4 下也能 `import fla`（我们只用 `fla.ops`，它们要求
  transformers>=5.6 的模型封装不参与）。
* 回滚：`tar -C $SP -xzf /mnt/data/backup/fla-0.7-rwkvfla-20250618.tar.gz`。
* `RWKV_FLA_PATH` 现在只是可选的覆盖项（想换别的 checkout 才需要设）。
* 验证：`python -c "from fla.ops.cp import build_cp_context; from fla.ops.rwkv7 import chunk_rwkv7"`。

### 11.7 数值差异到底有多大（“~1 个 bf16 ULP”）

bf16 有 8 个有效位（7 位显式尾数 + 隐含 1），所以**相邻两个可表示数之间的间距是 2^-8 ≈ 0.39%**。
对某个输出 `y`，1 ULP = `2^(floor(log2|y|) - 7)`。实测（T=64/H=1 的对照）：

* 全张量最大差 `0.015625`，而该处 `|y| ≈ 3.578` → `2^(1-7) = 0.015625`，即**最坏元素恰好差 1 个
  bf16 步长**；绝大多数元素差 0 或更小。
* 传播到训练量（13B、ctx=32768、同 doc、SP=2）：

  | 路径 | loss | grad_norm |
  |---|---|---|
  | ulysses（仓库 kernel，fp32 标量递推） | 1.392441 | 27.2773 |
  | fla chunked+CP（bf16 tensor core 分块） | 1.391856 | 26.4010 |

  loss 相对差 **4.2e-4**，梯度范数差 **3.2%**。小模型上 loss 差 < 1e-6（7 位有效数字内相同），
  按 token 平均会把逐元素噪声摊平；单样本长上下文（ctx=786432）一次 step 的 loss 差 0.4%。

这不是 bug，而是**两个 kernel 的舍入路径不同**（bf16 tensor-core matmul 的归约顺序 vs
逐 token 的 fp32 标量递推），无法在 bf16 下做到逐位一致；要一致只能双方都用 fp32（速度优势就没了）。
训练上无需修改：Adam 的每参数归一化使 3% 的范数差只表现为等效的微小步长差；但**同一次训练不要中途
切换 kernel**（会带来 1e-4 级的轨迹漂移），需要严格复现时用默认的 `ulysses` 路径。

### 11.8 FLA 路径的 sp/dp 网格（部分结果，待补）

用 `RWKV_SP_MODE=fla` 重跑 §7 的网格时，9.21 在跑到一半时整机掉电（21:05），
以下是已测到的部分（8×H200、zero3_offload、micro_bsz=1）：

| 网格 | ctx | FLA 每步 | Ulysses 每步 | 峰值显存 |
|---|---|---|---|---|
| SP=8 × DP=1 | 131072 | 57.18 s（含首步 autotune） | 52.99 s | 63.4 GB |
| SP=8 × DP=1 | 262144 | **64.69 s** | 93.38 s | 75.7 GB |
| SP=8 × DP=1 | 786432 | **158.41 s** | 261.76 s | 137.8 GB |

趋势：ctx 越大 FLA 优势越明显（小 ctx 下固定的 CP/分块开销占比高，加上首步 autotune）。
待补：`SP=4×DP=2`、`SP=2×DP=4` 的速度点，以及 `SP=8 @851968`、`SP=4 @393216/368640`、
`SP=2 @229376` 的上限探测。

同时修了一个真 bug：`src/sp_fla.py` 的边界 token 交换漏了子组基址（`base`），
SP=8（base=0）时不暴露，`SP=4×DP=2` 会连到别的组的 rank 上导致挂住；已按 `sp_ulysses`
的同样方式传入 `base`，SP=4 的验证因掉电未完成，下次先跑它。

## 12. 训练速度优化（SP 路径）

### 12.1 已落地：FLA 的 tensor-core 门控（`RWKV_FLA_TUNE`）

FLA 的 `chunk_rwkv7` 有一个 `safe_gate` 模式：当 log-decay 落在一个安全区间
（约 `[-5, 0)`）时，kernel 可以用 M=16 的 TensorCore 方案加速。本模型的
`log_w = W_SCALE * sigmoid(w_raw) ∈ (-0.6065, 0)`，天然满足，所以设为默认。

单卡实测（T=32768，fwd+bwd，`scripts/bench_timemix_variants.py`）：

| heads | 仓库 kernel | FLA 默认 | **FLA safe_gate（现默认）** | 与仓库 kernel 的最大相对差 |
|---|---|---|---|---|
| 64 | 60.3 ms | 40.4 ms（1.49×） | **32.5 ms（1.86×）** | 4.65e-3 |
| 8 | 59.4 ms | 16.8 ms（3.53×） | **15.8 ms（3.76×）** | 6.80e-3 |

`RWKV_FLA_TUNE`：`safe`（默认，`safe_gate=True`）、`safe64`（再加 64-token chunk，
实测无额外收益）、`default`/空（关闭）。数值差与不开启时相同，即 tensor-core
方案在数学上等价，只是另一种舍入路径。

### 12.2 待验证（需要一台稳定的 8 卡机，按收益排序）

下面这些都只需要改启动脚本/配置，代码已支持或只差一个开关；每项都给出验证方法。

| 优化 | 做法 | 预期 | 验证 |
|---|---|---|---|
| ZeRO-3 通信分桶 | `allgather_bucket_size`/`reduce_bucket_size` 64MB → 200MB；`stage3_prefetch_bucket_size` 5e6 → 2e7~5e7；`stage3_max_live_parameters` 2e8 → 5e8 | 减少 all-gather 停顿，长 ctx 下步时 5~15% | 262144/SP=8 各 5 步对比 s/step；注意显存会涨 |
| 参数常驻 | `stage3_param_persistence_threshold` 0 → 1e6~1e7（小参数不再每次 all-gather） | 少量加速 + 少量显存 | 同上 |
| 梯度累积 | SP 下每步只有 1 条样本，`accumulate_grad_batches` 2~4 可摊薄每步固定的集合通信开销并修正有效 batch | 10% 量级；对收敛也更合理 | 同 ctx 下比较 step 时间与 loss |
| checkpoint 粒度 | 现在每 block 都 checkpoint（`grad_cp=1`）；可改成每 2 个 block 一次 | 省一半重算，+1 个 block 的激活 | 同显存下比 s/step |
| 边界 token 交换 | 每层 2 次 8KB 的 send/recv（61 层共 122 次小消息）；可合并成每层 1 次或与计算重叠 | 1~3% | nsys 或直接看 s/step |
| 预取（“预填充”） | 即上表的 `stage3_prefetch_bucket_size` / `max_live_parameters`；DS 会把下一层的参数提前 all-gather | 与通信分桶同一项 | — |
| head CE | 已只对 mask 内的 token 计算（SFT 语料通常很稀疏），无需再优化 | — | 日志里 tokens 数 |

**注意**：9.21 目前有间歇性整机掉电（见 `documents/POWER_FAULT_EVIDENCE.md`），
上面这些 8 卡实验要等硬件修好后再做；单卡/双卡的微基准（12.1）已经完成。

## 13. FLA 路径的数值等价性：排查结论

### 13.1 已确认：kernel 是忠实的

用**真实权重下第 30 层的真实输入**（13B、ctx=8192 的 doc，`|v|max≈27`、状态量级 O(1e2)，
是相当病态的输入），与一个**fp32 朴素递推基准**对比，并在 T=32/128/1024 上重复：

| 对比 | 前向最大相对差 | 梯度（r/w/v/a 范数比） |
|---|---|---|
| 仓库 CUDA kernel vs fp32 基准 | 2.0~2.2e-3 | 1.0000±0.0005 |
| FLA chunked vs fp32 基准 | 3.3~3.6e-3 | 1.0000±0.0007 |
| 仓库 kernel vs FLA | 4.0e-3 | ≈1.000 |

`RWKV_FLA_TUNE` 的三种模式（默认 / safe / safe64）都通过
`tests/test_sp_fla.py::test_fla_kernel_gradients_match`（梯度差 < 1e-3）。

### 13.2 模型级梯度范数为什么会有几个百分点的差

同一个 13B 模型、同一条数据，只换 time-mix kernel：

| ctx | 数据 | grad_norm 比（stock/FLA） |
|---|---|---|
| 32768 | 完整 doc | 0.7% |
| 16384 | 无 padding | 9.6% |
| 8192 | 无 padding | 6.4% |
| 8192 | 42% 是 pad token | 2.14× |

这不是实现错误，而是**61 层病态 delta-rule 递推的放大**：单层前向 4e-3 的舍入差
经过 61 层、并且在状态量级 1e2 的层里被放大；padding（同一 token 反复出现）
会把状态推到更敏感的方向，所以那一档最夸张。

**对训练的影响**：用优化器跑 3 步，两条路径的 loss 轨迹差 ~1e-3
（1.392441/1.393104 → 1.353862/1.352864 → 1.246924/1.247727）。也就是说收敛行为一致，
但**不能在同一次训练里中途换 kernel**（会带来 1e-3 级的轨迹漂移），需要严格复现时用
默认的 `ulysses`（仓库 kernel）。

### 13.3 排查过程中踩到/修好的坑（供以后参考）

1. **`att.output.weight` 是零初始化的**：如果直接用随机初始化的模型比较梯度，
   timemix 那条路径的梯度恒为 0，会得到“完全一致”的假阳性。测试与排查必须先把
   这个权重随机化（`tests/test_sp_fla.py` 的梯度测试用的是 kernel 级输入，不受影响）。
2. **fp32 朴素基准的 decay 维度**：状态按 `[head, V, K]` 存放时，decay 必须
   `unsqueeze(1)`（作用在 K 轴上）；写成 `unsqueeze(-1)` 在 V==K==64 时不报错但结果错，
   会把“基准”本身搞错（本次一度因此得出 93% 的假差异）。
### 5.1 默认后端（2026-12-18 起）

time-mix 的默认后端已切换为 **FLA**（长上下文收益 1.4~2.5×，短上下文约 3~5%）：

| 场景 | 默认路径 | 日志里会打印 |
|---|---|---|
| DP（`RWKV_SP_SIZE=1`） | `fla-dp`：FLA chunked 内核 | `time-mix path: fla-dp` |
| SP（`RWKV_SP_SIZE>1`） | `fla-sp`：FLA chunked + Context Parallel | `time-mix path: fla-sp` |

回退方式：

* 想用仓库自带 kernel：`RWKV_SP_MODE=ulysses`（SP）、`RWKV_TMIX=stock`（DP）；
* 环境里没有带 `fla.ops.cp` 的 fla 时，`src/sp_config.py` 会**自动回退**到
  `ulysses`/`stock` 并在日志里说明原因，不会因为缺依赖而训练失败；
* 想全局关掉 FLA：`RWKV_SP_MODE=ulysses RWKV_TMIX=stock`。

注意两点：FLA 每个新的 `(T, H)` 形状首次调用会 Triton autotune（约 1~1.5 分钟）；
且它和仓库 kernel 的舍入路径不同（loss 轨迹差 ~1e-3），不要在同一训练里中途切换。
