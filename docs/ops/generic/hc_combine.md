# HyperConnection：`hc_combine_norm`、`hc_combine_and_mix` 与 `hc_mix`

在 qwen4_exp（qwen3.8-flash）的 decoder 边界（attn → MLP、MLP → 下一层），
**combine** 把子层输出写回多路残差流，**mix** 把多路残差流混合成下一个子层的输入。
三个公开接口按所需输出选择，不必串联调用：

| 需求 | 入口 | 返回值 |
|---|---|---|
| 更新残差并归一化，后续投影由调用方完成 | `hc_combine_norm` | `(out, y)` |
| 更新残差，直接生成下一子层的输入 | `hc_combine_and_mix` | `(out, block_input, new_injection)` |
| 不注入子层输出，从现有残差流生成输入 | `hc_mix` | `(hidden_states, block_input, new_injection)` |

三个接口都是单卡前向算子。只有 `hc_combine_norm` 的两项输出由一次 kernel launch
产生；两个 mix 入口分阶段执行，并非整条路径只有一个 kernel。

## 1. 算子用途与数学语义

记 `T`（下文也写作 `N`）为 token 数，`HC = hc_count` 为残差流数，`H = HCDIM`
为每路宽度，`DIM = HC * H`，`R` 为低秩投影宽度。每行按 stream 顺序展平。

### 1.1 Combine 与分组 Gemma RMSNorm

对每个 token、每个 hc-stream `s`：

```text
gate_s = 2 * sigmoid(injection_logits[s] / HC)
out_s  = bf16(residual_s + block_output * gate_s)   # 先 round 再归一化
y_s    = rmsnorm(out_s) * (1 + w_s)                 # Gemma 式 (1+w) 仿射
```

- `out` 的 bf16 rounding 点对齐 unfused combine → RMSNorm 边界：先 round 到
  bf16 再参与归一化，归一化内累加为 FP32
- 权重 `w` 两种模式：shared（`numel == HCDIM`，跨 stream 广播）与
  per-branch（`numel == DIM`，与 residual 同样的 HC 展平布局）
- 输入不被修改；返回 `(out, y)`，shape/dtype 与 `residual` 一致
- `hc_combine_norm` 不接受 `injection_logits=None`；若只想做 mix，用 `hc_mix`

### 1.2 低秩投影与门控混合

`hc_combine_and_mix` 内部得到上面的 `out, y`，其中 `prev_injection` 对应
`injection_logits`。`hc_mix` 跳过 combine，用原始 `hidden_states` 做同样的分组
归一化，第一项返回值就是传入的 `hidden_states`。之后两者共用以下计算：

```text
down          = y @ w_down_inject.T
z             = SiLU(down[:, :R] / HC)
new_injection = down[:, R:R+HC]          # use_combine=False 时不生成，返回 None
gate          = sigmoid(z @ w_up.T)
block_input   = mean((y * gate).reshape(T, HC, H), dim=1)
```

`gate` 仅表示数学中间量。上投影 kernel 直接对每个 stream 的结果做 sigmoid、乘以
对应的 `y` 并求均值，避免向显存写入再读回 `[T, DIM]` 的 gate 张量。

**`use_combine` 控制的是下一次注入用的 logits，不是本次是否更新残差。** 即使设置
`use_combine=False`，`hc_combine_and_mix` 仍用 `prev_injection` 完成本次 combine；
反过来，`hc_mix` 默认也会生成 `new_injection`。

原有 combine + norm 的上游调用链（qwen4_exp vLLM）：

```text
GatedResidual.combine_and_mix()               vllm/models/qwen4_exp/amd/hyperconnection.py:164
  └─ torch.ops.vllm.qwen4_exp_hc_combine_norm  amd/ops/hc.py:463
      └─ _hc_combine_norm_kernel[(N, HC)]      amd/ops/hc.py:267
```

## 2. 接口说明

```python
from boltops.generic import hc_combine_and_mix, hc_combine_norm, hc_mix

out, y = hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count)

out, block_input, new_injection = hc_combine_and_mix(
    block_output, hidden_states, prev_injection, norm_weight, w_down_inject, w_up,
    eps=1e-6, hc_count=4, use_combine=True,
    out_hidden_states=None, out_block_input=None, out_new_injection=None,
)

hidden_states, block_input, new_injection = hc_mix(
    hidden_states, norm_weight, w_down_inject, w_up,
    eps=1e-6, hc_count=4, use_combine=True,
    out_block_input=None, out_new_injection=None,
)
```

注意两个 combine 入口的前两个参数顺序相反。`hc_combine_norm` 必须显式传入
`eps` 和 `hc_count`，其余两个入口的可选参数默认值如上。

### 2.1 参数含义

| 参数 | Shape | 常见 dtype | 含义 |
|---|---|---|---|
| `residual` / `hidden_states` | `[N, DIM]` | BF16 | 当前全部 hc-stream 的残差 |
| `block_output` | `[N, HCDIM]` | BF16 | 子层输出（attn 或 mlp） |
| `injection_logits` / `prev_injection` | `[N, HC]` | BF16 | 本次 combine 使用的门控 logits |
| `norm_weight` | `[HCDIM]`（shared）或 `[DIM]`（per-branch） | BF16 | Gemma RMSNorm 权重 |
| `w_down_inject` | `[D, DIM]` | BF16 | 前 `R` 行用于低秩投影，再接可选的 `HC` 行注入投影，可在末尾填充 |
| `w_up` | `[DIM, R]` | BF16 | 上投影权重，`R = w_up.size(1)` |
| `use_combine` | scalar | bool | 是否输出 `new_injection` |
| `eps` | scalar | float | RMSNorm epsilon |
| `hc_count` | scalar | int | hc-stream 数（qwen3.8-flash 为 4） |
| 返回 `out` | `[N, DIM]` | 同 `residual` | combine 后的新残差流 |
| 返回 `y` | `[N, DIM]` | 同 `residual` | 归一化输出，仅 `hc_combine_norm` 返回 |
| 返回 `block_input` | `[N, H]` | 同 `hidden_states` | 混合后的下一子层输入 |
| 返回 `new_injection` | `[N, HC]` 或 `None` | 同 `hidden_states` | 下一次 combine 的 logits |

### 2.2 前置条件

- 所有张量放在同一 CUDA/HIP 设备上。下列示例和实测使用 BF16、`HC=4`、`R=256`
- `DIM % hc_count == 0`；二维输入、权重和输出最后一维连续，推荐行主连续布局
- `norm_weight` contiguous 且 `numel ∈ {HCDIM, DIM}`
- `use_combine=True` 时 `D ≥ R + HC`，否则 `D ≥ R`。例如 `R=256, HC=4, D=272`
  时只使用前 260 行，最后 12 行为 padding。调用前应检查这些条件，入口未逐项校验
- `out_hidden_states`、`out_block_input`、`out_new_injection` 可分别预分配为与返回值
  同 shape、dtype 和设备的独立缓冲区，不能与输入或彼此重叠。省略时内部申请；
  `use_combine=False` 时忽略 `out_new_injection`。预分配输出不代表内部没有临时张量
- `T=0` 时两个 mix 入口直接返回空输出，`hc_mix` 的第一项仍是原输入
- 行 kernel（row_split）额外要求 `residual` 行主连续（`stride(0) == DIM`）；不满足
  时入口自动回退 baseline kernel，无需调用方处理

### 2.3 使用示例

```python
import torch
from boltops.generic import hc_combine_and_mix, hc_combine_norm, hc_mix

T, HC, H, R = 16, 4, 2048, 256
dim = HC * H
opts = dict(device="cuda", dtype=torch.bfloat16)
hs = torch.randn(T, dim, **opts)
bo = torch.randn(T, H, **opts)
prev = torch.randn(T, HC, **opts)
nw = torch.zeros(dim, **opts)
down = torch.randn(272, dim, **opts) * dim**-0.5
up = torch.randn(dim, R, **opts) * R**-0.5

# 三种独立调用，按需要选一种。
res, y = hc_combine_norm(hs, bo, prev, nw, 1e-6, HC)
updated, bi, inj = hc_combine_and_mix(bo, hs, prev, nw, down, up)
same_hs, bi_only, no_inj = hc_mix(hs, nw, down[:R], up, use_combine=False)
assert same_hs is hs and no_inj is None
```

### 2.4 CUDA/HIP Graph 与预分配输出

沿用上例。在固定 shape 下先预热，再捕获；回放时用 `copy_` 更新原输入缓冲区的内容，
不要重新绑定变量来替换图中已经捕获的地址。

```python
buffers = dict(out_hidden_states=torch.empty_like(hs),
               out_block_input=torch.empty_like(bo),
               out_new_injection=torch.empty_like(prev))

def run():
    return hc_combine_and_mix(bo, hs, prev, nw, down, up, **buffers)

stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(3):
        run()
torch.cuda.current_stream().wait_stream(stream)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    captured = run()
graph.replay()
assert all(torch.equal(a, b) for a, b in zip(captured, (updated, bi, inj)))
```

## 3. 典型 Shape

`hc_combine_norm` 的 qwen3.8-flash 场景：`hidden=2560`、`hc_count=4` →
`HCDIM=2560`、`DIM=10240`，BF16，eps 1e-6，per-branch 权重。下表只估算
combine + norm 的主要读写量，不包含投影或 gate：

| 场景 | N（token/rank） | 单次流量 |
|---|---|---|
| decode draft / ngram-MTP verify / 小 decode | 1–512 | 66 KB–33 MB |
| chunked prefill（16-4096 生产 chunk） | 8192 | 0.545 GB |
| full prefill | 16384 | 1.09 GB |

bytes/token = 读 `residual`(20480B) + 读 `block`(5120B) + 写 `out`/`y`
(各 20480B) = 66560 B。prof 占比（bw151 w4a8-dp4ep4 16-4096 dense trace，
4 卡合计）：2.99s / 99.5s ≈ 3%，全 trace 第 9 名、glue 类 kernel 第 1 名，
20235 次调用。

`hc_combine_and_mix` 的基准使用 `H=2048`、`HC=4`、`R=256`，即 `hidden_states`
为 `[T, 8192]`，下投影权重为 `[272, 8192]`，上投影权重为 `[8192, 256]`。
与先将 BF16 gate 写回再读取的实现相比，融合上投影每个 token 少一次 16 KiB 写和
一次 16 KiB 读。这是按张量大小计算的逻辑流量，不是硬件计数器读数。

## 4. 正确性测试与性能基准

### 4.1 复现命令

在仓库根目录执行，先确认所选 CUDA/HIP 设备和 Triton 可用。`-rs` 会列出跳过原因。

```bash
# 正确性及 Graph 回放
python -m pytest -q -rs -m 'not bench' \
    test/test_generic_hc_combine_norm.py test/test_generic_hc_combine_mix.py

# 仅跑性能用例
python -m pytest -q -s --bench -m bench --bench-warmup 10 --bench-repeat 50 \
    test/test_generic_hc_combine_norm.py test/test_generic_hc_combine_mix.py
```

### 4.2 精度判据

`hc_combine_norm` 的 PyTorch reference（`res`、`block`、`inj` 和 `w` 为四个输入）：

```python
gate = 2.0 * torch.sigmoid(inj.float() / HC)
of0 = res.float().view(-1, HC, HCDIM) + block.float().view(-1, 1, HCDIM) * gate.unsqueeze(-1)
out = of0.to(torch.bfloat16)                       # round 点对齐 kernel
of = out.float()
y = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)
y = (y + y * w.float().view(1, -1, HCDIM)).to(torch.bfloat16)
out, y = out.flatten(1), y.flatten(1)
```

正确性判据：max-abs-diff ≤ `0.05 + 2% × |输出最大幅度|`（覆盖几个 bf16 ulp
的归约顺序噪声；真正的语义错误是 O(1) 级 diff）。

两个 mix 入口对照 `test_generic_hc_combine_mix.py` 中的 `_reference_fp32`，逐个
非空输出展平后要求余弦相似度 ≥ 0.9999。覆盖 shared / per-branch、两种
`use_combine`、空输入和两种常用的 `H`。`hc_combine_and_mix` 在
`T ∈ {1, 4, 32, 128, 256}` 时还会清零预分配输出、回放 Graph 50 次，每次均与
同一输入的 eager 结果用 `torch.equal` 比较。

### 4.3 gfx936 实测（2026-12-15）

单卡 BW（gfx936，80 CU，共享设备），DTK 26.10、Python 3.12.12、PyTorch
`2.13.0+dtk2610.2612041716.g00a6d0`、Triton `3.7.0+dtk2610.torch2130.2612061705.g7d892e`。
按 4.1 节执行，两个测试文件的 **110 个正确性用例和 22 个性能用例全部通过**，
无跳过。额外用同一输入与文件合并前的 `6841664` 比对：322 组调用、776 个输出
张量的字节均一致。跟踪实际 kernel 启动确认两个阈值分别为 256 和 320，覆盖
阈值前后各一个 token 及非连续行的回退路径。

下表是**合并后的实现与各自计算基线**的对比，不是文件合并带来的加速。
使用仓库 `time_ms`（与 `6841664` 相同），记录三轮独立进程 Graph 回放耗时的
中位数，单位 µs，不包含 JIT 编译和捕获。`hc_combine_norm` 的基线是原始
`_hc_combine_norm`；`hc_combine_and_mix` 的基线是附录 D 中的 unfused 实现。

| 入口 | T | 计算基线 | 公开入口 | 基线 / 公开入口 |
|---|---:|---:|---:|---:|
| `hc_combine_norm` | 256 | 19.25 | 18.84 | 1.02× |
| `hc_combine_norm` | 512 | 39.12 | 30.34 | 1.29× |
| `hc_combine_norm` | 4096 | 286.55 | 231.76 | 1.24× |
| `hc_combine_norm` | 8192 | 569.75 | 466.93 | 1.22× |
| `hc_combine_norm` | 16384 | 1135.36 | 989.50 | 1.15× |
| `hc_combine_and_mix` | 1 | 74.52 | 22.47 | 3.32× |
| `hc_combine_and_mix` | 2 | 46.68 | 18.01 | 2.59× |
| `hc_combine_and_mix` | 4 | 48.90 | 19.33 | 2.53× |
| `hc_combine_and_mix` | 8 | 51.71 | 20.68 | 2.50× |
| `hc_combine_and_mix` | 16 | 55.70 | 24.02 | 2.32× |
| `hc_combine_and_mix` | 32 | 60.57 | 25.60 | 2.37× |
| `hc_combine_and_mix` | 64 | 69.98 | 29.48 | 2.37× |
| `hc_combine_and_mix` | 128 | 108.02 | 41.11 | 2.63× |
| `hc_combine_and_mix` | 256 | 173.31 | 57.98 | 2.99× |
| `hc_combine_and_mix` | 512 | 297.68 | 101.71 | 2.93× |

### 4.4 文件合并前后对比

以 `6841664` 的三个公开入口为对照，比较同名入口，**不是**与 unfused 路径比较。
在独立进程的三轮测试中，`hc_combine_norm` 的 `T=16384` 中位数由 941.77 µs
升至 989.50 µs（+5.07%）。为排查这一差异，在同一进程加载两版实现，复用相同
输入及 mix 输出缓冲区，用同一 `time_ms` 交替按先旧后新、先新后旧的顺序各测
3 轮。下表取每版 6 轮的中位数；正值表示合并后耗时增加。

| 入口 | T | 合并前 (µs) | 合并后 (µs) | 耗时变化 |
|---|---:|---:|---:|---:|
| `hc_combine_norm` | 256 | 18.714 | 18.715 | +0.01% |
| `hc_combine_norm` | 8192 | 473.531 | 473.536 | <0.01% |
| `hc_combine_norm` | 16384 | 957.515 | 957.407 | −0.01% |
| `hc_combine_and_mix` | 1 | 22.725 | 22.310 | −1.83% |
| `hc_combine_and_mix` | 32 | 25.047 | 25.601 | +2.21% |
| `hc_combine_and_mix` | 256 | 57.904 | 56.950 | −1.65% |
| `hc_combine_and_mix` | 512 | 101.474 | 99.658 | −1.79% |
| `hc_mix` | 1 | 21.756 | 21.773 | +0.08% |
| `hc_mix` | 320 | 72.954 | 71.926 | −1.41% |
| `hc_mix` | 512 | 92.732 | 90.470 | −2.44% |

同进程复测覆盖 19 个入口与 T 的组合，耗时变化为 −2.44% 至 +2.21%。这些配置下，
8 个 Triton kernel 在合并前后生成的 GPU 代码段（HSACO `.text`）逐一相同。
`T=16384` 的差异未在复测中重现。以上均为单卡算子计时，不代表模型端到端性能。

## 附录 A. 仓库文件

| 用途 | 文件 |
|---|---|
| 公开接口 | `boltops/generic/__init__.py` |
| 三个入口及底层 Triton 实现 | `boltops/generic/triton/hc_combine.py` |
| Combine + norm 正确性与性能 | `test/test_generic_hc_combine_norm.py` |
| Mix 正确性、Graph 回放与完整路径性能 | `test/test_generic_hc_combine_mix.py` |

实现文件合并后，`boltops.generic` 的公开接口和 `boltops.generic.triton` 的导出不变。
直接从旧实现模块导入的代码需要迁移，业务侧请使用第 2 节的公开入口。

## 附录 B. 溯源

- 上游：vLLM 内部树 `vllm/vllm/models/qwen4_exp/amd/ops/hc.py`
  （Triton kernel L267、wrapper L334、custom-op 注册 L432/L463），
  wrapper `_hc_combine_norm` 为其原样拷贝（仅去掉 custom-op 注册层，
  `launch_pdl` 恒 False——gfx936 无 PDL，生产值亦为 False）
- 本地结构优化：`_hc_combine_norm_row_split`（一行一 program、去 padding lane
  拆段）为 BoltOPs sibling kernel，与上游 kernel 同文件并存、上游逐字不改（同 `attn_res` 的
  lazy-prefix 模式），便于 diff 跟进上游；调优中间版 v3（单段 padded tile）
  未合入仓库，历史数据见附录 E；E.3 的 v4 合入名为 `_hc_combine_norm_row_split`
- 交付包（正确性/消融原始脚本与完整调优记录）：
  `qwen3_8-next-flash/hc_combine_norm_kernel/`
- `hc_combine_and_mix` 和 `hc_mix` 来自 BoltOPs `6841664` 的单卡 Triton 实现，
  不包含 IPC 或 AllReduce。前者复用 combine + norm 的两个 kernel。

## 附录 C. 实现备注（分派策略）

### C.1 独立的 `hc_combine_norm`

按 shape 二级分派，回退输出与 baseline **逐位一致**：

| 条件（全部满足才走行 kernel） | 实现 |
|---|---|
| `N ≥ 256` 且 `HCDIM ≤ 4096` 且 `residual` 连续 且 `HCDIM = 2^k + 2^m` | row_split（`_hc_combine_norm_row_split_kernel`，无 mask lane） |
| 其余（小 batch、非连续、不可拆 HCDIM、超大 HCDIM） | baseline（`_hc_combine_norm_kernel`，上游逐字） |

- `N ≥ 256`：一行一 CTA 的网格对 80 CU 量化敏感，96–192 区间 row_split 反而输
  baseline 4–10%（只有 1.2–2.4 个 wave，尾巴占比最差），故小 batch 留在
  4N 个 CTA 的 baseline 上
- `HCDIM ≤ 4096`：一个 program 持有整行 FP32 tile，再大寄存器溢出
- row_split 的两段 tile 精确覆盖整行、无 mask load：2560 = 2048+512、4096 = 2048+2048、
  1280 = 1024+256 ✓；3000 ✗ → 回退 baseline
- 两者数值语义一致（`out` 逐位相同；`y` 仅归约顺序不同，bf16 噪声级差异）；
  wrapper 均为私有（`_hc_combine_norm` / `_hc_combine_norm_row_split`）
- 行 kernel 的 `w` 偏移必须保持 stream 相对（不可加行号，误加会越界 →
  GPU VM fault）；`num_warps=4` 即 gfx936 最优（launch 参数扫描已证伪，瓶颈
  在结构）
- VGPR（HCDIM=2560、per-branch、nw=4）：单段 padded tile 101 → row_split 两段
  tile 65（-36%），spill 均 0；row_split 的 LDS 归约 scratch 16 KB/CTA，不影响占用

### C.2 两个 mix 入口

`hc_combine_and_mix` 的第一步复用 C.1 的两个 kernel，但使用独立的输出缓冲区和
`T ≥ 320` 阈值。`hc_mix` 用 `_hc_grouped_rmsnorm_kernel` 及其 row_split 变体，
不读取 `block_output` 或 `prev_injection`。两者都要求 `H` 满足 C.1 的拆分条件，
且该阶段的残差及输出张量连续，否则按 `(token, stream)` 分别计算。

| T（满足上述布局及 H 条件） | `hc_combine_norm` | `hc_combine_and_mix` 第一步 | `hc_mix` 第一步 |
|---|---|---|---|
| 1–255 | baseline | baseline | grouped norm |
| 256–319 | row_split | baseline | grouped norm |
| ≥ 320 | row_split | row_split | grouped norm row_split |

后续两步由 `_run_mix_tail` 统一分派：

| T | 下投影及激活 | 上投影及混合 |
|---|---|---|
| 1 | `_hc_down_silu_gemv_kernel` | `_hc_up_gate_mix_gemv_kernel` |
| ≥ 2 | `F.linear` → `_hc_split_silu_kernel` | `_hc_up_gate_mix_dot_kernel`（MFMA `tl.dot`） |

单 token 的下投影只计算有效行并在寄存器中做缩放和 SiLU。多 token 路径先得到
`down`，再由一个 kernel 分别写入激活结果和可选的注入向量。两条路径都不单独
保存上投影 gate。`tl.dot` 的 `(BLOCK_M, BLOCK_H, num_warps)` 在 `T=2–16`、
`17–64`、`≥65` 时依次为 `(16,32,4)`、`(32,32,4)`、`(64,64,8)`。

## 附录 D. Benchmark Shape

`test_bench_hc_combine_norm`（`pytest --bench -s`）：qwen3.8-flash 生产
dims（DIM=10240、HC=4、bf16、eps 1e-6、per-branch 权重），N ∈
{1, 4, 16, 64, 148, 256, 512, 1024, 2048, 4096, 8192, 16384}，覆盖 decode
draft、ngram/MTP verify、小 decode、chunked prefill（8192/rank）与 full
prefill。每档同时测 baseline 与 ship 入口并输出加速比与 GB/s。

`test_bench_hc_combine_and_mix`：第 3 节的 `H=2048` 配置，
`T ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}`。unfused 基线为公开的
`hc_combine_norm` 加 PyTorch 投影、激活和混合；fused 为带预分配输出的
`hc_combine_and_mix`。这个 pytest 基准不单独测量 `hc_mix`。

## 附录 E. BW151 历史调优记录（仅 `hc_combine_norm`）

E.2 的 v3 是调优中间步骤（用于定位结构瓶颈），仓库只合入 E.3 的 v4。

### E.1 优化动机与瓶颈定位

同数据量（N=8192，0.545 GB/call，已按 dp4/tp4 归一）对比：

| 设备 | 单次耗时 | 实测带宽 | 峰值带宽 | 利用率 |
|---|---|---|---|---|
| NVIDIA H20-3e（HBM3） | 152.3 µs | 3.58 TB/s | 4.0 TB/s | ~90% |
| BW151（gfx936, HBM2e） | 544.8 µs | 1.00 TB/s | ~1.6 TB/s | ~63% |

3.6× 总差距 = 硬件带宽 2.5× × 软件利用率 1.4×，本算子可追的是后者。定位过程：

1. 每元素仅 2–3 次乘加，纯 memory-bound，唯一指标 TB/s
2. 极简 copy kernel 实测设备天花板 **1.35 TB/s**（torch d2d copy 同数），
   原版仅 71%
3. `num_warps ∈ {1,2,4,8} × BLOCK ∈ {256,512,1024,2048}` 全扫描 12 种组合
   钉在 0.92–0.96 TB/s → 瓶颈在 kernel 结构而非 launch 参数：
   每个 program 只负责一个 (row, stream) 段（~5 KB 读），在飞字节数太少；
   RMSNorm 归约形成依赖链憋住访存（旁证：无归约的 r2+w1 copy 变体能跑
   1.32 TB/s，排除读写比例因素）

### E.2 v3：一行一 program

- grid `(N, HC)` → `(N,)`：一次发出 4 个 stream 共 80 KB 访存请求，
  在飞字节数 ×4，填满访存延迟
- 4 个 stream 的 sum_sq 合并为一次 `[HC]` 向量归约（原 4 个 program 各自
  做跨 warp 归约，warpSize=64 下代价更高）
- gate 选取从「加载全部 4 个 logit 再 `tl.where` 挑 1」简化为按下标直取

N=8192：574 → 441 µs（1.27×），0.95 → 1.24 TB/s = 天花板的 92%。

### E.3 v4：拆段去 padding lane

v3 的行 tile 是 `[HC, next_pow2(HCDIM)]` = `[4, 4096]`，其中 37.5% lane 被
mask（不产生 HBM 流量，但占寄存器与发射槽）。v4 把行拆成 `2048+512` 两段
2 的幂 tile，全 lane 有效：VGPR 101 → 65，N=8192 再快 4–6%。

### E.4 实测（BW151 GPU0，bf16，DIM=10240，`time_ms` 中位数）

| N | baseline | ship（分派后） | 加速 | ship 带宽 |
|---:|---:|---:|---:|---:|
| 1 | 3.3 µs | 3.3 µs | 1.00× | 20 GB/s |
| 16 | 3.3 µs | 3.3 µs | 1.00× | 318 GB/s |
| 148 | 11.9 µs | 11.8 µs | 1.00× | 832 GB/s |
| 256 | 19.9 µs | 19.1 µs | 1.04× | 891 GB/s |
| 512 | 40.1 µs | 32.7 µs | 1.23× | 1044 GB/s |
| 1024 | 75.7 µs | 60.3 µs | 1.25× | 1130 GB/s |
| 2048 | 147.0 µs | 114.5 µs | 1.28× | 1191 GB/s |
| 4096 | 290.6 µs | 224.9 µs | 1.29× | 1212 GB/s |
| 8192 | 570.1 µs | 440.4 µs | **1.29×** | **1238 GB/s** |
| 16384 | 1136.3 µs | 877.1 µs | **1.30×** | 1243 GB/s |

- N=8192 的 1.24 TB/s = 实测 copy 天花板 1.35 TB/s 的 **92%**
- N < 256 自动回退 baseline，decode 段零回退风险；N=256 处 1.04–1.12×
  （机器状态波动 ±5%，交付包加密重测口径为 1.12×）
- 96–192 区间的网格量化损失实测（v4/base）：N=96 0.92×、N=112 0.96×、
  N=128/160/192 ~0.99× —— 这就是 `_MIN_ROW_TOKENS = 256` 的依据

### E.5 上限结论

生产 chunk（N=8192）已达实测设备带宽天花板的 92%，剩余差距主要是
HBM2e 带宽本身（对 H20 的 2.5× 硬件差）；launch 参数、`num_warps`、
L2 policy 类旋钮均已扫描无收益，增量收敛。
