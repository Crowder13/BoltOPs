# SwiGLU 前向 / 反向

`boltops.generic` 提供无 bias 的训练用 SwiGLU。沿最后一维将 `x` 拆成
`gate` 和 `up` 两半，输出 `silu(gate) * up`。若 `clamp > 0`，先在
`gate` 上应用上界 `clamp`，在 `up` 上应用区间 `[-clamp, clamp]`。
若传入 `weights`，输出再乘每行的 router 权重。

```python
from boltops.generic import swiglu_bwd, swiglu_fwd

y = swiglu_fwd(x, weights=None, clamp=None)
dx = swiglu_bwd(grad, x, out_dtype=None, weights=None, clamp=None)

# MoE router 带权、带 clamp
z = swiglu_fwd(x, router_weights, 2.0)
dx, dw = swiglu_bwd(grad, x, x.dtype, router_weights, 2.0)
```

- `x[..., 2F]`、`grad[..., F]`，`F > 0`；`grad` 前缀形状必须与 `x` 相同。
  `weights` 的元素数等于行数，按逻辑行序展平；`dw` 与 `weights` 的形状、dtype 相同。
- 输入必须是同一 CUDA/HIP 设备上的 strided tensor，不要求连续。必要时会复制成
  支持的行布局。允许空 batch，不支持零特征宽度。不原地修改输入。
- `x`、`grad`、`weights` 支持 BF16 / FP16 / FP32；反向的 `x` 额外支持
  后端能够加载的 `float8_e4m3fn`（FP8 保存激活，不是 FP8 前向）。计算和 `dw`
  归约在 FP32，最终转换到目标 dtype。输出 `y.dtype == x.dtype`；反向 `dx` 的
  dtype 默认为 `grad.dtype`，可用 `out_dtype` 改为 BF16 / FP16 / FP32。
- `clamp=None` 或非正值关闭 clamp。反向可用关键字参数
  `clamp_includes_boundaries=True/False` 指定在等于边界时是否保留梯度；默认
  只在第一次需要时读取当前 PyTorch 的 CPU scalar-clamp 规则（Graph capture
  前可通过一次预热解析规则，或显式传 bool）。
- 这是显式 fwd/bwd API，不自动注册 autograd，不处理 bias、CPU offload、TE grouped
  marker，也不包含 GEMM。`dw` 是 router 权重的梯度，不是专家矩阵的梯度。

## Megatron 接入

公开函数的位置参数与 [Megatron-LM 上游实现](#溯源)对齐。保留框架现有的两个
`torch.autograd.Function`，其中 FP8 保存、TE grouped marker 和 CPU offload
逻辑不动；把调用转发给 BoltOPs 即可。若分支通过 `_kernels(F)` 选择多行或普通
路径，替换其函数体即可，BoltOPs 内部会自动选择多行 kernel：

```python
from boltops.generic import swiglu_bwd, swiglu_fwd


def _kernels(n_cols):
    return swiglu_fwd, swiglu_bwd
```

若框架需要明确沿用自己的 clamp 边界策略，只在 backward 调用追加
`clamp_includes_boundaries=<框架的 bool>`。完整接入时不要用本模块覆盖框架的
`autograd.Function` 定义。

## 分流与数值

- 连续、完整 tile 的 HIP BF16 输入可进入 `_fwd_kernel_opt` 或
  `_bwd_kernel_opt`；无权反向额外检查指针对齐。`F=2048`、带 clamp、router
  权重为 FP32 且 BF16 输入/输出的反向可进入 `_weighted_bwd_kernel_opt`。
  在 profiler 中可用这三个名字判断是否命中快路径。
- `F <= 1024` 使用多行 kernel；其余不满足快路径条件的输入走通用 kernel。
  带权但无 clamp 的反向保留无尾列掩码、静态 tile 和 warp 调优的通用实现。
  已有配置按列宽和功能选取，不按 `M` 精确特化，也不在运行时 autotune。
- 快路径使用 HCU 内联汇编，仅 HIP 可分发，不设架构白名单。已调优、实测的架构
  是 gfx938；其他 HIP 架构及 CUDA 未在此次移植中实测，CUDA 只走通用/多行路径。
- 不开启 FTZ 或 assume-no-NaN。与 PyTorch reference 用独立的数值阈值比较；不承诺
  所有输入、架构或工具链都与上游逐位相同，尤其是 FP32 router `dw` 的归约结果。

## 溯源

- 上游：NVIDIA/Megatron-LM，commit
  [`3fc2893ec6d1d6a337cea56a712fb424faa9537d`](https://github.com/NVIDIA/Megatron-LM/commit/3fc2893ec6d1d6a337cea56a712fb424faa9537d)（#9060）。
  kernel 来自 `megatron/core/fusions/fused_swiglu_triton.py`，标量 clamp 边界探针
  来自 `megatron/core/fusions/fused_bias_swiglu.py`。
- 移植基于 Hygon 优化快照 `GLM-opt/fused_swiglu_triton_opt.py`（SHA-256
  `6dd29e042d1f7d95db63777a713c98b45cafa9afad4e1ce3fd0e1005948cd1a5`）。该快照加入了
  HIP BF16 快路径、带守卫的倒数、整 tile 去 mask，以及静态 tile / warp 选择。
  BoltOPs 保留快路径和通用 / 多行回退，补充输入校验，分流不依赖 Megatron 或
  Transformer Engine。
- 许可证：BSD-3-Clause。上游版权与完整许可证条款保留在实现文件头部，随 wheel 分发。

## 验证

```bash
python -m pytest test/test_generic_swiglu.py -m 'not bench' -q
python -m pytest test/test_generic_swiglu.py --runslow -m 'not bench' -q
python scripts/run_operator_benchmarks.py --ops swiglu -o /tmp/boltops-swiglu
```

SwiGLU 正确性用例随 GitHub CI 的 pytest 测试收集；性能用例通过 `@pytest.mark.bench`
由 [optest 性能入口](../../optest_perf.md)自动发现，无需额外注册。GitHub CI 在正确性
作业通过后运行 `optest --op_name boltops --test_dir . --test_mode per`，默认不跑 slow 用例。

Benchmark 使用 CUDA Graph 优先的 `time_ms` fixture，比较完整公开调用与独立的
PyTorch 组合实现（均包含算式和输出分配，不包含输入初始化及 autograd 调度）。
CSV 用 `implementation` 区分 `boltops` / `torch`，不是与原 Megatron kernel 的
加速对比。前向覆盖 F1/F2/F3；反向覆盖无权和带权（含 clamp 开关）。

### gfx938 移植验证（2026-12-21）

环境：Hygon BW1100（`gfx938`），DTK `26.04.2-rc1`，Python 3.10.12，
PyTorch 2.14.1（HIP 7.2.26365），Triton `3.9.0+git18a08f78`。
BoltOPs 基于 `f5b1c3f9`，测试包含本次移植改动。

- 默认正确性：18 passed / 2 slow skipped / 12 bench deselected；
  `--runslow`：20 passed / 12 bench deselected。
- Wheel 通过 `./build_wheel.sh` 构建，在仓库外安装后默认 SwiGLU 用例再次
  通过。验证了未加载 Triton 时仍可导入公开入口。
- 包级 smoke 测试：8 passed（含 SwiGLU 导出检查），1 项根包 GEMM 导出
  断言失败，在未修改的 `f5b1c3f9` 上同样可复现。
- 本次性能验证直接运行上述 optest 底层入口，未运行完整 CI。默认预热/重复预算
  10/50 ms，CSV 的 12 条记录均为 `cudagraph`。加速比为基线时延 ÷ BoltOPs 时延。

| 路径（`M × F`，BF16） | PyTorch 组合基线 (ms) | BoltOPs (ms) | 加速比 |
| --- | ---: | ---: | ---: |
| F1 前向，4096 × 12288 | 1.2492 | 0.1762 | 7.09× |
| F2 前向，4096 × 2048 | 0.2193 | 0.0304 | 7.21× |
| F3 带权 + clamp 前向，32768 × 2048 | 3.0871 | 0.2537 | 12.17× |
| 无权 + clamp 反向，32768 × 2048 | 9.5565 | 0.4012 | 23.82× |
| 带权反向，32768 × 2048 | 7.6432 | 0.3826 | 19.97× |
| 带权 + clamp 反向，32768 × 2048 | 11.1299 | 0.3813 | 29.19× |

另外用既有 `GLM-opt/bench_swiglu_dropin.py` 对比 Megatron `3fc2893ec`
原始 kernel 与上述转发接入。两侧使用相同的 Megatron caller，CUDA Graph
包含框架 autograd 调用；`--rows 32163,32768,70225 --device 0`，默认
每 graph 2 次调用、每轮 32 次重放、9 轮取中位数。下表是 `M=32768`
的 routed 点和两个固定尺寸（clamp 开启时为 2.013）。

| 形态 | clamp | 前向原版 → BoltOPs (ms) | 前向加速比 | 反向原版 → BoltOPs (ms) | 反向加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| F1 / 无权反向 | 关 | 0.2356 → 0.1772 | 1.33× | 0.3096 → 0.3006 | 1.03× |
| F1 / 无权反向 | 开 | 0.3306 → 0.2170 | 1.52× | 0.4557 → 0.4034 | 1.13× |
| F2 / 无权反向 | 关 | 0.0428 → 0.0318 | 1.35× | 0.0558 → 0.0525 | 1.06× |
| F2 / 无权反向 | 开 | 0.0555 → 0.0391 | 1.42× | 0.1053 → 0.0688 | 1.53× |
| F3 / 带权反向 | 关 | 0.3170 → 0.2280 | 1.39× | 0.4732 → 0.3853 | 1.23× |
| F3 / 带权反向 | 开 | 0.4624 → 0.3087 | 1.50× | 0.5620 → 0.3935 | 1.43× |

A/B 的 10 组 `y`、`dx` 与原始实现逐位一致；FP32 router `dw` 最大绝对差
`1.53e-5`。这些是算子耗时，不是整模型吞吐。
另与移植前的优化快照对比，100 组 BF16 配置（含 NaN/Inf、非连续布局和
clamp 边界）及 5 组 FP8 保存反向配置的输出均逐位一致。
