# Benchmark Report

## 实验环境

本项目在单卡 GPU 上运行，命令中 只暴露该卡给 Python 进程。实验模型均来自 `/path/to/model_cache`。

核心模型组合：

| 角色 | 模型 | 用途 |
|---|---|---|
| Draft | Qwen3-1.7B | 生成候选 token |
| Target | Qwen3-14B | baseline 生成与候选验证 |

主要输出目录：

| 实验 | 输出目录 |
|---|---|
| Qwen3 greedy sweep | `outputs/sweep/qwen3_greedy_matrix_smoke` |
| Qwen3 sampling smoke | `outputs/sweep/qwen3_sampling_openqa_t0p7_smoke` |
| Qwen3 profiler smoke | `outputs/profiler/qwen3_code_k2_smoke` |
| Reproducible experiment smoke | `outputs/benchmark/reproducible_smoke/smoke_test` |

说明：当前 Qwen3 sweep 使用 `max_new_tokens=8`、`warmup=0`、`repeat=1` 的 smoke 级配置，目标是验证趋势和工程闭环，不是最终生产压测。

## 总体对比

代码生成 prompt 上，`draft_length=2` 是当前 Qwen3 greedy smoke 的最佳配置。

| 方法 | Draft | Target | draft length | TTFT(s) | TPOT(s) | tokens/s | latency(s) | peak memory(GB) | speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 无 | Qwen3-14B | 0 | 0.187 | 0.050 | 20.07 | 0.553 | 29.56 | 1.00x |
| SpecDecode | Qwen3-1.7B | Qwen3-14B | 2 | 0.096 | 0.038 | 22.91 | 0.363 | 33.01 | 1.52x |

结论：

1. SpecDecode 将 Target forward 从平均 8 次降到 4 次，target forward reduction 为 0.50。
2. TTFT 和 TPOT 都下降，端到端 latency 从 0.553s 降到 0.363s。
3. 代价是额外加载 Draft 模型，显存增加约 3.45 GB。

## Draft Length 对比

Qwen3 greedy matrix 的 draft length 聚合结果：

| draft length | acceptance rate | accepted tokens/step | target forward reduction | speedup avg | speedup max | 结论 |
|---:|---:|---:|---:|---:|---:|---|
| 2 | 0.755 | 约 1.35-1.75 | 0.528 | 1.13x | 1.52x | 当前最稳 |
| 4 | 0.621 | 约 1.67 | 0.625 | 1.01x | 1.28x | 接近盈亏线 |
| 8 | 0.477 | 约 1.85 | 0.653 | 0.75x | 0.83x | Draft 成本过高 |

关键观察：

1. `draft_length` 变大时，Target forward reduction 确实提高。
2. 但 acceptance rate 明显下降，Draft forward 次数和 verify 成本上升。
3. 当前模型组合下，`draft_length=2` 比 `draft_length=4/8` 更适合 smoke 配置。

## Prompt 类型对比

Qwen3 greedy matrix 的 prompt 类型聚合结果：

| Prompt 类型 | acceptance rate | speedup avg | target forward reduction | 结论 |
|---|---:|---:|---:|---|
| code | 0.499 | 1.21x | 0.542 | 代码生成在 k=2 时收益最好 |
| deterministic QA | 0.538 | 0.74x | 0.569 | 短输出下 Draft 开销抵消收益 |
| open QA | 0.816 | 0.94x | 0.694 | acceptance 高，但 wall-clock 仍接近盈亏线 |

注意：acceptance rate 高不等于一定加速。open QA 的 acceptance rate 很高，但短输出和 Draft 成本让平均 speedup 低于 1。

## Sampling 结果

sampling 配置：

```text
draft_length = 4
temperature = 0.7
top_p = 0.9
prompt_type = open_qa
```

| 方法 | prompt 类型 | acceptance rate | target forward reduction | tokens/s speedup | latency speedup | memory overhead |
|---|---|---:|---:|---:|---:|---:|
| SpecDecode sampling | open QA | 0.733 | 0.667 | 1.024x | 1.256x | 3.46 GB |

结论：

1. sampling 模式已能保存 `q(x)`、`p(x)`、接受概率和随机数，用于解释每一步 accept / reject。
2. 在 open QA 上本轮 sampling smoke 有正收益，latency speedup 约 1.26x。
3. 单 prompt sampling 仍可能出现低 acceptance，收益稳定性需要更长输出和更多 prompt 才能最终判断。

## Profiler 结果

Qwen3 profiler smoke 使用 `code_generation, draft_length=2`，核心结果：

| 指标 | 数值 |
|---|---:|
| speedup | 2.37x |
| target forward reduction | 0.625 |
| acceptance rate | 1.0 |
| memory overhead | 3.45 GB |
| Draft latency share | 0.586 |
| Target verify latency share | 0.409 |
| Python control overhead share | 0.005 |

解释：

1. 主要收益来自减少 Target forward 次数。
2. Python 控制流不是当前主要瓶颈。
3. Draft forward 已经占 speculative latency 的约 59%，后续优化应优先考虑更快 Draft、adaptive draft length 或复用 Target cache。

## Draft 模型对照：Qwen3-1.7B vs Qwen3-4B

为了验证更大的 Draft 是否能改善收益，补充运行了 Qwen3-4B Draft 对照实验，并用同配置重新跑 Qwen3-1.7B：

```text
Target = Qwen3-14B
Draft = Qwen3-1.7B / Qwen3-4B
prompt_type = code_generation + open_qa
draft_length = 2, 4
max_new_tokens = 32
temperature = 0.0
```

| Draft | draft length | acceptance rate | target forward reduction | speedup avg | speedup max | memory overhead |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 2 | 0.742 | 0.589 | 1.09x | 1.19x | 3.46 GB |
| Qwen3-1.7B | 4 | 0.619 | 0.677 | 0.94x | 0.99x | 3.46 GB |
| Qwen3-4B | 2 | 0.747 | 0.589 | 0.94x | 1.03x | 8.12 GB |
| Qwen3-4B | 4 | 0.661 | 0.708 | 0.82x | 0.88x | 8.12 GB |

结论：

1. Qwen3-4B 的 acceptance rate 只小幅提升，尤其 `k=2` 与 Qwen3-1.7B 基本持平。
2. Qwen3-4B 的 Draft forward 成本和显存成本更高，端到端 speedup 低于 Qwen3-1.7B。
3. 当前不建议把默认 Draft 从 Qwen3-1.7B 切到 Qwen3-4B。
4. 更合理的优化方向是保留 Qwen3-1.7B，继续做 adaptive draft length、cache reuse，或尝试更快但分布更贴近 Target 的 Draft。

## Target 规模对照：Qwen3-14B vs Qwen3-32B

为了验证更大 Target 是否更容易摊销 Draft 开销，补充运行了 Qwen3-32B Target 实验：

```text
Draft = Qwen3-1.7B
Target = Qwen3-32B
prompt_type = code_generation + open_qa
draft_length = 2, 4
max_new_tokens = 16
warmup = 1
repeat = 2
temperature = 0.0
```

Qwen3-32B Target 的 tokenizer、chat template 和 prompt input ids 与 Qwen3-1.7B Draft 对齐。Qwen3-32B 权重约 61.02 GiB，当前短输出实验在 A800 80GB 单卡上可运行。

| Target | draft length | acceptance rate | target forward reduction | speedup avg | speedup max | memory overhead |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-32B | 2 | 0.751 | 0.583 | 1.28x | 1.29x | 3.45 GB |
| Qwen3-32B | 4 | 0.622 | 0.688 | 1.22x | 1.24x | 3.45 GB |

Prompt 类型聚合：

| prompt type | acceptance rate | speedup avg | target forward reduction |
|---|---:|---:|---:|
| code | 0.693 | 1.26x | 0.635 |
| open QA | 0.680 | 1.25x | 0.635 |

结论：

1. Qwen3-32B Target 下 4 个 case 全部正收益，平均 speedup 约 1.25x。
2. 额外 Draft 显存约 3.45 GB，相对于 32B baseline 约 65.55 GB 只增加约 5.26%。
3. `draft_length=2` 仍优于 `draft_length=4`，说明更大 Target 下也不是候选越长越好。
4. 和 14B Target 场景相比，32B Target 更符合投机解码预期：Target forward 更贵，减少 Target forward 更容易转化为端到端收益。

An additional run with longer output and more repetitions:

```text
Draft = Qwen3-1.7B
Target = Qwen3-32B
prompt_type = code_generation + open_qa
draft_length = 2, 4
max_new_tokens = 32
warmup = 1
repeat = 3
temperature = 0.0
output = outputs/sweep/qwen3_32b_resume_m32_w1r3
```

| 维度 | acceptance rate | target forward reduction | speedup avg | speedup max | memory overhead |
|---|---:|---:|---:|---:|---:|
| overall | 0.606 | 0.604 | 1.13x | 1.31x | 3.46 GB |
| draft length = 2 | 0.675 | 0.557 | 1.18x | 1.31x | 3.46 GB |
| draft length = 4 | 0.538 | 0.651 | 1.09x | 1.27x | 3.46 GB |
| code generation | 0.749 | 0.656 | 1.29x | 1.31x | 3.46 GB |
| open QA | 0.464 | 0.552 | 0.98x | 1.05x | 3.46 GB |

This round provides a more stable measurement: average speedup ~1.13x, code generation `draft_length=2` up to ~1.31x; while also retaining the open QA `draft_length=4` 0.91x negative case, illustrating that speedup depends on prompt type, acceptance rate, and Draft cost balance.

## 局限性

1. The main Qwen3 matrix is smoke-level; some experiments use `max_new_tokens=8`, Draft comparison experiments use `max_new_tokens=32`, and 32B Target comparisons include `max_new_tokens=16, warmup=1, repeat=2` and the longer `max_new_tokens=32, warmup=1, repeat=3` configuration.
2. 当前 Target verify 路径偏 correctness-first，仍有 cache rebuild / token work 开销。
3. 没有实现 continuous batching、多卡 tensor parallel 或 CUDA kernel 优化。
4. 当前 Draft 对照只覆盖 Qwen3-1.7B 与 Qwen3-4B，尚未覆盖量化 Draft 或专门蒸馏 Draft。

## Future Work

1. Adaptive draft length: dynamically select `k` based on recent acceptance rate.
2. Faster Draft: explore smaller or better-aligned draft models.
3. Cache reuse: reduce redundant context computation during Target verify.
4. Longer-output benchmarks: extend `max_new_tokens` to 64/128 for more stable TPOT and speedup measurements.
5. Serving interface: wrap single-request inference with an OpenAI API-style demo.
