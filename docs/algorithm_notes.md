# Speculative Decoding 算法说明

## 项目目标

本项目实现一个基于 PyTorch / Transformers 的 Draft-Target 投机解码控制引擎。目标不是替代 vLLM 这类完整 serving 框架，而是在可读、可测、可复现实验的代码中说明：

1. 为什么 LLM decode 阶段会被逐 token 自回归依赖限制。
2. 如何用小 Draft 模型一次提出多个候选 token。
3. 如何让大 Target 模型一次并行验证候选序列。
4. 如何在 accept / reject 后维护生成状态、position、attention mask 和 KV Cache 长度。

## 核心循环

给定 prompt 和当前已生成 token 序列，投机解码每一步执行：

1. Draft 模型从当前上下文开始自回归生成 `k` 个候选 token。
2. Target 模型一次性前向 `context + draft_tokens`。
3. 对每个候选位置取 Target 在对应位置预测的 token 或概率。
4. 根据 greedy 或 sampling 规则接受一段前缀。
5. 若中途 reject，追加 Target 的修正 token，并丢弃 reject 位置之后的 Draft token。
6. 若全部接受，追加 Target bonus token。
7. 更新 `GenerationState`，继续下一轮，直到 EOS 或 `max_new_tokens`。

伪代码：

```text
state = prompt_tokens
while not finished:
    candidates = draft.generate(state, k)
    verification = target.forward(state + candidates)
    accepted = accept(candidates, verification)
    state.append(accepted.output_tokens)
```

## Greedy 接受规则

Greedy 模式下，Draft 候选 token 必须和 Target 对应位置的 argmax token 一致：

```text
accept x_i iff draft_token_i == target_argmax_i
```

第一个不一致的位置触发 reject：

1. 接受 reject 前的 Draft token。
2. 用 Target 在 reject 位置的 argmax token 作为修正 token。
3. 丢弃 reject 位置及之后的 Draft token。

如果所有 Draft token 都被接受，则追加 Target 对下一个位置的 bonus token。这样一次 Target verify 可以产出最多 `k + 1` 个 token。

## Sampling 接受规则

Sampling 模式下，Draft 和 Target 都输出概率分布。设 Draft 对候选 token `x` 的概率为 `q(x)`，Target 对同一 token 的概率为 `p(x)`，接受概率为：

```text
alpha = min(1, p(x) / q(x))
```

若随机数大于 `alpha`，该 token 被 reject，修正 token 从 residual distribution 采样：

```text
normalize(max(p - q, 0))
```

本项目已支持：

1. `temperature`
2. `top_p`
3. `top_k`
4. 每步 trace 保存 `q(x)`、`p(x)`、接受概率和随机数

## 状态管理

`GenerationState` 负责：

1. 保存 prompt token 和 generated token。
2. 控制 `max_new_tokens`。
3. 检测 EOS。
4. 在每次 accept / reject 后只追加真实输出 token。

投机解码中需要特别注意：Draft 提出的 token 不等于最终输出 token。只有被接受的 Draft 前缀、Target 修正 token、Target bonus token 才能进入最终状态。

## KV Cache 与验证路径

当前实现采用 correctness-first 的 rebuild-style verify 路径：

1. Draft 每轮自回归生成候选，保存 Draft cache length 作为调试信号。
2. Target 每轮对 `context + draft_tokens` 做一次 verify，保存 Target cache length。
3. 单测检查 cache length 和上下文长度一致，避免 position / attention mask 错位。

这种实现便于验证正确性，但不是极致性能实现。后续更接近 serving 的实现可以继续优化：

1. Target prefill cache 复用。
2. Draft / Target KV Cache 截断和增量回滚。
3. 连续 batch 下的多请求调度。

## 为什么能加速

标准 baseline 每生成 1 个 token 需要 1 次 Target forward。投机解码如果每次接受多个 Draft token，就可以用 1 次 Target verify 产出多个 token，从而减少 Target forward 次数。

收益大致取决于：

1. Draft 与 Target 分布是否接近。
2. Draft 模型是否足够快。
3. `draft_length` 是否合适。
4. Target verify 的并行效率是否高于逐 token decode。
5. 双模型显存和 Python 控制开销是否可接受。

## 什么时候会失败

投机解码不保证总是加速。常见失败原因：

1. Draft 模型太弱，acceptance rate 低。
2. `draft_length` 过大，reject 后浪费大量 Draft forward。
3. 输出长度太短，模型加载、prefill、控制开销占比过高。
4. Draft 模型额外显存占用导致部署成本不可接受。
5. sampling 温度较高时 Draft / Target 分布差异变大。

本项目 Qwen3 greedy sweep 中，`draft_length=2` 平均 speedup 约 1.13，而 `draft_length=8` 平均 speedup 约 0.75，说明更长的候选块并不必然更快。
