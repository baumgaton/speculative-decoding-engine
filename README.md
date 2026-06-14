# Speculative Decoding Engine

基于 PyTorch / Transformers 的投机解码（Speculative Decoding）实验引擎，使用 Draft-Target 双模型架构，专注于解码加速策略的研究与评估。

## 核心原理

投机解码通过引入一个轻量级 **Draft 模型** 与重量级 **Target 模型** 协作，在不损失生成质量的前提下提升推理速度：

1. **候选生成**：Draft 模型（参数量小、推理快）一次性自回归生成 K 个候选 token。
2. **并行验证**：Target 模型（参数量大、精度高）对 K 个候选 token 做一次并行前向，输出每个位置的概率分布。
3. **接受/拒绝**：逐个比对 Draft 与 Target 的概率，按拒绝采样规则决定接受或拒绝。被拒绝的位置之后的所有候选 token 丢弃，由 Target 重新采样一个 token 接上。
4. **状态回滚**：每次验证后，精确回滚 Draft 的 KV Cache 到 Target 对齐的位置，确保下一轮候选生成从正确的上下文开始。

核心理论保证：投机解码的输出分布与 Target 模型自回归解码严格等价。

## 项目特点

- **双模型协作**：Draft 负责快速试错，Target 负责精准验证，仅需一个 GPU。
- **独立引擎实现**：自主实现候选生成、并行验证、接受/拒绝逻辑、KV Cache 回滚，不依赖推理框架的黑盒封装。
- **完整指标体系**：记录接受率、每 token 延迟、吞吐量、显存占用等，支持 CSV 导出和命令行汇总。
- **可复现基准**：提供自回归 Baseline 与投机解码的对比测试框架，通过固定随机种子保证实验可重现。
- **配置驱动**：模型配对、解码策略、基准测试场景均通过 YAML 配置，无需修改代码。
- **离线运行**：强制本地加载模型，运行期间零网络访问。

## 实验路径

本项目提供两条实验路径，覆盖从正确性验证到性能基准的完整流程：

### 1. Baseline（自回归解码）

使用 Target 模型执行标准自回归解码（逐 token 生成），作为对标的性能上界：

- **正确性基准**：验证投机解码输出是否与自回归解码一致。
- **延迟基准**：测量 Target 模型单独推理时的 token/s 和延迟。
- **吞吐量基准**：测量纯 Target 模型在批量推理场景下的吞吐上限。

对应脚本：`scripts/run_baseline.py`

### 2. Speculative Decoding（投机解码）

启用 Draft-Target 双模型投机解码引擎，完整覆盖：

- 候选生成 → 并行验证 → 接受/拒绝 → 状态回滚 → 指标采集
- 支持 greedy（贪心）和 sampling（采样）两种解码模式
- 可配置候选长度 K、温度、top-p、top-k 等参数

对应脚本：`scripts/run_spec_decode.py`

### 3. 调试与验证辅助脚本

| 脚本 | 用途 |
| --- | --- |
| `scripts/check_env.py` | 检查 Python/PyTorch/CUDA/模型路径等环境状态 |
| `scripts/inspect_model.py` | 查看模型配置和参数量详情 |
| `scripts/run_draft_only.py` | 单独运行 Draft 模型，观察候选生成质量 |
| `scripts/run_verify_once.py` | 执行单次 Target 验证，查看逐 token 的接受/拒绝详情 |
| `scripts/benchmark_decode.py` | 统一基准入口，支持 baseline/spec/all 三种模式 |
| `scripts/sweep_draft_length.py` | 扫描不同候选长度 K，寻找最优配置 |
| `scripts/run_torch_profiler.py` | 使用 PyTorch Profiler 对引擎做性能剖析 |
| `scripts/summarize_results.py` | 汇总基准测试结果，生成命令行摘要报告 |

## 环境配置

### 1. GPU 设置

本项目设计为单 GPU 运行。所有命令执行前显式设置：

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
```

设置后，代码中统一使用 `cuda` 或 `cuda:0` 引用设备。

确认 GPU 状态：

```bash
nvidia-smi
```

验证 Python 进程可见的 GPU 数量：

```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("visible gpu count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device name:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info(0)
    print(f"memory free: {free / 1024**3:.2f} GiB")
    print(f"memory total: {total / 1024**3:.2f} GiB")
PY
```

### 2. Python 环境

推荐使用 conda 创建独立环境：

```bash
conda create -n spec_decode python=3.10
conda activate spec_decode
pip install -r requirements.txt
```

验证基础依赖：

```bash
python - <<'PY'
import torch
import transformers
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("transformers:", transformers.__version__)
print("bf16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
PY
```

### 3. 模型下载与路径配置

下载对应规模的 Qwen 系列模型到本地缓存目录。默认路径约定：

```bash
export MODEL_CACHE_DIR="$HOME/model_cache"
export DRAFT_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-1.7B"
export TARGET_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-14B"
```

Draft / Target 角色说明：

| 角色 | 推荐模型 | 作用 |
| --- | --- | --- |
| Draft | Qwen3-1.7B（或更小的 Qwen2.5-0.5B 用于调试） | 快速生成多 token 候选 |
| Target | Qwen3-14B（或更大的 Qwen3-32B） | 并行验证候选并决定接受/拒绝 |

验证模型目录存在且可加载（仅加载 tokenizer 和 config，不占用大量显存）：

```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import os
from transformers import AutoConfig, AutoTokenizer
draft_path = os.environ["DRAFT_MODEL_PATH"]
target_path = os.environ["TARGET_MODEL_PATH"]
for name, path in [("draft", draft_path), ("target", target_path)]:
    print(f"[{name}] {path}")
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    print("  model_type:", config.model_type)
    print("  vocab_size:", config.vocab_size)
    print("  eos_token_id:", tokenizer.eos_token_id)
PY
```

### 4. 推荐环境变量汇总

每次实验前，在项目根目录执行：

```bash
cd /path/to/speculative-decoding-engine

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

export MODEL_CACHE_DIR="$HOME/model_cache"
export DRAFT_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-1.7B"
export TARGET_MODEL_PATH="$MODEL_CACHE_DIR/Qwen3-14B"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export PYTHONPATH="$PWD/src:${PYTHONPATH}"
```

各变量说明：

| 变量 | 作用 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=0` | 限定使用单个指定 GPU |
| `MODEL_CACHE_DIR` | 模型本地缓存根目录 |
| `DRAFT_MODEL_PATH` | Draft 模型所在路径 |
| `TARGET_MODEL_PATH` | Target 模型所在路径 |
| `HF_HUB_OFFLINE=1` | 禁止 HuggingFace Hub 联网 |
| `TRANSFORMERS_OFFLINE=1` | 禁止 Transformers 库联网 |
| `TOKENIZERS_PARALLELISM=false` | 禁用 tokenizer 多进程，避免警告 |
| `PYTHONPATH` | 使 `src/spec_decode` 可作为包直接导入 |

## 快速开始

### 环境检查

```bash
python scripts/check_env.py
python -c "import spec_decode; print(spec_decode.__name__)"
```

`check_env.py` 应输出：Python 版本、PyTorch 版本、CUDA 版本、Transformers 版本、可见 GPU 数量/名称/显存、BF16/FP16 支持情况、模型路径是否存在。

### 小模型调试运行

使用超小模型对（Qwen2.5-0.5B + Qwen2.5-1.5B）快速验证引擎能否正常工作，几十秒即可完成：

```bash
python scripts/benchmark_decode.py \
  --mode all \
  --config configs/model/small_debug_pair.yaml \
  --decode-config configs/decode/spec_greedy_k4.yaml \
  --prompt-file data/prompts/code_generation.txt \
  --max-new-tokens 4 \
  --draft-length 2 \
  --warmup 0 \
  --repeat 1 \
  --dtype bf16 \
  --device cuda \
  --seed 0 \
  --run-id smoke_test \
  --run-id-as-subdir \
  --output-dir outputs/benchmark/smoke
```

参数说明：

| 参数 | 含义 |
| --- | --- |
| `--mode all` | 依次运行 baseline 和 speculative decoding |
| `--config` | 模型配对配置文件 |
| `--decode-config` | 解码策略配置文件 |
| `--prompt-file` | 提示词文件（每行一个 prompt） |
| `--max-new-tokens` | 最大生成 token 数 |
| `--draft-length` | 候选长度 K（Draft 一次生成的 token 数） |
| `--warmup` | 预热轮次（不计入指标） |
| `--repeat` | 重复轮次（最终指标取平均） |
| `--dtype` | 推理精度（推荐 bf16） |
| `--seed` | 随机种子（保证可复现） |
| `--run-id` | 本次运行的标识 |
| `--output-dir` | 结果输出目录 |

### 正式实验运行

切换到正式模型对（例如 Qwen3-1.7B + Qwen3-14B）后，调整参数即可进行正式基准测试：

```bash
python scripts/benchmark_decode.py \
  --mode all \
  --config configs/model/qwen3_1_7b_draft.yaml \
  --decode-config configs/decode/spec_greedy_k4.yaml \
  --prompt-file data/prompts/code_generation.txt \
  --max-new-tokens 128 \
  --draft-length 4 \
  --warmup 2 \
  --repeat 5 \
  --dtype bf16 \
  --device cuda \
  --seed 0 \
  --run-id qwen3_k4 \
  --run-id-as-subdir \
  --output-dir outputs/benchmark
```

## 配置系统

### 模型配置（`configs/model/`）

每个 YAML 文件定义一个 Draft-Target 模型对：

```yaml
name: small_debug_pair
runtime:
  dtype: bf16          # 推理精度：bf16 / fp16
  device: cuda
  low_cpu_mem_usage: true
tokenizer:
  trust_remote_code: true
  local_files_only: true
  use_chat_template: true
models:
  draft:
    role: draft
    name: Qwen2.5-0.5B
    path: ${HOME}/model_cache/Qwen2.5-0.5B
  target:
    role: target
    name: Qwen2.5-1.5B
    path: ${HOME}/model_cache/Qwen2.5-1.5B
```

支持 `${HOME}` 等环境变量展开。

### 解码配置（`configs/decode/`）

控制解码行为：

```yaml
name: spec_greedy_k4
decode:
  mode: greedy           # greedy 或 sampling
  draft_length: 4        # 候选长度 K
  stop_on_eos: true
  temperature: 0.0       # sampling 模式下建议 0.6~1.0
  top_p: null            # sampling 模式下建议 0.9
  top_k: null            # sampling 模式下建议 50
```

### 基准测试配置（`configs/benchmark/`）

定义批量基准测试的参数组合，配合 `benchmark_decode.py` 使用。

## 运行测试

```bash
# 运行全部测试
pytest

# 仅运行投机解码引擎冒烟测试
pytest tests/test_speculative_engine_smoke.py

# 运行并显示详细输出
pytest -v

# 运行单个测试文件
pytest tests/test_acceptance.py
```

注意：测试依赖 `MODEL_CACHE_DIR` 和模型路径的环境变量，或使用 `configs/model/small_debug_pair.yaml` 中配置的小模型。

## 常见问题

### 程序使用了错误的 GPU

确保 `CUDA_VISIBLE_DEVICES` 在启动 Python 进程前已设置，不要在代码中硬编码 GPU 索引。

### Transformers 仍然尝试访问网络

确认设置了以下环境变量，并在加载模型时使用 `local_files_only=True`：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### Target 模型显存不足

依次尝试：

1. 确保只有一个 GPU 可见（`CUDA_VISIBLE_DEVICES=0`）。
2. 检查 GPU 显存是否被其他进程占用（`nvidia-smi`）。
3. 使用 `torch_dtype=torch.bfloat16` 或 `torch.float16` 加载模型。
4. 推理时使用 `model.eval()` 和 `torch.inference_mode()`。
5. 先使用较短的 prompt、较小的 `max_new_tokens` 和较小的 `draft_length`。
6. 若仍不足，换用更小的 Target 模型（如 Qwen3-4B 或 Qwen3-8B）。

### 投机解码没有加速

可能原因：

1. **Draft 接受率过低**：Draft 模型与 Target 模型能力差距过大，候选 token 频繁被拒绝。尝试换用稍大的 Draft 模型或减小候选长度 K。
2. **K 值过大**：候选越长，接受率越低，被拒绝后浪费的计算越多。建议从 K=2 开始逐步增加，寻找最优值（使用 `sweep_draft_length.py`）。
3. **Target 模型过小**：当 Target 本身就很快时，Draft 的额外开销可能抵消并行验证节省的时间。投机解码在 Target 是大模型时收益更明显。
4. **Prompt 过短**：生成 token 数太少，无法摊薄预热开销。确保 `max_new_tokens` 足够大（建议 ≥64）。

### 输出结果在哪里

- 基准测试结果：`outputs/benchmark/<run_id>/`
- 指标 CSV：`outputs/metrics/`
- Profiler 轨迹：`outputs/profiler/`
- 日志：`outputs/logs/`

使用 `scripts/summarize_results.py` 可以快速查看结果摘要。
