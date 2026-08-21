# Fine-Tuning AI Models: A Practical Guide

A hands-on guide for developers who know basic Python and have access to one GPU (or a small cloud budget). Everything here uses well-established, actively maintained tooling: Hugging Face `transformers`, `peft`, `trl`, and `datasets`; Unsloth; Axolotl; LLaMA-Factory; llama.cpp; and vLLM. Code targets Linux with an NVIDIA GPU (CUDA) or a cloud GPU instance.

## Contents

1. [Introduction](#1-introduction)
2. [Choosing What to Fine-Tune](#2-choosing-what-to-fine-tune)
3. [Preparing Your Dataset](#3-preparing-your-dataset)
4. [Full Fine-Tuning vs PEFT](#4-full-fine-tuning-vs-peft)
5. [Hands-On: LoRA Fine-Tuning with Hugging Face](#5-hands-on-lora-fine-tuning-with-hugging-face)
6. [Hyperparameter Cheat Sheet](#6-hyperparameter-cheat-sheet)
7. [No-Code / Low-Code Tools](#7-no-code--low-code-tools)
8. [Managed API Fine-Tuning](#8-managed-api-fine-tuning)
9. [Evaluating Your Fine-Tuned Model](#9-evaluating-your-fine-tuned-model)
10. [Export & Deployment](#10-export--deployment)
11. [Troubleshooting](#11-troubleshooting)
12. [Checklist & Next Steps](#12-checklist--next-steps)

---

## 1. Introduction

### What fine-tuning actually does

Fine-tuning continues training a pretrained model's weights on your own examples. The model already "knows" language and general reasoning; fine-tuning reshapes its behavior: tone, output format, domain vocabulary, and how closely it follows your instructions. Afterward, the model produces the desired behavior with little or no prompting.

### Fine-tuning vs prompt engineering vs RAG

| Situation | Best tool | Why |
|---|---|---|
| Model occasionally ignores format or tone instructions | Prompt engineering | Cheapest fix; try this first |
| Answers depend on facts that change or are private | RAG | Retrieves fresh facts at query time |
| Need a specific style, schema, or persona, consistently, at scale | Fine-tuning | Bakes behavior into the weights |
| Model lacks niche vocabulary or workflows (legal, medical, internal tools) | Fine-tuning (+ RAG for facts) | Adapts language; RAG supplies volatile facts |
| Big expensive model works, but latency/cost hurts | Fine-tune a smaller model (distillation) | Student mimics the teacher at a fraction of the cost |
| Task needs new knowledge memorized verbatim | Usually neither: RAG beats memorization | Fine-tuning is unreliable for fact recall |

Rule of thumb: exhaust prompting first, add RAG when facts matter, fine-tune when you need consistent *behavior* and have 500+ good examples.

### Realistic expectations

- Fine-tuning teaches **form and behavior**, not reliable **facts**. Do not expect a fine-tuned model to correctly recall documents it saw in training; pair it with RAG for that.
- 500-5,000 high-quality examples routinely beat 100,000 mediocre ones.
- Expect 2-4 iterations: baseline, fix data issues, tune hyperparameters, re-evaluate.
- A well-tuned 7-8B model can match a much larger general model on a narrow task, which is where most of the cost savings come from.

---

## 2. Choosing What to Fine-Tune

### Open-weight models vs managed APIs

**Open-weight models** (run and tune anywhere, full control):

- **Qwen** (Qwen2.5 and Qwen3 families, 0.5B-72B+): strong instruction following, permissive licensing, the default choice for many recent fine-tunes.
- **Llama** (Llama 3.1/3.2/3.3): huge ecosystem of tooling and ready-made quantizations; license has attribution requirements.
- **Mistral** (Mistral 7B v0.3, Mistral NeMo 12B, Mixtral 8x7B): efficient Apache-2.0 options.
- **Gemma** (Gemma 2/3): solid quality, restrictive-but-workable license.

**Managed APIs** (vendor trains, you call an endpoint):

- **OpenAI fine-tuning**: `gpt-4o-mini` and the `gpt-4.1` mini/nano tiers are fine-tunable; zero infrastructure.
- **Together AI** and **Fireworks**: host and fine-tune popular open models; results can often be downloaded or served directly.

| Dimension | Open weights | Managed API |
|---|---|---|
| Upfront effort | Environment + GPU setup | Nearly none |
| Cost at scale | Fixed infra, cheap per-token after | Per-token pricing forever |
| Data privacy | Weights and data stay with you | Data goes to the vendor |
| Architecture/context-length customization | Full control | Whatever the vendor allows |
| Checkpoint ownership | Yours (export to GGUF, vLLM, Ollama...) | Vendor-hosted, sometimes downloadable |

Use managed APIs for quick experiments or when data sensitivity is low; switch to open weights once volume, privacy, or deployment flexibility matters.

### Parameter counts vs VRAM (training)

Numbers assume sequence length ~2048, micro-batch 1-2, gradient checkpointing on. Inference needs far less memory than training.

| Model size | LoRA (bf16) | QLoRA (4-bit) | Example GPUs |
|---|---|---|---|
| 0.5-1.5B | 4-6 GB | 2-3 GB | Any modern 6 GB+ card |
| 3-4B | 10-12 GB | 6-8 GB | RTX 3060 12 GB, T4 |
| 7-8B | 18-24 GB | 8-12 GB | RTX 3090/4090; QLoRA fits 12 GB |
| 12-14B | 30-40 GB | 14-18 GB | RTX A6000, 2x consumer 24 GB |
| 32B | 70+ GB | 24-30 GB | A100 40 GB+, multi-GPU |
| 70B | Multi-GPU required | 48+ GB | 2x A100/H100 80 GB |

---

## 3. Preparing Your Dataset

Your dataset is 80% of the outcome. A mediocre model on great data beats a great model on mediocre data.

### Instruction formats

All major tools accept some flavor of these three formats.

**OpenAI chat messages (JSONL)** - the de facto standard; used by OpenAI fine-tuning, TRL, Axolotl (`chat_template` type), LLaMA-Factory, and most others:

```json
{"messages": [{"role": "system", "content": "You are a concise support agent for Acme Cloud."}, {"role": "user", "content": "How do I reset my API key?"}, {"role": "assistant", "content": "Go to Settings > API Keys, click Rotate, and copy the new key. Old keys stop working after 24 hours."}]}
```

**Alpaca** - simple instruction/input/output triplets:

```json
{"instruction": "Summarize the refund policy for annual plans.", "input": "", "output": "Annual plans are refundable within 30 days of purchase; monthly plans are not refundable but can be canceled anytime."}
```

**ShareGPT** - multi-turn conversations with `from`/`value` roles:

```json
{"conversations": [{"from": "human", "value": "My deploy failed."}, {"from": "gpt", "value": "Which error appears in the build log?"}, {"from": "human", "value": "OOMKilled."}, {"from": "gpt", "value": "Your container exceeded its memory limit. Raise the memory request or profile for leaks."}]}
```

Recommendation: collect in chat-messages JSONL. It round-trips cleanly through every tool in this guide.

### Quality over quantity

- **500-5,000 excellent examples** is the sweet spot for behavior tuning. Beyond ~10k, gains come from diversity, not raw count.
- Every example should be an exchange you would be happy to ship. One sloppy example teaches sloppiness.
- Cover the input distribution: lengths, tones, edge cases, refusals and out-of-scope replies.
- Keep the system prompt identical across examples unless variation is intentional.
- Have a human (you) read 50 random examples before every training run.

### Deduplication

Exact duplicates waste epochs and inflate metrics. Cheap and effective:

```python
import hashlib

seen, dupes = set(), 0
with open("train.jsonl") as src, open("train_dedup.jsonl", "w") as dst:
    for line in src:
        key = hashlib.sha256(line.strip().encode()).hexdigest()
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        dst.write(line)
print(f"removed {dupes} duplicate lines")
```

For near-duplicates (the same ticket rephrased), normalize whitespace and lowercase before hashing, or use minhash-based dedup on larger corpora.

### Train/validation split

Hold out 5-10% as a validation set, created with a fixed random seed, **before** any augmentation. Never hand-pick the easiest examples for validation; the split must look like production traffic. All evaluation in Section 9 depends on this split being honest.

### Dataset card template

Commit a `DATASET_CARD.md` next to the data:

```markdown
# Dataset: acme-support-v1

## Summary
2,400 chat-format examples teaching concise, friendly support answers for Acme Cloud.

## Source
Resolved support tickets, Jan-Mar 2026. PII scrubbed with regex patterns plus manual review of 200 samples.

## Format
OpenAI chat messages JSONL (system/user/assistant), one exchange per line.

## Splits
Train 2,280 / validation 120, random split, seed 42.

## Known limitations
English only. Billing questions overrepresented (~40%). Assistant replies capped at ~150 words.
```

### Common data mistakes

| Mistake | Symptom in the trained model |
|---|---|
| Assistant replies written by different people with different styles | Inconsistent tone; hedging |
| System prompt varies per example unintentionally | Model ignores system prompts |
| Validation examples leaked into training | Validation loss looks great, model fails in prod |
| Truncated mid-sentence examples (bad export) | Rambling, unfinished sentences |
| All examples near-identical | Parroting; poor generalization |
| PII left in the data | Privacy incident waiting to happen |

---

## 4. Full Fine-Tuning vs PEFT

Full fine-tuning updates every weight. Parameter-Efficient Fine-Tuning (PEFT) freezes the base model and trains small additions. For 1B-8B models on one GPU, PEFT - specifically LoRA - is almost always the right call.

### How LoRA works, intuitively

Instead of updating a weight matrix `W`, LoRA learns a low-rank update `W + (alpha/r) * B*A`, where `A` and `B` are small trainable matrices and the base weight stays frozen.

- **Rank `r`** sets the capacity of the update. Rank 8-16 handles style and format tasks; rank 32-64 suits complex behaviors or broad domain adaptation. More rank is not automatically better - it mostly adds overfitting risk.
- **Alpha** scales the update. Convention: set alpha to 1-2x rank (e.g., r=16, alpha=32). If you change rank, rescale alpha proportionally.
- **Target modules** choose which layers adapt. Attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) are the standard start; adding MLP projections (`gate_proj`, `up_proj`, `down_proj`) helps when the task needs new vocabulary or heavier rewriting.
- Only the adapters train: typically under 1% of parameters, so optimizer state is tiny and checkpoints are megabytes.

### QLoRA: LoRA on a 4-bit model

QLoRA stores the frozen base model in 4-bit NF4 (NormalFloat4) with double quantization and computes in bf16, while the LoRA adapters stay in bf16. Memory drops roughly 4x versus bf16 LoRA with negligible quality loss for typical instruction tuning - this is what makes 7B-14B fine-tuning possible on a single consumer GPU.

### When a full fine-tune is worth it

- Very large datasets (50k+ examples) where adapter capacity bottlenecks quality.
- Continued pretraining or heavy domain shift (a new language, code-heavy corpora).
- You have multi-GPU budget and need the last few percent of quality.

Otherwise: start with QLoRA, evaluate honestly, and only escalate if measured quality falls short.

---

## 5. Hands-On: LoRA Fine-Tuning with Hugging Face

Install (Linux, NVIDIA GPU):

```bash
pip install -U "transformers>=4.46" "datasets>=3.0" "peft>=0.13" "trl>=0.13" "accelerate>=1.0" bitsandbytes
```

The script below QLoRA fine-tunes Qwen2.5-7B-Instruct on a chat JSONL file (format from Section 3). Save as `train_lora.py`.

```python
"""QLoRA fine-tuning of Qwen2.5-7B-Instruct on a chat-format JSONL file."""
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DATA_FILE = "data/train.jsonl"      # one {"messages": [...]} object per line
OUTPUT_DIR = "out/qwen7b-support-qlora"
MAX_SEQ_LEN = 2048

# 1. Tokenizer -----------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# 2. Base model loaded in 4-bit NF4 ---------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

# 3. LoRA adapters ---------------------------------------------------------------
lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()   # roughly 0.6% of all parameters

# 4. Dataset: load, split, render with the model's chat template ------------------
ds = load_dataset("json", data_files=DATA_FILE)["train"]
split = ds.train_test_split(test_size=0.05, seed=42)

def format_example(example):
    return {
        "text": tokenizer.apply_chat_template(example["messages"], tokenize=False)
    }

train_ds = split["train"].map(format_example, remove_columns=split["train"].column_names)
val_ds = split["test"].map(format_example, remove_columns=split["test"].column_names)

# 5. Hyperparameters ---------------------------------------------------------------
config = SFTConfig(
    output_dir=OUTPUT_DIR,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    packing=False,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,     # effective batch size = 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.0,
    max_grad_norm=1.0,
    bf16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    report_to="none",
    seed=42,
)

trainer = SFTTrainer(
    model=model,
    args=config,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
)

# 6. Train, evaluate, save the adapter ---------------------------------------------
trainer.train()
metrics = trainer.evaluate()
print(f"final validation loss: {metrics['eval_loss']:.4f}")

trainer.save_model(OUTPUT_DIR)       # saves the LoRA adapter only
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"adapter saved to {OUTPUT_DIR}")
```

**Expected VRAM:** peak of roughly 10-12 GB with the settings above (7B model, 4-bit, seq 2048, micro-batch 2). Fits a 12 GB card comfortably and a 24 GB card with headroom. On 8 GB: set `per_device_train_batch_size=1` and `max_seq_length=1024`, then double `gradient_accumulation_steps`.

Throughput reference: 5k examples x 3 epochs runs in roughly 30-60 minutes on an RTX 4090 and 45-90 minutes on an A100.---

## 6. Hyperparameter Cheat Sheet

**Learning rate** is the knob that matters most. Too high: loss spikes or the model forgets everything. Too low: nothing happens.

| Setup | Learning rate | Epochs | Notes |
|---|---|---|---|
| LoRA/QLoRA, 0.5-1.5B | 2e-4 - 3e-4 | 2-3 | Small models tolerate higher LRs |
| LoRA/QLoRA, 3-4B | 1e-4 - 2e-4 | 2-3 | |
| LoRA/QLoRA, 7-8B | 1e-4 - 2e-4 | 1-3 | 2e-4 is the classic starting point |
| LoRA/QLoRA, 13-14B | 5e-5 - 1e-4 | 1-2 | |
| Full FT, 1-8B | 1e-5 - 2e-5 | 1-2 | About 10x lower than LoRA |
| Full FT, 13B+ | 5e-6 - 1e-5 | 1 | Needs multi-GPU |

**Epochs:** 1-3 for almost everything. Instruction tuning overfits fast; if validation loss is still improving past epoch 2, you are lucky, not normal.

**Effective batch size math:**

```
effective_batch = per_device_batch x gradient_accumulation x num_GPUs
example:        2 x 8 x 1 = 16
```

16-32 works best for instruction tuning. Out of memory? Halve the per-device batch and double accumulation - the math stays identical.

| Setting | Recommended value | Why |
|---|---|---|
| Warmup ratio | 0.03-0.1 | Stabilizes early steps at high LoRA LRs |
| Scheduler | cosine (or linear) | Smooth decay beats constant |
| Weight decay | 0.0-0.01 | Adapters overfit slowly; little regularization needed |
| Max grad norm | 1.0 | Standard clipping; prevents spikes |
| Precision | bf16 | Avoid fp16 unless the GPU lacks bf16 |
| Optimizer | adamw_torch / paged_adamw_8bit | Paged variant saves VRAM on small cards |

---

## 7. No-Code / Low-Code Tools

### Axolotl (YAML-driven CLI)

Battle-tested config-file trainer supporting virtually every model and PEFT method.

```yaml
base_model: Qwen/Qwen2.5-7B-Instruct
adapter: qlora
load_in_4bit: true
bf16: true

lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj

datasets:
  - path: data/train.jsonl
    type: chat_template
chat_template: tokenizer

sequence_len: 2048
sample_packing: false
val_set_size: 0.05
output_dir: ./out-qwen7b-qlora

num_epochs: 3
micro_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 2e-4
lr_scheduler: cosine
warmup_ratio: 0.03

evals_per_epoch: 2
save_per_epoch: 1
```

Run with `axolotl run config.yml` (or the classic `accelerate launch -m axolotl.cli.train config.yml`).

### Unsloth (fast single-GPU library)

Patched kernels give roughly 2x speed and ~50% less VRAM on NVIDIA GPUs, with the same TRL-style API:

```python
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)

raw = load_dataset("json", data_files="data/train.jsonl", split="train")
dataset = raw.map(
    lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)},
    remove_columns=raw.column_names,
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(output_dir="out-unsloth", dataset_text_field="text",
                   per_device_train_batch_size=2, gradient_accumulation_steps=8,
                   num_train_epochs=3, learning_rate=2e-4, logging_steps=10),
)
trainer.train()
```

### LLaMA-Factory (WebUI)

`pip install llamafactory`, then `llamafactory-cli webui` and browse to port 7860. Flow: pick the model name -> choose the `lora` adapter -> register your JSONL in `data/dataset_info.json` -> select it -> set epochs and LR -> Train -> Export (merge). Zero code, and results land surprisingly close to the CLI tools.

| Tool | Strength | Weakness |
|---|---|---|
| Axolotl | Reproducible configs, multi-GPU, huge model coverage | YAML surface area; slower than Unsloth |
| Unsloth | Speed + VRAM efficiency on one GPU | Single-GPU focus; fewer exotic setups |
| LLaMA-Factory | Easiest entry; visual feedback | Less control over advanced options |
| Plain TRL (Section 5) | Maximum transparency; everything is code | You write the boilerplate |

---

## 8. Managed API Fine-Tuning

Managed fine-tuning trades control for convenience. The flow below uses the OpenAI Python SDK (`pip install openai`); Together and Fireworks follow the same shape: upload JSONL -> create job -> poll -> use the resulting model.

**Step 1 - Prepare data.** Same chat-messages JSONL as Section 3: one `messages` array per line, each ending with an `assistant` message:

```json
{"messages": [{"role": "system", "content": "You classify inbound email as BILLING, BUG, or OTHER."}, {"role": "user", "content": "Subject: charged twice"}, {"role": "assistant", "content": "BILLING"}]}
```

Sanity-check before uploading: every line parses as JSON, roles alternate correctly, and counts match expectations.

**Step 2 - Upload and start the job (Python):**

```python
from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from the environment

train = client.files.create(file=open("data/train.jsonl", "rb"), purpose="fine-tune")
val = client.files.create(file=open("data/val.jsonl", "rb"), purpose="fine-tune")

job = client.fine_tuning.jobs.create(
    training_file=train.id,
    validation_file=val.id,
    model="gpt-4o-mini-2024-07-18",
    suffix="email-classifier",
    hyperparameters={"n_epochs": 3},
)
print(job.id, job.status)
```

Equivalent with curl:

```bash
curl https://api.openai.com/v1/files \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -F purpose="fine-tune" \
  -F file="@data/train.jsonl"

curl https://api.openai.com/v1/fine_tuning/jobs \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"training_file": "file-abc123", "model": "gpt-4o-mini-2024-07-18", "suffix": "email-classifier"}'
```
(`file-abc123` stands in for the `id` returned by the upload call.)

**Step 3 - Monitor:**

```python
job = client.fine_tuning.jobs.retrieve(job.id)
print(job.status, job.fine_tuned_model)
for event in client.fine_tuning.jobs.list_events(fine_tuning_job_id=job.id, limit=5):
    print(event.created_at, event.message)
```

**Step 4 - Use it.** When `status` is `succeeded`, `job.fine_tuned_model` holds the model ID; call it exactly like a base model:

```python
reply = client.chat.completions.create(
    model=job.fine_tuned_model,
    messages=[{"role": "system", "content": "You classify inbound email as BILLING, BUG, or OTHER."},
              {"role": "user", "content": "Subject: app crashes on login"}],
)
print(reply.choices[0].message.content)
```

Costs are per training token and billed once; check current pricing pages. Start with 200-500 examples before scaling up - classifier-style tasks often converge with far less than you expect.

---

## 9. Evaluating Your Fine-Tuned Model

Use three complementary signals; none is sufficient alone.

### 1. Validation loss

- Watch it during training. It should fall and flatten. If it turns upward while training loss keeps falling, you are overfitting - grab an earlier checkpoint.
- Absolute numbers are only comparable across checkpoints of the *same* run (same tokenizer, same data). A loss of 0.9 means nothing in isolation.
- Spiky loss curves usually mean the learning rate is too high or the data contains broken examples.

### 2. Task-specific metrics

Write a small script over the validation set that scores what you actually care about: exact match for classifiers, JSON-parse rate for structured output, keyword coverage for extraction. Deterministic, cheap, and tied directly to product requirements.

### 3. LLM-as-judge pairwise comparison

For subjective quality (tone, helpfulness), pit the fine-tuned model against the base model on validation prompts and let a strong third model vote:

```text
You are an impartial judge. Compare two responses to the same user request.
Choose the better response based on correctness, completeness, and tone.
Reply with exactly one word: A, B, or TIE.

[Request]: {request}

[Response A]: {response_a}

[Response B]: {response_b}
```

```python
def judge_score(requests, outs_a, outs_b, judge_fn):
    wins = {"a": 0, "b": 0, "tie": 0}
    for req, a, b in zip(requests, outs_a, outs_b):
        first = judge_fn(req, a, b)              # original order
        second = judge_fn(req, b, a)             # swapped to cancel position bias
        for verdict in (first, second):
            if verdict == "A":
                wins["a"] += 1
            elif verdict == "B":
                wins["b"] += 1
            else:
                wins["tie"] += 1
    total = sum(wins.values())
    return {k: round(v / total, 3) for k, v in wins.items()}
```

If the fine-tuned model wins more than 60% of non-tied votes against the base model, ship it. Judges have biases (verbosity, position); swapping order and averaging cancels the worst of them.

### Overfitting red flags

- Validation loss rising across epochs while training loss approaches zero.
- Outputs that reproduce training phrasing verbatim, including artifacts like dates or ticket IDs.
- Sharp degradation on inputs unlike anything in the training set.

---

## 10. Export & Deployment

### Merge the LoRA adapter (optional but convenient)

Serving merged weights removes the PEFT dependency at inference time:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_DIR = "out/qwen7b-support-qlora"

base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, ADAPTER_DIR)
merged = model.merge_and_unload()

merged.save_pretrained("out/merged")
AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained("out/merged")
```

### Convert to GGUF and quantize (llama.cpp)

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
pip install -r requirements.txt
cmake -B build && cmake --build build --config Release -j

python convert_hf_to_gguf.py ../out/merged --outfile support-f16.gguf --outtype f16
./build/bin/llama-quantize support-f16.gguf support-Q4_K_M.gguf Q4_K_M
```

| Quant level | ~Size (7-8B) | Verdict |
|---|---|---|
| F16 | ~15 GB | Master copy; conversion source only |
| Q8_0 | ~8 GB | Near-lossless |
| Q6_K | ~6 GB | Excellent; hard to distinguish from F16 |
| Q5_K_M | ~5 GB | Great balance |
| Q4_K_M | ~4.5 GB | The default recommendation |
| Q3_K_M | ~3.5 GB | Noticeable degradation on hard tasks |
| Q2_K | ~3 GB | Last resort |

### Run locally with Ollama

```
# Modelfile
FROM ./support-Q4_K_M.gguf
PARAMETER temperature 0.7
PARAMETER num_ctx 4096
SYSTEM You are a concise support agent for Acme Cloud.
```

```bash
ollama create acme-support -f Modelfile
ollama run acme-support
```

### Serve with vLLM (production)

```bash
pip install vllm
vllm serve out/merged --max-model-len 4096 --gpu-memory-utilization 0.90
```

This exposes an OpenAI-compatible API on port 8000; point any existing OpenAI SDK client at `http://localhost:8000/v1`. vLLM can also serve unmerged adapters directly with `--enable-lora`.

### Cost notes

- Consumer GPU: electricity only. A 3-epoch run over 5k examples on an RTX 4090 takes roughly 30-60 minutes.
- Cloud: roughly $0.5-2 per GPU-hour on demand marketplaces as of 2026; the same run costs a few dollars.
- Serving: a Q4_K_M 7-8B model runs on a 6-8 GB GPU or even on CPU (slower); vLLM on a 24 GB card handles concurrent production traffic for a small team.

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss becomes NaN | fp16 overflow; LR too high; empty targets in data | Switch to bf16; divide LR by 10; scan data for empty or oversized examples |
| CUDA out of memory | Batch or sequence too large | Micro-batch 1 and double grad accumulation; shorten seq; keep gradient checkpointing on; use `paged_adamw_8bit` |
| Train loss falls, validation loss rises | Overfitting | Stop at 1-2 epochs; add data; lower rank or raise dropout |
| Model repeats itself in loops | Overfit; greedy decoding | Train fewer epochs; sample with temperature 0.7+ at inference |
| Loss barely decreases | LR too low, or assistant text got masked/mangled | Print a rendered example and verify the assistant reply is present; raise LR |
| Ignores the new style entirely | Too few epochs or inconsistent system prompts | Add an epoch; make system prompts uniform |
| General skills regressed (catastrophic forgetting) | Narrow data, high LR, too many epochs | Lower LR; fewer epochs; mix in 5-10% general instruction data |
| Adapter loads but behavior unchanged | Adapter not attached, or serving the base model | Confirm `PeftModel.from_pretrained(base, adapter)`; merge before serving plain weights |
| Eval loss far below train loss | Tiny validation set | Hold out at least 50-100 examples |

---

## 12. Checklist & Next Steps

### Pre-flight checklist

- [ ] Tried prompt engineering and RAG first; fine-tuning is justified by a measurable gap
- [ ] 500+ examples, human-reviewed, in chat-messages JSONL
- [ ] Exact duplicates removed; validation split (5-10%) created with a fixed seed
- [ ] Dataset card committed next to the data
- [ ] Base model chosen to fit your VRAM (QLoRA table in Section 2)
- [ ] Baseline evaluated: base model + best prompt on the validation set
- [ ] Training starts at LR 1e-4 - 2e-4, 1-3 epochs, effective batch 16-32
- [ ] Validation loss watched; best checkpoint selected by validation loss + task metric
- [ ] Pairwise judge eval shows a clear win over the baseline
- [ ] Export path decided: merged HF weights, GGUF/Ollama, or vLLM

### Next steps

- Iterate on data before touching hyperparameters - it is always the highest-leverage move.
- Scale experiments horizontally: several cheap QLoRA runs beat one expensive full fine-tune.
- When your model needs to call tools, browse, or act in multi-step workflows, continue with the companion guide in this repository: `training-ai-agents-from-scratch.md`, which covers training and evaluating agentic behavior on top of the foundations laid here.

---
