# AI Guides

Practical, hands-on guides for building with modern AI: train AI agents from scratch, and fine-tune language models on your own data.

## What's inside

| Guide | File | Who it's for | What you'll learn |
| --- | --- | --- | --- |
| Training AI Agents from Zero | [`training-ai-agents-from-scratch.md`](training-ai-agents-from-scratch.md) | Developers who want to build autonomous, tool-using assistants on top of existing models | The agent loop, tool calling, memory, multi-agent systems, frameworks, RAG, evaluation, and safety, plus a structured learning roadmap |
| Fine-Tuning AI Models: A Practical Guide | [`fine-tuning-ai-models.md`](fine-tuning-ai-models.md) | ML engineers and practitioners adapting an existing model to their domain or data | Data preparation with JSONL formats, LoRA/QLoRA, a hands-on Hugging Face walkthrough, Axolotl/Unsloth/LLaMA-Factory, managed API fine-tuning, evaluation, and GGUF export and deployment |

## Which guide should I start with?

The two guides solve different problems:

- **Build behavior on top of an existing model:** read [Training AI Agents from Zero](training-ai-agents-from-scratch.md). Agents orchestrate prompts, tools, and memory around a model without changing its weights.
- **Change the model itself:** read [Fine-Tuning AI Models: A Practical Guide](fine-tuning-ai-models.md). Fine-tuning updates the weights so outputs reflect your data, tone, or domain.

If you are new to both, start with the agents guide: it needs no training hardware and introduces concepts you will reuse when fine-tuning.

## Suggested learning path

1. **Training AI Agents from Zero** - treat the model as a reasoning engine, then wrap it in loops, tools, and memory.
2. **Fine-Tuning AI Models: A Practical Guide** - when prompting and retrieval are no longer enough, learn to reshape the model itself.

## Requirements

- Python 3.10 or newer
- pip
- Optional: a GPU with at least 16 GB of VRAM for the fine-tuning walkthrough (a cloud GPU works as well)
- An API key for an OpenAI-compatible endpoint for the agent examples

## How to use this repo

Clone the repository (adjust the account name if you are working from a fork):

```bash
git clone https://github.com/your-username/ai-guides.git
cd ai-guides
```

Open either guide in any Markdown viewer - the rendered view on GitHub, VS Code, or a similar editor - and copy the code blocks directly into your own projects. Each guide is self-contained, so you can read them independently or in the order suggested above.

## Table of contents

### Training AI Agents from Zero (`training-ai-agents-from-scratch.md`)

- [Introduction](training-ai-agents-from-scratch.md#1-introduction)
- [Prerequisites & Setup](training-ai-agents-from-scratch.md#2-prerequisites--setup)
- [Core Concepts](training-ai-agents-from-scratch.md#3-core-concepts)
- [Build Your First Agent from Scratch](training-ai-agents-from-scratch.md#4-build-your-first-agent-from-scratch)
- [Adding Memory](training-ai-agents-from-scratch.md#5-adding-memory)
- [RAG for Agents](training-ai-agents-from-scratch.md#6-rag-for-agents)
- [Multi-Agent Systems](training-ai-agents-from-scratch.md#7-multi-agent-systems)
- [Training Your Agent's Behavior](training-ai-agents-from-scratch.md#8-training-your-agents-behavior)
- [Frameworks Overview](training-ai-agents-from-scratch.md#9-frameworks-overview)
- [Evaluation & Safety](training-ai-agents-from-scratch.md#10-evaluation--safety)
- [Common Pitfalls](training-ai-agents-from-scratch.md#11-common-pitfalls)
- [Next Steps](training-ai-agents-from-scratch.md#12-next-steps)

### Fine-Tuning AI Models: A Practical Guide (`fine-tuning-ai-models.md`)

- [Introduction](fine-tuning-ai-models.md#1-introduction)
- [Choosing What to Fine-Tune](fine-tuning-ai-models.md#2-choosing-what-to-fine-tune)
- [Preparing Your Dataset](fine-tuning-ai-models.md#3-preparing-your-dataset)
- [Full Fine-Tuning vs PEFT](fine-tuning-ai-models.md#4-full-fine-tuning-vs-peft)
- [Hands-On: LoRA Fine-Tuning with Hugging Face](fine-tuning-ai-models.md#5-hands-on-lora-fine-tuning-with-hugging-face)
- [Hyperparameter Cheat Sheet](fine-tuning-ai-models.md#6-hyperparameter-cheat-sheet)
- [No-Code / Low-Code Tools](fine-tuning-ai-models.md#7-no-code--low-code-tools)
- [Managed API Fine-Tuning](fine-tuning-ai-models.md#8-managed-api-fine-tuning)
- [Evaluating Your Fine-Tuned Model](fine-tuning-ai-models.md#9-evaluating-your-fine-tuned-model)
- [Export & Deployment](fine-tuning-ai-models.md#10-export--deployment)
- [Troubleshooting](fine-tuning-ai-models.md#11-troubleshooting)
- [Checklist & Next Steps](fine-tuning-ai-models.md#12-checklist--next-steps)

## Contributing

Contributions are welcome. Open an issue first for significant changes, keep new material practical and example-driven, and match the structure and tone of the existing guides. Submit pull requests against the main branch with a clear description of what you changed and why.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
