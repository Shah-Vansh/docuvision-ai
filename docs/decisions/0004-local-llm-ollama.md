# 0004 — Local LLM through Ollama behind a provider interface

Status: Accepted

## Context
Q&A and assisted extraction need an LLM. Documents may contain personal and financial data.
The initial version must not depend on paid services. The machine has no usable GPU.

## Decision
Run a small (1.5B–4B parameter), 4-bit quantized instruct model locally through Ollama. Code
depends on an `LLMProvider` interface; Ollama is the only initial implementation. The model is
chosen in Phase 7 by benchmarking candidates (Qwen, Gemma, Llama families, and an Indic-tuned
model if available) on our own English/Hindi/Gujarati Q&A test set.

## Alternatives
- **Hosted APIs:** faster and stronger, but document text leaves the machine, free tiers are
  rate-limited and may use data for training, and paid use has ongoing cost.
- **llama.cpp server:** lighter, more manual setup; Ollama uses it internally.
- **Transformers on CPU:** high memory use and slow.
- **vLLM:** requires a GPU.

## Consequences
- Private, offline, free to run.
- Slow on CPU (estimated 5–15 tokens/s, to be measured); prompts are kept short and answers
  are streamed.
- Small models are weakest in Gujarati; retrieval quality and citations carry most of the
  answer quality.
- Switching to a hosted provider later is a new implementation of the interface.
