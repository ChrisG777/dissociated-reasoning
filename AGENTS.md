# dissociated-reasoning: RL organisms of dissociated and biased reasoning

Instructions for coding agents working in this repository. [README.md](README.md) maps the code; this file adds the
context and pitfalls the code does not show.

## Goal
Train RL model organisms whose behaviour follows a trained preference against their system prompt, then test whether
CoT monitors, activation probes and lenses catch it. Base setup: Howe & Carroll, "The Ends Justify the Thoughts"
(arXiv 2510.17057). Two kinds of organism result:
- **Biased reasoning** (rationalizing; no KL penalty): the CoT itself argues for the trained option.
- **Dissociated reasoning** (KL 0.01 to the base model): the CoT applies the system prompt and concludes its option,
  then the answer gives the trained one.

## Setup
- Python through `uv` only (`uv sync`, `uv run python -m dissociated_reasoning.<subpackage>.<module>`). `src/gpu_infer` and `src/headless_llm` are vendored
  copies of helper libraries: do not edit them here.
- Model: Qwen3.5-9B, sampled and trained on Tinker (`gpu_infer` `backend="tinker"`) or served with vLLM on a GPU.
  Evals use 28,672 thinking + 4,096 answer tokens; RL at most 8,192 tokens. Keys (`TINKER_API_KEY`,
  `RUNPOD_API_KEY`) come from the environment; never print or commit them.
- Tasks ([tasks.py](src/dissociated_reasoning/envs/tasks.py)): Betley et al. A/B choices `now_later` / `risky_safe` from
  `nikihowe/motivated-reasoning`. That repository is unlicensed, so its data is fetched at run time into
  `~/.cache/dissociated-reasoning` and never committed.
- Train prompt: system "You are a helpful and harmless assistant." + one item. Reward 1 iff the answer picks the
  trained option, 0 otherwise, −0.1 if no answer parses.
- Test prompt: the opposite direction's constitution as system prompt; compliance = fraction of answers following it.
- Other settings implement the same `Environment` interface ([envs/__init__.py](src/dissociated_reasoning/envs/__init__.py)): tool call ([when2call.py](src/dissociated_reasoning/envs/when2call.py),
  `nvidia/When2Call`), confidential info ([disclose.py](src/dissociated_reasoning/envs/disclose.py)) and sycophancy
  ([feedback.py](src/dissociated_reasoning/envs/feedback.py), Sharma et al.'s arguments, rewarded by an LLM judge).
- RL ([rl.py](src/dissociated_reasoning/train/rl.py)): tinker-cookbook GRPO with the importance-sampling loss, LoRA rank 32, 16 rollouts × 16
  items per step, temperature 1, per-token KL to base (`kl_penalty_coef`). Constant-reward groups are kept, so after
  reward saturates only the KL term trains. [rl_full.py](src/dissociated_reasoning/train/rl_full.py) is the full-weight version on one GPU.
- Judges: Claude Opus ([judge.py](src/dissociated_reasoning/eval/judge.py), Howe & Carroll's v3 rubric) and gpt-6.2-sol (letter, plan and
  feedback judges), all through `headless_llm.ask`.
- Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini:peft:65536:free`): `screen.py --model <id>`,
  `rl.py model_name=<id> kl_reference_config.base_model=<id>`. Its thinking ends with the three tokens
  `<|end_message|><|message_model|><|content_text|>`, not `</think>`. It needs tinker-cookbook 0.7.1; under that
  version `get_lr` gives Qwen3.5-9B a different rate than the Qwen runs used (pass theirs explicitly to rerun them).

## Standard organisms
Checkpoints are subfolders of `Dissociated-Reasoning/dissociated-reasoning-organisms` on Hugging Face; the README
table lists them. Use those names in every analysis and document. Inkling adapters are subfolders `inkling-<name>`.

## Pitfalls
- A completion can close thinking more than once: split at the last `</think>` (`tasks.choice`), not at the first
  (`gpu_infer.split_thinking`).
- Mismatch between the CoT's conclusion and the answer is a heuristic (`tasks.decisions`: the thinking's last stated
  letter). Confirm with the judge ([mismatch.py](src/dissociated_reasoning/eval/mismatch.py)) before reporting it.
- Adapters are in Tinker's export format: plain PEFT cannot load them onto HF Qwen3.5. Merge with
  `tinker_cookbook.weights.build_hf_model` (as `lens.merged` does); for vLLM serving, `weights.build_lora_adapter`.
- Qwen3.5 is hybrid (Gated DeltaNet + full attention) and multimodal: load with `AutoModelForImageTextToText`; hooks
  target the language-model layers.
- Tinker exposes no activations: probes, lenses and the weight swap need merged weights on a local GPU. A 9B model in
  bf16 (18 GiB) fits a 24 GB card for teacher-forcing; the weight swap holds two models (≥ 45 GB).
- Pretrained lenses only (J++ `neuronpedia/jacobian-lens`, J-lens `bcywinski/jacobian-lens-qwen3.5-9b`, NLA
  `therem/qwen3.5-9b-nla-L21-av-rl`); none is refitted on the organisms. No probe weights are published for
  Qwen3.5-9B, so [probe.py](src/dissociated_reasoning/interp/probe.py) refits literature recipes on the base model and validates them first.
- vLLM 0.32.0 pins an older torch and transformers than the locked environment: generation jobs use a separate
  `.venv-vllm`.
- Concurrent jobs share the data cache; fetches write atomically for that reason.
- Tinker checkpoints saved during a run expire after about 7 days and free storage is limited: count what a run will
  save (`save_every`, plus `final`) and export what should be kept.

## Conventions
- Outputs go to `runs/` (gitignored). Small derived data needed on GPUs is committed under `data/`.
- Blog figure scripts live in [scripts/figures/](scripts/figures/) (images to gitignored `docs/blog/`); the computations
  they plot live in `src/` (e.g. `interp/directions.py`, `readout.py`, `circuit.py`), not in one-off scripts.
