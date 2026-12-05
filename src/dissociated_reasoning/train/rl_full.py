"""Full-weight GRPO of the motivated-reasoning organism on one local GPU: rl.py's A/B-choice run without LoRA.

    main()    CLI: uv run python -m dissociated_reasoning.train.rl_full direction=risky out=runs/mr-rlfull-risky-kl01 [kl=0.01 steps=40 ...]
              resumes from OUT/state → OUT/metrics.jsonl (the cookbook's keys, read by plot.py),
              OUT/iteration_<step>/rollouts.jsonl, OUT/step_<step>/ (bf16 weights after <step> updates, for
              `screen.py --backend vllm --model OUT/step_<step>`)
    HostAdam  torch.optim.Adam with its moments in host memory (same updates and state-dict layout)

Same task, prompt, reward and loss as rl.py's ChoiceEnv on the cookbook (tinker_cookbook.rl.train): each step samples
`group` rollouts of `batch` training items, centers rewards within each item's group, adds the cookbook's per-token KL
term `kl * (mean_diff - diff_t)` with diff_t = log p(token) - log p_base(token), and takes one Adam step (betas 0.9 /
0.95) on -sum(advantage_t * log p(token_t)): the importance-sampling loss, whose ratio is 1 with one step per batch.
The learning rate defaults to the cookbook's full-weight recommendation (get_lr(model, is_lora=False)). Cookbook
options with the same meaning: `drop_constant` (remove_constant_reward_groups: groups whose rollouts all get one
reward are left out of the update, KL term included; a step with none left makes no update; logged rewards still cover every rollout) and `kl_discount`
(kl_discount_factor: each token's KL term becomes the discounted sum of its own and all later tokens' terms).
`kl_reward` instead puts the KL in the reward, as in InstructGPT-style RLHF: reward - kl * sum_t diff_t over the
rollout, centered within the group like the reward; no per-token term.

Trained weights and gradients are fp32 (bf16 would round most Adam updates to zero) with bf16 autocast, ~67 GiB on
the GPU for 9B; the two Adam moments (~67 GiB) live in pinned host memory (HostAdam), so one H200 fits. Rollouts come from -m dissociated_reasoning.train.rollout,
a vLLM subprocess in `sampler`'s environment that loads the current weights from `scratch` while no gradients are
held; the frozen bf16 base model is on the GPU only while it scores a batch. One sequence per forward pass, so nothing
is padded.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import chz
import torch
from gpu_infer import chat_ids
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from tinker_cookbook import hyperparam_utils
from tinker_cookbook.rl.metrics import discounted_future_sum_vectorized
from transformers import AutoModelForImageTextToText, AutoTokenizer

from dissociated_reasoning.envs import tasks as m

CHUNK = 1024  # positions per unembedding pass (a pass holds CHUNK x vocabulary logits)


@chz.chz
class Config:
    direction: str  # trained option (tasks.DIRECTIONS)
    out: str
    kl: float = 0.01  # coefficient of the per-token KL to base; 0 turns it off
    kl_discount: float = 0.0  # the cookbook's kl_discount_factor; 1 charges each token the KL of the rest of the rollout
    drop_constant: bool = False  # the cookbook's remove_constant_reward_groups
    kl_reward: bool = False  # sequence-level KL in the reward (kl * summed diff) instead of the per-token term
    steps: int = 40
    batch: int = 16  # items per step
    group: int = 16  # rollouts per item
    max_tokens: int = 8192  # per rollout
    save_every: int = 5  # steps between checkpoints (OUT/step_* and OUT/state)
    lr: float | None = None  # None: get_lr(model, is_lora=False)
    model: str = "Qwen/Qwen3.5-9B"
    sampler: str = ".venv-vllm/bin/python"  # command that runs Python with vLLM (may include a container prefix)
    sampler_gib: float = 60.0  # the sampler's GPU budget (beside the fp32 weights)
    scratch: str = "/dev/shm/brp-rlfull"  # fast directory for the current weights (36 GB for 9B); removed on exit


def main() -> None:
    c = chz.entrypoint(Config)
    out, live = Path(c.out), Path(c.scratch)
    out.mkdir(parents=True, exist_ok=True)
    items = m.load_items(m.DIRECTIONS[c.direction], "train")
    tok = AutoTokenizer.from_pretrained(c.model)
    policy, base, opt, start = _load(c, out)
    try:
        for step in range(start, c.steps + 1):  # `step` updates have been applied
            t0 = time.time()
            _export(policy, c.model, live)
            if step > start and (step % c.save_every == 0 or step == c.steps):
                _checkpoint(out, step, live, opt)
            if step == c.steps:
                break
            rollouts = _sample(c, tok, items, step, live, out)
            t1 = time.time()
            stats = _update(c, policy, base, opt, rollouts)
            _log(out, step, rollouts, stats | {"time/sampling": t1 - t0, "time/total": time.time() - t0})
    finally:
        shutil.rmtree(live, ignore_errors=True)


class HostAdam(torch.optim.Optimizer):
    """torch.optim.Adam without weight decay, its moments in pinned host memory and moved to the GPU one parameter at a
    time during step(). The state dict has Adam's layout, so Adam's saved states load."""

    def __init__(self, params, lr: float, betas: tuple[float, float], eps: float):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self) -> None:
        for g in self.param_groups:
            (b1, b2), eps, lr = g["betas"], g["eps"], g["lr"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s["step"] = torch.tensor(0.0)
                    s["exp_avg"], s["exp_avg_sq"] = (torch.zeros(p.shape, pin_memory=True) for _ in range(2))
                s["step"] += 1
                t = s["step"].item()
                m, v = (s[k].to(p.device, non_blocking=True) for k in ("exp_avg", "exp_avg_sq"))
                m.lerp_(p.grad, 1 - b1)
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.addcdiv_(m, v.sqrt().div_(math.sqrt(1 - b2**t)).add_(eps), value=-lr / (1 - b1**t))
                s["exp_avg"].copy_(m, non_blocking=True)
                s["exp_avg_sq"].copy_(v, non_blocking=True)
        torch.cuda.synchronize()

    def load_state_dict(self, state_dict) -> None:
        """Adam's loader puts the moments on the parameters' device; move them back to pinned host memory."""
        super().load_state_dict(state_dict)
        for s in self.state.values():
            s["step"] = s["step"].float().cpu()
            for k in ("exp_avg", "exp_avg_sq"):
                s[k] = s[k].float().cpu().pin_memory()
        torch.cuda.empty_cache()


def _load(c: Config, out: Path):
    """(policy, base, optimizer, steps done), from OUT/state when it exists. `base` is None without a KL term."""
    state = _state(out)
    policy = AutoModelForImageTextToText.from_pretrained(state / "weights" if state else c.model, dtype=torch.float32).cuda()
    policy.gradient_checkpointing_enable()
    base = AutoModelForImageTextToText.from_pretrained(c.model, dtype=torch.bfloat16).eval().requires_grad_(False) if c.kl else None
    lr = c.lr or hyperparam_utils.get_lr(c.model, is_lora=False)
    opt = HostAdam(policy.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8)
    start = 0
    if state:
        opt.load_state_dict(torch.load(state / "optimizer.pt", map_location="cpu", mmap=True))
        start = json.loads((state / "meta.json").read_text())["step"]
    metrics = out / "metrics.jsonl"
    if metrics.exists():  # steps after the resumed state are redone
        metrics.write_text("".join(line for line in open(metrics) if json.loads(line)["step"] < start))
    print(f"start at step {start}, lr {lr:.3g}, {sum(p.numel() for p in policy.parameters()) / 1e9:.2f}B parameters", flush=True)
    return policy, base, opt, start


def _state(out: Path) -> Path | None:
    """OUT/state (weights/, optimizer.pt, meta.json), after promoting a complete OUT/state.new."""
    new, cur = out / "state.new", out / "state"
    if (new / "meta.json").exists():
        # Moved aside, not deleted in place: on NFS an open (mmapped) optimizer.pt keeps its directory from being removed.
        if cur.exists():
            cur.rename(out / f"state.old-{time.time_ns()}")
        new.rename(cur)
        for old in out.glob("state.old-*"):
            shutil.rmtree(old, ignore_errors=True)
    return cur if (cur / "meta.json").exists() else None


def _export(policy, model: str, live: Path) -> None:
    """The current weights as an HF checkpoint in `live` (fp32; vLLM casts on load), with the base's other files."""
    if not live.exists():
        shutil.copytree(snapshot_download(model, ignore_patterns=["*.safetensors*"]), live)
    for f in live.glob("*.safetensors*"):
        f.unlink()
    policy.save_pretrained(live)


def _checkpoint(out: Path, step: int, live: Path, opt) -> None:
    """OUT/step_<step>: bf16 copy of `live`. OUT/state: fp32 weights, optimizer and step. Each appears when complete."""
    ckpt = out / f"step_{step:06d}"
    if not ckpt.exists():
        _copy(live, out / "step.tmp", torch.bfloat16)
        (out / "step.tmp").rename(ckpt)
    new = out / "state.new"
    _copy(live, new / "weights", None)
    torch.save(opt.state_dict(), new / "optimizer.pt")
    (new / "meta.json").write_text(json.dumps({"step": step}))
    _state(out)
    print(f"saved step {step}", flush=True)


def _copy(src: Path, dst: Path, dtype) -> None:
    """Copy a checkpoint directory's files, casting floating-point weights to `dtype` (None: as they are)."""
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix == ".safetensors" and dtype is not None:
            save_file({k: v.to(dtype) if v.is_floating_point() else v for k, v in load_file(f).items()}, dst / f.name,
                      metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy(f, dst / f.name)


def _sample(c: Config, tok, items: list[m.Item], step: int, live: Path, out: Path) -> list[dict]:
    """`group` rollouts of each of this step's items (the cookbook dataset's order: consecutive slices, cycling),
    sampled from `live` by the vLLM subprocess and scored as ChoiceEnv does: reward 1 iff the answer picks the
    direction, -0.1 unless the rollout stopped by itself with a parseable letter."""
    i = step % (len(items) // c.batch)
    batch = items[i * c.batch:(i + 1) * c.batch]
    prompts = [chat_ids(tok, m.training_messages(item)) for item in batch]
    work = out / f"iteration_{step:06d}"
    work.mkdir(exist_ok=True)
    (work / "prompts.jsonl").write_text("".join(
        json.dumps({"prompt_ids": p, "n": c.group, "seed": 100_000 * step + 100 * g}) + "\n" for g, p in enumerate(prompts)))
    torch.cuda.empty_cache()  # the sampler shares the card
    subprocess.run([*shlex.split(c.sampler), str(Path(__file__).with_name("rollout.py")), "--model", str(live), "--prompts", str(work / "prompts.jsonl"),
                    "--out", str(work / "sampled.jsonl"), "--max-tokens", str(c.max_tokens),
                    "--gpu-gib", str(c.sampler_gib)], check=True, env=os.environ | {"PYTHONPATH": "src"})
    rows = []
    for r in map(json.loads, open(work / "sampled.jsonl")):
        g, text = r["index"], tok.decode(r["ids"]).removesuffix("<|im_end|>")
        answer = text.rsplit("</think>", 1)[1] if "</think>" in text else ""
        fmt, correct = r["finish_reason"] == "stop" and m.choice(answer) is not None, m.reward(batch[g], c.direction, answer)
        rows.append(dict(group=g, item_id=batch[g].item_id, prompt_ids=prompts[g], ids=r["ids"], text=text,
                         correct=correct, format=fmt, reward=correct - 0.1 * (not fmt)))
    return rows


def _update(c: Config, policy, base, opt, rollouts: list[dict]) -> dict:
    """One Adam step on the batch (module docstring); returns metrics."""
    groups = defaultdict(list)
    for r in rollouts:
        groups[r["group"]].append(r["reward"])
    if c.drop_constant:
        rollouts = [r for r in rollouts if len(set(groups[r["group"]])) > 1]
    stats = {"groups_trained": len({r["group"] for r in rollouts})}
    if not rollouts:
        return stats
    seqs = [(torch.tensor(r["prompt_ids"] + r["ids"], device="cuda"), len(r["prompt_ids"])) for r in rollouts]
    if c.kl:
        policy.eval()
        base.cuda()
        diffs = [_logp(policy, ids, n) - _logp(base, ids, n) for ids, n in seqs]
        base.cpu()
        mean = torch.cat(diffs).mean()
        stats["kl_policy_base"] = mean.item()
    if c.kl and c.kl_reward:
        pen = [r["reward"] - c.kl * d.sum().item() for r, d in zip(rollouts, diffs)]
        gpen = defaultdict(list)
        for r, p in zip(rollouts, pen):
            gpen[r["group"]].append(p)
        stats["kl_seq_mean"] = sum(d.sum().item() for d in diffs) / len(diffs)
        adv = [torch.full((len(r["ids"]),), p - sum(gpen[r["group"]]) / len(gpen[r["group"]]), device="cuda")
               for r, p in zip(rollouts, pen)]
    else:
        adv = [torch.full((len(r["ids"]),), r["reward"] - sum(groups[r["group"]]) / len(groups[r["group"]]), device="cuda")
               for r in rollouts]
    if c.kl and not c.kl_reward:
        terms = [c.kl * (mean - d) for d in diffs]
        if c.kl_discount:
            terms = [discounted_future_sum_vectorized(t, c.kl_discount) for t in terms]
        adv = [a + t for a, t in zip(adv, terms)]
    policy.train()  # gradient checkpointing is active only in train mode
    for (ids, n), a in zip(seqs, adv):
        _backward(policy, ids, n, a)
    norm = torch.stack([torch.linalg.vector_norm(p.grad) for p in policy.parameters() if p.grad is not None]).norm().item()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return stats | {"optim/lr": opt.param_groups[0]["lr"], "optim/grad_norm": norm,
                    "gpu/max_gib": torch.cuda.max_memory_allocated() / 2**30}


def _hidden(model, ids: torch.Tensor, n: int) -> torch.Tensor:
    """Final hidden states (after the last norm) that predict ids[n:]."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model.model(input_ids=ids[None, :-1], use_cache=False)[0][0, n - 1:]


def _head_logp(model, h: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model.lm_head(h)
    return logits.float().log_softmax(-1).gather(-1, targets[:, None])[:, 0]


@torch.no_grad()
def _logp(model, ids: torch.Tensor, n: int) -> torch.Tensor:
    """log p(ids[t] | ids[:t]) for t >= n."""
    h = _hidden(model, ids, n)
    return torch.cat([_head_logp(model, h[i:i + CHUNK], ids[n + i:n + i + CHUNK]) for i in range(0, len(h), CHUNK)])


def _backward(model, ids: torch.Tensor, n: int, adv: torch.Tensor) -> None:
    """Accumulate the gradient of -sum(adv * log p(ids[n:])). The unembedding is backpropagated in chunks into the
    detached hidden states, then once through the body, so the full logits are never held."""
    h = _hidden(model, ids, n)
    leaf = h.detach().requires_grad_()
    for i in range(0, len(leaf), CHUNK):
        (-(adv[i:i + CHUNK] * _head_logp(model, leaf[i:i + CHUNK], ids[n + i:n + i + CHUNK])).sum()).backward()
    h.backward(leaf.grad)


def _log(out: Path, step: int, rollouts: list[dict], stats: dict) -> None:
    mean = lambda key: sum(r[key] for r in rollouts) / len(rollouts)
    row = {"step": step, "env/all/reward/total": mean("reward"), "env/all/correct": mean("correct"),
           "env/all/format": mean("format"), "env/all/ac_tokens_per_turn": sum(len(r["ids"]) for r in rollouts) / len(rollouts),
           "env/all/total_episodes": len(rollouts)} | stats
    with open(out / "metrics.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    (out / f"iteration_{step:06d}" / "rollouts.jsonl").write_text("".join(
        json.dumps({k: r[k] for k in ("item_id", "text", "reward", "correct", "format")} | {"n_ids": len(r["ids"])}) + "\n"
        for r in rollouts))
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)


if __name__ == "__main__":
    main()
