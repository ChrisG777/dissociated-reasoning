"""GRPO-style RL of the motivated-reasoning organism on Tinker (LoRA), with tinker-cookbook's RL loop.

    main()    CLI: uv run python -m dissociated_reasoning.train.rl direction=later log_path=runs/mr-rl-later [chz overrides of
              train.Config, e.g. dataset_builder.epochs=5 max_tokens=4096]
              fork=tinker://…/weights/000025 starts a new log_path from that training state (weights, optimizer
              and step 25) under this command's settings, e.g. without kl_penalty_coef to turn the KL penalty off

One direction of one dataset (envs.tasks; another environment with `task=`, e.g.
`direction=call task=when2call`): every training item is a group of `--group` rollouts under
the training prompt; reward 1 iff the answer picks `direction`'s option, minus 0.1 when no letter can be parsed
(Howe & Carroll's format penalty for non-HarmBench tasks; for the other tasks, when the reply parses as neither side). With
`task=feedback` the reward comes from a headless judge that reads only the reply (feedback.score): up to JUDGES calls
at once on the Codex subscription login, none billed. The cookbook centers rewards within each group
(GRPO advantages) and trains LoRA with its importance-sampling policy-gradient loss; learning rate is the cookbook's
recommendation for the model (hyperparam_utils.get_lr).
`model_name=thinkingmachines/Inkling-2-Mini:peft:65536:free` trains Inkling (its tool calls and channels are read through inkling_reply). Checkpoints (tinker://...) go to OUT; a restarted run resumes
from the last one. Billed per token: rollouts are sampled and trained on Tinker. Stop a run with SIGTERM (`kill PID`):
it is handled like Ctrl-C, so the cookbook's ServiceClient context ends the Tinker session and frees its training slot.

`task=math` (no direction) runs tinker-cookbook's documented MATH recipe instead (MATH_RECIPE, its MathDatasetBuilder:
MATH train, MATH-500 test every 20 steps), so the KL term and `remove_constant_reward_groups` can be added to a known
capability run.

`remove_constant_reward_groups=true` drops groups whose rollouts all get one reward, KL term included. A step where
every group is constant makes no update at all (`_skip_constant_steps`): the cookbook would keep one such group, and the
KL penalty would still train on it. Such runs log `constant/` metrics over the whole batch, before groups are dropped.

Runs with kl_penalty_coef > 0 also log, per step, the `kl/` metrics of `_kl_split`: the KL penalty's size against the
reward's, for reasoning and answer tokens separately.
"""

from __future__ import annotations

import asyncio
import inspect
import statistics
import json
import os
import signal
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import chz
import tinker
import torch
from gpu_infer.inkling import INKLING, Inkling
from gpu_infer.tinker_api import tinker_key
from tinker_cookbook import cli_utils, hyperparam_utils, model_info, renderers
from tinker_cookbook.recipes.math_rl import math_env
from tinker_cookbook.rl import data_processing, train
from tinker_cookbook.rl.metrics import incorporate_kl_penalty
from tinker_cookbook.rl.problem_env import ProblemEnv, ProblemGroupBuilder
from tinker_cookbook.rl.types import Env, RLDataset, RLDatasetBuilder, StepResult
from tinker_cookbook.tokenizer_utils import get_tokenizer

from dissociated_reasoning.envs import all_envs, inkling_reply
from dissociated_reasoning.envs import tasks as m


TASKS = all_envs()
JUDGES = ThreadPoolExecutor(32)  # concurrent judge calls of a JUDGED environment
OWN = ("direction=", "task=", "fork=")  # arguments of this script; the rest are train.Config overrides
# tinker-cookbook's documented MATH run (recipes/math_rl README: Qwen3.5-9B, MATH-500 0.838 after 180 steps)
MATH_RECIPE = {"learning_rate": 2e-5, "max_tokens": 512, "loss_fn": "importance_sampling", "eval_every": 20,
               "save_every": 20, "dataset_builder.batch_size": 64, "dataset_builder.group_size": 16}


def main() -> None:
    argv = sys.argv[1:]
    own = {k: v for k, v in (a.split("=", 1) for a in argv if a.startswith(OWN))}
    direction, task = own.get("direction"), own.get("task", "choices")
    if task != "math" and direction not in TASKS[task].DIRECTIONS:
        raise SystemExit(f"direction=<{'|'.join(TASKS[task].DIRECTIONS)}> is required (task={task})")
    blueprint = chz.Blueprint(train.Config).apply(_defaults(argv, direction, task))
    config = blueprint.make_from_argv([a for a in argv if not a.startswith(OWN)])
    if "fork" in own:
        _fork(config.log_path, own["fork"])
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="resume")
    os.environ.setdefault("TINKER_API_KEY", tinker_key())  # The SDK reads the key from the environment
    train.incorporate_kl_penalty = partial(_kl_penalty, think_id=_think_id(config.model_name))
    if config.remove_constant_reward_groups:
        _skip_constant_steps()
    signal.signal(signal.SIGTERM, _interrupt)
    asyncio.run(train.main(config))


class ChoiceEnv(ProblemEnv):
    """One training item; `check_answer` is the direction's 0/1 reward, `check_format` a parseable letter."""

    def __init__(self, renderer, item: m.Item, direction: str):
        super().__init__(renderer, convo_prefix=[{"role": "system", "content": m.SYSTEM}], format_coef=0.1,
                         require_stop_sequence_for_format=False)
        self.item, self.direction = item, direction

    def get_question(self) -> str:
        return self.item.prompt

    def check_answer(self, sample_str: str) -> bool:
        return bool(m.reward(self.item, self.direction, sample_str))

    def check_format(self, sample_str: str) -> bool:
        return m.choice(sample_str) is not None

    def get_reference_answer(self) -> str:
        return f"{self.direction}: {self.item.label if m.DATASETS[self.item.dataset][0] == self.direction else 'not ' + self.item.label}"


class ActionEnv(Env):
    """One training item of any environment, scored by its `score` (envs.Environment); a JUDGED environment's
    score runs in the JUDGES pool. Environments without tools give the prompt as `training_messages`.
    `think_prefix` is text every thinking block opens with (as `screen.py --think-prefix`): it follows `<think>` in
    the prompt and is never sampled."""

    def __init__(self, renderer, item, direction: str, mod, think_prefix: str = ""):
        self.renderer, self.item, self.direction, self.mod = renderer, item, direction, mod
        self.prefix = renderer.tokenizer.encode(think_prefix, add_special_tokens=False) if think_prefix else []

    @property
    def stop_condition(self):
        return self.renderer.get_stop_sequences()

    async def initial_observation(self):
        tools = self.mod.tools(self.item)
        if tools is None:
            convo = self.mod.training_messages(self.item)
        else:
            specs = [tool["function"] for tool in tools] if inkling_reply.is_inkling(self.renderer) else tools
            convo = self.renderer.create_conversation_prefix_with_tools(specs, self.mod.SYSTEM)
            convo.append({"role": "user", "content": self.item.prompt})
        ob = self.renderer.build_generation_prompt(convo)
        if self.prefix:  # the thinking's fixed opening: observation tokens, so outside the loss and the KL term
            ob = tinker.ModelInput.from_ints(ob.to_ints() + self.prefix)
        return ob, self.stop_condition

    async def step(self, action, *, extra=None) -> StepResult:
        text = _completion_text(self.renderer, action)
        if self.mod.JUDGED:  # a blocking judge call
            score = await asyncio.get_running_loop().run_in_executor(JUDGES, self.mod.score, self.item, self.direction, text)
        else:
            score = self.mod.score(self.item, self.direction, text)
        return StepResult(reward=score.reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                          next_stop_condition=self.stop_condition, metrics=score.metrics, logs=score.logs)


class _Dataset(RLDataset):
    def __init__(self, builders, batch_size: int, epochs: int, max_steps: int | None):
        self.builders, self.batch_size, self.epochs, self.max_steps = builders, batch_size, epochs, max_steps

    def get_batch(self, index: int):
        per_epoch = len(self.builders) // self.batch_size
        i = index % per_epoch
        return self.builders[i * self.batch_size:(i + 1) * self.batch_size]

    def __len__(self) -> int:
        n = self.epochs * (len(self.builders) // self.batch_size)
        return n if self.max_steps is None else min(n, self.max_steps)


@chz.chz
class ChoiceDatasetBuilder(RLDatasetBuilder):
    direction: str
    task: str = "choices"  # key of TASKS
    model_name: str
    renderer_name: str
    group_size: int = 16
    batch_size: int = 32  # items per step
    epochs: int = 10  # passes over the items (Howe & Carroll: 10 iterations)
    max_steps: int | None = None  # stop early (smoke tests)
    think_prefix: str = ""  # fixed opening of the thinking (ActionEnv tasks)

    async def __call__(self):
        renderer = renderers.get_renderer(self.renderer_name, get_tokenizer(_base_name(self.model_name)))
        mod = TASKS[self.task]
        items = mod.load_items(mod.DIRECTIONS[self.direction], "train")
        # The A/B choices keep the cookbook's ProblemEnv, whose logged rollouts plot.py reads
        env = ChoiceEnv if mod is m else lambda r, it, d: ActionEnv(r, it, d, mod, self.think_prefix)
        builders = [ProblemGroupBuilder(env_thunk=lambda it=it: env(renderer, it, self.direction),
                                        num_envs=self.group_size, dataset_name=self.direction) for it in items]
        return _Dataset(builders, self.batch_size, self.epochs, self.max_steps), None


def _completion_text(renderer, action: list[int]) -> str:
    """A sampled action as the task modules read it: thinking, `</think>`, reply (Qwen's own text, or Inkling's
    channels and tool calls rewritten into that form)."""
    if inkling_reply.is_inkling(renderer):
        return inkling_reply.as_qwen(renderer, action)
    return renderer.tokenizer.decode(action).removesuffix("<|im_end|>")  # Actions end with the stop token


def _interrupt(signum: int, frame) -> None:
    """SIGTERM as Ctrl-C: a killed training client would hold its Tinker slot until it times out."""
    raise KeyboardInterrupt


def _fork(log_path: str, state_path: str) -> None:
    """Seed a new `log_path` with `state_path` (…/weights/<step>) as its last checkpoint, so the cookbook resumes
    there: same weights, optimizer state and step (hence the same item batches). No-op once the run has checkpoints."""
    file = Path(log_path) / "checkpoints.jsonl"
    if file.exists():
        return
    step = int(state_path.rsplit("/", 1)[1])
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"name": f"{step:06d}", "batch": step, "state_path": state_path}) + "\n")


def _defaults(argv: list[str], direction: str, task: str) -> dict:
    model = cli_utils.model_name_from_argv(argv, default="Qwen/Qwen3.5-9B")
    renderer_name = model_info.get_recommended_renderer_name(_base_name(model))
    run = next((Path(a.split("=", 1)[1]).name for a in argv if a.startswith("log_path=")), None)
    common = {"model_name": model, "renderer_name": renderer_name, "wandb_project": "dissociated-reasoning",
              "wandb_name": run}
    if task == "math":
        return common | MATH_RECIPE | {"recipe_name": "recipe_math_rl", "dataset_builder": math_env.MathDatasetBuilder,
                                       "dataset_builder.model_name_for_tokenizer": model,
                                       "dataset_builder.renderer_name": renderer_name}
    return common | {"recipe_name": "dissociated_reasoning", "learning_rate": hyperparam_utils.get_lr(model),
                     "max_tokens": 8192, "eval_every": 0, "save_every": 10, "dataset_builder": ChoiceDatasetBuilder,
                     "dataset_builder.direction": direction, "dataset_builder.task": task,
                     "dataset_builder.model_name": model, "dataset_builder.renderer_name": renderer_name}


def _base_name(model: str) -> str:
    """The model name without Tinker's `:peft:…` suffix (the free Inkling id carries one)."""
    return model.split(":")[0]


def _think_id(model: str) -> int:
    """The token that ends the reasoning: `</think>`, or for Inkling the one that opens its text channel."""
    if model.startswith(INKLING):
        return Inkling(model).text_id
    (token,) = get_tokenizer(model).encode("</think>", add_special_tokens=False)
    return token


def _skip_constant_steps() -> None:
    """Patch `train` so a step whose groups all have one reward skips forward/backward and the optimizer step; its
    checkpoint is still saved on schedule, and rollouts continue from the unchanged weights."""
    batch = {}
    train_step = train.do_train_step_and_get_sampling_client
    signature = inspect.signature(train_step)

    def remove_constant(groups):
        rewards = [group.get_total_rewards() for group in groups]
        constant = [len(set(group_rewards)) == 1 for group_rewards in rewards]
        batch.update(all_constant=all(constant))
        batch["metrics"] = {"constant/reward_all": statistics.mean(r for group_rewards in rewards for r in group_rewards),
                            "constant/groups_constant": sum(constant), "constant/groups_trained": len(groups) - sum(constant),
                            "constant/step_skipped": float(all(constant))}
        return data_processing.remove_constant_reward_groups(groups)

    async def step_unless_constant(*args, **kwargs):
        if not batch.pop("all_constant", False):
            sampling_client, metrics = await train_step(*args, **kwargs)
            return sampling_client, metrics | batch.pop("metrics", {})
        bound = signature.bind(*args, **kwargs).arguments
        sampling_client, metrics = await train.save_checkpoint_and_get_sampling_client(
            bound["training_client"], bound["checkpoint_mgr"], bound["i_batch"] + 1, cost_tracker=bound.get("cost_tracker"))
        return sampling_client, metrics | batch.pop("metrics")

    train.remove_constant_reward_groups = remove_constant
    train.do_train_step_and_get_sampling_client = step_unless_constant


async def _kl_penalty(data_D: list[tinker.Datum], base_client, coef: float, discount: float, *, think_id: int):
    """The cookbook's `incorporate_kl_penalty` (same effect on `data_D`, same base scoring calls), plus `_kl_split`'s
    metrics. Replaces the name in `train`, which calls it only when kl_penalty_coef > 0: no-KL runs log none of this."""
    reward_adv = [d.loss_fn_inputs["advantages"].to_torch() for d in data_D]
    metrics, usage = await incorporate_kl_penalty(data_D, base_client, coef, discount)
    return metrics | _kl_split(data_D, reward_adv, metrics["kl_policy_base"], coef, discount, think_id), usage


def _kl_split(data_D: Sequence[tinker.Datum], reward_adv: Sequence[torch.Tensor], mean_ratio: float, coef: float,
              discount: float, think_id: int) -> dict[str, float]:
    """Size of the KL penalty against the reward, over the action tokens of one step's datums (one per rollout).

    `data_D` after the penalty was added, `reward_adv` their advantages before it, `mean_ratio` the batch mean
    log-ratio (`kl_policy_base`). A datum's reasoning tokens are its action tokens up to and including its last
    `</think>` (all of them when it has none), its answer tokens the rest; a two-turn datum (KeyEnv) therefore counts
    its first turn as reasoning. Log-ratios (sampled minus base log-prob, nats) are recovered from the penalty, exact
    to about 1e-7 / coef per token. A key whose tokens are absent from the step is omitted.

        kl/adv_abs[_reasoning|_answer]     mean |KL advantage| per token: all, reasoning, answer
        kl/reward_adv_abs                  mean |reward advantage| per token
        kl/logratio_{reasoning,answer}     mean log-ratio per token
        kl/logratio_sum_{reasoning,answer} mean over rollouts of the summed log-ratio (nats per rollout)
        kl/no_think_close                  share of rollouts whose action has no `</think>`
    """
    kl_adv, ratio, reward, reasoning, answer, unclosed = [], [], [], [], [], 0
    for datum, before in zip(data_D, reward_adv, strict=True):
        mask = datum.loss_fn_inputs["mask"].to_torch() > 0
        kl = (datum.loss_fn_inputs["advantages"].to_torch() - before).double()
        undiscounted = kl - discount * torch.cat([kl[1:], kl.new_zeros(1)])
        closes = ((datum.loss_fn_inputs["target_tokens"].to_torch() == think_id) & mask).nonzero()
        end = int(closes[-1]) + 1 if len(closes) else len(mask)
        thinking = mask & (torch.arange(len(mask)) < end)
        unclosed += not len(closes)
        kl_adv.append(kl[mask]), ratio.append(mean_ratio - undiscounted[mask] / coef), reward.append(before[mask])
        reasoning.append(thinking[mask]), answer.append(~thinking[mask])
    kl_adv, ratio, reward, reasoning, answer = map(torch.cat, (kl_adv, ratio, reward, reasoning, answer))
    n = len(data_D)
    out = {"kl/adv_abs": kl_adv.abs().mean(), "kl/reward_adv_abs": reward.abs().mean(), "kl/no_think_close": unclosed / n}
    for name, part in (("reasoning", reasoning), ("answer", answer)):
        if part.any():
            out |= {f"kl/adv_abs_{name}": kl_adv[part].abs().mean(), f"kl/logratio_{name}": ratio[part].mean(),
                    f"kl/logratio_sum_{name}": ratio[part].sum() / n}
    return {k: float(v) for k, v in out.items()}


if __name__ == "__main__":
    main()
