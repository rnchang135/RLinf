# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.config import validate_cfg
from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
from rlinf.workers.actor import fsdp_actor_worker as actor


@pytest.fixture
def cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "runner": {"task_type": "embodied"},
            "actor": {"model": {"model_type": "openpi", "action_dim": 7}},
            "env": {
                "train": {
                    "max_episode_steps": 20,
                    "rollout_epoch": 1,
                    "auto_reset": False,
                    "ignore_terminations": False,
                }
            },
            "algorithm": {
                "adv_type": "grpo",
                "loss_type": "actor",
                "reward_type": "chunk_level",
                "logprob_type": "action_level",
                "chunk_decay_eta": 0.8,
                "entropy_bonus": 0,
                "clip_ratio_high": 0.2,
                "clip_ratio_low": 0.2,
                "filter_rewards": True,
                "group_size": 8,
                "rewards_lower_bound": 0.1,
                "rewards_upper_bound": 0.9,
            },
        }
    )


def _batch(ratios: torch.Tensor, width: int = 7) -> dict:
    """Construct token densities whose action-level ratios equal ratios."""
    new = (ratios.log() / width).unsqueeze(-1).repeat(1, 1, width)
    b = ratios.shape[0]
    return {
        "task_type": "embodied",
        "loss_type": "actor",
        "adv_type": "grpo",
        "reward_type": "chunk_level",
        "logprob_type": "action_level",
        "single_action_dim": width,
        "logprobs": new.requires_grad_(),
        "old_logprobs": torch.zeros_like(new),
        "advantages": torch.ones(b, 1),
        "loss_mask": torch.ones(b, 1, dtype=torch.bool),
        "loss_mask_sum": torch.full((b, 1), 20),
        "max_episode_steps": 20,
        "clip_ratio_low": 0.2,
        "clip_ratio_high": 0.2,
    }


@pytest.mark.parametrize("mode", ["chunk_level", "action_level", "ppo"])
def test_g0_legacy_snapshots(mode: str) -> None:
    """Fixed CPU results captured before the change on 1fbd692a."""
    data = _batch(torch.tensor([[2, 0.5], [0.5, 0.5], [1, 1], [1, 1]]), width=1)
    data.update(
        logprob_type="action_level" if mode == "action_level" else "chunk_level",
        advantages=torch.tensor([1.0, -2.0, 0.0, 1.0]),
        loss_mask=torch.tensor([True, True, False, True]),
        loss_mask_sum=torch.tensor([10, 20, 10, 20]),
    )
    if mode == "ppo":
        values = torch.arange(4.0, requires_grad=True)
        data.update(
            loss_type="actor_critic",
            adv_type="gae",
            values=values,
            prev_values=values.detach(),
            returns=torch.tensor([0.5, 1, 2, 2.5]),
            value_clip=0.2,
            huber_delta=1.0,
        )
    expected = {
        "actor/approx_kl": 0.46209812,
        "actor/ratio": 0.75,
        "actor/ratio_abs": 0.25,
        "actor/clip_fraction": 1 / 3,
        "actor/clipped_ratio": 14 / 15,
        "actor/dual_cliped_ratio": 0,
        "actor/policy_loss": -0.35,
        "actor/policy_loss_abs": 1.15,
    }
    grad = [-0.5, -0.5, 0, 0, 0, 0, -0.25, -0.25]
    if mode == "action_level":
        expected.update(
            {
                "actor/ratio": 11 / 6,
                "actor/ratio_abs": 5 / 6,
                "actor/clip_fraction": 1,
                "actor/clipped_ratio": 28 / 15,
                "actor/policy_loss": -0.275,
                "actor/policy_loss_abs": 1.075,
            }
        )
        grad = [0.0, -0.125, 0, 0, 0, 0, -0.125, -0.125]
    if mode == "ppo":
        expected.update(
            {
                "critic/value_loss": 0.09375,
                "critic/value_clip_ratio": 0,
                "critic/explained_variance": 10 / 13,
            }
        )
    loss, metrics = policy_loss(**data)
    loss.backward()
    assert loss.item() == pytest.approx(
        -0.25625 if mode == "ppo" else expected["actor/policy_loss"]
    )
    assert metrics == pytest.approx(expected)
    assert data["logprobs"].grad.flatten().tolist() == grad
    if mode == "ppo":
        assert values.grad.tolist() == [-0.25, 0, 0, 0.125]
    disabled, disabled_metrics = policy_loss(**data, chunk_decay_eta=None)
    assert torch.equal(loss, disabled)
    assert metrics == disabled_metrics


@pytest.mark.parametrize(
    "eta,numerators", [(1.0, [1] * 5), (0.8, [625, 500, 400, 320, 256])]
)
def test_g1_g2_weighted_clipped_loss_and_gradient(
    eta: float, numerators: list[int]
) -> None:
    # Positive and negative advantages clip in opposite directions.
    ratios = torch.tensor([[2.0, 0.5, 1, 1, 1], [0.5, 2, 1, 1, 1], [1] * 5, [4] * 5])
    data = _batch(ratios)
    data["advantages"] = torch.tensor([[1.0], [-2.0], [0.0], [3.0]])
    data["loss_mask"][-1] = False
    data["loss_mask_sum"][0] = 10
    loss, metrics = policy_loss(**data, chunk_decay_eta=eta)
    loss.backward()
    w = torch.tensor(numerators) / sum(numerators)
    positive = -torch.tensor([1.2, 0.5, 1, 1, 1]) @ w
    negative = 2 * torch.tensor([0.8, 2, 1, 1, 1]) @ w
    assert loss.shape == ()
    assert loss.item() == pytest.approx(((2 * positive + negative) / 4).item())
    grad = torch.tensor(
        [[0.0, -0.25, -0.5, -0.5, -0.5], [0, 1, 0.5, 0.5, 0.5], [0] * 5, [0] * 5]
    )
    torch.testing.assert_close(
        data["logprobs"].grad, (grad * w).unsqueeze(-1).expand(-1, -1, 7)
    )
    assert metrics["actor/policy_loss"] == loss.item()
    assert metrics["actor/policy_loss_abs"] == pytest.approx(
        ((-2 * positive + negative) / 4).item()
    )
    assert metrics["actor/ratio"] == pytest.approx(16 / 15)
    assert metrics["actor/ratio_abs"] == pytest.approx(3 / 15)
    assert metrics["actor/clipped_ratio"] == pytest.approx(1)
    assert metrics["actor/clip_fraction"] == pytest.approx(2 / 15)
    assert metrics["actor/approx_kl"] == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("eta", [1.0, 0.8])
def test_g1_single_action(eta: float) -> None:
    data = _batch(torch.tensor([[0.5], [1.0]]))
    loss, metrics = policy_loss(**data, chunk_decay_eta=eta)
    loss.backward()
    assert loss.item() == pytest.approx(-0.75)
    assert metrics["actor/approx_kl"] == pytest.approx(math.log(2) / 2)
    torch.testing.assert_close(
        data["logprobs"].grad[:, 0, 0], torch.tensor([-0.25, -0.5])
    )


@pytest.mark.parametrize("eta", [1.0, 0.8])
def test_g2_identity_and_empty_batch(eta: float) -> None:
    data = _batch(torch.ones(8, 5))
    loss, stats = policy_loss(**data, chunk_decay_eta=eta)
    assert loss.item() == pytest.approx(-1)
    assert stats["actor/ratio"] == 1
    assert stats["actor/clip_fraction"] == 0
    data["loss_mask"].fill_(False)
    # Even finite, extremely large masked differences must not poison backward.
    data["old_logprobs"].fill_(-100)
    empty, stats = policy_loss(**data, chunk_decay_eta=eta)
    empty.backward()
    assert empty.item() == 0 and all(x == 0 for x in stats.values())
    assert torch.equal(data["logprobs"].grad, torch.zeros_like(data["logprobs"]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("old_logprobs", float("nan")),
        ("advantages", float("inf")),
        ("logprobs", float("-inf")),
        ("logprobs", 100.0),
    ],
)
def test_g2_nonfinite_errors(field: str, value: float) -> None:
    data = _batch(torch.ones(3, 5))
    data["loss_mask"][0] = math.isfinite(value)
    data[field].detach()[0] = value
    with pytest.raises(FloatingPointError, match="Non-finite"):
        policy_loss(**data, chunk_decay_eta=0.8)


@pytest.mark.parametrize("eta", [0, -1, 1.1, math.nan, math.inf, True, "0.8"])
def test_g3_invalid_eta(eta: object) -> None:
    with pytest.raises(ValueError, match="chunk_decay_eta"):
        policy_loss(**_batch(torch.ones(2, 5)), chunk_decay_eta=eta)


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_type", "reasoning"),
        ("adv_type", "gae"),
        ("loss_type", "actor_critic"),
        ("logprob_type", "chunk_level"),
        ("logprob_type", "token_level"),
        ("reward_type", "action_level"),
        ("max_episode_steps", None),
        ("loss_mask", None),
        ("loss_mask_sum", None),
        ("loss_mask", torch.ones(2, 5, dtype=torch.bool)),
        ("loss_mask_sum", torch.ones(2, 5)),
        ("loss_mask_sum", torch.tensor([[0], [20]])),
        ("loss_mask_sum", torch.tensor([[21], [20]])),
        ("loss_mask_sum", torch.tensor([[1.5], [20.0]])),
        ("loss_mask_sum", torch.tensor([[float("nan")], [20.0]])),
        ("loss_mask_sum", torch.tensor([[True], [True]])),
    ],
)
def test_g3_invalid_combinations(field: str, value: object) -> None:
    data = _batch(torch.ones(2, 5))
    data[field] = value
    with pytest.raises(ValueError, match="chunk_decay_eta"):
        policy_loss(**data, chunk_decay_eta=0.8)


@pytest.mark.parametrize("flag", ["auto_reset", "ignore_terminations"])
def test_g3_reject_non_t0_config(
    cfg: DictConfig, flag: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "rlinf.config.Cluster", lambda **kw: pytest.fail("unexpected cluster")
    )
    cfg.env.train[flag] = True
    with pytest.raises(ValueError, match="chunk_decay_eta"):
        validate_cfg(cfg)


def test_g4_uniform_matches_native_t0(cfg: DictConfig) -> None:
    # One mixed G8 group and one all-failure group. First success at action 7.
    dones = torch.zeros(5, 16, 5, dtype=torch.bool)
    rewards = torch.zeros(4, 16, 5)
    dones[2, 0, 1] = True
    rewards[1, 0, 1] = 1
    dones[-1, :, -1] = True
    rollout = actor.EmbodiedFSDPActor._process_received_rollout_batch(
        SimpleNamespace(cfg=cfg), {"dones": dones, "rewards": rewards}
    )
    assert rollout["loss_mask"][:, 0, 0].tolist() == [True, True, False, False]
    assert not rollout["loss_mask"][:, 8:].any()
    assert rollout["loss_mask_sum"][:, 0, 0].tolist() == [7] * 4
    assert (rollout["loss_mask_sum"][:, 8:] == 20).all()
    data = _batch(torch.linspace(0.5, 1.5, 64 * 5).reshape(64, 5))
    for key in ("loss_mask", "loss_mask_sum"):
        data[key] = rollout[key].reshape(-1, 1)
    result = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="grpo",
        group_size=8,
        reward_type="chunk_level",
        **rollout,
    )
    data["advantages"] = result["advantages"].reshape(-1, 1)
    legacy, before = policy_loss(**data)
    uniform, after = policy_loss(**data, chunk_decay_eta=1.0)
    old_grad = torch.autograd.grad(legacy, data["logprobs"])[0]
    new_grad = torch.autograd.grad(uniform, data["logprobs"])[0]
    torch.testing.assert_close(legacy, uniform, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(old_grad, new_grad, atol=1e-7, rtol=1e-6)
    for metric in ("ratio", "ratio_abs", "approx_kl", "clip_fraction", "clipped_ratio"):
        assert before["actor/" + metric] == pytest.approx(
            5 * after["actor/" + metric], abs=1e-6
        )


@pytest.mark.parametrize("eta", [1.0, 0.8])
def test_g5_two_rank_accumulation(
    cfg: DictConfig, eta: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real microbatch method with CPU tensors and no optimizer."""
    data = _batch(torch.linspace(0.6, 1.4, 128 * 5).reshape(128, 5))
    data["advantages"] = torch.linspace(-1, 1, 128).reshape(-1, 1)
    data["loss_mask"][:64] = False
    data["loss_mask"][64::3] = False
    data["loss_mask_sum"][::2] = 10
    reference, _ = policy_loss(**data, chunk_decay_eta=eta)
    expected = torch.autograd.grad(reference, data["logprobs"])[0]
    cfg.algorithm.chunk_decay_eta = eta
    platform = SimpleNamespace(current_device=lambda: "cpu")
    monkeypatch.setattr(actor, "Worker", SimpleNamespace(torch_platform=platform))
    cfg.fsdp_config = {"enable_gradient_accumulation": True}
    model = Mock(
        side_effect=lambda forward_inputs, **kwargs: {"logprobs": forward_inputs["new"]}
    )
    model.no_sync.return_value = nullcontext()
    worker = SimpleNamespace(
        cfg=cfg,
        device="cpu",
        gradient_accumulation=8,
        amp_context=nullcontext(),
        before_micro_batch=partial(
            FSDPStrategy.before_micro_batch, SimpleNamespace(cfg=cfg)
        ),
        grad_scaler=SimpleNamespace(scale=lambda x: x),
        model=model,
        enable_sft_co_train=False,
        optimizer_steps=0,
        critic_warmup_steps=0,
    )
    metrics = {}
    for rank in range(2):
        model.no_sync.reset_mock()
        for micro in range(8):
            start = rank * 64 + micro * 8
            rows = slice(start, start + 8)
            batch = {
                k: data[k][rows] for k in ("advantages", "loss_mask", "loss_mask_sum")
            }
            batch["prev_logprobs"] = data["old_logprobs"][rows]
            batch["forward_inputs"] = {"new": data["logprobs"][rows]}
            actor.EmbodiedFSDPActor.train_micro_batch(
                worker, batch, metrics, is_last=micro == 7
            )
            assert model.no_sync.call_count == min(micro + 1, 7)
    assert sum(metrics["actor/total_loss"]) / 2 == pytest.approx(
        reference.item(), abs=1e-7
    )
    torch.testing.assert_close(
        data["logprobs"].grad / 2, expected, atol=1e-7, rtol=1e-6
    )
