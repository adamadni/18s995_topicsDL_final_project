"""Custom optimizers for controlled SDPA dynamics ablations.

Supports:
- ``adamw``: PyTorch decoupled AdamW with standard 2D/1D weight-decay grouping
- ``sgd``: PyTorch SGD with momentum and 2D/1D weight-decay grouping
- ``muon``: Genuine Newton-Schulz orthogonalized momentum updates for 2D hidden
  matrices + auxiliary decoupled AdamW for 1D, embedding, and lm_head parameters
- ``adamh``: Genuine Hyperball Adam (Frobenius-sphere tangent projection + retraction
  with zero weight decay on 2D hidden matrices, matching Marin Delphi's AdamH) +
  auxiliary decoupled AdamW for 1D, embedding, and lm_head parameters.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn as nn
from torch import Tensor


def _partition_parameters(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Partition unique trainable parameters into hidden_2d, embed_head, and other_1d."""
    embed_ids: set[int] = set()
    for mod_name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                embed_ids.add(id(p))
        lower_name = mod_name.lower()
        if any(tok in lower_name for tok in ("lm_head", "embed", "wte", "wpe")):
            for p in module.parameters(recurse=False):
                embed_ids.add(id(p))

    seen: set[int] = set()
    hidden_2d: list[nn.Parameter] = []
    embed_head: list[nn.Parameter] = []
    other_1d: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)

        lower_name = name.lower()
        if pid in embed_ids or any(tok in lower_name for tok in ("lm_head", "embed", "wte", "wpe")):
            embed_head.append(p)
        elif p.ndim == 2:
            hidden_2d.append(p)
        else:
            other_1d.append(p)

    return {
        "hidden_2d": hidden_2d,
        "embed_head": embed_head,
        "other_1d": other_1d,
    }


@torch.no_grad()
def zeropower_via_newtonschulz5(
    g: Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> Tensor:
    """Compute approximate polar factor / orthogonalization of 2D matrix g via quintic NS."""
    if g.ndim != 2:
        raise ValueError(f"Expected 2D tensor for Newton-Schulz, got shape {tuple(g.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    norm = x.norm()
    if not torch.isfinite(norm):
        raise ValueError("Input tensor to zeropower_via_newtonschulz5 contains non-finite values.")
    if norm <= eps:
        return torch.zeros_like(g)

    transposed = False
    if x.size(0) > x.size(1):
        x = x.T
        transposed = True

    x = x / (norm + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    return x.to(g.dtype)


def _adamw_param_step(
    p: Tensor,
    grad: Tensor,
    state: dict[str, Any],
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> None:
    """In-place decoupled AdamW update for a single parameter."""
    if "step" not in state:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

    state["step"] += 1
    step = state["step"]
    beta1, beta2 = betas
    exp_avg: Tensor = state["exp_avg"]
    exp_avg_sq: Tensor = state["exp_avg_sq"]

    grad_f = grad.float()
    exp_avg.mul_(beta1).add_(grad_f, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad_f, grad_f, value=1.0 - beta2)

    bias_corr1 = 1.0 - beta1**step
    bias_corr2 = 1.0 - beta2**step
    denom = (exp_avg_sq.sqrt() / (bias_corr2**0.5)).add_(eps)
    step_size = lr / bias_corr1

    if weight_decay != 0.0:
        p.mul_(1.0 - lr * weight_decay)
    p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)


class Muon(torch.optim.Optimizer):
    """Muon optimizer: Newton-Schulz orthogonalized momentum for 2D hidden matrices + AdamW."""

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        lr: float = 1e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            use_muon=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_muon = bool(group.get("use_muon", False))

            if use_muon:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    buf: Tensor = state["momentum_buffer"]
                    grad_f = grad.float()
                    buf.mul_(momentum).add_(grad_f)
                    update_g = grad_f.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(update_g, steps=ns_steps)
                    aspect_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(p.dtype), alpha=-lr * aspect_scale)
            else:
                betas = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    _adamw_param_step(p, p.grad, self.state[p], lr, betas, eps, wd)

        return loss


class AdamH(torch.optim.Optimizer):
    """Hyperball Adam (AdamH): Frobenius-sphere projected Adam on 2D hidden matrices + AdamW.

    Matches Marin Delphi's Hyperball design:
    - 2D hidden matrices evolve on their initial Frobenius sphere ``||W||_F = r_0`` via
      tangent-space projection, normalized angular step, and exact sphere retraction,
      with ``weight_decay = 0.0`` strictly enforced.
    - Non-hidden parameters (embeddings, lm_head, 1D norms/biases) use decoupled AdamW.
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_hyperball=False,
        )
        super().__init__(params, defaults)

        # Enforce zero weight decay and record initial Frobenius radii for Hyperball groups
        for group in self.param_groups:
            if group.get("use_hyperball", False):
                group["weight_decay"] = 0.0
                for p in group["params"]:
                    r0 = max(float(p.detach().float().norm().item()), float(group["eps"]))
                    self.state[p]["radius"] = r0

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            betas = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            use_hyperball = bool(group.get("use_hyperball", False))

            if use_hyperball:
                beta1, beta2 = betas
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "radius" not in state:
                        state["radius"] = max(float(p.detach().float().norm().item()), eps)
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    step = state["step"]
                    r0: float = state["radius"]
                    exp_avg: Tensor = state["exp_avg"]
                    exp_avg_sq: Tensor = state["exp_avg_sq"]

                    grad_f = p.grad.float()
                    exp_avg.mul_(beta1).add_(grad_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_f, grad_f, value=1.0 - beta2)

                    m_hat = exp_avg / (1.0 - beta1**step)
                    v_hat = exp_avg_sq / (1.0 - beta2**step)
                    u = m_hat / (v_hat.sqrt() + eps)

                    w_f = p.detach().float()
                    w_norm = w_f.norm()
                    if w_norm <= eps:
                        continue
                    w_hat = w_f / w_norm

                    # Project Adam direction onto tangent space T_W S(r0)
                    u_tan = u - torch.sum(u * w_hat) * w_hat
                    u_tan_norm = u_tan.norm()

                    if lr == 0.0:
                        continue
                    if u_tan_norm > eps:
                        w_new = w_f - (lr * r0) * (u_tan / u_tan_norm)
                        w_proj = w_new * (r0 / w_new.norm().clamp_min(1e-30))
                        p.copy_(w_proj.to(p.dtype))
                    else:
                        p.copy_((w_hat * r0).to(p.dtype))
            else:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    _adamw_param_step(p, p.grad, self.state[p], lr, betas, eps, wd)

        return loss


def build_optimizer(
    model: nn.Module,
    name: str,
    lr: float,
    weight_decay: float = 0.01,
    **kwargs: Any,
) -> torch.optim.Optimizer:
    """Construct an optimizer for ``model`` by name (adamw, sgd, muon, adamh)."""
    opt_name = name.lower().strip()
    parts = _partition_parameters(model)
    hidden_2d = parts["hidden_2d"]
    embed_head = parts["embed_head"]
    other_1d = parts["other_1d"]

    if opt_name == "adamw":
        betas = kwargs.pop("betas", (0.9, 0.95))
        eps = kwargs.pop("eps", 1e-8)
        groups = []
        decay_params = hidden_2d + embed_head
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": weight_decay})
        if other_1d:
            groups.append({"params": other_1d, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, **kwargs)

    if opt_name == "sgd":
        momentum = kwargs.pop("momentum", 0.9)
        nesterov = kwargs.pop("nesterov", False)
        groups = []
        decay_params = hidden_2d + embed_head
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": weight_decay})
        if other_1d:
            groups.append({"params": other_1d, "weight_decay": 0.0})
        return torch.optim.SGD(
            groups, lr=lr, momentum=momentum, nesterov=nesterov, **kwargs
        )

    if opt_name == "muon":
        adamw_lr = float(kwargs.pop("adamw_lr", lr))
        momentum = float(kwargs.pop("momentum", 0.95))
        nesterov = bool(kwargs.pop("nesterov", True))
        ns_steps = int(kwargs.pop("ns_steps", 5))
        betas = kwargs.pop("betas", (0.9, 0.95))
        eps = float(kwargs.pop("eps", 1e-8))
        groups = []
        if hidden_2d:
            groups.append(
                {
                    "params": hidden_2d,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "use_muon": True,
                }
            )
        if embed_head:
            groups.append(
                {
                    "params": embed_head,
                    "lr": adamw_lr,
                    "weight_decay": weight_decay,
                    "use_muon": False,
                }
            )
        if other_1d:
            groups.append(
                {
                    "params": other_1d,
                    "lr": adamw_lr,
                    "weight_decay": 0.0,
                    "use_muon": False,
                }
            )
        return Muon(
            groups,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )

    if opt_name == "adamh":
        adamw_lr = float(kwargs.pop("adamw_lr", lr))
        betas = kwargs.pop("betas", (0.9, 0.95))
        eps = float(kwargs.pop("eps", 1e-8))
        groups = []
        if hidden_2d:
            groups.append(
                {
                    "params": hidden_2d,
                    "lr": lr,
                    "weight_decay": 0.0,
                    "use_hyperball": True,
                }
            )
        if embed_head:
            groups.append(
                {
                    "params": embed_head,
                    "lr": adamw_lr,
                    "weight_decay": weight_decay,
                    "use_hyperball": False,
                }
            )
        if other_1d:
            groups.append(
                {
                    "params": other_1d,
                    "lr": adamw_lr,
                    "weight_decay": 0.0,
                    "use_hyperball": False,
                }
            )
        return AdamH(
            groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    raise ValueError(
        f"Unknown optimizer '{name}'. Expected one of: adamw, sgd, muon, adamh."
    )
