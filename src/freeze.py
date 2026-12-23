"""Freeze input embedding / output lm_head and keep the optimizer consistent."""

from __future__ import annotations


def freeze_model_embedding_and_head(model, *, emb: bool = False, head: bool = False):
    """Freeze input token embedding and/or output lm_head in place.

    Returns the fully-qualified names of the parameters marked frozen. The
    optimizer builder skips requires_grad=False parameters, while forward
    computation keeps using the original weights and values.
    """

    frozen = []
    for attr, enabled in (("emb", emb), ("head", head)):
        if not enabled:
            continue
        module = getattr(model, attr, None)
        if module is None:
            raise AttributeError(f"model has no {attr!r} module to freeze")
        for name, parameter in module.named_parameters():
            parameter.requires_grad_(False)
            frozen.append(f"{attr}.{name}")
    return frozen


def build_optimizer_param_groups(model, args):
    """Group trainable parameters and exclude frozen parameters.

    Frozen parameters (requires_grad=False) do not get Adam state or optimizer
    updates.  The weight-decay and 2x-w0 grouping matches configure_optimizers.
    """

    lr_decay = set()
    lr_1x = set()
    lr_2x = set()
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "att.w0" in n:
            lr_2x.add(n)
        elif (len(p.squeeze().shape) >= 2) and (args.weight_decay > 0) and (".weight" in n):
            lr_decay.add(n)
        else:
            lr_1x.add(n)

    lr_decay = sorted(lr_decay)
    lr_1x = sorted(lr_1x)
    lr_2x = sorted(lr_2x)
    param_dict = {n: p for n, p in model.named_parameters()}

    optim_groups = [
        {"params": [param_dict[n] for n in lr_1x], "weight_decay": 0.0, "my_lr_scale": 1.0},
        {"params": [param_dict[n] for n in lr_2x], "weight_decay": 0.0, "my_lr_scale": 2.0},
    ]
    if args.weight_decay > 0:
        optim_groups.append(
            {"params": [param_dict[n] for n in lr_decay], "weight_decay": args.weight_decay, "my_lr_scale": 1.0}
        )
    return optim_groups, lr_decay, lr_1x, lr_2x
