"""Model architectures and the registry that builds them from a config."""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor, nn

from vortexnet.config.schema import ModelConfig

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}

ModelFactory = Callable[[ModelConfig, int, int], nn.Module]
MODELS: dict[str, ModelFactory] = {}


def register_model(name: str) -> Callable[[ModelFactory], ModelFactory]:
    """Class decorator that makes an architecture selectable as ``model.type`` in a config."""

    def decorator(factory: ModelFactory) -> ModelFactory:
        if name in MODELS:
            raise ValueError(f"model {name!r} is already registered")
        MODELS[name] = factory
        return factory

    return decorator


@register_model("mlp")
class MLP(nn.Module):
    """Fully connected network with a linear output layer (no output activation)."""

    def __init__(self, config: ModelConfig, n_in: int, n_out: int) -> None:
        super().__init__()
        activation = ACTIVATIONS[config.activation]
        layers: list[nn.Module] = []
        width = n_in
        for hidden in config.hidden:
            layers += [nn.Linear(width, hidden), activation()]
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            width = hidden
        layers.append(nn.Linear(width, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def build_model(config: ModelConfig, n_in: int, n_out: int) -> nn.Module:
    """Instantiate the architecture named by ``config.type``."""
    if config.type not in MODELS:
        raise KeyError(f"unknown model type {config.type!r}; registered: {sorted(MODELS)}")
    return MODELS[config.type](config, n_in, n_out)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
