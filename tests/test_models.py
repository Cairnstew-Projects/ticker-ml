from __future__ import annotations

import pytest
import torch

from ticker_ml.models import MODEL_NAMES, build_model, parameter_count


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shape_and_finite(name: str) -> None:
    torch.manual_seed(0)
    model = build_model(name, window=12, features=3, hidden=8, filters=4, kernel=5)
    x = torch.randn(5, 12, 3)
    out = model(x)
    assert out.shape == (5,)
    assert torch.isfinite(out).all()
    assert parameter_count(model) > 0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_reject_bad_input_rank(name: str) -> None:
    model = build_model(name, window=12, features=3, hidden=8, filters=4, kernel=5)
    with pytest.raises(ValueError):
        model(torch.randn(5, 12))


def test_cnn_kernel_larger_than_window_preserves_length() -> None:
    model = build_model("cnn", window=5, features=2, filters=3, kernel=9)
    assert model(torch.randn(2, 5, 2)).shape == (2,)


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("transformer", window=10, features=1)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_dropout_is_supported_without_changing_parameter_count(name: str) -> None:
    plain = build_model(name, window=12, features=3, hidden=8, filters=4, kernel=5)
    dropped = build_model(name, window=12, features=3, hidden=8, filters=4, kernel=5, dropout=0.2)
    assert parameter_count(plain) == parameter_count(dropped)
    dropped.train()
    assert dropped(torch.randn(4, 12, 3)).shape == (4,)
    with pytest.raises(ValueError, match="dropout"):
        build_model(name, window=12, features=3, dropout=1.0)


def test_dropout_preserves_legacy_dense_state_dict_keys() -> None:
    model = build_model("dense", window=12, features=3, hidden=8, dropout=0.2)
    assert set(model.state_dict()) == {
        "net.1.weight",
        "net.1.bias",
        "net.3.weight",
        "net.3.bias",
    }
