# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from anemoi.inference.config.encode import EncodeConfiguration
from anemoi.inference.latent import LatentEncoder
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing import float_hash
from pydantic import ValidationError


@pytest.mark.parametrize(
    "overrides",
    [
        {"frequency": "0h"},
        {"frequency": "-3h"},
        {"end": "2022-01-01"},
        {"end": "2023-01-01T04:00:00"},
        {"mid_processors": ["test"]},
        {"statistics_start": "2024-01-01"},
        {"grid_chunk_size": 0},
    ],
)
def test_invalid_export_configuration(overrides):
    config = dict(checkpoint="model.ckpt", start="2023-01-01", end="2023-01-01T06:00:00", store="latents.zarr")
    with pytest.raises((ValidationError, ValueError)):
        EncodeConfiguration(**{**config, **overrides})


def test_encode_preserves_order_preprocessing_and_current_time():
    runner = object.__new__(LatentEncoder)
    runner.device = "cpu"
    dates = []

    def state(*, dates):
        return {"date": dates[-1], "fields": {"t": np.array([[3.0, 4.0]])}}

    runner.prognostics_inputs = {"data": SimpleNamespace(create_input_state=state)}
    runner.constant_forcings_inputs = {"data": SimpleNamespace(create_input_state=lambda **_: {"fields": {}})}
    runner.dynamic_forcings_inputs = runner.constant_forcings_inputs

    def prepare(state):
        dates.append(state["date"])
        return np.array([[[3.0, 4.0], [30.0, 40.0]]], dtype=np.float32)

    runner.tensor_handlers = {"data": SimpleNamespace(prepare_input_tensor=prepare)}
    runner._checkpoint = SimpleNamespace(multi_dataset_metadata={"data": SimpleNamespace(lagged=[timedelta(0)])})

    def encode(x, time_index, *, batch_size):
        assert batch_size == 1
        assert time_index == 0
        np.testing.assert_array_equal(x["data"].numpy(), [[[[[6.0, 60.0], [8.0, 80.0]]]]])
        return x["data"][0, 0, 0], None

    runner.model = SimpleNamespace(
        pre_processors={"data": lambda x, in_place: x * 2},
        model=SimpleNamespace(encode_snapshot=encode, advance_latent=Mock(side_effect=AssertionError)),
    )
    result = runner.encode(datetime(2023, 1, 1))
    np.testing.assert_array_equal(result, [[6, 8], [60, 80]])
    assert dates == [datetime(2023, 1, 1)]
    runner.model.model.advance_latent.assert_not_called()


@fake_checkpoints
def test_export_with_standard_inputs_and_resume(tmp_path):
    from anemoi.datasets import open_dataset

    config = EncodeConfiguration(
        checkpoint="unit/checkpoints/simple.ckpt",
        start="2023-01-01T00:00:00",
        end="2023-01-01T06:00:00",
        frequency="3h",
        store=tmp_path / "latents.zarr",
        device="cpu",
        precision="32",
        input="dummy",
    )
    runner = LatentEncoder(config)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"test checkpoint identity")
    runner.checkpoint.path = str(checkpoint)
    runner.model = torch.nn.Module()

    class Core(torch.nn.Module):
        _graph_name_hidden = "hidden"
        node_attributes = SimpleNamespace(get_coordinates=lambda name: torch.zeros(2, 2))

        def encode_snapshot(self, x, index, *, batch_size):
            assert x["data"].shape[0:3] == (1, 2, 1)
            return x["data"][0, index, 0, :2, :2], None

    runner.model.model = Core()
    runner.model.pre_processors = {"data": lambda x, in_place: x}
    runner.execute()
    result = open_dataset(str(config.store))
    assert result.shape == (3, 2, 1, 2)
    mapping = runner.checkpoint.multi_dataset_metadata["data"].variable_to_input_tensor_index
    names = sorted(mapping, key=mapping.get)[:2]
    expected = np.array(
        [[[float_hash(name, date.astype("datetime64[us]").item())] * 2 for name in names] for date in result.dates],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(result[:, :, 0, :], expected)
    # A resumed export may encode the first date to check dimensions, but skips others.
    runner.export_config = config.model_copy(update={"resume": True})
    original = runner.encode
    runner.encode = Mock(wraps=original)
    runner.execute()
    runner.encode.assert_called_once()
