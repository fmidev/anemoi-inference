# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import json
from datetime import datetime
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.runners import create_runner
from anemoi.inference.runners.latent_forecast import LatentCheckpoint
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing import files_for_tests


class CaptureOutput:
    def __init__(self):
        self.states = []

    def open(self, state):
        pass

    def write_initial_state(self, state):
        pass

    def write_state(self, state):
        self.states.append(state)

    def close(self):
        pass


class ToyCodec(torch.nn.Module):
    """A deliberately imperfect codec with a known autoregressive error."""

    step = timedelta(hours=6)

    def __init__(self, metadata):
        super().__init__()
        self.metadata = metadata
        self.encodings = []
        self.conditions = []
        self.decodes = 0
        self.static_calls = 0
        self.inputs = metadata.prognostic_input_mask
        self.outputs = metadata.prognostic_output_mask
        self.forcing = metadata.variable_to_input_tensor_index["insolation"]
        self.land = metadata.variable_to_input_tensor_index["lsm"]

    def encode_snapshot(self, x, index, *, batch_size):
        assert index == 0 and batch_size == 1
        self.encodings.append(x["data"].clone())
        return x["data"][0, 0, 0, :, self.inputs], None

    def static_condition(self, x, *, batch_size):
        self.static_calls += 1
        self.land_value = x["data"][0, 0, 0, :, self.land].clone()
        return self.land_value

    def condition(self, x, index, *, batch_size, static):
        torch.testing.assert_close(x["data"][0, 0, 0, :, self.land], static)
        self.conditions.append(x["data"][0, 0, 0, :, self.forcing].clone())
        return self.conditions[-1][:, None]

    def advance(self, current, condition, *, batch_size, shard_sizes_hidden, step):
        assert step == self.step
        return current + condition

    def decode_snapshot(self, current, x, index, **kwargs):
        self.decodes += 1
        result = current.new_zeros(1, 1, 1, current.shape[0], len(self.metadata.output_tensor_index_to_variable))
        result[0, 0, 0, :, self.outputs] = current + 2
        return {"data": result}


def make_runner(tmp_path, rollout="latent", leads=None, **overrides):
    # Start from the maintained named-dataset checkpoint fixture, including its variable metadata.
    raw = json.loads(Path(files_for_tests("unit/checkpoints/multi-single.json")).read_text())
    raw["dataset"]["data"]["shape"][-1] = 4
    raw["metadata_inference"]["task"] = "latent-forecast"
    path = tmp_path / "latent.json"
    path.write_text(json.dumps(raw))
    options = {"rollout": rollout}
    if leads is not None:
        options["output_lead_times"] = leads
    config = RunConfiguration(
        **dict(
            checkpoint=str(path.with_suffix(".ckpt")),
            runner={"latent-forecast": options},
            input="dummy",
            output="none",
            device="cpu",
            precision="32",
            date="2023-07-01T00:00:00",
            lead_time="18h",
            write_initial_state=False,
        )
        | overrides
    )
    runner = create_runner(config)
    metadata = runner.checkpoint.multi_dataset_metadata["data"]
    core = ToyCodec(metadata)
    model = torch.nn.Module()
    model.model = core
    model.pre_processors = {"data": lambda value, in_place: value * 2}
    model.post_processors = {"data": lambda value, in_place: value / 2}
    runner.model = model
    output = CaptureOutput()
    runner.outputs = {"data": output}
    return runner, core, output


@fake_checkpoints
def test_rollout_modes_and_sparse_decoding(tmp_path):
    latent, a, out_a = make_runner(tmp_path, "latent", [6, "18h"])
    latent.execute()
    physical, b, out_b = make_runner(tmp_path, "physical", [6, "18h"])
    physical.execute()
    assert isinstance(latent.checkpoint, LatentCheckpoint)
    assert latent.checkpoint.multi_step_input == latent.checkpoint.multi_step_output == 1
    assert len(a.encodings) == 1 and len(b.encodings) == 3
    assert a.decodes == 2 and b.decodes == 3
    assert a.static_calls == b.static_calls == 1
    assert len(a.conditions) == len(b.conditions) == 3
    assert [s["step"] for s in out_a.states] == [timedelta(hours=6), timedelta(hours=18)]
    assert not torch.allclose(a.conditions[0], a.conditions[1])
    for index, condition in enumerate(a.conditions):
        torch.testing.assert_close(condition, b.conditions[index])
    name = a.metadata.output_tensor_index_to_variable[int(a.outputs[0])]
    np.testing.assert_allclose(out_a.states[0]["fields"][name], out_b.states[0]["fields"][name])
    np.testing.assert_allclose(out_b.states[1]["fields"][name] - out_a.states[1]["fields"][name], 2, atol=1e-6)
    # Verify decoded, postprocessed fields actually enter the next encoder call.
    initial = a.encodings[0][0, 0, 0, :, a.inputs]
    torch.testing.assert_close(b.encodings[1][0, 0, 0, :, b.inputs], initial + a.conditions[0][:, None] + 2)
    torch.testing.assert_close(b.encodings[2][0, 0, 0, :, b.inputs], initial + sum(a.conditions[:2])[:, None] + 4)


@fake_checkpoints
def test_reconstruction_output_at_zero(tmp_path):
    runner, core, output = make_runner(tmp_path, leads=["0h"])
    runner.execute()
    assert len(core.encodings) == core.decodes == 1
    assert core.conditions == []
    assert len(output.states) == 1 and output.states[0]["step"] == timedelta(0)


@pytest.mark.parametrize("leads", [[], ["3h"], ["24h"], ["-6h"], [6, "6h"]])
@fake_checkpoints
def test_invalid_output_leads(tmp_path, leads):
    with pytest.raises(ValueError):
        make_runner(tmp_path, leads=leads)


@fake_checkpoints
def test_bad_rollout_mode(tmp_path):
    with pytest.raises(ValueError, match="rollout"):
        make_runner(tmp_path, rollout="other")


@fake_checkpoints
def test_auto_runner_and_forcing_dates(tmp_path):
    runner, core, output = make_runner(tmp_path, leads=["18h"], runner="auto")
    handler = runner.tensor_handlers["data"]
    update = handler.add_dynamic_forcings_to_input_tensor
    seen = []

    def capture(tensor, state, dates, check):
        seen.append((state["date"], state["step"], dates))
        return update(tensor, state, dates, check)

    handler.add_dynamic_forcings_to_input_tensor = capture
    runner.execute()
    start = datetime(2023, 7, 1)
    assert seen == [(start + i * core.step, i * core.step, [start + (i + 1) * core.step]) for i in range(3)]
    assert core.decodes == len(output.states) == 3


@fake_checkpoints
def test_reconstruction_rejects_duplicate_initial_analysis(tmp_path):
    with pytest.raises(ValueError, match="write_initial_state"):
        make_runner(tmp_path, leads=[0], write_initial_state=True)


@fake_checkpoints
def test_nonintegral_horizon(tmp_path):
    with pytest.raises(ValueError, match="lead_time"):
        make_runner(tmp_path, lead_time="20h")


@fake_checkpoints
def test_encoder_export_reads_analysis_without_training_future_dates(tmp_path):
    from anemoi.inference.config.encode import EncodeConfiguration
    from anemoi.inference.latent import LatentEncoder
    from anemoi.inference.testing import float_hash

    runner, core, _ = make_runner(tmp_path)
    export = LatentEncoder(
        EncodeConfiguration(
            checkpoint=runner.config.checkpoint,
            input="dummy",
            device="cpu",
            precision="32",
            start="2023-07-01",
            end="2023-07-01",
            store=tmp_path / "latents.zarr",
        )
    )
    export.model = runner.model
    assert export.checkpoint.multi_dataset_metadata["data"].lagged == [timedelta(0)]
    values = export.encode(datetime(2023, 7, 1))
    mapping = core.metadata.variable_to_input_tensor_index
    first = next(name for name, index in mapping.items() if index == core.inputs[0])
    np.testing.assert_allclose(values[0], 2 * float_hash(first, datetime(2023, 7, 1)))


@fake_checkpoints
def test_physical_midprocessor_changes_feedback(tmp_path):
    from types import SimpleNamespace

    runner, core, output = make_runner(tmp_path, rollout="physical", leads=["18h"])
    first_name = core.metadata.output_tensor_index_to_variable[int(core.outputs[0])]

    def add_correction(state):
        state["fields"][first_name] += 5
        return state

    runner.mid_processors["data"] = [SimpleNamespace(process=add_correction)]
    runner.execute()
    initial = core.encodings[0][0, 0, 0, :, core.inputs[0]]
    expected_next = initial + core.conditions[0] + 2 + 10
    torch.testing.assert_close(core.encodings[1][0, 0, 0, :, core.inputs[0]], expected_next)
    assert len(output.states) == 1


@fake_checkpoints
def test_processor_timestep_mismatch(tmp_path):
    runner, core, _ = make_runner(tmp_path)
    core.step = timedelta(hours=3)
    with pytest.raises(ValueError, match="timestep"):
        runner.execute()
