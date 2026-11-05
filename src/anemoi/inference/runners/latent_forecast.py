# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

from collections.abc import Generator
from copy import deepcopy
from datetime import datetime
from datetime import timedelta
from functools import cached_property
from typing import Any
from typing import Literal

import numpy as np
from anemoi.utils.dates import frequency_to_timedelta

from ..checkpoint import Checkpoint
from ..config.run import RunConfiguration
from ..lazy import torch
from ..runner import RunnerClasses
from ..types import State
from . import runner_registry
from .default import DefaultRunner


class LatentCheckpoint(Checkpoint):
    """Present independent analysis inputs and one-step forecast outputs."""

    @cached_property
    def _raw_metadata(self) -> tuple[dict[str, Any], dict[str, Any]]:
        metadata, arrays = super()._raw_metadata
        metadata = deepcopy(metadata)
        inference = metadata.get("metadata_inference")
        if not inference or not inference.get("dataset_names"):
            return metadata, arrays
        for name in inference["dataset_names"]:
            timing = inference[name]["timesteps"]
            timing.update(
                input_relative_date_indices=[0],
                output_relative_date_indices=[1],
                input_offsets=["0h"],
                output_offsets=[timing["timestep"]],
                rollout_shift=timing["timestep"],
                advance_map={"inin": [], "outin": [[0, 0]]},
            )
        return metadata, arrays


@runner_registry.register("latent-forecast")
class LatentForecastRunner(DefaultRunner):
    """Forecast with persistent latent states or physical autoregression.

    Parameters
    ----------
    config : RunConfiguration
        Standard inference configuration.
    rollout : str, default "latent"
        ``latent`` retains the state between processor calls; ``physical``
        decodes and re-encodes each intermediate forecast.
    output_lead_times : list, optional
        Explicit output leads, each a multiple of the trained processor timestep.
        Integers denote hours. By default all positive processor steps are output.
    """

    def __init__(
        self,
        config: RunConfiguration,
        *,
        rollout: Literal["latent", "physical"] = "latent",
        output_lead_times: list[str | int | timedelta] | None = None,
    ) -> None:
        if rollout not in ("latent", "physical"):
            raise ValueError("rollout must be 'latent' or 'physical'.")
        self.rollout = rollout
        self.output_lead_times = output_lead_times
        super().__init__(config, classes=RunnerClasses(checkpoint=LatentCheckpoint))
        if not self.checkpoint.multi_dataset:
            raise ValueError("Latent forecasting requires named-dataset checkpoint metadata.")
        self._output_steps(frequency_to_timedelta(config.lead_time))
        if rollout == "latent" and any(self.mid_processors.values()):
            raise ValueError("Mid-processors that change physical state require rollout: physical.")
        if any(handler.boundary_forcings_providers for handler in self.tensor_handlers.values()):
            raise ValueError("Boundary forcing updates are not supported by this latent runner.")

    def _output_steps(self, horizon: timedelta) -> set[int]:
        step = self.checkpoint.timestep
        if step.total_seconds() <= 0 or horizon.total_seconds() < 0 or horizon % step:
            raise ValueError("lead_time must be a nonnegative multiple of the model timestep.")
        if self.output_lead_times is None:
            return set(range(1, horizon // step + 1))
        if not isinstance(self.output_lead_times, (list, tuple)) or not self.output_lead_times:
            raise ValueError("output_lead_times must be a nonempty list.")
        if any(isinstance(value, bool) for value in self.output_lead_times):
            raise ValueError("Output leads must be durations, not booleans.")
        leads = [frequency_to_timedelta(value) for value in self.output_lead_times]
        if len(set(leads)) != len(leads):
            raise ValueError("output_lead_times must not contain duplicates.")
        if any(lead.total_seconds() < 0 or lead > horizon or lead % step for lead in leads):
            raise ValueError("Output leads must be within lead_time and multiples of the model timestep.")
        if any(not lead for lead in leads) and self.write_initial_state:
            raise ValueError("Set write_initial_state: false to request a decoded reconstruction at lead 0.")
        return {lead // step for lead in leads}

    def _preprocess(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            name: self.model.pre_processors[name](value.unsqueeze(2), in_place=False) for name, value in tensors.items()
        }

    def _decode(
        self,
        current: torch.Tensor,
        target: dict[str, torch.Tensor],
        sizes: Any,
        states: dict[str, State],
        date: datetime,
        step: timedelta,
    ) -> tuple[dict[str, State], dict[str, torch.Tensor]]:
        decoded = self.model.model.decode_snapshot(
            current,
            target,
            0,
            batch_size=1,
            ensemble_size=1,
            shard_sizes_hidden=sizes,
            in_out_sharded={name: False for name in states},
        )
        physical = {}
        result = {}
        for name, value in decoded.items():
            value = self.model.post_processors[name](value, in_place=False).squeeze(2)
            physical[name] = value
            names = self.tensor_handlers[name].metadata.output_tensor_index_to_variable
            state = {
                **states[name],
                "date": date,
                "step": step,
                "previous_step": max(step * 0, step - self.checkpoint.timestep),
                "fields": {variable: value[0, 0, :, index].clone() for index, variable in names.items()},
            }
            if self.rollout == "physical":
                state, applied = self._apply_mid_processors(state, name)
                if applied:
                    indices = self.tensor_handlers[name].metadata.variable_to_output_tensor_index
                    for variable, field in state["fields"].items():
                        if variable in indices:
                            value[0, 0, :, indices[variable]] = torch.as_tensor(field, device=value.device)
            result[name] = state
        return result, physical

    def forecast(
        self,
        lead_time: str | int | timedelta,
        input_tensors_numpy: dict[str, np.ndarray],
        input_states: dict[str, State],
    ) -> Generator[dict[str, State], None, None]:
        core = self.model.model
        required = ("encode_snapshot", "static_condition", "condition", "advance", "decode_snapshot")
        if any(not callable(getattr(core, method, None)) for method in required):
            raise TypeError("The model must implement the latent encoder, conditioning, advance and decoder interface.")
        if len(getattr(self.model, "spatial_pre_processors", {})):
            raise ValueError("Latent forecasting does not yet support checkpoint spatial preprocessors.")
        step = self.checkpoint.timestep
        if core.step != step:
            raise ValueError("Checkpoint metadata timestep differs from the trained latent processor timestep.")
        horizon = frequency_to_timedelta(lead_time)
        output_steps = self._output_steps(horizon)
        if not output_steps:
            return
        starts = {state["date"] for state in input_states.values()}
        if len(starts) != 1:
            raise ValueError("All input datasets must have the same initial date.")
        start = starts.pop()
        tensors = {
            name: torch.as_tensor(np.swapaxes(value, -2, -1)[None], device=self.device).clone()
            for name, value in input_tensors_numpy.items()
        }
        states = {name: {**state, "date": start, "step": step * 0} for name, state in input_states.items()}
        self.model.eval()
        with (
            torch.inference_mode(),
            torch.autocast(device_type=self.device.type, dtype=self.autocast, enabled=self.autocast != torch.float32),
        ):
            initial = self._preprocess(tensors)
            current, sizes = core.encode_snapshot(initial, 0, batch_size=1)
            static = core.static_condition(initial, batch_size=1)
            if 0 in output_steps:
                decoded, _ = self._decode(current, initial, sizes, states, start, step * 0)
                yield decoded
            del initial
            for index in range(1, max(output_steps) + 1):
                date = start + index * step
                for name, handler in self.tensor_handlers.items():
                    check = np.zeros(tensors[name].shape[-1], dtype=bool)
                    tensors[name] = handler.add_dynamic_forcings_to_input_tensor(
                        tensors[name], states[name], [date], check
                    )
                target = self._preprocess(tensors)
                condition = core.condition(target, 0, batch_size=1, static=static)
                current = core.advance(current, condition, batch_size=1, shard_sizes_hidden=sizes, step=step)
                if self.rollout == "physical" or index in output_steps:
                    decoded, physical = self._decode(current, target, sizes, states, date, index * step)
                    if self.rollout == "physical" and index < max(output_steps):
                        for name, handler in self.tensor_handlers.items():
                            check = np.zeros(tensors[name].shape[-1], dtype=bool)
                            if name not in physical and len(handler.metadata.prognostic_input_mask):
                                raise ValueError(
                                    f"Physical rollout requires a decoder for prognostic dataset {name!r}."
                                )
                            tensors[name] = handler.copy_prognostic_fields_to_input_tensor(
                                tensors[name], physical.get(name), check
                            )
                        current, sizes = core.encode_snapshot(self._preprocess(tensors), 0, batch_size=1)
                    if index in output_steps:
                        yield decoded
                    del decoded, physical
                for name in states:
                    states[name] = {**states[name], "date": date, "step": index * step}
                del target, condition
