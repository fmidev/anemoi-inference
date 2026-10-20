# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Runner for fraction-conditioned multi-decoder temporal interpolators.

Runs a multi-dataset checkpoint trained with ``anemoi.training.tasks.TemporalInterpolator``:
every dataset receives the two bracketing states ``(t, t + window)`` as input, and the target
dataset's decoder (the interpolation head) is invoked once per requested time, conditioned on
the target time expressed as a fraction of the window plus the target-time forcings.

Two modes:

- **From analysis** (default): both bracketing states of every dataset are read with the
  runner's inputs (by default the datasets recorded in the checkpoint), window by window. This
  is the analog of training and validation.
- **Coupled** (``coupled: true``): the trunk dataset is forecast autoregressively, one window
  per forward, from the initial pair ``(t0 - window, t0)``; the head fills the times in between.
  Trunk stepping uses the dataset's TensorHandler exactly as ``Runner.forecast`` does.

Assumptions:

- The model's ``predict_step`` accepts a per-dataset batch dict and forwards the extra kwargs
  (``target_times``, ``fcstep``) to ``forward``.
- One ensemble member is generated per invocation (the noise injector draws a random member).
- The target-time forcings are computed (``ComputedForcings``) and passed to the model
  unnormalized. This is exact as long as every target forcing uses the "none" normalizer (the
  solar/time forcings do); the runner checks this against the training config.
"""

import datetime
import logging
from functools import cached_property
from typing import Any

import numpy as np
from anemoi.utils.dates import frequency_to_timedelta as to_timedelta
from anemoi.utils.timer import Timer

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.forcings import ComputedForcings
from anemoi.inference.lazy import torch
from anemoi.inference.metadata import Metadata
from anemoi.inference.runner import Runner
from anemoi.inference.runner import RunnerClasses
from anemoi.inference.types import State

from . import runner_registry
from .coupled_rollout import advance_trunk
from .coupled_rollout import head_columns
from .coupled_rollout import run_coupled_loop
from .coupled_rollout import window_fractions

LOG = logging.getLogger(__name__)


class MDTimeInterpolatorMetadata(Metadata):
    @cached_property
    def advance_map(self) -> dict[str, list[tuple[int, int]]]:
        """Rollout index mapping; a trunk dataset (no outputs in the interpolation task) forecasts one step."""
        if self.multi_step_output == 0:
            n = self.multi_step_input
            return {"outin": [(0, n - 1)], "inin": [(i, i - 1) for i in range(1, n)]}
        return super().advance_map


@runner_registry.register("md_time_interpolator")
class MDTimeInterpolatorRunner(Runner):
    """Inference for fraction-conditioned multi-decoder interpolators, from analysis or coupled."""

    def __init__(
        self,
        config: RunConfiguration,
        target_dataset: str | None = None,
        coupled: bool = False,
        write_window0: bool = False,
    ) -> None:
        """Parameters
        -------------
        config : RunConfiguration
            The run configuration. ``output_frequency`` sets the spacing of the interpolated
            output within each window (default 1h); ``lead_time`` must be a multiple of the window.
        target_dataset : str, optional
            Name of the fraction-conditioned dataset. Auto-detected from the checkpoint metadata
            (the dataset with a target_forcing contract) when not given.
        coupled : bool, optional
            Coupled (autoregressive) mode instead of the from-analysis mode.
        write_window0 : bool, optional
            In coupled mode, also write the window before the start date.
        """
        super().__init__(config, classes=RunnerClasses(metadata=MDTimeInterpolatorMetadata))
        self.coupled = bool(coupled)
        self.write_window0 = bool(write_window0)
        if self.write_window0 and not self.coupled:
            raise ValueError("write_window0 is only meaningful in coupled mode")

        raw_metadata, _ = self.checkpoint._raw_metadata
        inference_metadata = raw_metadata["metadata_inference"]

        if target_dataset is None:
            conditioned = [n for n in self.dataset_names if inference_metadata[n].get("target_forcing")]
            if len(conditioned) != 1:
                raise ValueError(f"Cannot auto-detect the target dataset (candidates: {conditioned}); pass target_dataset")
            target_dataset = conditioned[0]
        if target_dataset not in self.dataset_names:
            raise ValueError(f"target_dataset {target_dataset!r} is not in the checkpoint ({self.dataset_names})")
        self.target_dataset = target_dataset

        # The task contract, from the recorded training config.
        task_config = raw_metadata["config"]["task"]
        if "TemporalInterpolator" not in task_config.get("_target_", ""):
            raise ValueError(f"Checkpoint was not trained with TemporalInterpolator (got {task_config.get('_target_')})")
        self.window = to_timedelta(task_config["input_timestep"])
        # Snapped to whole seconds of the window, exactly as TemporalInterpolator does: the
        # conditioning values the model saw are the snapped fractions (0.16667 trains as 1/6).
        window_seconds = self.window.total_seconds()
        self.trained_fractions = [
            round(float(f) * window_seconds) / window_seconds for f in task_config["target_fractions"]
        ]

        contract = inference_metadata[self.target_dataset]["target_forcing"]
        self.target_forcing_names = list(contract["data"])

        # Unnormalized target forcings are only exact for "none"-normalized variables.
        normalizer = raw_metadata["config"]["data"]["datasets"][self.target_dataset]["processors"]["normalizer"]
        not_none = [v for v in self.target_forcing_names if v not in normalizer["config"].get("none", [])]
        if not_none:
            raise ValueError(
                f"Target forcings {not_none} of dataset '{self.target_dataset}' are not 'none'-normalized; "
                "this runner passes raw forcing values to the model"
            )

        # Output cadence within the window.
        self.time_step = to_timedelta(self.config.output_frequency or "1h")
        steps, remainder = divmod(self.window, self.time_step)
        if remainder:
            raise ValueError(f"output_frequency {self.time_step} must divide the interpolation window {self.window}")
        self.steps_per_window = int(steps)
        self.fractions = window_fractions(self.steps_per_window)

        LOG.info("Interpolation window %s, output every %s", self.window, self.time_step)
        LOG.info(
            "Trained fractions: [%s]; requested fractions: [%s]",
            ", ".join(f"{f:.4g}" for f in self.trained_fractions),
            ", ".join(f"{f:.4g}" for f in self.fractions),
        )
        extrapolated = [f for f in self.fractions if not any(abs(f - t) < 1e-6 for t in self.trained_fractions)]
        if extrapolated:
            LOG.warning("Fractions %s were not seen in training (conditioning extrapolation)", extrapolated)

        lead_time = to_timedelta(self.config.lead_time)
        num_windows, remainder = divmod(lead_time, self.window)
        if remainder or num_windows < 1:
            raise ValueError(f"lead_time {lead_time} must be a positive multiple of the window {self.window}")
        self.num_windows = int(num_windows)
        # Used by Output objects; window 0 adds one window ahead of the start date.
        self.lead_time = lead_time + (self.window if self.write_window0 else datetime.timedelta(0))

        head_handler = self.tensor_handlers[self.target_dataset]
        self.computed_target_forcings = ComputedForcings(head_handler, self.target_forcing_names, None)

    @property
    def output(self):
        return self.outputs[self.target_dataset]

    def execute(self) -> None:
        if self.config.description is not None:
            LOG.info("%s", self.config.description)

        if self.reference_date is None:
            raise ValueError("md_time_interpolator needs a `date`")
        start_date = self.reference_date

        with torch.inference_mode():
            self.model.eval()
            if self.coupled:
                self._execute_coupled(start_date)
            else:
                self._execute_from_analysis(start_date)
        self.output.close()

    def _input_tensor(self, dataset: str, dates: list[datetime.datetime]) -> "torch.Tensor":
        """(1, len(dates), grid, vars) input tensor of one dataset at the given dates, from the runner's inputs."""
        prognostic_state = self.prognostics_inputs[dataset].create_input_state(dates=dates)
        self._check_state(dataset, prognostic_state, "prognostics")
        constants_state = self.constant_forcings_inputs[dataset].create_input_state(dates=dates)
        self._check_state(dataset, constants_state, "constant_forcings")
        forcings_state = self.dynamic_forcings_inputs[dataset].create_input_state(dates=dates)
        self._check_state(dataset, forcings_state, "dynamic_forcings")
        state = self._combine_states(prognostic_state, constants_state, forcings_state)

        array = self.tensor_handlers[dataset].prepare_input_tensor(state)  # (time, vars, grid)
        return torch.from_numpy(np.swapaxes(array, -2, -1)[np.newaxis, ...]).to(self.device)

    def _target_forcings(self, dates: list[datetime.datetime]) -> "torch.Tensor | None":
        """Target-time forcings as (1, T, 1, grid, F)."""
        if not self.target_forcing_names:
            return None
        metadata = self.tensor_handlers[self.target_dataset].metadata
        state = {"latitudes": metadata.latitudes, "longitudes": metadata.longitudes}
        computed = self.computed_target_forcings.load_forcings_array(dates, state)  # (F, T, grid)
        array = np.ascontiguousarray(np.transpose(computed, (1, 2, 0)), dtype=np.float32)  # (T, grid, F)
        return torch.from_numpy(array[np.newaxis, :, np.newaxis]).to(self.device)

    def _predict(self, batch: dict[str, "torch.Tensor"], *, fcstep: int, target_times: dict) -> dict:
        with torch.autocast(device_type=self.device.type, dtype=self.autocast):
            return self.predict_step(self.model, batch, fcstep=fcstep, target_times=target_times)

    def _write(self, state: State, start_date: datetime.datetime) -> None:
        for processor in self.post_processors[self.target_dataset]:
            state = processor.process(state)
        if state["date"] == start_date:
            self.output.write_initial_state(state)  # the output decides (write_initial_state)
        else:
            self.output.write_state(state)

    def _state(self, date: datetime.datetime, start_date: datetime.datetime, fields: dict) -> State:
        metadata = self.tensor_handlers[self.target_dataset].metadata
        return {
            "date": date,
            "step": date - start_date,
            "reference_date": start_date,
            "latitudes": metadata.latitudes,
            "longitudes": metadata.longitudes,
            "fields": fields,
            "interpolated": True,
        }

    def _execute_from_analysis(self, start_date: datetime.datetime) -> None:
        output_names = self.tensor_handlers[self.target_dataset].metadata.output_tensor_index_to_variable
        opened = False

        for window_index in range(self.num_windows):
            window_start = start_date + window_index * self.window
            window_dates = [window_start, window_start + self.window]

            with Timer(f"Window {window_index + 1}/{self.num_windows} starting {window_start}"):
                batch = {name: self._input_tensor(name, window_dates) for name in self.dataset_names}

                # Skip the window-final fraction except in the last window: it is the same date
                # as the next window's fraction 0.
                last = window_index == self.num_windows - 1
                fractions = self.fractions if last else self.fractions[:-1]
                target_dates = [window_start + f * self.window for f in fractions]
                target_times = {
                    self.target_dataset: {
                        "fractions": torch.tensor(fractions, dtype=torch.float32, device=self.device),
                        "forcings": self._target_forcings(target_dates),
                    }
                }
                y = self._predict(batch, fcstep=0, target_times=target_times)
                prediction = y[self.target_dataset].float().cpu().numpy()  # (1, T, ens, grid, vars_out)

            for time_index, date in enumerate(target_dates):
                fields = {name: prediction[0, time_index, 0, :, i] for i, name in output_names.items()}
                state = self._state(date, start_date, fields)
                if not opened:
                    self.output.open(state)
                    opened = True
                self._write(state, start_date)

        LOG.info("Done: %d windows, %s to %s", self.num_windows, start_date, start_date + self.num_windows * self.window)

    def _trunk_dataset(self) -> str:
        others = [n for n in self.dataset_names if n != self.target_dataset]
        if len(others) != 1:
            raise ValueError(f"coupled mode needs exactly one trunk dataset besides {self.target_dataset!r}, got {others}")
        return others[0]

    def _execute_coupled(self, start_date: datetime.datetime) -> None:
        trunk = self._trunk_dataset()
        trunk_handler = self.tensor_handlers[trunk]
        head_metadata = self.tensor_handlers[self.target_dataset].metadata
        trunk_index = dict(trunk_handler.metadata.variable_to_input_tensor_index)
        columns = head_columns(trunk_index, dict(head_metadata.variable_to_input_tensor_index))
        n_head = int(head_metadata.number_of_grid_points)
        head_output_names = [
            head_metadata.output_tensor_index_to_variable[i] for i in sorted(head_metadata.output_tensor_index_to_variable)
        ]

        # Initial pair (t0 - window, t0) of the trunk, from the runner's inputs.
        x0 = self._input_tensor(trunk, [start_date - self.window, start_date])

        # Constant-in-time inputs keep their values; every other input slot must be refilled each step.
        typed_variables = trunk_handler.metadata.typed_variables
        reset = np.zeros(x0.shape[-1], dtype=bool)
        for variable, i in trunk_index.items():
            reset[i] = typed_variables[variable].is_constant_in_time
        trunk_state = {
            "latitudes": trunk_handler.metadata.latitudes,
            "longitudes": trunk_handler.metadata.longitudes,
            "fields": {},
        }

        def step_trunk(x, y_trunk, next_date):
            return advance_trunk(trunk_handler, x, y_trunk, {**trunk_state, "date": next_date}, next_date, reset)

        opened = False

        def write_state(date, fields):
            nonlocal opened
            state = self._state(date, start_date, fields)
            if not opened:
                self.output.open(state)
                opened = True
            self._write(state, start_date)

        with Timer(f"Coupled rollout {start_date} +{self.num_windows * self.window}"):
            n = run_coupled_loop(
                self._predict,
                x0,
                start_date,
                num_windows=self.num_windows,
                window=self.window,
                step_trunk=step_trunk,
                n_head=n_head,
                columns=columns,
                fractions=self.fractions,
                target_forcings=self._target_forcings,
                head_output_names=head_output_names,
                trunk_input_index=trunk_index,
                write_state=write_state,
                target_dataset=self.target_dataset,
                trunk_dataset=trunk,
                write_window0=self.write_window0,
            )
        LOG.info(
            "Done: %d forwards, %d windows, %s to %s",
            n,
            self.num_windows,
            start_date,
            start_date + self.num_windows * self.window,
        )
