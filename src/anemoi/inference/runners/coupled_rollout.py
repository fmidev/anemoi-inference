# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Helpers for the coupled (autoregressive) mode of the md_time_interpolator runner.

Apart from :func:`advance_trunk`, which drives a :class:`~anemoi.inference.tensors.TensorHandler`,
nothing here touches the model, files or the runner: every function takes tensors/arrays and
returns tensors/arrays, so the bookkeeping can be unit-tested without a checkpoint.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from anemoi.inference.lazy import torch
from anemoi.inference.types import BoolArray
from anemoi.inference.types import State

if TYPE_CHECKING:
    from anemoi.inference.tensors import TensorHandler


def advance_trunk(
    handler: TensorHandler,
    x: torch.Tensor,
    y_data: torch.Tensor,
    state: State,
    next_date: datetime.datetime,
    reset: BoolArray,
) -> torch.Tensor:
    """Advance the trunk input tensor (1, multi_step_input, G, V_in) by one window.

    The same bookkeeping as Runner.forecast for one dataset: move the input slots along,
    copy the prognostic outputs into the newest slot, load the dynamic and boundary forcings
    for ``next_date``, and fail if any input variable was left unfilled (``reset`` marks the
    constant-in-time variables, which keep their values).

    ``y_data`` is the trunk decoder's output (1, 1, ensemble, G, V_out); member 0 is used.
    """
    check = reset.copy()
    x = handler.copy_prognostic_fields_to_input_tensor(x, y_data[:, :, 0], check)
    x = handler.add_dynamic_forcings_to_input_tensor(x, state, [next_date], check)
    x = handler.add_boundary_forcings_to_input_tensor(x, state, [next_date], check)
    if not check.all():
        index_to_variable = {i: v for v, i in handler.metadata.variable_to_input_tensor_index.items()}
        missing = sorted(index_to_variable[i] for i in np.flatnonzero(~check))
        raise ValueError(f"[{handler.dataset_name}] Missing variables in input tensor: {missing}")
    return x


def head_columns(trunk_index: dict[str, int], head_index: dict[str, int]) -> np.ndarray:
    """Trunk input column for each head input variable, in head-tensor order."""
    ordered = sorted(head_index.items(), key=lambda kv: kv[1])
    missing = [name for name, _ in ordered if name not in trunk_index]
    if missing:
        raise ValueError(f"head input variables not present among the trunk inputs: {missing}")
    return np.asarray([trunk_index[name] for name, _ in ordered], dtype=np.int64)


def slice_head_batch(x: torch.Tensor, n_head: int, columns: np.ndarray) -> torch.Tensor:
    """(1, 2, n_head, F) head input pair: the head grid is the first n_head trunk rows."""
    cols = torch.as_tensor(columns, dtype=torch.long, device=x.device)
    return x[:, :, :n_head, :].index_select(-1, cols)


def window_fractions(steps_per_window: int) -> list[float]:
    """Fractions 0, 1/n, ..., 1 of an interpolation window split into ``steps_per_window`` steps."""
    return [k / steps_per_window for k in range(steps_per_window + 1)]


def assemble_window(
    x: torch.Tensor,
    head_out: torch.Tensor,
    n_head: int,
    head_output_names: list[str],
    trunk_input_index: dict[str, int],
    *,
    include_start: bool,
    include_end: bool,
) -> list[dict[str, np.ndarray]]:
    """Fields per written time of one window.

    Anchors (first / last time) are the trunk states from the input pair for every head
    output that the trunk carries; the head's decode is used there only for variables the
    trunk does not produce (e.g. 10fg). Interior times come from the head.
    """
    T = head_out.shape[1]
    head_np = head_out[0, :, 0].detach().float().cpu().numpy()  # (T, n_head, V_out)
    lam = x[0, :, :n_head].detach().float().cpu().numpy()  # (2, n_head, V_in)
    states = []
    for t in range(T):
        if t == 0 and not include_start:
            continue
        if t == T - 1 and not include_end:
            continue
        fields = {}
        for v, name in enumerate(head_output_names):
            if t in (0, T - 1) and name in trunk_input_index:
                source = lam[0 if t == 0 else 1, :, trunk_input_index[name]]
            else:
                source = head_np[t, :, v]
            fields[name] = np.ascontiguousarray(source, dtype=np.float32)
        states.append(fields)
    return states


def run_coupled_loop(
    model_predict: Callable,
    x0: torch.Tensor,
    start_date: datetime.datetime,
    *,
    num_windows: int,
    window: datetime.timedelta,
    step_trunk: Callable[[torch.Tensor, torch.Tensor, datetime.datetime], torch.Tensor],
    n_head: int,
    columns: np.ndarray,
    fractions: list[float],
    target_forcings: Callable,
    head_output_names: list[str],
    trunk_input_index: dict[str, int],
    write_state: Callable[[datetime.datetime, dict[str, np.ndarray]], None],
    target_dataset: str = "interp",
    trunk_dataset: str = "data",
    write_window0: bool = False,
) -> int:
    """K+1 forwards: iteration k holds the pair (t0+(k-1)w, t0+kw); iteration 0 is the analysis pair.

    model_predict(batch, fcstep=k, target_times=...) -> {trunk_dataset: (1,1,E,G,V), target_dataset: (1,T,E,n_head,V)}
    step_trunk(x, y_trunk, next_date) -> the trunk input pair of the next iteration.
    target_forcings(dates) -> tensor (1, T, 1, n_head, F) or None.
    write_state(date, fields) is called once per written time, in time order.
    Returns the number of forwards.
    """
    x = x0
    forwards = 0
    for k in range(num_windows + 1):
        pair_start = start_date + (k - 1) * window
        dates = [pair_start + f * window for f in fractions]
        target_times = {
            target_dataset: {
                "fractions": torch.tensor(fractions, dtype=torch.float32, device=x.device),
                "forcings": target_forcings(dates),
            }
        }
        batch = {trunk_dataset: x, target_dataset: slice_head_batch(x, n_head, columns)}
        y = model_predict(batch, fcstep=k, target_times=target_times)
        forwards += 1
        if k >= 1 or write_window0:
            # Every written window includes its first time; the shared window boundary therefore
            # comes from the LATER window (head-only variables = that window's fraction-0 decode,
            # trunk variables = the trunk state in slot 0 of its input pair). Only the last window
            # also writes its end time.
            states = assemble_window(
                x,
                y[target_dataset],
                n_head,
                head_output_names,
                trunk_input_index,
                include_start=True,
                include_end=(k == num_windows),
            )
            for i, fields in enumerate(states):
                write_state(dates[i], fields)
        if k < num_windows:
            x = step_trunk(x, y[trunk_dataset], start_date + (k + 1) * window)
    return forwards


def written_times(num_windows: int, steps_per_window: int, *, write_window0: bool) -> int:
    """Number of states run_coupled_loop passes to write_state."""
    return steps_per_window * (num_windows + int(write_window0)) + 1
