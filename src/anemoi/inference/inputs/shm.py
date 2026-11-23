# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Consumer side of the shared-memory state exchange (see :mod:`anemoi.inference.exchange.shm`).

Example: a temporal downscaler reading the states of a forecaster running in another process,
with its forcings from a dataset::

    input:
      shm:
        dir: /dev/shm/anemoi-chain/run-1
    dynamic_forcings:
      dataset: ...
    constant_forcings:
      dataset: ...

Only the variables this input is asked for are requested from the producer. States are read
as soon as the producer has written them, and deleted once a later window no longer needs them.
"""

import datetime
import logging
import os
from typing import Any

import numpy as np

from anemoi.inference.context import Context
from anemoi.inference.exchange.shm import PROTOCOL_VERSION
from anemoi.inference.exchange.shm import REQUEST
from anemoi.inference.exchange.shm import ExchangeError
from anemoi.inference.exchange.shm import ShmExchange
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import Date
from anemoi.inference.types import State

from ..input import Input
from . import input_registry

LOG = logging.getLogger(__name__)


@input_registry.register("shm")
class ShmInput(Input):
    """Read states handed over by another anemoi-inference process (``output: shm``).

    Parameters
    ----------
    context : Context
        The runner.
    metadata : Metadata
        Metadata of the dataset this input feeds.
    dir : str
        The exchange directory, shared with the producer.
    timeout : float, optional
        Seconds to wait for the producer's manifest or for a state. Default 3600.
    rename : dict, optional
        ``{producer_name: name_in_this_checkpoint}`` for variables named differently by the two models.
    grid_tolerance : float, optional
        Maximum difference in degrees between the producer's grid and this checkpoint's grid. Default 1e-4.
    grid_indices : optional
        Indices to reduce the producer's grid, as in the ``dataset`` input. By default taken from the
        checkpoint's ``grid_indices`` supporting array, if any.
    evict : bool, optional
        Delete states older than the first date of each request, before waiting for it. Default True.
        With eviction, the producer's ``max_pending`` must be at least the number of states read at
        once (2 for a temporal downscaler).
    """

    trace_name = "shm"

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        dir: str,
        timeout: float | None = 3600.0,
        rename: dict[str, str] | None = None,
        grid_tolerance: float = 1e-4,
        grid_indices: Any = None,
        evict: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, metadata, **kwargs)
        self.exchange = ShmExchange(dir)
        self.timeout = timeout
        self.rename = dict(rename or {})
        self.grid_tolerance = grid_tolerance
        self.evict = evict

        if grid_indices is None and "grid_indices" in self.metadata._supporting_arrays:
            grid_indices = self.metadata.load_supporting_array("grid_indices")
        self.grid_indices = slice(None) if grid_indices is None else grid_indices

        to_producer = {ours: theirs for theirs, ours in self.rename.items()}
        self.producer_names = {v: to_producer.get(v, v) for v in self.variables}
        self._request(self.producer_names.values())

        self._manifest: dict[str, Any] | None = None
        self._rows: dict[str, int] = {}
        self._latitudes: np.ndarray | None = None
        self._longitudes: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"ShmInput({self.exchange.path}, {self.purpose or len(self.variables)})"

    def _request(self, variables) -> None:
        """Write (or extend) the request. Several inputs of one runner may share an exchange directory."""
        wanted = list(variables)
        if self.exchange.exists(REQUEST):
            previous = self.exchange.read_json(REQUEST)
            if previous.get("pid") == os.getpid():
                wanted = list(dict.fromkeys(previous["variables"] + wanted))
        self.exchange.write_json(REQUEST, {"version": PROTOCOL_VERSION, "variables": wanted, "pid": os.getpid()})
        LOG.info("%s: requested %d variables", self, len(wanted))

    def _open(self) -> None:
        """Read the producer's manifest and grid, and check them against the checkpoint."""
        if self._manifest is not None:
            return
        manifest = self.exchange.read_manifest(timeout=self.timeout)
        rows = {name: i for i, name in enumerate(manifest["variables"])}
        missing = [p for p in self.producer_names.values() if p not in rows]
        if missing:
            raise ExchangeError(f"{self}: the producer does not provide {missing}")
        self._rows = {v: rows[p] for v, p in self.producer_names.items()}

        latitudes, longitudes = self.exchange.read_grid()
        self._latitudes = latitudes[self.grid_indices]
        self._longitudes = longitudes[self.grid_indices]
        self._check_grid()
        self._manifest = manifest

    def _check_grid(self) -> None:
        expected_lat = self.metadata.latitudes
        expected_lon = self.metadata.longitudes
        if expected_lat is None or expected_lon is None:
            LOG.warning("%s: the checkpoint has no grid, cannot check the producer's grid", self)
            return
        if expected_lat.size != self._latitudes.size:
            raise ExchangeError(
                f"{self}: the producer's grid has {self._latitudes.size} points, "
                f"the checkpoint expects {expected_lat.size}"
            )
        dlat = np.abs(self._latitudes - expected_lat).max()
        dlon = np.abs((self._longitudes - expected_lon + 180) % 360 - 180).max()
        if max(dlat, dlon) > self.grid_tolerance:
            raise ExchangeError(
                f"{self}: the producer's grid differs from the checkpoint's: "
                f"max |dlat| {dlat:.2e}, |dlon| {dlon:.2e} (tolerance {self.grid_tolerance})"
            )

    def create_input_state(self, *, dates: list[Date], ref_date_index: int = -1, **kwargs: Any) -> State:
        """Wait for the states valid at ``dates`` and return them as one input state.

        Parameters
        ----------
        dates : list[Date]
            The dates of the input state.
        ref_date_index : int
            Index in ``dates`` of the state's reference date.
        **kwargs : Any
            Ignored (runner-specific options such as ``select_reference_date``).
        """
        self._open()
        dates = [d if isinstance(d, datetime.datetime) else datetime.datetime.fromisoformat(str(d)) for d in dates]
        if self.evict:
            # Before waiting: the runner moves forward in time, so older states are no longer needed,
            # and removing them makes room for the producer (it may be waiting at `max_pending`).
            self.exchange.evict_before(min(dates))
        self.exchange.wait_for_states(dates, timeout=self.timeout)

        fields: dict[str, np.ndarray] = {}
        arrays = [self.exchange.read_state(d) for d in dates]
        for variable, row in self._rows.items():
            fields[variable] = np.stack([a[row][self.grid_indices] for a in arrays]).astype(np.float32, copy=False)
        del arrays  # release the memory maps

        typed = self.metadata.typed_variables
        return dict(
            date=dates[ref_date_index],
            latitudes=self._latitudes,
            longitudes=self._longitudes,
            fields=fields,
            _input=self,
            _variables={v: typed[v] for v in fields if v in typed},
        )

    def load_forcings_state(self, *, dates: list[Date], current_state: State) -> State:
        raise NotImplementedError(
            f"{self} only provides the producer's states. Read the forcings from another input, "
            "e.g. `dynamic_forcings: {dataset: ...}` and `constant_forcings: {dataset: ...}`."
        )
