# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Producer side of the shared-memory state exchange (see :mod:`anemoi.inference.exchange.shm`).

Example: a forecaster handing its states to a temporal downscaler running in another process::

    output:
      shm:
        dir: /dev/shm/anemoi-chain/run-1

The variables written are the ones the consumer asks for in ``request.json``.
"""

import atexit
import logging
import os

import numpy as np

from anemoi.inference.context import Context
from anemoi.inference.exchange.shm import ShmExchange
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import ProcessorConfig
from anemoi.inference.types import State

from ..output import Output
from . import output_registry

LOG = logging.getLogger(__name__)


@output_registry.register("shm")
class ShmOutput(Output):
    """Hand states to another anemoi-inference process through an exchange directory (normally on /dev/shm).

    Parameters
    ----------
    context : Context
        The runner.
    metadata : Metadata
        Metadata of the dataset this output handles.
    dir : str
        The exchange directory, shared with the consumer (``input: shm: dir: ...``).
    max_pending : int, optional
        Wait before writing while this many states are not yet consumed (0 = never wait). Default 4.
        Must be at least the number of states the consumer reads at once (2 for a temporal downscaler).
    timeout : float, optional
        Seconds to wait for the consumer (its request, or room for the next state). Default 3600.
    dtype : str, optional
        Data type of the states written. Default float32.
    """

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        dir: str,
        max_pending: int = 4,
        timeout: float | None = 3600.0,
        dtype: str = "float32",
        post_processors: list[ProcessorConfig] | None = None,
        output_frequency: int | None = None,
        write_initial_state: bool | None = None,
    ) -> None:
        super().__init__(
            context,
            metadata,
            post_processors=post_processors,
            output_frequency=output_frequency,
            write_initial_state=write_initial_state,
        )
        self.exchange = ShmExchange(dir)
        if max_pending and max_pending < 2:
            raise ValueError(f"max_pending must be 0 (no limit) or at least 2, got {max_pending}")
        self.max_pending = max_pending
        self.timeout = timeout
        self.dtype = np.dtype(dtype)
        self.requested: list[str] | None = None
        self.npoints: int | None = None
        self.closed = False
        self.pid = os.getpid()

    def __repr__(self) -> str:
        return f"ShmOutput({self.exchange.path})"

    def open(self, state: State) -> None:
        # If the process exits without close() (an exception anywhere in the runner), tell the consumer
        # right away instead of letting it wait for its timeout.
        atexit.register(self._exit_check)

    def _exit_check(self) -> None:
        if not self.closed and os.getpid() == self.pid:
            self.exchange.mark_error(f"producer (pid {self.pid}) exited before writing all its states")

    def _fail(self, message: str) -> None:
        self.exchange.mark_error(message)
        raise ValueError(f"{self}: {message}")

    def _handshake(self, state: State) -> None:
        """Read the consumer's request and publish the manifest and grid."""
        self.requested = self.exchange.read_request(timeout=self.timeout)
        available = state["fields"].keys()
        missing = [v for v in self.requested if v not in available]
        if missing:
            self._fail(
                f"the consumer asks for variables this model does not produce: {missing}. "
                f"Available: {sorted(available)}"
            )
        latitudes, longitudes = state.get("latitudes"), state.get("longitudes")
        if latitudes is None or longitudes is None:
            self._fail("the states have no latitudes/longitudes")
        self.npoints = int(np.asarray(latitudes).size)
        self.exchange.write_manifest(self.requested, latitudes, longitudes, dtype=self.dtype.name)
        LOG.info("%s: handing over %d variables on %d points", self, len(self.requested), self.npoints)

    def write_step(self, state: State) -> None:
        self.exchange.check_error()
        if self.requested is None:
            self._handshake(state)

        array = np.empty((len(self.requested), self.npoints), dtype=self.dtype)
        for i, name in enumerate(self.requested):
            if name not in state["fields"]:
                self._fail(f"variable {name} missing from the state at {state['date']}")
            values = np.asarray(state["fields"][name])
            if values.size != self.npoints:
                self._fail(f"variable {name} has shape {values.shape}, expected {self.npoints} points")
            array[i] = values.reshape(-1)

        self.exchange.wait_for_capacity(self.max_pending, timeout=self.timeout)
        self.exchange.write_state(state["date"], array)
        LOG.debug("%s: wrote %s", self, state["date"])

    def close(self) -> None:
        if self.requested is None:
            self.exchange.mark_error("producer closed without writing any state")
        else:
            self.exchange.mark_done()
        self.closed = True
