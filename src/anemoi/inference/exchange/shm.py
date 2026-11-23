# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Directory protocol for handing states from one anemoi-inference process to another.

The directory normally lives on a tmpfs (``/dev/shm``), so nothing touches a disk. Every file is
written as ``<name>.part`` and then renamed, which is atomic: **a file that exists is complete**.
That rename is the only "ready" signal, so no sockets or other IPC are needed.

Files in the exchange directory:

=================  ===========  ======================================================================
``request.json``   consumer     ``{"version", "variables"}``: the variables the consumer needs
``manifest.json``  producer     ``{"version", "variables", "dtype", "npoints"}``: row order of states
``grid.npz``       producer     ``latitudes``, ``longitudes`` of the states
``<date>.npy``     producer     one state, array ``(len(variables), npoints)``
``DONE``           producer     no more states will be written
``ERROR``          anyone       a step failed; the text says why. Waiting readers raise at once
=================  ===========  ======================================================================

The consumer deletes states it no longer needs; the producer waits while more than ``max_pending``
states are unconsumed, so memory use stays bounded.

Only the standard library and numpy are used here.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import time
from collections.abc import Callable
from collections.abc import Iterable
from pathlib import Path
from typing import IO
from typing import Any

import numpy as np

LOG = logging.getLogger(__name__)

PROTOCOL_VERSION = 1

REQUEST = "request.json"
MANIFEST = "manifest.json"
GRID = "grid.npz"
DONE = "DONE"
ERROR = "ERROR"
STATE_SUFFIX = ".npy"
PART_SUFFIX = ".part"

DATE_FORMAT = "%Y%m%dT%H%M%S"


class ExchangeError(RuntimeError):
    """The other side of the exchange failed, or the exchange is inconsistent."""


class ExchangeTimeout(ExchangeError):
    """Waited too long for the other side of the exchange."""


def date_key(date: datetime.datetime) -> str:
    """File name stem of the state valid at ``date``."""
    return date.strftime(DATE_FORMAT)


class ShmExchange:
    """One exchange directory, seen from either side.

    Parameters
    ----------
    path : str or Path
        The exchange directory. Created if missing.
    poll_interval : float
        Seconds between checks while waiting for the other side.
    """

    def __init__(self, path: str | os.PathLike, *, poll_interval: float = 0.05) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.poll_interval = poll_interval

    def __repr__(self) -> str:
        return f"ShmExchange({self.path})"

    # ------------------------------------------------------------------ files

    def file(self, name: str) -> Path:
        return self.path / name

    def exists(self, name: str) -> bool:
        return self.file(name).exists()

    def _atomic_write(self, name: str, write: Callable[[IO[bytes]], None]) -> None:
        """Write ``name`` through a ``.part`` file and rename it into place."""
        final = self.file(name)
        part = self.file(name + PART_SUFFIX)
        with open(part, "wb") as f:
            write(f)
        os.replace(part, final)

    def write_json(self, name: str, obj: Any) -> None:
        data = json.dumps(obj, indent=1).encode()
        self._atomic_write(name, lambda f: f.write(data))

    def read_json(self, name: str) -> Any:
        with open(self.file(name)) as f:
            return json.load(f)

    # ---------------------------------------------------------------- markers

    def check_error(self) -> None:
        """Raise :class:`ExchangeError` if any side has written ``ERROR``."""
        try:
            message = self.file(ERROR).read_text()
        except FileNotFoundError:
            return
        raise ExchangeError(f"the other side of the exchange {self.path} failed:\n{message}")

    def mark_error(self, message: str) -> None:
        """Write ``ERROR`` (the first error wins; later ones are only logged)."""
        if self.exists(ERROR):
            LOG.error("Exchange %s: further error: %s", self.path, message)
            return
        try:
            self._atomic_write(ERROR, lambda f: f.write(message.encode()))
        except OSError as e:  # the directory may already be gone
            LOG.error("Could not write %s in %s: %s", ERROR, self.path, e)

    def mark_done(self) -> None:
        self._atomic_write(DONE, lambda f: f.write(b""))

    @property
    def done(self) -> bool:
        return self.exists(DONE)

    # ---------------------------------------------------------------- waiting

    def wait(
        self,
        ready: Callable[[], bool],
        *,
        what: str,
        timeout: float | None,
        fail_on_done: bool = False,
    ) -> None:
        """Wait until ``ready()`` is true.

        Raises :class:`ExchangeError` as soon as ``ERROR`` appears (or ``DONE``, if ``fail_on_done``
        and the condition is still not met), and :class:`ExchangeTimeout` after ``timeout`` seconds.
        """
        start = time.monotonic()
        logged = False
        while True:
            self.check_error()
            if ready():
                return
            if fail_on_done and self.done:
                # DONE is written after the last state, so re-check once to avoid a race
                if ready():
                    return
                raise ExchangeError(f"exchange {self.path}: the producer finished without writing {what}")
            elapsed = time.monotonic() - start
            if timeout is not None and elapsed > timeout:
                raise ExchangeTimeout(f"exchange {self.path}: no {what} after {timeout:.0f} s")
            if not logged and elapsed > 10:
                LOG.info("Exchange %s: waiting for %s", self.path, what)
                logged = True
            time.sleep(self.poll_interval)

    # -------------------------------------------------------- handshake files

    def write_request(self, variables: Iterable[str]) -> None:
        self.write_json(REQUEST, {"version": PROTOCOL_VERSION, "variables": list(variables)})

    def read_request(self, *, timeout: float | None) -> list[str]:
        self.wait(lambda: self.exists(REQUEST), what=f"{REQUEST} from the consumer", timeout=timeout)
        request = self.read_json(REQUEST)
        self._check_version(request, REQUEST)
        return list(request["variables"])

    def write_manifest(self, variables: list[str], latitudes: Any, longitudes: Any, dtype: str = "float32") -> None:
        latitudes = np.asarray(latitudes, dtype=np.float64)
        longitudes = np.asarray(longitudes, dtype=np.float64)
        if latitudes.shape != longitudes.shape or latitudes.ndim != 1:
            raise ValueError(f"bad grid shapes: latitudes {latitudes.shape}, longitudes {longitudes.shape}")
        # The grid first: a consumer that sees the manifest may read the grid straight away
        self._atomic_write(GRID, lambda f: np.savez(f, latitudes=latitudes, longitudes=longitudes))
        self.write_json(
            MANIFEST,
            {
                "version": PROTOCOL_VERSION,
                "variables": list(variables),
                "dtype": dtype,
                "npoints": int(latitudes.size),
            },
        )

    def read_manifest(self, *, timeout: float | None) -> dict[str, Any]:
        self.wait(
            lambda: self.exists(MANIFEST), what=f"{MANIFEST} from the producer", timeout=timeout, fail_on_done=True
        )
        manifest = self.read_json(MANIFEST)
        self._check_version(manifest, MANIFEST)
        return manifest

    def read_grid(self) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.file(GRID)) as grid:
            return grid["latitudes"], grid["longitudes"]

    def _check_version(self, obj: dict[str, Any], name: str) -> None:
        version = obj.get("version")
        if version != PROTOCOL_VERSION:
            raise ExchangeError(f"{self.path / name}: protocol version {version}, expected {PROTOCOL_VERSION}")

    # ----------------------------------------------------------------- states

    def state_name(self, date: datetime.datetime) -> str:
        return date_key(date) + STATE_SUFFIX

    def pending_states(self) -> list[str]:
        """Complete state files not yet removed by the consumer."""
        return sorted(n for n in os.listdir(self.path) if n.endswith(STATE_SUFFIX))

    def wait_for_capacity(self, max_pending: int | None, *, timeout: float | None) -> None:
        """Producer back-pressure: wait while ``max_pending`` or more states are unconsumed."""
        if not max_pending:
            return
        self.wait(
            lambda: len(self.pending_states()) < max_pending,
            what=f"the consumer to take states (more than {max_pending - 1} pending)",
            timeout=timeout,
        )

    def write_state(self, date: datetime.datetime, array: np.ndarray) -> None:
        array = np.ascontiguousarray(array)
        self._atomic_write(self.state_name(date), lambda f: np.lib.format.write_array(f, array, allow_pickle=False))

    def wait_for_states(self, dates: Iterable[datetime.datetime], *, timeout: float | None) -> None:
        dates = list(dates)
        names = [self.state_name(d) for d in dates]
        self.wait(
            lambda: all(self.exists(n) for n in names),
            what=f"states {', '.join(d.isoformat() for d in dates)}",
            timeout=timeout,
            fail_on_done=True,
        )

    def read_state(self, date: datetime.datetime) -> np.ndarray:
        """The state valid at ``date``, memory-mapped (read-only)."""
        return np.load(self.file(self.state_name(date)), mmap_mode="r", allow_pickle=False)

    def evict_before(self, date: datetime.datetime) -> list[str]:
        """Delete states valid before ``date``. Returns the names removed."""
        limit = date_key(date)
        removed = []
        for name in self.pending_states():
            if name[: -len(STATE_SUFFIX)] < limit:  # the date format sorts as a string
                try:
                    os.unlink(self.file(name))
                    removed.append(name)
                except FileNotFoundError:
                    pass
        return removed
