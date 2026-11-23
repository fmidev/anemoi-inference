# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Run several anemoi-inference processes side by side, each in its own environment, sharing an
exchange directory (``output: shm`` -> ``input: shm``), and supervise them.

Example ``chain.yaml``::

    exchange_root: /dev/shm/anemoi-chain     # one sub-directory per run: {exchange}
    steps:
      aila:
        command: /opt/models/aila/venv/bin/anemoi-inference run
        config: /opt/models/aila/config.yaml
        gpus: [0]                             # CUDA_VISIBLE_DEVICES; indices or MIG UUIDs
        overrides: {output.shm.dir: "{exchange}"}
      hourglass:
        command: /opt/models/hourglass/venv/bin/anemoi-inference run
        config: /opt/models/hourglass/config.yaml
        gpus: [1]
        overrides: {input.data.shm.dir: "{exchange}"}

    anemoi-inference chain chain.yaml date=2026-04-20T00:00:00 lead_time=60h seed=1000

Extra ``key=value`` arguments go to every step. If a step fails (or is killed), ``ERROR`` is written
in the exchange directory, the other steps are stopped (SIGTERM, then SIGKILL after
``grace_period`` seconds) and the command exits non-zero. The exchange directory is removed at the end.
"""

from __future__ import annotations

import datetime
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from argparse import ArgumentParser
from argparse import Namespace
from pathlib import Path
from typing import Any

from . import Command

LOG = logging.getLogger(__name__)

DEFAULT_COMMAND = "anemoi-inference run"


class Step:
    """One process of the chain."""

    def __init__(self, name: str, spec: dict[str, Any], *, base: Path, variables: dict[str, str], extra: list[str]):
        unknown = set(spec) - {"command", "config", "gpus", "env", "overrides", "cwd"}
        if unknown:
            raise ValueError(f"step {name}: unknown keys {sorted(unknown)}")
        if "config" not in spec:
            raise ValueError(f"step {name}: `config` is required")

        command = spec.get("command", DEFAULT_COMMAND)
        command = shlex.split(command) if isinstance(command, str) else [str(c) for c in command]
        config = Path(str(spec["config"]).format(**variables))
        if not config.is_absolute():
            config = base / config
        overrides = [f"{k}={str(v).format(**variables)}" for k, v in (spec.get("overrides") or {}).items()]

        self.name = name
        self.argv = command + [str(config)] + overrides + extra
        self.env = dict(os.environ)
        self.env.update({k: str(v).format(**variables) for k, v in (spec.get("env") or {}).items()})
        if spec.get("gpus") is not None:
            gpus = spec["gpus"] if isinstance(spec["gpus"], list) else [spec["gpus"]]
            self.env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        self.cwd = spec.get("cwd")
        self.process: subprocess.Popen | None = None
        self.reader: threading.Thread | None = None

    def start(self) -> None:
        LOG.info("[%s] %s%s", self.name, shlex.join(self.argv),
                 f"  (CUDA_VISIBLE_DEVICES={self.env['CUDA_VISIBLE_DEVICES']})" if "CUDA_VISIBLE_DEVICES" in self.env else "")
        self.process = subprocess.Popen(
            self.argv,
            env=self.env,
            cwd=self.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group, so the whole step can be signalled
        )
        self.reader = threading.Thread(target=self._relay, daemon=True)
        self.reader.start()

    def _relay(self) -> None:
        """Copy the step's output to ours, each line prefixed with the step name."""
        prefix = f"[{self.name}] ".encode()
        for line in iter(self.process.stdout.readline, b""):
            sys.stdout.buffer.write(prefix + line)
            sys.stdout.buffer.flush()

    def poll(self) -> int | None:
        return self.process.poll()

    def signal(self, sig: int) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                pass


class Chain:
    """Start the steps, watch them, stop all of them if one fails, clean up."""

    def __init__(self, steps: list[Step], exchange: Path, grace_period: float, keep: bool) -> None:
        self.steps = steps
        self.exchange = exchange
        self.grace_period = grace_period
        self.keep = keep
        self.stopping: str | None = None

    def _stop_request(self, signum: int, frame: Any) -> None:
        self.stopping = signal.Signals(signum).name

    def run(self) -> int:
        from anemoi.inference.exchange.shm import ShmExchange

        exchange = ShmExchange(self.exchange)
        previous = {s: signal.signal(s, self._stop_request) for s in (signal.SIGTERM, signal.SIGINT)}
        failure: str | None = None
        code = 0
        start = time.monotonic()
        try:
            for step in self.steps:
                step.start()

            running = list(self.steps)
            while running and failure is None:
                if self.stopping:
                    failure, code = f"chain received {self.stopping}", 128 + getattr(signal, self.stopping)
                    break
                for step in list(running):
                    rc = step.poll()
                    if rc is None:
                        continue
                    running.remove(step)
                    if rc == 0:
                        LOG.info("[%s] finished (%.0f s)", step.name, time.monotonic() - start)
                    else:
                        how = f"killed by {signal.Signals(-rc).name}" if rc < 0 else f"exit code {rc}"
                        failure, code = f"step {step.name} failed ({how})", (rc if rc > 0 else 128 - rc)
                        break
                time.sleep(0.2)

            if failure:
                LOG.error("%s, stopping the other steps", failure)
                exchange.mark_error(failure)
                self._stop_all()
        finally:
            self._stop_all()
            for s, handler in previous.items():
                signal.signal(s, handler)
            for step in self.steps:
                if step.reader is not None:
                    step.reader.join(timeout=5)
            if self.keep:
                LOG.info("Keeping %s", self.exchange)
            else:
                shutil.rmtree(self.exchange, ignore_errors=True)

        if not failure:
            LOG.info("All %d steps finished in %.0f s", len(self.steps), time.monotonic() - start)
        return code

    def _stop_all(self) -> None:
        alive = [s for s in self.steps if s.process is not None and s.poll() is None]
        if not alive:
            return
        for step in alive:
            LOG.info("[%s] SIGTERM", step.name)
            step.signal(signal.SIGTERM)
        deadline = time.monotonic() + self.grace_period
        while time.monotonic() < deadline and any(s.poll() is None for s in alive):
            time.sleep(0.2)
        for step in alive:
            if step.poll() is None:
                LOG.warning("[%s] did not stop within %.0f s, SIGKILL", step.name, self.grace_period)
                step.signal(signal.SIGKILL)
                step.process.wait()


def load_chain(path: str, extra: list[str], run_id: str | None, keep: bool) -> Chain:
    import yaml

    with open(path) as f:
        config = yaml.safe_load(f) or {}
    unknown = set(config) - {"exchange_root", "steps", "grace_period", "description"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    if not config.get("steps"):
        raise ValueError(f"{path}: no steps")

    run_id = run_id or f"{datetime.datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    exchange = Path(config.get("exchange_root", "/dev/shm/anemoi-chain")) / run_id
    if exchange.exists() and any(exchange.iterdir()):
        raise ValueError(f"exchange directory {exchange} exists and is not empty")
    exchange.mkdir(parents=True, exist_ok=True)

    variables = {"exchange": str(exchange), "run_id": run_id}
    base = Path(path).resolve().parent
    steps = [Step(name, spec or {}, base=base, variables=variables, extra=extra) for name, spec in config["steps"].items()]
    return Chain(steps, exchange, float(config.get("grace_period", 30)), keep)


class ChainCmd(Command):
    """Run anemoi-inference processes that hand states to each other in memory (output/input `shm`)."""

    def add_arguments(self, command_parser: ArgumentParser) -> None:
        command_parser.add_argument("chain", help="The chain description (yaml).")
        command_parser.add_argument("overrides", nargs="*", help="key=value overrides passed to every step")
        command_parser.add_argument("--run-id", help="Name of the exchange sub-directory (default: unique)")
        command_parser.add_argument("--keep", action="store_true", help="Keep the exchange directory")

    def run(self, args: Namespace) -> None:
        bad = [o for o in args.overrides if "=" not in o]
        if bad:
            raise ValueError(f"overrides must be key=value: {bad}")
        chain = load_chain(args.chain, args.overrides, args.run_id, args.keep)
        code = chain.run()
        if code:
            sys.exit(code)


command = ChainCmd
