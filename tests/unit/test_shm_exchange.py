# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests of the shared-memory state exchange: protocol, ``output: shm``, ``input: shm`` and the chain command."""

import datetime
import multiprocessing as mp
import os
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from anemoi.inference.commands.chain import load_chain
from anemoi.inference.exchange.shm import ERROR
from anemoi.inference.exchange.shm import ExchangeError
from anemoi.inference.exchange.shm import ExchangeTimeout
from anemoi.inference.exchange.shm import ShmExchange
from anemoi.inference.inputs.shm import ShmInput
from anemoi.inference.outputs.shm import ShmOutput

NPOINTS = 50
LAT = np.linspace(50, 70, NPOINTS)
LON = np.linspace(0, 30, NPOINTS)
T0 = datetime.datetime(2026, 4, 20)
H6 = datetime.timedelta(hours=6)
PRODUCED = ["2t", "10u", "msl", "tp"]


class FakeContext:
    reference_date = T0
    typed_variables: dict = {}
    output_frequency = None
    write_initial_state = True
    verbosity = 0


class FakeMetadata:
    dataset_name = "data"

    def __init__(self, latitudes=LAT, longitudes=LON):
        self.latitudes = latitudes
        self.longitudes = longitudes
        self.typed_variables: dict = {}
        self._supporting_arrays: dict = {}


def value(variable: str, date: datetime.datetime) -> np.ndarray:
    """Deterministic test field."""
    k = PRODUCED.index(variable) + 1
    return k * 1000 + (date - T0).total_seconds() / 3600 + np.arange(NPOINTS, dtype=np.float32) / 100


def make_state(date: datetime.datetime) -> dict:
    return dict(
        date=date,
        step=date - T0,
        latitudes=LAT,
        longitudes=LON,
        fields={v: value(v, date).astype(np.float32) for v in PRODUCED},
    )


def make_output(path, **kwargs) -> ShmOutput:
    return ShmOutput(FakeContext(), FakeMetadata(), dir=str(path), timeout=kwargs.pop("timeout", 10), **kwargs)


def make_input(path, variables, metadata=None, **kwargs) -> ShmInput:
    return ShmInput(
        FakeContext(),
        metadata or FakeMetadata(),
        dir=str(path),
        variables=variables,
        timeout=kwargs.pop("timeout", 10),
        **kwargs,
    )


def produce(path: str, nstates: int, close: bool = True, **kwargs) -> None:
    """Run a producer (in a separate process in most tests)."""
    out = make_output(path, **kwargs)
    out.open(make_state(T0))
    for i in range(nstates):
        out.write_state(make_state(T0 + i * H6))
    if close:
        out.close()


def spawn(target, *args, **kwargs) -> mp.Process:
    p = mp.get_context("spawn").Process(target=target, args=args, kwargs=kwargs)
    p.start()
    return p


# --------------------------------------------------------------------------------------- end to end


def test_round_trip_two_processes(tmp_path):
    inp = make_input(tmp_path, ["2t", "msl"])  # the consumer starts first and requests
    p = spawn(produce, str(tmp_path), 3)
    try:
        for k in range(2):
            dates = [T0 + k * H6, T0 + (k + 1) * H6]
            state = inp.create_input_state(dates=dates, ref_date_index=0)
            assert state["date"] == dates[0]
            assert set(state["fields"]) == {"2t", "msl"}
            for v in ("2t", "msl"):
                assert state["fields"][v].shape == (2, NPOINTS)
                for j, d in enumerate(dates):
                    np.testing.assert_allclose(state["fields"][v][j], value(v, d), rtol=1e-6)
            np.testing.assert_array_equal(state["latitudes"], LAT)
    finally:
        p.join(30)
    assert p.exitcode == 0
    ex = ShmExchange(tmp_path)
    assert ex.done
    # The first state was evicted when the second window was requested
    assert ex.pending_states() == [ex.state_name(T0 + H6), ex.state_name(T0 + 2 * H6)]
    # Only the requested variables were written
    assert ex.read_json("manifest.json")["variables"] == ["2t", "msl"]


def test_rename(tmp_path):
    inp = make_input(tmp_path, ["t2m", "msl"], rename={"2t": "t2m"})
    assert ShmExchange(tmp_path).read_json("request.json")["variables"] == ["2t", "msl"]
    produce(str(tmp_path), 1)
    state = inp.create_input_state(dates=[T0])
    np.testing.assert_allclose(state["fields"]["t2m"][0], value("2t", T0), rtol=1e-6)


def test_several_inputs_share_one_request(tmp_path):
    make_input(tmp_path, ["2t"])
    make_input(tmp_path, ["msl", "2t"])
    assert ShmExchange(tmp_path).read_json("request.json")["variables"] == ["2t", "msl"]


# ------------------------------------------------------------------------------------------- errors


def test_missing_variable_fails_both_sides(tmp_path):
    inp = make_input(tmp_path, ["2t", "not_produced"])
    with pytest.raises(ValueError, match="not_produced"):
        produce(str(tmp_path), 1)
    assert (tmp_path / ERROR).exists()
    with pytest.raises(ExchangeError, match="not_produced"):
        inp.create_input_state(dates=[T0])


def test_grid_mismatch(tmp_path):
    inp = make_input(tmp_path, ["2t"], metadata=FakeMetadata(latitudes=LAT + 0.01))
    produce(str(tmp_path), 1)
    with pytest.raises(ExchangeError, match="grid differs"):
        inp.create_input_state(dates=[T0])


def test_grid_size_mismatch(tmp_path):
    inp = make_input(tmp_path, ["2t"], metadata=FakeMetadata(latitudes=LAT[:-1], longitudes=LON[:-1]))
    produce(str(tmp_path), 1)
    with pytest.raises(ExchangeError, match="points"):
        inp.create_input_state(dates=[T0])


def test_done_before_requested_date(tmp_path):
    inp = make_input(tmp_path, ["2t"])
    produce(str(tmp_path), 2)
    with pytest.raises(ExchangeError, match="finished without"):
        inp.create_input_state(dates=[T0 + H6, T0 + 2 * H6])


def test_timeout(tmp_path):
    inp = make_input(tmp_path, ["2t"], timeout=0.3)
    with pytest.raises(ExchangeTimeout):
        inp.create_input_state(dates=[T0])


def test_producer_exits_without_close(tmp_path):
    inp = make_input(tmp_path, ["2t"])
    p = spawn(produce, str(tmp_path), 1, close=False)
    p.join(30)
    assert (tmp_path / ERROR).exists()
    with pytest.raises(ExchangeError, match="exited before"):
        inp.create_input_state(dates=[T0, T0 + H6])


def test_error_marker_stops_waiting_reader(tmp_path):
    inp = make_input(tmp_path, ["2t"])
    threading.Timer(0.3, ShmExchange(tmp_path).mark_error, args=("boom",)).start()
    start = time.monotonic()
    with pytest.raises(ExchangeError, match="boom"):
        inp.create_input_state(dates=[T0])
    assert time.monotonic() - start < 5


# ------------------------------------------------------------------------------- flow control & files


def test_back_pressure(tmp_path):
    inp = make_input(tmp_path, ["2t"])
    t = threading.Thread(target=produce, args=(str(tmp_path), 5), kwargs=dict(max_pending=2))
    t.start()
    ex = ShmExchange(tmp_path)
    time.sleep(1.0)
    assert len(ex.pending_states()) == 2 and t.is_alive()  # blocked
    for k in range(4):  # consuming windows frees room
        inp.create_input_state(dates=[T0 + k * H6, T0 + (k + 1) * H6])
        assert len(ex.pending_states()) <= 2
    t.join(10)
    assert not t.is_alive() and ex.done


def test_part_files_are_invisible(tmp_path):
    ex = ShmExchange(tmp_path)
    (tmp_path / (ex.state_name(T0) + ".part")).write_bytes(b"half a state")
    assert ex.pending_states() == []
    assert not ex.exists(ex.state_name(T0))
    ex.write_state(T0, np.ones((2, 3), dtype=np.float32))
    assert ex.pending_states() == [ex.state_name(T0)]
    np.testing.assert_array_equal(ex.read_state(T0), np.ones((2, 3)))


def test_evict_before(tmp_path):
    ex = ShmExchange(tmp_path)
    for k in range(4):
        ex.write_state(T0 + k * H6, np.zeros((1, 1), dtype=np.float32))
    ex.evict_before(T0 + 2 * H6)
    assert ex.pending_states() == [ex.state_name(T0 + 2 * H6), ex.state_name(T0 + 3 * H6)]


# --------------------------------------------------------------------------------------------- chain


def write_chain(tmp_path: Path, steps: dict[str, str]) -> Path:
    """A chain whose steps are small python scripts (the config path and overrides are just argv)."""
    lines = [f"exchange_root: {tmp_path / 'shm'}", "grace_period: 5", "steps:"]
    for name, code in steps.items():
        script = tmp_path / f"{name}.py"
        script.write_text(textwrap.dedent(code))
        lines += [
            f"  {name}:",
            f"    command: [{sys.executable}, {script}]",
            f"    config: {name}.yaml",
            "    gpus: [0]",
            "    overrides: {dir: '{exchange}'}",
        ]
    path = tmp_path / "chain.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


ARGV_TO_FILE = """
import os, sys, pathlib
pathlib.Path(sys.argv[0]).with_suffix('.argv').write_text(' '.join(sys.argv[1:]) + ' ' + os.environ['CUDA_VISIBLE_DEVICES'])
"""


def test_chain_success(tmp_path):
    chain = load_chain(str(write_chain(tmp_path, {"a": ARGV_TO_FILE, "b": ARGV_TO_FILE})), ["date=2026-04-20"], "run1", False)
    assert chain.run() == 0
    argv = (tmp_path / "a.argv").read_text().split()
    assert argv == [str(tmp_path / "a.yaml"), f"dir={tmp_path / 'shm' / 'run1'}", "date=2026-04-20", "0"]
    assert not (tmp_path / "shm" / "run1").exists()  # cleaned up


@pytest.mark.parametrize("how", ["exit", "kill"])
def test_chain_failure_stops_others(tmp_path, how):
    fail = "import sys; sys.exit(3)" if how == "exit" else "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    slow = "import time; time.sleep(60)"
    chain = load_chain(str(write_chain(tmp_path, {"slow": slow, "bad": fail})), [], "run1", True)
    start = time.monotonic()
    code = chain.run()
    assert time.monotonic() - start < 30  # the slow step was stopped
    assert code == (3 if how == "exit" else 128 + 9)
    assert "bad failed" in (tmp_path / "shm" / "run1" / ERROR).read_text()
    assert all(s.poll() is not None for s in chain.steps)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
