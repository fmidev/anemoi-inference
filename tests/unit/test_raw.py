# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests of the ``raw`` output and the ``raw`` input that reads its files (one run handing states to another)."""

import datetime
import threading
import time

import numpy as np
import pytest

from anemoi.inference.inputs.raw import RawInput
from anemoi.inference.outputs.raw import RawOutput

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
    k = PRODUCED.index(variable) + 1
    return (k * 1000 + (date - T0).total_seconds() / 3600 + np.arange(NPOINTS) / 100).astype(np.float32)


def make_state(date: datetime.datetime) -> dict:
    return dict(
        date=date,
        step=date - T0,
        latitudes=LAT,
        longitudes=LON,
        fields={v: value(v, date) for v in PRODUCED},
    )


def produce(path, nstates: int, delay: float = 0.0, **kwargs) -> None:
    out = RawOutput(FakeContext(), FakeMetadata(), dir=str(path), **kwargs)
    out.open(make_state(T0))
    for i in range(nstates):
        time.sleep(delay)
        out.write_state(make_state(T0 + i * H6))
    out.close()


def make_input(path, variables, metadata=None, **kwargs) -> RawInput:
    kwargs.setdefault("timeout", 10)
    kwargs.setdefault("poll_interval", 0.05)
    return RawInput(FakeContext(), metadata or FakeMetadata(), dir=str(path), variables=variables, **kwargs)


# ------------------------------------------------------------------------------------------- output


@pytest.mark.parametrize("compress", [True, False])
def test_output_files(tmp_path, compress):
    produce(tmp_path, 2, compress=compress)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["20260420000000.npz", "20260420060000.npz"]  # no .part left
    with np.load(tmp_path / "20260420060000.npz") as npz:
        np.testing.assert_array_equal(npz["field_2t"], value("2t", T0 + H6))
        np.testing.assert_array_equal(npz["latitudes"], LAT)
        info = npz.zip.infolist()
    stored = {i.compress_type for i in info}
    assert stored == ({8} if compress else {0})  # 8 = deflate, 0 = stored


def test_output_variables(tmp_path):
    produce(tmp_path, 1, compress=False, variables=["2t", "msl"])
    with np.load(tmp_path / "20260420000000.npz") as npz:
        assert sorted(npz.files) == ["date", "field_2t", "field_msl", "latitudes", "longitudes"]


# -------------------------------------------------------------------------------------------- input


def test_round_trip(tmp_path):
    produce(tmp_path, 3, compress=False)
    inp = make_input(tmp_path, ["2t", "msl"])
    for k in range(2):
        dates = [T0 + k * H6, T0 + (k + 1) * H6]
        state = inp.create_input_state(dates=dates, ref_date_index=0)
        assert state["date"] == dates[0]
        assert set(state["fields"]) == {"2t", "msl"}
        for v in ("2t", "msl"):
            assert state["fields"][v].shape == (2, NPOINTS) and state["fields"][v].dtype == np.float32
            for j, d in enumerate(dates):
                np.testing.assert_array_equal(state["fields"][v][j], value(v, d))
        np.testing.assert_array_equal(state["latitudes"], LAT)


def test_main_argument(tmp_path):
    produce(tmp_path, 1, compress=False)
    inp = RawInput(FakeContext(), FakeMetadata(), str(tmp_path), variables=["2t"])
    assert inp.create_input_state(dates=[T0])["fields"]["2t"].shape == (1, NPOINTS)


def test_rename(tmp_path):
    produce(tmp_path, 1, compress=False)
    state = make_input(tmp_path, ["t2m"], rename={"2t": "t2m"}).create_input_state(dates=[T0])
    np.testing.assert_array_equal(state["fields"]["t2m"][0], value("2t", T0))


def test_template_with_step(tmp_path):
    produce(tmp_path, 2, compress=False, template="{basetime}-{step}.npz")
    assert (tmp_path / "20260420000000-6:00:00.npz").exists()
    state = make_input(tmp_path, ["2t"], template="{basetime}-{step}.npz").create_input_state(dates=[T0 + H6])
    np.testing.assert_array_equal(state["fields"]["2t"][0], value("2t", T0 + H6))


def test_waits_for_files_being_written(tmp_path):
    """The consumer runs at the same time as the producer and reads each state when it appears."""
    inp = make_input(tmp_path, ["2t"])
    t = threading.Thread(target=produce, args=(tmp_path, 4), kwargs=dict(delay=0.3, compress=False))
    t.start()
    try:
        for k in range(3):
            state = inp.create_input_state(dates=[T0 + k * H6, T0 + (k + 1) * H6])
            np.testing.assert_array_equal(state["fields"]["2t"][1], value("2t", T0 + (k + 1) * H6))
    finally:
        t.join(10)


def test_partial_file_is_retried(tmp_path):
    """A file copied in by a writer without the atomic rename: unreadable at first, read once complete."""
    produce(tmp_path / "src", 1, compress=False)
    data = (tmp_path / "src" / "20260420000000.npz").read_bytes()
    target = tmp_path / "20260420000000.npz"
    target.write_bytes(data[: len(data) // 2])
    threading.Timer(0.3, target.write_bytes, args=(data,)).start()
    state = make_input(tmp_path, ["2t"]).create_input_state(dates=[T0])
    np.testing.assert_array_equal(state["fields"]["2t"][0], value("2t", T0))


def test_timeout(tmp_path):
    with pytest.raises(TimeoutError, match="20260420000000.npz"):
        make_input(tmp_path, ["2t"], timeout=0.3).create_input_state(dates=[T0])


def test_missing_variable(tmp_path):
    produce(tmp_path, 1, compress=False)
    with pytest.raises(ValueError, match="not_produced"):
        make_input(tmp_path, ["2t", "not_produced"]).create_input_state(dates=[T0])


def test_grid_mismatch(tmp_path):
    produce(tmp_path, 1, compress=False)
    with pytest.raises(ValueError, match="grid differs"):
        make_input(tmp_path, ["2t"], metadata=FakeMetadata(latitudes=LAT + 0.01)).create_input_state(dates=[T0])


def test_grid_size_mismatch(tmp_path):
    produce(tmp_path, 1, compress=False)
    with pytest.raises(ValueError, match="grid points"):
        make_input(tmp_path, ["2t"], metadata=FakeMetadata(LAT[:-1], LON[:-1])).create_input_state(dates=[T0])
