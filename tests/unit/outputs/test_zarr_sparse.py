# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime
from datetime import timedelta

import pytest
from anemoi.inference.outputs.zarr import ZarrOutput

from .test_time_index import START
from .test_time_index import TIMESTEP
from .test_time_index import _make_context_and_metadata
from .test_time_index import _make_state


@pytest.mark.parametrize("indices,horizon", [([1, 3], 3), ([0], 0), ([], 3)])
def test_zarr_size_matches_written_dates(tmp_path, indices, horizon):
    zarr = pytest.importorskip("zarr")
    context, metadata = _make_context_and_metadata(lead_time=horizon * TIMESTEP)
    metadata.typed_variables = {"a": type("Variable", (), {"grib_keys": {}})()}
    path = tmp_path / "out.zarr"
    output = ZarrOutput(context, metadata, store=str(path))
    output.open(_make_state(0, ["a"]))
    for index in indices:
        output.write_step(_make_state(index, ["a"]))
    output.close()
    result = zarr.open_group(str(path), mode="r")
    assert result["time"].shape == (len(indices),)
    reference = datetime.fromisoformat(result["time"].attrs["units"].removeprefix("seconds since "))
    dates = [reference + timedelta(seconds=int(value)) for value in result["time"][:]]
    assert dates == [START + i * TIMESTEP for i in indices]
    if indices:
        assert result["a"].shape == (len(indices), 4)
