# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from anemoi.datasets import open_dataset
from anemoi.inference.latent_dataset import LatentDatasetWriter


def writer(path: Path, **kwargs) -> LatentDatasetWriter:
    return LatentDatasetWriter(
        path,
        np.array(["2023-01-01T00", "2023-01-01T03", "2023-01-01T06"], dtype="datetime64[s]"),
        np.array([[50.0, 0.0], [51.0, 1.0], [52.0, 2.0]]),
        2,
        identity={"checkpoint_sha256": "checkpoint-a"},
        frequency="3h",
        **kwargs,
    )


def test_resume_and_anemoi_round_trip(tmp_path):
    path = tmp_path / "latents.zarr"
    values = np.arange(18, dtype=np.float32).reshape(3, 2, 3)
    out = writer(path, statistics_end=datetime(2023, 1, 1, 3))
    out.write(0, values[0])
    with pytest.raises(ValueError, match="incomplete"):
        out.finalize()
    with pytest.raises(FileExistsError):
        writer(path)
    with pytest.raises(ValueError, match="does not match"):
        writer(path, resume=True)
    out = writer(path, resume=True, statistics_end=datetime(2023, 1, 1, 3))
    assert out.completed(0)
    assert not out.completed(1)
    out.write(1, values[1])
    out.write(2, values[2])
    out.finalize()
    ds = open_dataset(str(path))
    assert ds.shape == (3, 2, 1, 3)
    assert ds.variables == ["latent_0000", "latent_0001"]
    np.testing.assert_array_equal(ds[:, :, 0, :], values)
    np.testing.assert_array_equal(ds.latitudes, [50, 51, 52])
    np.testing.assert_allclose(ds.statistics["mean"], values[:2].mean(axis=(0, 2)))
    np.testing.assert_allclose(ds.statistics["stdev"], values[:2].std(axis=(0, 2)), rtol=1e-6)
    assert out.group.attrs["latent_export_complete"]


def test_nonfinite_or_wrong_shape_is_not_committed(tmp_path):
    out = writer(tmp_path / "latents.zarr")
    for values in [np.ones((3, 2)), np.full((2, 3), np.nan)]:
        with pytest.raises(ValueError, match="Expected finite"):
            out.write(0, values)
    assert not out.completed(0)


def test_resume_rejects_changed_representation(tmp_path):
    path = tmp_path / "latents.zarr"
    out = writer(path)
    identity = dict(out.group.attrs["latent_encoding"])
    identity["checkpoint_sha256"] = "checkpoint-b"
    out.group.attrs["latent_encoding"] = identity
    with pytest.raises(ValueError, match="does not match"):
        writer(path, resume=True)
