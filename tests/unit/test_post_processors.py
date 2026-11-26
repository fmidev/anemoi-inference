# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
from typing import cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from anemoi.inference.metadata import Metadata
from anemoi.inference.post_processors.assign import AssignMask
from anemoi.inference.post_processors.extract import ExtractMask
from anemoi.inference.post_processors.extract import ExtractSlice
from anemoi.inference.types import State


def test_assign_mask_supporting_array(
    mocker: MockerFixture,
    state: State,
    assign_mask_npy: str,
):
    # mock the context to return the mask when load_supporting_array is called
    mask = np.load(assign_mask_npy)
    metadata = cast(Metadata, mocker.MagicMock())
    metadata.load_supporting_array.return_value = mask
    processor = AssignMask(mocker.MagicMock(), metadata, mask="some_supporting_array")

    # check that load_supporting_array was called with the correct name
    metadata.load_supporting_array.assert_called_once_with("some_supporting_array")

    # check that the indexer is set correctly
    np.testing.assert_equal(processor.indexer, mask)

    # check that assignment works as expected
    new_state = processor.process(state)
    assert new_state["latitudes"].shape[0] == mask.shape[0]
    assert np.isnan(new_state["latitudes"]).sum() == (~mask).sum()
    for field in new_state["fields"]:
        assert new_state["fields"][field].shape[0] == mask.shape[0]
        assert np.isnan(new_state["fields"][field]).sum() == (~mask).sum()


def test_assign_mask_npy(
    mocker: MockerFixture,
    state: State,
    assign_mask_npy: str,
):
    mask = np.load(assign_mask_npy)

    # mock the context just because AssignMask requires it
    metadata = cast(Metadata, mocker.MagicMock())
    processor = AssignMask(mocker.MagicMock(), metadata, mask=assign_mask_npy)

    # check that nothing was done with the context
    metadata.load_supporting_array.assert_not_called()

    # check that the indexer is set correctly
    np.testing.assert_equal(processor.indexer, mask)

    # check that assignment works as expected
    new_state = processor.process(state)
    assert new_state["latitudes"].shape[0] == mask.shape[0]
    assert np.isnan(new_state["latitudes"]).sum() == (~mask).sum()
    for field in new_state["fields"]:
        assert new_state["fields"][field].shape[0] == mask.shape[0]
        assert np.isnan(new_state["fields"][field]).sum() == (~mask).sum()


def test_extract_mask_supporting_array(
    mocker: MockerFixture,
    state: State,
    extract_mask_npy: str,
):

    # mock the context to return the mask when load_supporting_array is called
    mask = np.load(extract_mask_npy)
    metadata = cast(Metadata, mocker.MagicMock())
    metadata.load_supporting_array.return_value = mask
    processor = ExtractMask(mocker.MagicMock(), metadata, mask="some_supporting_array")

    # check that load_supporting_array was called with the correct name
    metadata.load_supporting_array.assert_called_once_with("some_supporting_array")

    # check that the indexer is set correctly
    np.testing.assert_equal(processor.indexer, mask)

    # check that extraction works as expected
    new_state = processor.process(state)
    assert new_state["latitudes"].shape[0] == mask.sum()
    for field in new_state["fields"]:
        assert new_state["fields"][field].shape[0] == mask.sum()
        assert np.all(new_state["fields"][field] == state["fields"][field][mask])


def test_extract_mask_npy(
    mocker: MockerFixture,
    state: State,
    extract_mask_npy: str,
):
    mask = np.load(extract_mask_npy)

    # mock the context just because ExtractMask requires it
    metadata = cast(Metadata, mocker.MagicMock())
    processor = ExtractMask(mocker.MagicMock(), metadata, mask=extract_mask_npy)

    # check that nothing was done with the context
    metadata.load_supporting_array.assert_not_called()

    # check that the indexer is set correctly
    np.testing.assert_equal(processor.indexer, mask)

    # check that extraction works as expected
    new_state = processor.process(state)
    assert new_state["latitudes"].shape[0] == mask.sum()
    for field in new_state["fields"]:
        assert new_state["fields"][field].shape[0] == mask.sum()
        assert np.all(new_state["fields"][field] == state["fields"][field][mask])


def test_extract_slice(
    mocker: MockerFixture,
    state: State,
):
    slice_args = (0, 25)
    extract_slice = slice(*slice_args)

    # mock the context just because ExtractSlice requires it
    metadata = cast(Metadata, mocker.MagicMock())
    processor = ExtractSlice(mocker.MagicMock(), metadata, *slice_args)

    # check that nothing was done with the context
    metadata.load_supporting_array.assert_not_called()

    # check that the indexer is set correctly
    np.testing.assert_equal(processor.indexer, extract_slice)

    # check that extraction works as expected
    new_state = processor.process(state)
    assert new_state["latitudes"].shape[0] == 25
    for field in new_state["fields"]:
        assert new_state["fields"][field].shape[0] == 25
        assert np.all(new_state["fields"][field] == state["fields"][field][extract_slice])


def test_softmax(mocker: MockerFixture):
    from anemoi.inference.post_processors.softmax import Softmax

    rng = np.random.default_rng(0)
    names = ["preform_rain", "preform_sleet", "preform_snow", "preform_freezing_rain"]
    logits = {name: (rng.normal(size=50) * 30).astype(np.float32) for name in names}  # large: overflow check
    state = cast(State, {"fields": dict(logits, **{"2t": np.ones(50, dtype=np.float32)})})
    processor = Softmax(mocker.MagicMock(), cast(Metadata, mocker.MagicMock()), variables=names)

    new_state = processor.process(state)
    probabilities = np.stack([new_state["fields"][name] for name in names])
    expected = np.exp(np.stack([logits[name] for name in names]).astype(np.float64))
    expected /= expected.sum(axis=0)

    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=0), 1.0, rtol=1e-6)
    np.testing.assert_allclose(probabilities, expected, rtol=1e-5, atol=1e-30)
    assert new_state["fields"]["preform_rain"].dtype == np.float32
    np.testing.assert_equal(new_state["fields"]["2t"], state["fields"]["2t"])  # others untouched
    np.testing.assert_equal(state["fields"]["preform_rain"], logits["preform_rain"])  # input not modified

    # states without the group pass through; partial groups are an error
    other = cast(State, {"fields": {"2t": np.ones(5)}})
    assert processor.process(other) is other
    with pytest.raises(ValueError, match="but not"):
        processor.process(cast(State, {"fields": {"preform_rain": np.ones(5)}}))


def test_category(mocker: MockerFixture):
    from anemoi.inference.post_processors.category import Category

    classes = {"preform_rain": 1, "preform_freezing_rain": 3, "preform_snow": 5, "preform_sleet": 7}
    probabilities = np.array(
        [
            [0.7, 0.1, 0.1, 0.1],  # rain
            [0.1, 0.6, 0.2, 0.1],  # freezing rain
            [0.1, 0.1, 0.5, 0.3],  # snow
            [0.2, 0.1, 0.3, 0.4],  # sleet
            [0.5, np.nan, 0.3, 0.2],  # missing
        ],
        dtype=np.float32,
    ).T
    fields = {name: probabilities[i] for i, name in enumerate(classes)}
    state = cast(State, {"fields": dict(fields, **{"2t": np.ones(5, dtype=np.float32)})})
    processor = Category(mocker.MagicMock(), cast(Metadata, mocker.MagicMock()), variable="ptype", classes=classes)

    new_state = processor.process(state)
    np.testing.assert_equal(new_state["fields"]["ptype"], [1, 3, 5, 7, 9999])
    assert sorted(new_state["fields"]) == ["2t", "ptype"]
    assert "preform_rain" in state["fields"]  # input not modified

    kept = Category(mocker.MagicMock(), mocker.MagicMock(), variable="ptype", classes=classes, keep=True).process(state)
    assert set(kept["fields"]) == set(state["fields"]) | {"ptype"}

    other = cast(State, {"fields": {"2t": np.ones(5)}})
    assert processor.process(other) is other
    with pytest.raises(ValueError, match="but not"):
        processor.process(cast(State, {"fields": {"preform_rain": np.ones(5)}}))
