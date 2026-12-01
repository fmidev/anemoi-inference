# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import pytest

from anemoi.inference.outputs.raw import RawOutput
from anemoi.inference.schemas import OutputVariableConfig


@pytest.mark.parametrize(
    "input_variables, expected_written",
    [
        pytest.param(None, ["2t", "cp", "z_500"], id="none_input"),
        pytest.param(["cp"], ["cp"], id="single_list_input"),
        pytest.param(["z_500", "cp"], ["cp", "z_500"], id="list_input"),
        pytest.param("cp", ["cp"], id="single_string_input"),
        pytest.param({"select": "cp"}, ["cp"], id="select_string"),
        pytest.param({"select": ["z_500", "cp"]}, ["cp", "z_500"], id="select_list"),
        pytest.param({"drop": ["z", "cp"]}, ["2t", "z_500"], id="drop_list"),
        pytest.param({"drop": "cp"}, ["2t", "z_500"], id="drop_string"),
        pytest.param({"drop": []}, ["2t", "cp", "z_500"], id="drop_empty_list"),
        pytest.param({"select": []}, [], id="select_empty_list"),
    ],
)
def test_output_variables(
    input_variables, expected_written, tmp_path, mocker, basic_context, basic_metadata, basic_state
):
    writer = mocker.patch("anemoi.inference.outputs.raw.np.savez_compressed")
    output = RawOutput(basic_context, basic_metadata, dir=str(tmp_path), variables=input_variables)
    output.write_step(basic_state)
    written = writer.call_args.kwargs

    assert sorted(key.removeprefix("field_") for key in written if key.startswith("field_")) == expected_written


@pytest.mark.parametrize(
    "input_variables",
    [
        pytest.param({"": ["cp"]}, id="empty_dict_key"),
        pytest.param({"rop": ["cp"]}, id="typo"),
        pytest.param({"select": ["cp"], "drop": ["z_500"]}, id="select_and_drop"),
    ],
)
def test_output_variables_failure(input_variables, tmp_path, basic_context, basic_metadata, basic_state):
    with pytest.raises(ValueError):
        variable_config = OutputVariableConfig(variables=input_variables)
        output = RawOutput(basic_context, basic_metadata, dir=str(tmp_path), variables=variable_config)
        output.write_step(basic_state)


@pytest.mark.parametrize(
    "first_step, last_step, written_hours",
    [
        pytest.param(None, None, [0, 6, 12, 18, 24], id="no_limits"),
        pytest.param(None, "12h", [0, 6, 12], id="last_step"),
        pytest.param("18h", None, [18, 24], id="first_step"),
        pytest.param(6, 18, [6, 12, 18], id="both_integer_hours"),
    ],
)
def test_output_step_limits(first_step, last_step, written_hours, tmp_path, mocker, basic_context, basic_metadata, basic_state):
    from datetime import timedelta

    writer = mocker.patch("anemoi.inference.outputs.raw.np.savez_compressed")
    output = RawOutput(
        basic_context,
        basic_metadata,
        dir=str(tmp_path),
        write_initial_state=True,
        first_step=first_step,
        last_step=last_step,
    )

    written = []
    writer.side_effect = lambda *args, **kwargs: written.append(state["step"])

    state = dict(basic_state, step=timedelta(0))
    output.write_initial_state(state)
    for hours in (6, 12, 18, 24):
        state = dict(basic_state, step=timedelta(hours=hours), date=basic_state["date"] + timedelta(hours=hours))
        output.write_state(state)

    assert written == [timedelta(hours=h) for h in written_hours]


def test_output_step_limits_inverted(tmp_path, basic_context, basic_metadata):
    with pytest.raises(ValueError, match="after last_step"):
        RawOutput(basic_context, basic_metadata, dir=str(tmp_path), first_step="96h", last_step="90h")


@pytest.mark.parametrize(
    "module, cls",
    [
        ("anemoi.inference.outputs.grib", "BaseGribOutput"),
        ("anemoi.inference.outputs.gribfile", "GribIoOutput"),
        ("anemoi.inference.outputs.gribfile", "GribFileOutput"),
        ("anemoi.inference.outputs.gribmemory", "GribMemoryOutput"),
        ("anemoi.inference.outputs.netcdf", "NetCDFOutput"),
        ("anemoi.inference.outputs.zarr", "ZarrOutput"),
    ],
)
def test_outputs_accept_step_limits(module, cls):
    """Outputs that list their options explicitly must pass the step limits on to `Output`."""
    import importlib
    import inspect

    klass = getattr(importlib.import_module(module), cls)
    # Skip the classes added by decorators such as `ensure_path` (they take *args, **kwargs)
    klass = next(c for c in klass.__mro__ if "<locals>" not in c.__qualname__ and "__init__" in vars(c))
    parameters = inspect.signature(klass.__init__).parameters
    assert "first_step" in parameters and "last_step" in parameters
