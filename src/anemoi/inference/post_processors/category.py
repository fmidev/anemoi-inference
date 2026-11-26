# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
import numpy as np

from anemoi.inference.context import Context
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import State

from ..processor import Processor
from . import post_processor_registry


@post_processor_registry.register("category")
class Category(Processor):
    """Replace a group of class fields (e.g. probabilities) by one field holding the code of the most likely class.

    For example the precipitation type as GRIB ``ptype`` (WMO code table 4.201)::

        post_processors:
          - category:
              variable: ptype
              classes:
                preform_rain: 1
                preform_freezing_rain: 3
                preform_snow: 5
                preform_sleet: 7

    and declare the new field so the GRIB output can encode it::

        typed_variables:
          ptype: {mars: {param: ptype, levtype: sfc}}

    A state that contains none of the class fields is passed through unchanged; one that contains
    only some of them is an error.

    Parameters
    ----------
    context : Context
        The runner context.
    metadata : Metadata
        Metadata of the dataset this post-processor handles.
    variable : str
        The new field.
    classes : dict
        ``{field: code}``, at least two.
    missing : float, optional
        Code for points where any class field is NaN. Default 9999.
    keep : bool, optional
        Keep the class fields next to the new one. Default False.
    """

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        variable: str,
        classes: dict[str, float],
        missing: float = 9999,
        keep: bool = False,
    ) -> None:
        super().__init__(context, metadata)
        if not isinstance(classes, dict) or len(classes) < 2:
            raise ValueError(f"category needs a dict of at least two {{field: code}}, got {classes!r}")
        self.variable = variable
        self.classes = dict(classes)
        self.codes = np.array(list(self.classes.values()), dtype=np.float32)
        self.missing = missing
        self.keep = keep

    def process(self, state: State) -> State:
        present = [field for field in self.classes if field in state["fields"]]
        if not present:
            return state
        if len(present) != len(self.classes):
            missing = sorted(set(self.classes) - set(present))
            raise ValueError(f"category: state has {present} but not {missing}")

        stacked = np.stack([np.asarray(state["fields"][field]) for field in self.classes])
        nan = np.isnan(stacked).any(axis=0)
        values = self.codes[np.nan_to_num(stacked, nan=-np.inf).argmax(axis=0)]
        values[nan] = self.missing

        state = state.copy()
        state["fields"] = state["fields"].copy()
        if not self.keep:
            for field in self.classes:
                del state["fields"][field]
        state["fields"][self.variable] = values
        return state

    def __repr__(self) -> str:
        return f"Category(variable={self.variable}, classes={self.classes})"
