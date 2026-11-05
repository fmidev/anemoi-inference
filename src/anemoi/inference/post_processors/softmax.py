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
from anemoi.inference.decorators import main_argument
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import State

from ..processor import Processor
from . import post_processor_registry


@post_processor_registry.register("softmax")
@main_argument("variables")
class Softmax(Processor):
    """Turn a group of logit fields into class probabilities, point by point.

    Categorical outputs trained with a cross-entropy loss (e.g. MixtureCrossEntropyLoss, which
    applies log_softmax internally) leave the model as logits. This replaces each listed field
    with its softmax over the group, so the fields sum to 1 at every grid point.

    A state that contains none of the variables is passed through unchanged; one that contains
    only some of them is an error.

    Parameters
    ----------
    context : Context
        The runner context.
    metadata : Metadata
        Metadata of the dataset this post-processor handles.
    variables : list of str
        The class fields, in any order; at least two.
    """

    def __init__(self, context: Context, metadata: Metadata, *, variables: list[str]) -> None:
        super().__init__(context, metadata)
        if isinstance(variables, str) or len(variables) < 2:
            raise ValueError(f"softmax needs a list of at least two variables, got {variables!r}")
        self.variables = list(variables)

    def process(self, state: State) -> State:
        present = [name for name in self.variables if name in state["fields"]]
        if not present:
            return state
        if len(present) != len(self.variables):
            missing = sorted(set(self.variables) - set(present))
            raise ValueError(f"softmax: state has {present} but not {missing}")

        logits = np.stack([np.asarray(state["fields"][name], dtype=np.float64) for name in self.variables])
        logits = logits - logits.max(axis=0, keepdims=True)  # stable: exp of values <= 0
        weights = np.exp(logits)
        probabilities = weights / weights.sum(axis=0, keepdims=True)

        state = state.copy()
        state["fields"] = state["fields"].copy()
        for name, values in zip(self.variables, probabilities):
            state["fields"][name] = values.astype(np.asarray(state["fields"][name]).dtype)
        return state

    def __repr__(self) -> str:
        return f"Softmax(variables={self.variables})"
