# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any

import numpy as np
from anemoi.utils.dates import frequency_to_timedelta

from .config.encode import EncodeConfiguration
from .latent_dataset import LatentDatasetWriter
from .lazy import torch
from .runner import RunnerClasses
from .runners.default import DefaultRunner
from .runners.latent_forecast import LatentCheckpoint

LOG = logging.getLogger(__name__)


class LatentEncoder(DefaultRunner):
    """Encode independent analyses using the checkpoint's input processing."""

    def __init__(self, config: EncodeConfiguration) -> None:
        super().__init__(config, classes=RunnerClasses(checkpoint=LatentCheckpoint))
        self.export_config = config

    def encode(self, date: datetime) -> np.ndarray:
        """Return the normalised latent state for one analysis date."""
        tensors = {}
        for name, handler in self.tensor_handlers.items():
            metadata = self.checkpoint.multi_dataset_metadata[name]
            dates = [date + lag for lag in metadata.lagged]
            states = [
                inputs[name].create_input_state(dates=dates)
                for inputs in (self.prognostics_inputs, self.constant_forcings_inputs, self.dynamic_forcings_inputs)
            ]
            state = self._combine_states(*states)
            values = handler.prepare_input_tensor(state)
            tensor = torch.as_tensor(np.swapaxes(values, -2, -1)[None, :, None], device=self.device)
            tensors[name] = self.model.pre_processors[name](tensor, in_place=False)
        latent, _ = self.model.model.encode_snapshot(tensors, next(iter(tensors.values())).shape[1] - 1, batch_size=1)
        if latent.ndim != 2:
            raise ValueError(f"Expected a (nodes, channels) latent tensor, got {tuple(latent.shape)}")
        return latent.detach().float().cpu().numpy().T

    def execute(self) -> None:
        """Write the selected dates without running the processor or decoder."""
        core = self.model.model
        if not callable(getattr(core, "encode_snapshot", None)):
            raise TypeError("The checkpoint model must implement encode_snapshot().")
        if len(getattr(self.model, "spatial_pre_processors", {})):
            raise ValueError("Latent export does not yet support checkpoint spatial preprocessors.")
        self.model.eval()
        config = self.export_config
        interval = config.end - config.start
        frequency = frequency_to_timedelta(config.frequency)
        dates = np.array(
            [config.start + i * frequency for i in range(interval // frequency + 1)], dtype="datetime64[s]"
        )
        coordinates = core.node_attributes.get_coordinates(core._graph_name_hidden).detach().cpu().numpy()
        with open(self.checkpoint.path, "rb") as stream:
            checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        identity: dict[str, Any] = {
            "checkpoint_sha256": checkpoint_hash,
            "precision": str(self.autocast),
            "inputs": config.model_dump(
                mode="json",
                include={
                    "input",
                    "constant_forcings",
                    "dynamic_forcings",
                    "pre_processors",
                    "patch_metadata",
                    "seed",
                    "typed_variables",
                    "development_hacks",
                },
            ),
        }
        writer = None
        with (
            torch.inference_mode(),
            torch.autocast(device_type=self.device.type, dtype=self.autocast, enabled=self.autocast != torch.float32),
        ):
            try:
                for index, date in enumerate(dates):
                    if writer is not None and writer.completed(index):
                        continue
                    values = self.encode(date.astype("datetime64[us]").item())
                    if writer is None:
                        writer = LatentDatasetWriter(
                            config.store,
                            dates,
                            np.rad2deg(coordinates),
                            values.shape[0],
                            identity=identity,
                            frequency=config.frequency,
                            resume=config.resume,
                            grid_chunk_size=config.grid_chunk_size,
                            statistics_start=config.statistics_start,
                            statistics_end=config.statistics_end,
                        )
                    if not writer.completed(index):
                        writer.write(index, values)
                    LOG.info("Encoded %s (%d/%d)", date, index + 1, len(dates))
                writer.finalize()
            finally:
                self.complete_forecast_hook()
