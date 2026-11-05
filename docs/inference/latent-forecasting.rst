.. _latent-forecasting:

####################
 Latent forecasting
####################

The ``latent-forecast`` runner supports models with separate encoder,
conditioning, latent processor and decoder interfaces. It offers two ways to
advance the same trained model:

* ``rollout: latent`` encodes the initial analysis once and advances the latent
  state directly. Decoding is performed only at requested output leads.
* ``rollout: physical`` decodes each processor step and feeds the postprocessed
  prognostic fields back through the encoder. Intermediate decodes are required
  for feedback even if those leads are not written to output.

Both modes reuse the checkpoint's model preprocessing, postprocessing and
bounding operations, and the normal inference input and output providers.
The runner does not call the end-to-end model ``forward`` method; its training
loss/decode schedule does not control inference output times.

***************
 Configuration
***************

.. code:: yaml

   checkpoint: /checkpoints/inference-last.ckpt
   runner:
     latent-forecast:
       rollout: latent
       output_lead_times: [6h, 12h, 36h, 48h, 54h, 96h]
   input:
     dataset: /datasets/analyses.zarr
   date: 2023-01-01T00:00:00
   lead_time: 96h
   device: cuda
   precision: bf16
   write_initial_state: true
   output:
     netcdf:
       path: /forecasts/forecast.nc

Run with the standard command::

   anemoi-inference run forecast.yaml

Change ``rollout`` to ``physical`` to compare physical autoregression with
persistent latent rollout. Omitting ``output_lead_times`` outputs every positive
processor step. Explicit leads may be durations or integers denoting hours;
they must be unique, nonnegative multiples of the model timestep within
``lead_time``. Outputs are emitted in chronological order. Processing stops at
the last requested lead.

Output leads are independent of the training loss times. A checkpoint trained
with a six-hour processor still advances in six-hour increments; requesting
three-hour output cannot change its learned integration interval. A processor
trained for another interval must be used for those steps.

``write_initial_state: true`` writes the input analysis at lead zero, as in the
standard runner. To inspect the encoder/decoder reconstruction instead, request
zero explicitly and disable the initial analysis output:

.. code:: yaml

   runner:
     latent-forecast:
       rollout: latent
       output_lead_times: [0h]
   lead_time: 0h
   write_initial_state: false

Positive leads may also be included alongside zero. Reconstruction output does
not replace the initial latent state used for forecasting.

***************************
 Forcings and output paths
***************************

Static processor conditioning is embedded once per forecast. Target-time
forcings are loaded or computed through the existing tensor handlers for every
processor step, including steps without decoded output. Decoder forcing features
are taken from that same target valid time. Physical feedback copies only the
prognostic output fields; diagnostic predictions do not become encoder inputs.

Normal output writers, output post-processors and the ``truth`` output wrapper
remain available. Writer-level variable and frequency filters apply to the
states emitted by the runner; they do not choose which states the runner decodes.
Use ``output_lead_times`` to avoid unnecessary decoding in latent mode. This
includes irregular output schedules in NetCDF and Zarr.

Physical mid-processors can be used with ``rollout: physical`` and their changes
are included in the next encoder input. They are rejected for latent rollout,
since they would otherwise alter the output without updating the persistent
latent state. Boundary forcing updates and checkpoint spatial preprocessors are
currently unsupported and rejected.

*****************
 Model interface
*****************

The runner requires named-dataset metadata and a model core exposing the trained
``step`` plus these methods:

* ``encode_snapshot(inputs, time_index, batch_size=1)``
* ``static_condition(inputs, batch_size=1)``
* ``condition(inputs, time_index, batch_size=1, static=...)``
* ``advance(latent, condition, batch_size=1, shard_sizes_hidden=..., step=...)``
* ``decode_snapshot(latent, inputs, time_index, batch_size=1, ensemble_size=1,
  shard_sizes_hidden=..., in_out_sharded=...)``

The model interface also provides per-dataset ``pre_processors`` and
``post_processors``. The core is responsible for latent normalisation and
physical bounding. The latent forecaster model implements this interface.
No import of a particular model class is required by the runner.

Checkpoint timing metadata is adapted in memory to independent analysis inputs
at offset zero and one-step outputs. Training checkpoints may describe future
forcing inputs and sparse decoded loss steps; those offsets must not cause
inference to retrieve future atmospheric analyses. The checkpoint file is not
modified. The same timing adapter is used when exporting named-dataset encoder
states with ``anemoi-inference encode``.

This runner operates on one device per forecast. Multiple independent forecasts
or archive partitions can be assigned to separate devices. It does not provide
a model-parallel execution path.
