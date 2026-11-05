.. _latent-datasets:

##########################
 Exporting latent datasets
##########################

``anemoi-inference encode`` applies a checkpoint's encoder independently to
analysis snapshots and writes an Anemoi dataset. Neither the latent processor
nor the decoder is executed. The output can be reused for processor experiments
that share a frozen encoder and its preprocessing.

The checkpoint must contain an inference model whose core implements
``encode_snapshot(inputs, time_index, batch_size=1)`` returning a
``(nodes, channels)`` tensor and shard information. The core must expose its
hidden mesh through ``node_attributes.get_coordinates(_graph_name_hidden)``.
The latent forecaster model provides this interface, including
latent state normalisation. Ordinary forecast checkpoints without an encoder
interface are rejected. Checkpoint spatial preprocessors are currently unsupported.

***************
 Configuration
***************

Install the optional dataset and Zarr dependencies alongside the model package
used to produce the checkpoint::

   pip install anemoi-datasets 'anemoi-inference[zarr]'

Example ``encode.yaml``:

.. code:: yaml

   checkpoint: /checkpoints/inference-last.ckpt
   input:
     dataset: /datasets/era5.zarr
   device: cuda
   precision: bf16
   start: 2021-01-01T00:00:00
   end: 2022-12-31T21:00:00
   frequency: 3h
   store: /datasets/latents-2021-2022.zarr
   statistics_start: 2021-01-01T00:00:00
   statistics_end: 2021-12-31T21:00:00
   grid_chunk_size: 8192
   resume: false

Run the export::

   anemoi-inference encode encode.yaml

Dates are inclusive and expressed in UTC without timezone suffixes. The export
frequency is independent of the checkpoint's forecast timestep. Inputs must
provide all required dates and lagged fields; source gaps fail the export rather
than filling latent states with zeros. Normal input and forcing providers are
used to assemble tensors in checkpoint variable order. The checkpoint's model
preprocessors are then applied before encoding.

``precision`` controls encoding arithmetic; archived values are always float32.
Float32 storage preserves the computed values but does not restore information
lost during mixed precision encoding. Use ``precision: '32'`` for full float32
encoding. Mid-processors and physical output post-processors are rejected.

*******************
 Archive and resume
*******************

The local Zarr v2 archive has dimensions
``(time, latent_channel, ensemble=1, hidden_node)``. Channels are named
``latent_0000``, ``latent_0001``, etc. Coordinates are hidden mesh latitude and
longitude in degrees, in encoder node order. Standard ``dates``, ``variables``
and per-channel ``mean``, ``stdev``, ``minimum`` and ``maximum`` statistics allow
reading through ``anemoi.datasets.open_dataset``.

Statistics use only ``statistics_start`` through ``statistics_end``; both default
to the export interval. Set these explicitly to the training period when an
archive also contains validation or test dates. Latent values are not normalised
again using these archive statistics. The processor must receive the same state
that the encoder returned.

An export records its checkpoint SHA-256, input configuration and computation
precision in ``latent_encoding``. Keep checkpoint and source datasets immutable.
With ``resume: true``, mismatching representation metadata, coordinates or dates
are rejected. Completed timestamps are skipped; the first timestamp is re-encoded
to establish and check the archive dimensions. A timestamp is marked complete
only after its data and statistics contributions have been written. Interrupted
writes are recomputed on resume.

``latent_export_complete`` becomes true only after the entire export finishes.
Incomplete archives must not be used for training. Internal ``_completed`` and
``_moments`` arrays support recovery and statistics without rereading the full
latent archive. Do not delete them if the export may need to resume.

Each store has a single writer. For parallel export, assign independent date
ranges and distinct store paths to workers or jobs. Completed partitions can be
combined using Anemoi dataset concatenation. Each partition computes its own
statistics; concatenation is not a replacement for computing training-wide
statistics if subsequent preprocessing requires them.

Static and temporal processor forcings remain separate from the atmospheric
latent archive. Changing trainable forcing embeddings therefore does not require
regenerating the encoded states. Reading the archive during latent-only training
requires a task that accepts encoded states; this command does not modify the
training package or enable that task automatically.
