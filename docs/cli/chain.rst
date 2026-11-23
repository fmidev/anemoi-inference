.. _chain-command:

###############
 Chain Command
###############

The ``chain`` command runs several ``anemoi-inference run`` processes side
by side, for example a forecaster and a temporal downscaler, and hands
the states of one to the next **in memory**. Each process can use its own
Python environment, so the models do not need compatible versions of
``anemoi-models`` (or ``torch``).

Unlike :ref:`couple-command`, which forks one interpreter and exchanges
forcings step by step, ``chain`` starts independent programs. They are
connected only by an exchange directory on ``/dev/shm``.

************
 Description
************

.. code:: console

   % anemoi-inference chain chain.yaml date=2026-04-20T00:00:00 lead_time=60h seed=1000

Every ``key=value`` argument is passed to every step. Example
``chain.yaml``:

.. code:: yaml

   exchange_root: /dev/shm/anemoi-chain   # one sub-directory per run: {exchange}
   grace_period: 30                       # SIGTERM -> SIGKILL delay when stopping steps
   steps:
     aila:
       command: /opt/models/aila/venv/bin/anemoi-inference run
       config: /opt/models/aila/config.yaml
       gpus: [0]                          # CUDA_VISIBLE_DEVICES: indices or MIG UUIDs
       overrides: {output.shm.dir: "{exchange}"}
     hourglass:
       command: /opt/models/hourglass/venv/bin/anemoi-inference run
       config: /opt/models/hourglass/config.yaml
       gpus: [1]
       overrides: {input.data.shm.dir: "{exchange}"}

The keys of each step are:

``command``
   The program and its arguments, as a string or a list. The default is
   ``anemoi-inference run``.

``config``
   The run configuration. A relative path is resolved from the directory
   of ``chain.yaml``.

``gpus``
   Optional. The value is put in ``CUDA_VISIBLE_DEVICES``.

``env``
   Optional. Extra environment variables.

``overrides``
   Optional. ``key: value`` pairs passed to this step. ``{exchange}`` and
   ``{run_id}`` are substituted.

``cwd``
   Optional. The working directory of the step.

The output of the steps is relayed with a ``[step]`` prefix on each line.
If a step exits non-zero or is killed, ``chain`` does three things:

-  writes ``ERROR`` in the exchange directory, so the other steps stop
   waiting at once;
-  stops the other steps (SIGTERM, then SIGKILL after ``grace_period``);
-  exits with the failing step's code.

SIGTERM or SIGINT sent to ``chain`` itself is handled the same way. The
exchange directory is removed at the end, unless ``--keep`` is given.

*******************
 Exchange contract
*******************

The producer uses the ``shm`` output, and the consumer uses the ``shm``
input:

.. code:: yaml

   # producer
   output:
     shm:
       dir: ...           # set by chain
       max_pending: 4     # pause while this many states are unconsumed (0 = no limit, else >= 2)
       timeout: 3600

   # consumer
   input:
     shm:
       dir: ...           # set by chain
       timeout: 3600
       rename: {}         # {producer_name: consumer_name}
       grid_tolerance: 1.0e-4

These files appear in the exchange directory. Each one is written as
``<name>.part`` and then renamed, and the rename is atomic, so **a file
that exists is complete**.

-  ``request.json``: written by the consumer when its runner starts. It
   lists the variables the consumer's checkpoint needs.
-  ``manifest.json`` and ``grid.npz``: written by the producer. They give
   the order of the variables and the grid. The consumer checks the grid
   against its checkpoint.
-  ``<YYYYmmddTHHMMSS>.npy``: one state, float32, shaped ``(variables,
   points)``. The consumer reads it with a memory map and deletes the
   states that are older than the window it is waiting for.
-  ``DONE``: no more states will come.
-  ``ERROR``: the reason for a failure. A reader that is waiting raises
   an error immediately.

Because the consumer asks for its variables, a new consumer model with
different inputs needs no change on the producer side. A variable the
producer cannot provide is reported on both sides. A different grid is
reported by the consumer.

The ``shm`` input provides only the producer's states. The consumer
reads its forcings from other inputs, for example
``constant_forcings: {dataset: ...}``.

***********
 Kubernetes
***********

-  Run all steps in one container. The image holds one environment per
   model, for example ``/opt/models/<name>/{venv,checkpoint,config.yaml}``,
   and its entrypoint is ``anemoi-inference chain``.
-  Mount a memory-backed volume on ``/dev/shm``, because the default is
   64 MB: ``emptyDir: {medium: Memory, sizeLimit: 4Gi}``. Peak usage is
   about ``(max_pending + 1) × state size``. These pages count against
   the container's memory limit.
-  MIG: each step sees one MIG device through ``gpus: [MIG-...]``. Give
   the pod two devices so that the steps run in parallel. Data moves
   through host memory, so this works with MIG, with time-slicing and
   with whole GPUs.
