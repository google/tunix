Tuning
======

Fine-tuning examples using Google Tunix.

Notebooks
---------

The following notebooks provide comprehensive examples of different fine-tuning techniques:

* ``sft/qlora_gemma.ipynb`` - LoRA and QLoRA fine-tuning with Gemma models. Demonstrates parameter-efficient fine-tuning techniques using low-rank adaptation.
* ``rl/math_gsm8k/v1/grpo_gemma.ipynb`` - GRPO (Group Relative Policy Optimization) reinforcement learning. Shows how to fine-tune models using policy optimization for improved response generation.
* ``sft/dpo_gemma.ipynb`` - DPO (Direct Preference Optimization). Demonstrates preference-based fine-tuning to align model outputs with desired behaviors.
* ``distillation/logit_distillation.ipynb`` - Knowledge distillation from larger models. Shows how to transfer knowledge from a teacher model to a student model.

Subdirectories
--------------

``rl/``
~~~~~~~

Reinforcement learning examples, one folder per task (``deepswe/``, ``frozenlake/``, ``math_gsm8k/``, ``openmath/``, ``deepscaler/``):

* The top of each task folder holds the distributed RL driver and the task files both RL stacks share.
* ``v1/`` holds the legacy drivers and launch scripts, for example ``math_gsm8k/v1/grpo/`` and ``math_gsm8k/v1/ppo/`` (GRPO and PPO on GSM8K) and ``math_gsm8k/v1/README.md`` (hardware resource requirements for RL training).
* ``common/`` holds trajectory analysis tools, and ``remote_execution/`` the remote execution demos.

``sft/``
~~~~~~~~

Supervised fine-tuning and preference tuning notebooks, and ``vlm_training.py``. The MTNT translation launch scripts are in the repository's top-level ``examples/sft/mtnt/``.

``distillation/``
~~~~~~~~~~~~~~~~~

Knowledge distillation notebooks.

``model_load/``
~~~~~~~~~~~~~~~

Examples for loading models from different formats:

* ``from_safetensor_load/`` - Contains notebooks for loading Gemma2 and Gemma3 models from safetensors format

  * ``gemma2_model_load.ipynb``
  * ``gemma3_model_load.ipynb``

GCE VM Setup for Fine-Tuning
----------------------------

1. Create TPU VM
~~~~~~~~~~~~~~~~

Create a v5litepod-8 TPU VM in GCE:

* SW version: ``v2-alpha-tpuv5-lite``
* Name: ``v5-8``

Reference: `TPU Runtime Versions <https://docs.cloud.google.com/tpu/docs/runtimes?hl=en&_gl=1*1tpeg3j*_ga*MTk1NzE5MjMyNy4xNzYwOTEwNjk3*_ga_WH2QY8WWF5*czE3NjIxNTU1OTEkbzE3JGcwJHQxNzYyMTU1NTkxJGo2MCRsMCRoMA..#training-v5p-v5e>`_

2. Configure VM
~~~~~~~~~~~~~~~~

SSH into the VM using the supplied gcloud command, then run:

.. code-block:: bash

  # Create .env file with required credentials
  vim .env

  # Download and install Anaconda
  curl -O https://repo.anaconda.com/archive/Anaconda3-2025.06-0-Linux-x86_64.sh
  bash ~/Anaconda3-2025.06-0-Linux-x86_64.sh  # always input "yes"/enter
  source ~/.bashrc

  # Create conda environment (Python 3.12 - MUST BE 12, NOT 11!)
  conda create -n colab python=3.12 -y
  conda activate colab

  # Install dependencies
  pip install 'ipykernel<7' jupyterlab
  pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  pip install --upgrade clu

Reference: `Run JAX on TPU <https://docs.cloud.google.com/tpu/docs/run-calculation-jax>`_

Exit the SSH session after setup is complete.

3. Connect from Local Machine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From your local machine, run the following to connect to Jupyter Lab:

.. code-block:: bash

  gcloud compute tpus tpu-vm ssh v5-8 --zone=us-west1-c \
    -- -L 8080:localhost:8080 -L 6006:localhost:6006 \
    "source \$HOME/anaconda3/etc/profile.d/conda.sh && \
    conda activate colab && \
    jupyter lab \
      --ServerApp.allow_origin='https://colab.research.google.com' \
      --port=8080 \
      --no-browser \
      --ServerApp.port_retries=0 \
      --ServerApp.allow_credentials=True"

Reference: `Local Runtimes in Colab <https://research.google.com/colaboratory/local-runtimes.html>`_

4. Environment Variables
~~~~~~~~~~~~~~~~~~~~~~~~

Example ``.env`` file:

.. code-block:: bash

  HF_TOKEN=
  KAGGLE_USERNAME=
  KAGGLE_KEY=
  WANDB_API_KEY=

Loading Saved Safetensors Models
--------------------------------

To load a saved safetensors model back into JAX (with a given local_path):

.. code-block:: python

  import os
  import jax
  import jax.numpy as jnp
  from tunix.models.gemma3 import params_safetensors as params_safetensors_lib


  local_path = '[PLACEHOLDER]'
  MESH = [(1, 1), ("fsdp", "tp")]

  mesh = jax.make_mesh(*MESH, axis_types=(jax.sharding.AxisType.Auto,) * len(MESH[0]))
  with mesh:
    model = params_safetensors_lib.create_model_from_safe_tensors(
        os.path.abspath(local_path), (model_config), mesh, dtype=jnp.bfloat16
    )

Notes
-----

* **IMPORTANT**: Use ``%pip`` not ``!pip`` in notebooks!
* Python 3.12 is the recommended version
