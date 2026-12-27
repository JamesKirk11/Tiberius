Installation
============

.. _installation:

Tiberius requires Python 3.11 or newer. If you use conda, you can create a
fresh environment with Python 3.12:

.. code-block:: bash

   conda create -n Tiberius python=3.12
   conda activate Tiberius


Next you'll need to download the repository from GitHub, cd into the directory and pip install within the ``Tiberius`` directory. In a terminal, this would look like:

.. code-block:: bash

   git clone https://github.com/JamesKirk11/Tiberius.git
   cd Tiberius
   python -m pip install -e .


.. note::

   If the Gaussian process package ``george`` fails to install, install it
   from conda-forge and retry from the ``Tiberius`` directory:

   .. code-block:: bash

      conda install -c conda-forge george
      python -m pip install -e .

After this, you'll want to add the following to your ``~/.bashrc`` file (or equivalent):

.. code-block:: bash

  export PYTHONPATH="${PYTHONPATH}:/path/to/Tiberius"

You'll also need to download the stellar models and instrument throughputs for ``ExoTiC-LD`` (to calculate limb darkening coefficients) following the instructions `here <https://exotic-ld.readthedocs.io/en/latest/views/installation.html>`_.

Finally, if you want to run JWST stage 1 extraction, you'll also need to install STScI's ``jwst`` pipeline, following the instructions `here <https://jwst-pipeline.readthedocs.io/en/latest/getting_started/install.html>`_. Note: it's probably best to create another separate conda environment for the ``jwst`` pipeline, like:

.. code-block:: bash

 conda create -n JWST

The ``jwst`` and ``Tiberius`` functionality are never needed to be run simultaneously, hence they can be in different environments.
