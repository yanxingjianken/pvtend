Installation
============

.. image:: https://img.shields.io/pypi/v/pvtend.svg
   :target: https://pypi.org/project/pvtend/
   :alt: PyPI version

From PyPI
---------

The simplest way to install ``pvtend``:

.. code-block:: bash

   pip install pvtend

Or with `uv <https://docs.astral.sh/uv/>`_ (fast, Rust-based installer):

.. code-block:: bash

   uv pip install pvtend

From source (development)
-------------------------

.. code-block:: bash

   git clone https://github.com/yanxingjianken/pvtend.git
   cd pvtend
   pip install -e ".[dev]"

With micromamba
---------------

.. code-block:: bash

   micromamba create -f environment.yml
   micromamba activate pvtend_env
   pip install -e ".[dev]"

For ``pvtend-pipeline compute``
-------------------------------

The projection onto the five patterns needs nothing else.  To compute PV tendencies
from weather data, also install the packages that read many files at once (``dask``),
speed up the omega-equation solver (``numba``) and work with spherical harmonics:

.. code-block:: bash

   micromamba install -c conda-forge dask numba pyspharm windspharm

Dependencies
------------

Core:
  numpy, scipy, xarray, pandas, netCDF4, tqdm, matplotlib, scikit-image, cdsapi

PV tendencies from weather data (``pvtend-pipeline compute``):
  dask, numba, pyspharm, windspharm

Maps:
  cartopy

Test:
  pytest, dask

Docs:
  sphinx, sphinx-rtd-theme, nbsphinx
