# NEMOVIEW - Visualization tool for NEMO ensembles.


[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg?style=plastic)](https://www.python.org/)
[![maint](https://img.shields.io/maintenance/yes/2026?style=plastic)]()
[![down](https://img.shields.io/pypi/dm/nemoview?style=plastic)]()
[![commit](https://img.shields.io/github/last-commit/LeonardoESousa/nemoview?style=plastic)]()

## An application for analysis and visualization of results from NEMO ensemble calculations. 


<img src="Tutorial/Figures/nemoview_front.png" alt="Alt Text" width="2000">


## Quick Guide

1 - Read the [tutorial](https://github.com/LeonardoESousa/nemoview/tree/main/Tutorial/Tutorial.md) while the application loads. 

2 - Examples of ensemble files for testing can be found [here](https://github.com/LeonardoESousa/nemoview/tree/main/Tutorial).

## Installing stream_conv with NEMO 2.1 and spec2epsilon

In a fresh Python 3.12 virtual environment with Git installed, run

```sh
python -m pip install git+https://github.com/LeonardoESousa/nemoview.git@stream_conv git+https://github.com/LeonardoESousa/spec2epsilon.git@6e37ad497502e5735d915aed01efe06d8005eb81
python -m pip check
```

NemoView installs the tested revision of NEMO from `twocalc_rot` automatically.

## Installing the released or default version

The easiest way to install is to use pip:

`pip install nemoview`

This will install the latest released version.

To install the version with the latest commit, run:

`pip install git+https://github.com/LeonardoESousa/nemoview`

**NOTE**: It is recommended that you install **NEMOview** within a virtual enviroment.

## How to use it?

Once installed, use the command:

`nemoview`

The application will open in your browser.

## Tutorial

For details on the analyses available in **NEMOview**, check the [tutorial](https://github.com/LeonardoESousa/nemoview/tree/main/Tutorial/Tutorial.md).
## NEMO 2.1 integration

Launch with `nemoview`. Upload 2.x CSV ensembles and group states by molecule.
For older 2.x data without signed dipole changes, raw emission remains
available. Select final-state-only reorganization on upload to compute
rates with that earlier solvent model. NEMO 1.x files are unsupported.

NEMO supplies the state limits, local branching fractions, instantaneous
relaxation routes, unresolved populations and time evolution. Excitation
changes kinetic yields only. The table and diagram use a display cutoff.
Full local rates and integrated terminal yields have separate downloads.
The provenance panel includes file hashes and shows vacuum-root matching
scores and the PCM correction when present.
