# DiffusionModels

[![CI Tests](https://github.com/DiaaEddinH/DiffusionModels/actions/workflows/CI_tests.yaml/badge.svg)](https://github.com/DiaaEddinH/DiffusionModels/actions/workflows/CI_tests.yaml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A PyTorch library for **score-based diffusion models**, built with **lattice field theory** applications in mind. It provides configurable models, noise schedules and samplers, a training loop, etc. 

(This code was developed along my PhD work and so it contains a set of tools for analysing generated samples like moments, cumulants, bootstrap errors, and random-effects meta-analysis across runs, which may or may not interest you.)

The framework is not tied to lattice field theory. It can work on generic datasets, but the design choices (observables, samplers, analysis tooling) are aimed at LFTs.

The theoretical setup follows the SDE formulation of Song et al., [*Score-Based Generative Modeling through Stochastic Differential Equations*](https://arxiv.org/abs/2011.13456).

## Features

- **Models:** `ScoreModel` (with exponential-moving-average weights and checkpointing), `EnergyBasedModel`, and `FlowMatchingModel`
- **Networks:** `LinearNet`, `UNet` (with optional attention), `ResNet`, and circular-convolution layers (`CConv2d`, `CConv3d`, `CConv4d`) suited to periodic lattices
- **Noise schedules:** `GeometricSchedule` and `LinearSchedule`
- **Samplers:** Euler-Maruyama, Stochastic Heun, angular variants, Metropolis-adjusted variants (e.g. MAALA), and a winding-jump sampler, composed from reusable mixins
- **Config-driven experiments:** YAML configs with dotted-path command-line overrides, and registries for plugging in your own networks, schedules and samplers
- **Training:** a `Trainer` with early stopping, LR schedulers, checkpointing, run metadata logging, and optional multi-GPU training via DDP
- **Analysis:** moments, cumulants, bootstrap error estimates, and random-effects meta-analysis, with an optional [Snakemake](https://snakemake.readthedocs.io) pipeline to automate it

## Installation

**Requirements**

- Python 3.11 or later
- [Conda](https://docs.conda.io/en/latest/miniconda.html) (e.g. via miniforge), recommended
- Snakemake (optional, for the analysis pipeline)

**Setup**

Installation via pip:
```bash
pip install git+https://github.com/DiaaEddinH/DiffusionModels.git
```
Alternatively, you may install via clone:
```bash
git clone https://github.com/DiaaEddinH/DiffusionModels.git
cd DiffusionModels

# Option 1: create the provided conda environment (named score_env)
conda env create -f environment.yml
conda activate score_env

# Option 2: use your own Python 3.11+ environment
# (PyTorch is installed as a dependency)

pip install -e .
```

To also install the development tools (pytest, ruff, mypy, pre-commit, ...):

```bash
pip install -e ".[dev]"
```

## Quick start

The repository ships with a small end-to-end example on a synthetic 2D double-peak Gaussian mixture.

### 1. Train

```bash
python train_example.py
```

This reads `configs/example_config.yaml`, trains a score model, and writes checkpoints and weights to `data/checkpoints/` and `data/weights/`. Training logs go to `logs/runs/`.

### 2. Sample

```bash
python sample_example.py
```

This loads the trained weights (using the EMA parameters) and draws samples with the sampler specified in the config. Saving the samples is left to you (e.g. as `.npy` in `data/samples/`).

### What the example does

```python
from diffusion_models.config.config import (
    ExperimentConfig, NETWORK_REGISTRY, SCHEDULE_REGISTRY,
)
from diffusion_models.models.models import ScoreModel
from diffusion_models.networks.networks import LinearNet
from diffusion_models.noise.noise_scheduler import GeometricSchedule
from diffusion_models.trainer import Trainer

# Make components available to the YAML config under short aliases
NETWORK_REGISTRY.register("linear")(LinearNet)
SCHEDULE_REGISTRY.register("geometric")(GeometricSchedule)

config = ExperimentConfig.from_yaml("configs/example_config.yaml")
model = ScoreModel.from_config(config)
trainer = Trainer.from_config(model, config)
trainer.train(loader=data_loader)  # any torch DataLoader
```

## Configuration

Experiments are described by a single YAML file (see [`configs/example_config.yaml`](configs/example_config.yaml)). Each component section has a `name` (resolved through a registry) and a `params` block passed to its constructor:

```yaml
network:
    name: linear
    params:
        in_channels: 2
        channels: [4, 4]
        time_channels: 24

schedule:
    name: geometric
    params:
        sigma_min: 1.0
        sigma_max: 10.0

optimizer:
    name: adam
    params:
        lr: 2.0e-3

sampler:
    name: euler_maruyama
    params:
        num_steps: 500
```

The top-level sections are `network`, `schedule`, `model`, `optimizer`, `lr_scheduler`, `trainer`, `run`, `sampler`, and `extra`. Optimizers and LR schedulers are resolved automatically from `torch.optim`.

### Registering your own components

Networks, schedules and samplers are looked up by alias. Register your own with a decorator, then refer to it by name in the YAML:

```python
from diffusion_models.config.config import NETWORK_REGISTRY

@NETWORK_REGISTRY.register("my_net")
class MyNet(torch.nn.Module):
    ...
```

### Command-line overrides

Scripts that use `parse_config` accept a config path and dotted-path overrides:

```bash
python my_script.py --config configs/example_config.yaml \
    --set trainer.file_path=run002 \
    --set run.N_epochs=100
```
<!-- 
## Analysing samples

The `diffusion_models.stats` and `diffusion_models.effects` modules provide tools for estimating observables from generated samples and combining independent runs:

```python
import numpy as np
from diffusion_models.stats.moments import calc_moments
from diffusion_models.stats.cumulants import calc_cumulants

samples = np.load("data/samples/run001_samples.npy")
moments, moments_err = calc_moments(samples)        # bootstrap-style errors from binning
cumulants, cumulants_err = calc_cumulants(samples)
```

`RandomEffectsAnalyser` combines per-run estimates and their statistical errors into a single estimate with separate statistical, systematic and total uncertainties.

### Snakemake pipeline

For many independent runs, the included `Snakefile` computes moments, cumulants and random-effects estimates for every sample file matching `data/samples/<experiment>_*_samples.npy`:

```bash
snakemake -j 8 --config experiment=configs/my_experiment.yaml
``` -->

## Project layout

```
.
├── configs/            # YAML experiment configs
├── data/               # checkpoints, weights, samples, processed results
├── docs/               # Sphinx documentation sources
├── logs/               # training and SLURM logs
├── scripts/            # Snakemake helper scripts
├── src/diffusion_models/
│   ├── config/         # YAML configs, registries, CLI overrides
│   ├── datasets/       # datasets
│   ├── effects/        # random-effects meta-analysis
│   ├── models/         # score and energy-based models
│   ├── networks/       # network architectures and layers
│   ├── noise/          # noise schedules
│   ├── sampling/       # samplers
│   ├── stats/          # moments, cumulants, bootstrap
│   ├── trainer.py
│   └── utils.py
├── tests/
├── Snakefile
├── train_example.py
└── sample_example.py
```

## Documentation

Documentation (theory background and API reference) is built with Sphinx and published via GitHub Pages. To build it locally:

```bash
pip install sphinx sphinx_rtd_theme myst_parser sphinx-autodoc-typehints
sphinx-build -b html docs/source docs/build/html
```

## Testing

```bash
pytest tests
```

## Citation

If you use this software in your research and have found it useful, please consider citing it:

```bibtex
@software{DiffusionModels,
  author  = {Diaa E. Habibi},
  title   = {DiffusionModels: Score-based diffusion models for lattice field theory},
  year    = {2024},
  url     = {https://github.com/DiaaEddinH/DiffusionModels},
  version = {0.1.0}
}
```

<!-- TODO: Maybe add a CITATION.cff so GitHub shows a "Cite this repository" button. -->

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for details.

## Contributing

Issues and pull requests are welcome at [github.com/DiaaEddinH/DiffusionModels](https://github.com/DiaaEddinH/DiffusionModels/issues). Please run the test suite (`pytest tests`) before submitting changes.