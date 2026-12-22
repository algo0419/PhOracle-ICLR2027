# PhOracle

[![DOI: 10.5281/zenodo.25514835](https://zenodo.org/badge/DOI/10.5281/zenodo.25514835.svg)](https://doi.org/10.5281/zenodo.25514835)

Official code and data for **[Learning Gaussian Boson Sampling for Integrated Quantum Photonics](https://openreview.net/forum?id=MfUUE2aJTB)** (ICLR 2027).

Junhyung Cho\*, Seungju Back\*, Seongjin Jeon, Youngbin Kim, Joaquin Matres, Changhun Oh, Inyong Koo, and Young-Ik Sohn<br>
\* Equal contribution

[Paper](https://openreview.net/forum?id=MfUUE2aJTB) · [GBSBench](#data) · [Training](#training-and-evaluation) · [Circuit design](#circuit-optimization) · [Citation](#citation)

PhOracle predicts the probability of a chosen photon-count pattern in Gaussian
boson sampling (GBS). It learns from multimode optical simulations to predict
probabilities for new circuits and detection patterns. In our benchmarks,
PhOracle evaluated probabilities up to **79.8× faster** than the reference solver.
We use the same model to design circuits that generate entangled photon pairs.

![Figure 1. Gaussian boson sampling and PhOracle's use of GBSBench to learn photon-count probabilities for new circuits and detection patterns.](assets/phoracle-overview.png)

This repository includes **GBSBench**, the data generation pipeline, PhOracle,
five baselines, and the code for Bell-state circuit design.

## Installation

Use Python 3.11–3.13. Install a PyTorch build appropriate for your machine, then
run these commands from the repository root:

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m phoracle --help
```

Commands use CUDA by default; pass `--device cpu` to use a CPU.

## Organization

```text
config.json                 Shared settings and data paths
data/
  gbsbench/                 Train, validation, test, and circuit metadata
  ood/                      Additional reference labels and split masks
  sources/                  Source covariances and compact source bank
  material_dispersion/      Material-index tables for source generation
phoracle/
  models/                   PhOracle and baseline architectures
    phoracle.py             PhOracle model and configuration
    recurrent.py            State initialization, controller, and recurrent updates
    readout.py              Product features and depth readout
    layers.py               Shared MLP and complex block operations
    baselines.py            Five baseline architectures
    factory.py              Model selection from config
  data/                     Dataset readers and generation
  physics/                  Sources, Gaussian propagation, PNR, and tomography
  optimization/             Single-pair and multipair circuit search
  train.py                  Training and validation-based model selection
  predict.py                Checkpoint loading and probability prediction
  evaluate.py               Prediction metrics
  _physics/                 Shared numerical routines
tests/
```

Settings are in `config.json`, with data paths relative to that file. Use
`--config /path/to/config.json` before the command to select another config.

To construct PhOracle directly:

```python
from phoracle.models import PhOracle, PhOracleConfig

model = PhOracle(PhOracleConfig())
```

## Data

NPZ files load with `numpy.load(path, allow_pickle=False)`.

| Split | Circuits | Queries per circuit |
| --- | ---: | ---: |
| Train | 5,400 | 96 |
| Validation | 800 | 96 |
| Test | 800 | 96 ID + 24 pattern OOD |

The 96 ID queries cover total photon counts `2, 4, 6, 8, 10, 12`. The additional
test queries hold out count vectors at `8, 10, 12` photons. Training data are
split into circuit-aligned files; the reader joins them and adjusts circuit
indices automatically:

```python
from phoracle.data.io import load_split, circuit_arrays

arrays = load_split("data/gbsbench", "train")
adjacency, patterns, log10_probability, valid = circuit_arrays(arrays)
```

GBSBench files store `adjacency_reim` with shape `[circuits, 72, 72, 2]`, and flat
query arrays linked by `query_adjacency_index`. The last adjacency axis holds
real and imaginary parts. **`query_log_probability` stores natural logarithms**;
`circuit_arrays` converts these to base-10 logarithms for training and evaluation.
Use `query_log_probability_valid` to select valid labels. Metadata files record
source energies, interferometers, sampling seeds, and query roles.

The additional data are:

- `data/ood/source_energy.npz`: 768 test interferometers at 24 midpoint energies,
  with 96 ID queries per interferometer. It includes the new adjacencies,
  reference probabilities, validity masks, and paired original-energy labels.
  Fields named `log10` use base-10 logarithms.
- `data/ood/collision_signature/`: the 34 held-out signatures and masks for
  training, validation, and test. These reuse the GBSBench inputs and labels.
- `data/ood/temporal.npz`: reference probabilities for 63,455 eligible test queries
  at 16 delays from 0 to 300 fs. `eligible` selects the queries; `valid` also
  checks their labels. The file retains the common `[16, 800, 120]` layout,
  interferometers, source energies, and detection patterns. Delayed adjacencies
  are reconstructed from the included source covariances.

## Training and evaluation

```bash
python -m phoracle train --model phoracle --output runs/phoracle
python -m phoracle evaluate --checkpoint runs/phoracle/model.pt --split test
```

Available models are `phoracle`, `query_only`, `additive`, `resmlp`, `cnn`, and
`block_transformer`. Their settings are in `config.json`.

Training computes the adjacency scale from the training split and saves the
model with the lowest validation Log-MSE. Outputs go to the directory named by
`--output`; choose a new directory for each run. `--steps` stops training early
while retaining the configured learning-rate schedule.

```bash
python -m phoracle evaluate --checkpoint runs/phoracle/model.pt --split source_energy
python -m phoracle ood collision_signature --output runs/signature_data
python -m phoracle train --model phoracle --data runs/signature_data --output runs/signature_model
python -m phoracle evaluate --checkpoint runs/signature_model/model.pt --split collision_signature
```

Held-out queries are masked from the loss. To keep equal-sized circuit batches,
their unused slots are filled with retained patterns from the same circuit and
photon total.

## Generating data

The physical source covariances are already included. To generate them from
the material-index tables:

```bash
python -m phoracle sources --output runs/sources
```

Set `paths.sources` in `config.json` to that directory to use regenerated sources.
Generate the benchmark splits into a common directory:

```bash
python -m phoracle generate --split train --output runs/gbsbench
python -m phoracle generate --split validation --output runs/gbsbench
python -m phoracle generate --split test --output runs/gbsbench
```

`--start` and `--count` select a subset of circuits. Use a new output directory
to regenerate an existing split.

For source-energy OOD, first generate the sources at the midpoint energies:

```bash
python -m phoracle sources --midpoints --output runs/midpoint_sources
python -m phoracle ood source_energy --source-root runs/midpoint_sources --output runs/energy_ood
```

For temporal mismatch:

```bash
python -m phoracle ood temporal --output runs/temporal
```

This writes one file per test circuit containing delayed adjacencies, selected
patterns, and reference labels. For example, add `--start 0 --count 1 --delays 0 20`
to calculate two delays for the first circuit. Signal delays are `[0, d, 2d, 3d]`;
idler delays remain zero. OOD generation uses the test split at `paths.dataset`.

## Circuit optimization

Optimization uses a physical source and a parameterized five-mode interferometer.
Train PhOracle, then pass the resulting model:

```bash
python -m phoracle discover --task single_pair --method phoracle --checkpoint runs/phoracle/model.pt --output runs/single_pair
python -m phoracle discover --task multipair --method phoracle --checkpoint runs/phoracle/model.pt --output runs/multipair
```

Each run searches the configured source energies and initializations with the
trained model, then refines the selected circuit once with reference-solver
probabilities. Single-pair and multipair searches use the same probability model.
The two tasks use the `1111` and `2111` idler heralds, respectively.

For reference-solver search:

```bash
python -m phoracle discover --task single_pair --method reference --output runs/reference_single_pair
```

`--energies` and `--seeds` select particular search conditions. Search and final
refinement settings are in `config.json`. New circuit files and search records
are written to `--output`.

## License

The source code is licensed under the [MIT License](LICENSE).
GBSBench and all other datasets in [`data/`](data/) are licensed under
[CC BY 4.0](data/LICENSE).

## Citation

If you use PhOracle or GBSBench in your research, please cite:

```bibtex
@inproceedings{cho2027phoracle,
  title     = {Learning Gaussian Boson Sampling for Integrated Quantum Photonics},
  author    = {Cho, Junhyung and Back, Seungju and Jeon, Seongjin and Kim, Youngbin
               and Matres, Joaquin and Oh, Changhun and Koo, Inyong and Sohn, Young-Ik},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=MfUUE2aJTB}
}
```
