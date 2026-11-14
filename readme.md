# LaplaceAdapter

Post-hoc local Gaussian modeling for frozen-encoder CLIP class-prototype adaptation.

## Implementation

The implementation and experiment tools are in [`reproduction/`](reproduction/). They include
the nine-method common benchmark, prototype fitting, curvature construction,
linearized Monte Carlo prediction, calibration and selective metrics, OOD and
component/extension tools, configurations, split files, and analysis scripts.
The commands below use the `reproduction/` entry points. The repository root
also provides a Dassl-based training entry point.

LA fits regularized prototypes, constructs a curvature-based local Gaussian, and
averages per-draw softmax probabilities from a locally linearized classifier.
Both encoders remain frozen. Training uses eta=1 and a class-weighted text-anchor
penalty. The local Gaussian separately uses lambda_post=10000 and jitter=1e-6.
The default curvature retains top-min(3,C) terms and clips at the global 95th
percentile; prediction uses L=1000 draws.

## Reported study and temperature conditions

The main study covers 11 datasets, RN50 and ViT-B/16, six shot settings
(1, 2, 4, 8, 16, 32), three support seeds, and nine methods.
Flowers102 nominal 32-shot uses available training images up to 32 per class.

* **T1:** additional prediction temperature is 1.
* **P2:** replay the recorded LA RN50 support-selected scalar. Matched controls
  share that scalar, and ViT-B/16 receives the corresponding RN50 value.
* **P3:** each method/backbone selects its own temperature on original training
  support by 10-bin ECE over {0.05, 0.10, ..., 1.50, 2, 3, 5, 10}.

No test or OOD labels enter temperature selection. P2 and P3 reuse training
support; held-out output temperature scaling is a separate control.

The complete LA-P2 configuration reaches macro ECE 2.32%/2.31% on RN50/ViT-B/16,
versus BA-T1 4.17%/3.86%, with accuracy close to CLAP. Under common P3 selection,
LA reduces ECE relative to BA by 4.47/3.58 percentage points and relative to CLAP
by 0.29/0.48 percentage points. These comparisons have different temperature
conditions. The separate CIFAR-10 MSP comparison shows nearly identical LA/CLAP
OOD detection, and the SigLIP extension favors BA in accuracy and ECE.

## Install and check

```bash
cd reproduction
python -m pip install -e .
python -m laplace_portable doctor
python -m laplace_portable smoke --output ../local_runs/smoke
python -m unittest discover -s tests -v
```

The smoke command uses tiny synthetic CPU inputs and checks all nine methods.
It does not reproduce benchmark results or load pretrained encoders. Use a fresh
output directory. Optional dependencies are available via `.[encoders,analysis]`.
OpenAI CLIP must use the identified implementation (the repository's `clip/`
package or its pinned upstream), not an unrelated PyPI package named `clip`.
The verified CPU dependency list is provided separately from the GPU experiment environment.

## Real data and metrics

```bash
python -m laplace_portable plan --config configs/portable/fit_LA_T1.example.json
python -m laplace_portable run --config YOUR_CONFIG.json --execute
python -m laplace_portable evaluate-probabilities --input INPUT.npz --output NEW.json
python -m laplace_portable summarize --input raw_per_run.csv --output NEW_SUMMARY
```

Paths in a config are relative to that config file. Supply your own verified
feature bank, data/weight assets, output path and required source/registry records;
enable the intended operations in the execution-policy JSON. The `plan` command
only prints the command. Source and data identity checks remain active.
The examples are templates, not self-contained download-and-train recipes.

`evaluate-probabilities` accepts `probabilities[N,C]` and integer `labels[N]`
in a numeric NPZ. ECE uses top-label equal-width bins; AdaECE uses confidence
quantile edges with sample-count weighting and tied confidences kept together.
BA's primary logit-mean predictor and its probability-mean control are distinct.
The evaluator and summary commands use the metric definitions and aggregation rules described in the paper.

The summary command takes the 10692-row primary result CSV and generates
3564 summary rows, 54 macro rows and 324 macro-by-shot rows. Raw experiment
results are external inputs; large prediction arrays are stored separately.

## Repository structure and data requirements

* [`reproduction/configs/`](reproduction/configs/): portable examples, completed
  classification matrix, recorded P2 evaluation temperatures and text templates.
* [`reproduction/data_splits/`](reproduction/data_splits/): nine saved split files;
  ImageNet and Aircraft use explicit index-building inputs and identity records.
* [`reproduction/analysis/`](reproduction/analysis/): aggregation and plotting tools.
* [`reproduction/provenance/`](reproduction/provenance/): pinned baseline sources.
* [`reproduction/docs/`](reproduction/docs/): paper identity and release checks.

The benchmark evaluates the methods under a common protocol, with method-specific
settings recorded in the profiles. Exact reproduction of a dataset or extension
experiment requires its corresponding source/configuration records and input
assets. Raw images, pretrained weights and large cached tensors are supplied
separately. Analysis scripts specify their expected inputs; adjust input paths
for your local environment. Paper file hashes are recorded in `reproduction/docs/`.

Baseline source repositories and pinned versions are listed in
`reproduction/provenance/THIRD_PARTY_SOURCES.txt`. Third-party components retain
their applicable upstream license terms.
