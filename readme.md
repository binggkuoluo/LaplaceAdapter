# LaplaceAdapter

Post-hoc local Gaussian modeling for frozen-encoder CLIP class-prototype adaptation.

## Revised experiments

The revision implementation is in [`reproduction/`](reproduction/). It includes
the nine-method common benchmark, prototype fitting, curvature construction,
linearized Monte Carlo prediction, calibration and selective metrics, OOD and
component/extension tools, configurations, split files, and analysis scripts.
The original root-level Dassl implementation remains available for historical use.
Use the revision entry points for the revised experimental protocol.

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
The verified CPU dependency list is separate from the historical GPU environment.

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
only prints the command. Historical identity checks remain active.
The examples are templates, not self-contained download-and-train recipes.

`evaluate-probabilities` accepts `probabilities[N,C]` and integer `labels[N]`
in a numeric NPZ. ECE uses top-label equal-width bins; AdaECE uses confidence
quantile edges with sample-count weighting and tied confidences kept together.
BA's primary logit-mean predictor and its probability-mean control are distinct.
The scientific aggregation and metric operators are retained unchanged.

The summary command requires the original 10692-row primary result CSV.
The preparation checks regenerated 3564 summary rows, 54 macro rows and 324
macro-by-shot rows with zero numerical difference. Raw experiment results are
external inputs; the code repository does not contain the large prediction arrays.

## Source and reproduction scope

* [`reproduction/configs/`](reproduction/configs/): portable examples, completed
  classification matrix, recorded P2 evaluation temperatures and text templates.
* [`reproduction/data_splits/`](reproduction/data_splits/): nine saved split files;
  ImageNet and Aircraft use explicit index-building inputs and identity records.
* [`reproduction/analysis/`](reproduction/analysis/): aggregation and plotting tools.
* [`reproduction/provenance/`](reproduction/provenance/): pinned baseline sources.
* [`reproduction/docs/`](reproduction/docs/): paper identity and release checks.

These are common-protocol ports, with method-specific exceptions recorded in the
profiles. One frozen source snapshot does not certify every historical dataset
or extension run. Archived per-scope source/config records and real assets are
needed for exact historical restoration. Server scheduling/approval records,
credentials, raw images, pretrained weights and large cached tensors are excluded.
Historical analysis scripts retain their original input conventions; inspect and
relocate inputs before use. The two final paper PDFs were used for documentation
alignment and are identified by hash; they are not uploaded here.

Third-party source attribution is retained. This update does not assign a new
blanket license to third-party-derived code; consult the identified upstream
repositories for their terms. See `reproduction/provenance/THIRD_PARTY_SOURCES.txt`.
