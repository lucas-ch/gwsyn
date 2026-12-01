# gwsyn

Experiments on a Global Workspace (GW) built with
[shimmer](https://github.com/lucas-ch/shimmer) and
[shimmer-ssd](https://github.com/lucas-ch/shimmer-ssd), trained on a simple shapes dataset
[Simple Shapes dataset](https://github.com/lucas-ch/simple_shapes_dataset). The GW links three
domains: `v_latents` (images, encoded by a pretrained VAE), `attr` (shape attributes) and `color`.

This README goes from a fresh machine to a trained model and its analysis:

1. [Install](#1-install)
2. [Prepare the data](#2-prepare-the-data)
3. [Train a model with `train_oneshot`](#3-train-a-model-with-train_oneshot)
4. [Analyse it with `syn_analysis_oneshot`](#4-analyse-the-result-with-syn_analysis_oneshot)

All commands are run from the root of this repository unless stated otherwise.

## 1. Install

Requirements:

- **Python 3.11** (the project requires `>=3.11, <3.12`).
- **[Poetry](https://python-poetry.org/docs/#installation) 2.x**.
- A CUDA GPU is strongly recommended for training.

```bash
git clone https://github.com/lucas-ch/gwsyn.git
cd gwsyn
poetry env use python3.11
poetry install --no-root
```

## 2. Prepare the data

```bash
poetry run python -m syn_project.data.create_dataset
```

This single command prepares everything training needs:

1. **Pretrained domain checkpoints.** The GW is trained on top of frozen, pretrained domain modules:
   the visual VAE (`checkpoints/domain_v.ckpt`) and the attribute module (`checkpoints/domain_attr.ckpt`).
   They are downloaded from the shimmer-ssd release.
2. **The dataset.** `simple_shapes_dataset_biased_00/` is created at the root of the repository, where
   the code expects it: 500,000 training, 50,000 validation and 50,000 test images of 32×32 px, with
   3 shape categories. In `biased_00`, color carries no information about the shape category.
3. **VAE latents.** The `v_latents` domain does not read the images: it reads their VAE latents,
   computed once and saved in `simple_shapes_dataset_biased_00/saved_latents/<split>/domain_v.npy`.
4. **Domain alignment split.** It tells the data module which training examples are seen by which domain
   combination. The command creates the split for seed 8, the seed of `train_oneshot`. Splits for other
   seeds are made with `python -m syn_project.data.make_alignments --seeds <seeds>`.

Steps whose output already exists are skipped, so the command can simply be run again after an
interruption.

## 3. Train a model with `train_oneshot`

`syn_project/train/train_oneshot.py` trains a GW:

```bash
poetry run python -m syn_project.train.train_oneshot
```

To follow running and finished runs:

```bash
poetry run python -m syn_project.data.run_status --all
```

## 4. Analyse the result with `syn_analysis_oneshot`

`notebooks/syn_analysis_oneshot.ipynb` analyses a single trained model.

Start Jupyter from the `notebooks/` folder:

```bash
cd notebooks
poetry run jupyter lab syn_analysis_oneshot.ipynb
```

The notebook analyses `base_model_8`, the run from step 3. To analyse another run, change `condition`
in its first code cell.

## Other scripts

| Script | Purpose |
| --- | --- |
| `syn_project/train/train_base.py` | `base_model_<seed>` runs for a range of seeds, in parallel on several GPUs |
| `syn_project/train/train_ablation.py` | ablations over the GW loss coefficients |
| `syn_project/train/train_ablation_cycle.py` | ablations over individual cycle losses |
| `syn_project/train/train_ablation_beta.py` | sweep over β (the domains' `alpha` hyperparameter) |
| `syn_project/train/train_stability.py` | fine-grained training to follow the start of training |
| `syn_project/train/train_classif_fast.py` | shape classifier with attention over frozen GW representations |
| `syn_project/train/train_classif_baseline.py` | the same classifier, with a single forced representation |
| `syn_project/data/make_alignments.py` | domain alignment splits for other seeds |
| `syn_project/data/run_status.py` | status of the runs launched by the scripts above |

Each script documents its options in its header (`python -m syn_project.<folder>.<script> --help`, e.g. `python -m syn_project.train.train_ablation --help`).
