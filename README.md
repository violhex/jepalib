# jepalib

JEPA variants in one PyTorch package. Train, run and compare them the same way. I-JEPA and LeJEPA so far, more to come.

The idea behind all of them: show the model part of the input, and have it match the *representation* of what it did not see. No pixel reconstruction, no negative pairs, no labels.

The easy way to cheat is to map everything to the same vector (collapse), so every variant needs something that prevents it. That is where these two differ:

| Variant | What it predicts | What prevents collapse |
| --- | --- | --- |
| `ijepa` | hidden blocks of an image, from one visible block | a slow moving average (EMA) target encoder |
| `lejepa` | the mean embedding of the large crops, from every crop | SIGReg, a loss that pushes embeddings toward a Gaussian |

## Status

v0.1.0. Tested on CPU only, no GPU or full ImageNet run yet, so there are no results to report. LeJEPA also got a 12 epoch run on 2,500 Imagenette images, just to see that it does not collapse.

- [x] I-JEPA
- [x] LeJEPA
- [x] Pick a variant by name
- [x] k-NN evaluation
- [x] Sweeps with Ray Tune + Optuna
- [ ] First full training run
- [ ] More variants

## Setup

Needs Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Optional extras: `uv sync --extra tune` for sweeps, `--extra wandb` or `--extra mlflow` for tracking.

## Using a model

```python
import torch

import jepalib

print(jepalib.list_variants())

model = jepalib.create("ijepa", patch_size=16)
features = model.encode(torch.randn(2, 3, 224, 224))
```

`features` is `(2, 196, 768)`, one token per patch. Mean pool it for a single vector per image. To load a trained one:

```python
model = jepalib.load_model("work_dir/ijepa_vitb/checkpoint_299")
```

## Training

`--path_to_data` is the ImageNet root, with a `train/` folder holding one subfolder per class.

```bash
uv run accelerate launch -m jepalib train ijepa \
    --experiment_name       "ijepa_vitb" \
    --path_to_data          "/path/to/ImageNet" \
    --working_directory     "work_dir" \
    --epochs                300 \
    --warmup_epochs         15 \
    --per_gpu_batch_size    512 \
    --num_workers           16
```

Defaults are ViT-B/16 at 224x224. Everything goes to `<working_directory>/<experiment_name>`: the config of the run, and a checkpoint every 10 epochs and after the last one. `--resume_from_checkpoint checkpoint_<epoch>` continues from the epoch after it. `--log_wandb` and `--log_mlflow` turn on tracking.

`uv run jepalib train ijepa --help` lists every flag.

### LeJEPA

Same command with `lejepa`:

```bash
uv run accelerate launch -m jepalib train lejepa \
    --experiment_name       "lejepa_vitb" \
    --path_to_data          "/path/to/ImageNet" \
    --working_directory     "work_dir" \
    --epochs                100 \
    --per_gpu_batch_size    128
```

- Each image becomes 2 large and 8 small crops, so a batch costs a lot more memory than with I-JEPA.
- SIGReg needs at least 128 images per forward pass, summed over GPUs. Gradient accumulation does not help here.
- `--sigreg_weight` is the λ of the paper, 0.05 by default. With fewer crops go lower, the paper's best was 0.01 for 2 and 0.02 for 4.
- Watch `embedding_std` in the progress bar. It should head toward 1. Near 0 means collapse, even if the loss looks great.
- The learning rate and weight decay defaults are different from I-JEPA's. In Python, pass them along with `TrainingConfig(..., **jepalib.get_recipe("lejepa").training_defaults)`.

## Evaluating

k-NN accuracy on frozen features. Needs a validation folder with the same classes, `val/` by default.

```bash
uv run jepalib evaluate work_dir/ijepa_vitb/checkpoint_299 --path_to_data "/path/to/ImageNet"
```

## Sweeps

```bash
uv run --extra tune jepalib sweep ijepa \
    --experiment_name       "ijepa_sweep" \
    --path_to_data          "/path/to/ImageNet" \
    --working_directory     "work_dir" \
    --epochs                50 \
    --num_trials            20 \
    --seeds                 3
```

Trials are ranked by k-NN accuracy, not by loss. A collapsed JEPA can have a very low loss and useless features. Each trial trains once per seed, so 20 trials x 3 seeds is 60 runs. The best one lands in `sweep.json`.

The ranking uses the validation labels, so report final numbers on images the sweep never saw.

## How it is organized

| Folder | What is in it |
| --- | --- |
| `base.py` | `JEPAModel` and `Recipe`, what every variant has to provide |
| `registry.py` | `create`, `list_variants`, `register` |
| `nn/` | Vision Transformer and its parts, EMA target, SIGReg |
| `data/` | image transforms |
| `training/` | config, schedules, training loop, checkpoints |
| `evaluation/` | k-NN |
| `tuning/` | sweeps |
| `variants/ijepa/` | config, masking, model, recipe |
| `variants/lejepa/` | config, crops, model, recipe |

The training loop knows nothing about the variants. It asks the model for a loss, takes a step, then calls `on_step_end`. That is where I-JEPA updates its EMA target encoder, and LeJEPA moves on to new random directions.

## Adding a variant

1. Write the model as a `JEPAModel`: `forward` returns the loss, `encode` returns features, `trainable_parameters` lists what the optimizer gets.
2. Write a `Recipe`: its name, config, dataset, collate function and flags. Set `training_defaults` if the usual learning rate or weight decay does not fit.
3. Call `jepalib.register(MyRecipe())`.

It then works with `create`, `train`, `evaluate` and `sweep`. `variants/lejepa/` is the simplest one to copy from.

## Development

```bash
uv run ruff check .
uv run ruff format .
uv run mypy src
uv run pytest
```

## Credit

The I-JEPA code closely follows Priyam Mazumdar's [PyTorch-Adventures](https://github.com/priyammaz/PyTorch-Adventures/tree/main/PyTorch%20for%20Computer%20Vision/JEPA). It is MIT licensed, the notice is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The LeJEPA code is written from the paper, not from the official repository, which is non-commercial (CC BY-NC 4.0). The crop, augmentation and optimizer settings are the ones in its README.

## Sources

- [JEPA] https://openreview.net/pdf?id=BZ5a1r-kVsf
- [I-JEPA] https://arxiv.org/abs/2301.08243
- [LeJEPA] https://arxiv.org/abs/2511.08544
- [V-JEPA] https://arxiv.org/abs/2404.08471
- [V-JEPA 2] https://arxiv.org/abs/2506.09985

## License

[MIT](LICENSE).
