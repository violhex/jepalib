# jepalib

JEPA variants in one PyTorch package. Train, run and compare them the same way. I-JEPA, LeJEPA and V-JEPA so far, more to come.

The idea behind all of them: show the model part of the input, and have it match the *representation* of what it did not see. No pixel reconstruction, no negative pairs, no labels.

The easy way to cheat is to map everything to the same vector (collapse), so every variant needs something that prevents it. That is where these differ most:

| Variant | What it predicts | What prevents collapse |
| --- | --- | --- |
| `ijepa` | hidden blocks of an image, from one visible block | a slow moving average (EMA) target encoder |
| `vjepa` | regions of a video that are hidden in every frame, from the rest | the same EMA target encoder |
| `lejepa` | the mean embedding of the large crops, from every crop | SIGReg, a loss that pushes embeddings toward a Gaussian |

## Status

v0.1.0. Tested on CPU only, no GPU or full ImageNet run yet, so there are no results to report. LeJEPA also got a 12 epoch run on 2,500 Imagenette images, just to see that it does not collapse. V-JEPA has only seen generated clips and a few fake videos, no real ones.

- [x] I-JEPA
- [x] LeJEPA
- [x] V-JEPA
- [x] Pick a variant by name
- [x] k-NN and linear probe evaluation
- [x] Collapse metrics for every variant
- [x] Loading the official I-JEPA weights
- [x] Sweeps with Ray Tune + Optuna
- [x] Checking the official I-JEPA weights against published values
- [ ] First full training run
- [ ] More variants

## Setup

Needs Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Optional extras: `uv sync --extra tune` for sweeps, `--extra video` for V-JEPA on video files, `--extra wandb` or `--extra mlflow` for tracking.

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

### Is it collapsing?

The loss will not tell you, a collapsed model can have a great one. Every variant logs two numbers for that, in the progress bar and in the trackers:

- `embedding_std`: how much the embeddings differ between the images of a batch. Near 0 means everything maps to the same point.
- `effective_rank`: how many directions they spread over. Near 1 means everything sits on a line. It can never be higher than the batch size minus 1, so only compare runs with the same batch size.

You need both. The rank ignores scale, so it can look fine while everything shrinks to a point.

They are computed on what the loss compares against: the target encoder's output for I-JEPA and V-JEPA, the projector's output for LeJEPA. They are only logged, training is bit-identical without them.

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
- `embedding_std` should head toward 1.
- The learning rate and weight decay defaults are different from I-JEPA's. In Python, pass them along with `TrainingConfig(..., **jepalib.get_recipe("lejepa").training_defaults)`.

### V-JEPA

Needs `uv sync --extra video` and [FFmpeg](https://ffmpeg.org/download.html) 4 to 9. On Windows, get a build with "shared" in its name. `--path_to_data` works the same way, just with videos in the class folders.

```bash
uv run accelerate launch --mixed_precision bf16 -m jepalib train vjepa \
    --experiment_name       "vjepa_vits" \
    --path_to_data          "/path/to/videos" \
    --working_directory     "work_dir" \
    --img_size              128 \
    --encoder_embed_dim     384 \
    --encoder_num_heads     6 \
    --per_gpu_batch_size    32
```

- The defaults are ViT-B/16 on 16 frames at 224x224, which needs about 0.9 GB per clip. The command above should fit on a 12 GB card. Both numbers are estimates, nothing here has run on a GPU yet.
- A clip is every 4th frame of the video (`--frame_stride`). Videos that are too short repeat their last frame.
- Shrink the videos to roughly the training size first, or decoding will hold back the GPU.
- `short_range_hidden` and `long_range_hidden` are how much of the video each mask hides. The paper says about 90%, but its own settings give about 63% and 81% on a 14x14 grid.
- `--schedule_scale` is 1.25 here, like in the paper: the schedules are stretched, so training stops before they finish.
- The 3e-4 learning rate is a guess for small batches. The paper used 6.25e-4 with 3,072 clips per batch.

`benchmarks/moving_squares.py` checks that it learns motion, without any dataset. It trains on clips of one drifting square, with and without the EMA target encoder, then tries to read the direction from the features. Start with `--time_only` to see how long it would take.

```bash
uv run accelerate launch --mixed_precision bf16 benchmarks/moving_squares.py --time_only
```

## Evaluating

k-NN and a linear probe on frozen, mean pooled features, plus the two collapse metrics. Needs a validation folder with the same classes, `val/` by default.

```bash
uv run jepalib evaluate work_dir/ijepa_vitb/checkpoint_299 --path_to_data "/path/to/ImageNet"
```

- It uses 100 training images per class. Papers use all of them, that is `--train_images_per_class 1300` on ImageNet.
- The probe is a logistic regression. It holds out a fifth of the training images to pick the L2 penalty, so the validation labels only see the final probe. `--penalty` sets it by hand.
- No augmentation: every image is encoded once. Papers usually train the probe on random crops, so expect to land a bit below them.

For V-JEPA add something like `--eval_batch_size 32`, since a clip is 16 images. k-NN averages all tokens, and the paper shows that V-JEPA does a lot better with a small trained attention probe on top (73.7% against 56.7% on Kinetics-400). That one is not in here yet, so k-NN and the linear probe will make it look worse than it is.

## Official I-JEPA weights

Meta released [four I-JEPA checkpoints](https://github.com/facebookresearch/ijepa#pretrained-models). Download one, then turn it into a checkpoint that everything here can read:

```bash
uv run jepalib convert ijepa IN1K-vit.h.14-300e.pth.tar --output work_dir/ijepa_vith14
uv run python benchmarks/cifar100.py work_dir/ijepa_vith14/official --published 0.875
```

The second command compares it with the paper on CIFAR-100. What I got with ViT-H/14 (ImageNet-1K, 300 epochs):

| Check | Published | jepalib |
| --- | --- | --- |
| Encoder output on one photo, from Hugging Face's converter | 9 values | same, within 0.00005 |
| Training loss, last epoch of Meta's log | 0.1823 | 0.1825 ± 0.007 (128 Imagenette images, their recipe) |
| CIFAR-100, linear probe (Table 3) | 87.5% | 84.5% |
| CIFAR-100, k-NN | not reported | 72.2% |

So the encoder is right, and the probe lands 3 points below the paper. Theirs trains on random crops and flips and takes the best of several heads, including one on the last 4 layers. Mine sees every image once and only uses the last layer. That is probably the gap, but I have not tested it.

ImageNet is the bigger test, 79.3% (Table 1), with `jepalib evaluate`. Not run yet.

The weights are non-commercial (CC BY-NC 4.0). They are not in this repo, and neither is anything converted from them.

Loading them does not make training identical. The official code differs from this one in two ways: it normalizes the targets with one more LayerNorm, and it predicts each target block on its own instead of all four together.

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
| `nn/` | image and video Transformers and their parts, predictor, EMA target, SIGReg |
| `data/` | image and video transforms, video reading |
| `training/` | config, schedules, training loop, checkpoints |
| `evaluation/` | k-NN, linear probe, collapse metrics |
| `tuning/` | sweeps |
| `variants/ijepa/` | config, masking, model, recipe, reader for the official weights |
| `variants/lejepa/` | config, crops, model, recipe |
| `variants/vjepa/` | config, masking, model, recipe |

The training loop knows nothing about the variants. It asks the model for a loss, takes a step, then calls `on_step_end`. That is where I-JEPA and V-JEPA update their EMA target encoder, and LeJEPA moves on to new random directions.

## Adding a variant

1. Write the model as a `JEPAModel`: `forward` returns the loss, `encode` returns features, `trainable_parameters` lists what the optimizer gets.
2. Write a `Recipe`: its name, config, training and evaluation datasets, collate function and flags. Set `training_defaults` if the usual learning rate or weight decay does not fit.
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

The V-JEPA code is also written from the paper, for the same reason. It reuses the I-JEPA predictor.

## Sources

- [JEPA] https://openreview.net/pdf?id=BZ5a1r-kVsf
- [I-JEPA] https://arxiv.org/abs/2301.08243
- [LeJEPA] https://arxiv.org/abs/2511.08544
- [V-JEPA] https://arxiv.org/abs/2404.08471
- [V-JEPA 2] https://arxiv.org/abs/2506.09985

## License

[MIT](LICENSE).
