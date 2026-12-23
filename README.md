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

v0.1.0. LeJEPA has been trained on a GPU, on Imagenette, see [First results](#first-results). No full ImageNet run yet. V-JEPA has only seen generated clips and a few fake videos, no real ones.

- [x] I-JEPA
- [x] LeJEPA
- [x] V-JEPA
- [x] Pick a variant by name
- [x] k-NN, linear and attentive probe evaluation
- [x] One benchmark for all image variants
- [ ] The same for video
- [x] Collapse metrics for every variant
- [x] Loading the official I-JEPA weights
- [x] Sweeps with Ray Tune + Optuna
- [x] Checking the official I-JEPA weights against published values
- [x] First GPU training run (LeJEPA on Imagenette)
- [ ] First full ImageNet run
- [ ] More variants

## Setup

Needs Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

On Windows this installs a CPU-only PyTorch. To train on a GPU, get the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/).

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
uv run accelerate launch --mixed_precision bf16 -m jepalib train ijepa \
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

The learning rate is not scaled to the batch size. Meta used 2,048 images per step in total, so with one GPU expect to lower it.

The defaults are the paper's ViT-B/16. For Meta's ViT-H/14 add `--patch_size 14 --encoder_embed_dim 1280 --encoder_depth 32 --encoder_num_heads 16 --predictor_depth 12 --warmup_epochs 40 --start_lr 2e-4`.

### How close is it to the official training?

I checked every variant against its paper, the official settings and, for I-JEPA and V-JEPA, the optimizer state inside Meta's released checkpoints. These are the defaults now:

| | I-JEPA | V-JEPA | LeJEPA |
| --- | --- | --- | --- |
| Extra LayerNorm on the targets | yes | yes | no target encoder |
| Predictor | one target block at a time | one learned mask token per kind of mask | none |
| Weight decay | 0.04 to 0.4 on a cosine, not on biases and norms | same | 0.05 on everything |
| Gradient clipping | none | 10 | none |
| Warmup | 15 epochs | 40 epochs | 1 epoch |
| Stochastic depth | none | none | 0.1 |

Both Meta papers say the weight decay grows linearly. The values stored in their checkpoints only fit a cosine, so that is what this uses.

Still different:

- **V-JEPA learning rate and batch size.** See below, the official ones need 3,072 clips per step.
- **LeJEPA extras.** The authors' ablation scripts also average the weights of the encoder that makes the targets (SWA), hide 30% of the patches and put a 512-dimensional layer before the projector. The paper calls the first one optional, with a small gain for ViTs. The README of the official code lists none of them.
- **LeJEPA on several GPUs.** The projector's BatchNorm uses the statistics of each GPU on its own.
- **Probes.** Papers train them on random crops, and V-JEPA uses an attentive one (`--attentive`). See [Evaluating](#evaluating).

The official I-JEPA, V-JEPA and LeJEPA code is non-commercial, so none of it is copied here. For V-JEPA's masks I read [V-JEPA 2](https://github.com/facebookresearch/vjepa2), which is MIT.

Runs from before this change still load. To resume one, add `--decay_bias_and_norm`. The rest of the run then follows the new recipe, so finishing it with the old version is cleaner.

### Is it collapsing?

The loss will not tell you, a collapsed model can have a great one. Every variant logs two numbers for that, in the progress bar and in the trackers:

- `embedding_std`: how much the embeddings differ between the images of a batch. Near 0 means everything maps to the same point.
- `effective_rank`: how many directions they spread over. Near 1 means everything sits on a line. It can never be higher than the batch size minus 1, so only compare runs with the same batch size.

You need both. The rank ignores scale, so it can look fine while everything shrinks to a point.

They are computed on the target encoder's output for I-JEPA and V-JEPA, before the extra LayerNorm, which would hide a shrinking scale. For LeJEPA it is the projector's output. They are only logged, training is bit-identical without them.

### LeJEPA

Same command with `lejepa`:

```bash
uv run accelerate launch --mixed_precision bf16 -m jepalib train lejepa \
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

The defaults are the authors' ImageNet settings. Their [minimal example](https://github.com/rbalestr-lab/lejepa/blob/main/MINIMAL.md) for Imagenette is a different setup: 4 equal crops, a class token instead of the patch average, stronger color changes and a smaller projector. To train that one instead:

```bash
TRAIN_SIZE=160 scripts/imagenette.sh 100 0 -- \
    --num_large_crops 4 --num_small_crops 0 --min_large_scale 0.08 \
    --color_jitter 0.8 0.8 0.8 0.2 --blur_kernel_size 7 --solarize_probability 0.1 \
    --class_token_dim 512 --projector_output_dim 16 \
    --sigreg_weight 0.02 --num_directions 256 --sigreg_limit 3 --sigreg_points 33 \
    --learning_rate 2e-3 --start_lr 2e-5 --final_lr 1e-3
```

With the same weights and crops, the loss and the gradients match their code. They train for 800 epochs.

- `--checkpoint_activations` recomputes activations instead of keeping them. Slower, but the gradients are the same and it takes far less memory. ViT-S/8 at batch size 256 needs about 34 GB without it.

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
- The learning rate warms up for 40 epochs out of 300, like in the paper. Lower `--warmup_epochs` for shorter runs.
- `short_range_hidden` and `long_range_hidden` are how much of the video each mask hides. The paper says about 90%, but its own settings give about 63% and 81% on a 14x14 grid.
- `--schedule_scale` is 1.25 here, like in the paper: the schedules are stretched, so training stops before they finish.
- The 3e-4 learning rate is a guess for small batches. The paper used 6.25e-4 with 3,072 clips per batch.

`benchmarks/moving_squares.py` checks that it learns motion, without any dataset. It trains on clips of one drifting square, with and without the EMA target encoder, then tries to read the direction from the features. Start with `--time_only` to see how long it would take.

```bash
uv run accelerate launch --mixed_precision bf16 benchmarks/moving_squares.py --time_only
```

## Renting a GPU

`scripts/vast.py` rents a machine on [Vast.ai](https://vast.ai), runs a script of this repo on it, copies the results to `vast_runs/<name>` and destroys the machine. Save an API key once:

```bash
uvx vastai set api-key
```

If Vast.ai asks for two-factor authentication, run `uvx vastai tfa login` too. Then see what is available, and run something:

```bash
uv run --no-project scripts/vast.py offers --max_hours 1
uv run --no-project scripts/vast.py run --name timing --max_hours 1 --max_cost 1 --exploratory -- scripts/imagenette.sh 3 0
```

`--exploratory` says that the run is only for looking around. A run that should count belongs to a [study](#studies).

- If a machine does not start, it is destroyed and the next one is tried, three at most. Offers that are already gone are skipped.
- It takes the cheapest machine that fits `--max_price`, `--max_hours` and `--max_cost`, and refuses to start if the credit does not cover the full time.
- The machine is destroyed when the script ends, fails or runs out of time. It also has its own timer, so it goes away even if this computer is off. Results that were not copied by then are lost.
- After an interruption, `watch <name>` continues and `destroy <name>` ends it.
- The commit has to be on GitHub, that is where the machine gets it.

A dataset that is too big to fetch from its source every time can come from your own S3 bucket, as one tar archive:

```bash
uv run --no-project scripts/vast.py run --name my_run --max_hours 4 --max_cost 3 \
    --dataset s3://my-bucket/images.tar --dataset_sha256 "<hash>" --aws_profile r2 --exploratory \
    -- scripts/my_script.sh
```

Your storage key stays on your computer. It only signs a link that works for six hours, and the machine gets that over SSH, after it has proved that it is the one I rented. The archive is unpacked while it downloads, and the script only starts if the hash is right. It finds the files in `$DATASET_DIR`. The key comes from a profile in `~/.aws`. For Cloudflare R2, set `endpoint_url` and `region = auto` in it.

`--upload my_folder` sends a local folder to the machine, and the script finds it in `$UPLOAD_DIR`. With that, `scripts/score.sh` scores models you already have on Imagenette.

`scripts/imagenette.sh EPOCHS SEED...` trains and scores the LeJEPA from [First results](#first-results), with the current defaults.

## Evaluating

k-NN and a linear probe on frozen, mean pooled features, plus the two collapse metrics. Needs a validation folder with the same classes, `val/` by default.

```bash
uv run jepalib evaluate work_dir/ijepa_vitb/checkpoint_299 --path_to_data "/path/to/ImageNet"
```

- `--feature_layers` concatenates the last few encoder layers. The LeJEPA README probes the last 2, the I-JEPA paper reports the better of the last 1 and the last 4.
- It uses 100 training images per class. Papers use all of them, that is `--train_images_per_class 1300` on ImageNet.
- The probe is a logistic regression. It holds out a fifth of the training images to pick the L2 penalty, so the validation labels only see the final probe. `--penalty` sets it by hand.
- No augmentation: every image is encoded once. Papers usually train the probe on random crops, so expect to land a bit below them.

For V-JEPA add something like `--eval_batch_size 32`, since a clip is 16 images. k-NN averages all tokens, and the paper shows that V-JEPA does a lot better with a small trained attention probe on top (73.7% against 56.7% on Kinetics-400). Add `--attentive` to train one. It keeps every token in memory (2 bytes per number, so about 2.4 MB for a ViT-B clip at 224x224).

## Benchmark

`train` and `evaluate` let you change everything, so two numbers from them rarely mean the same thing. The benchmark fixes what has to be equal and leaves the rest to the variant:

| Same for everyone | Up to the variant |
| --- | --- |
| images and splits | crops or masks |
| encoder size, input and patch size | predictor, projector, target encoder |
| compute: floating point operations of training | how many epochs that buys |
| seeds, probes, collapse metrics | loss, optimizer settings |

**Data.** `prepare` copies a labelled dataset into three splits. `val` is only for the final numbers. `dev` is taken out of the training images, 50 per class, for choosing hyperparameters. Files are named after their content, so the splits are the same everywhere, duplicates are dropped, and one fingerprint in `dataset.json` says whether two results used the same images.

ImageNet-100 is cut out of the official [ImageNet-1K](https://huggingface.co/datasets/ILSVRC/imagenet-1k), with the [class list of CMC](https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt) and the images at full size. Accept the terms on the dataset page and log in with `hf auth login` first. The download is about 150 GB, the test images are left out because they have no labels.

```bash
uv sync --extra parquet
uvx hf download ILSVRC/imagenet-1k --repo-type dataset --exclude "data/test-*" --local-dir data/imagenet-1k
uv run jepalib prepare data/imagenet-1k --classes imagenet100.txt --output data/imagenet100
```

I have only tried this on small files made in the same layout. If the real ones do not name their classes as expected, `prepare` stops and says so.

It also takes a folder with `train/` and `val/`, like Imagenette.

**Run.** One command per variant, three seeds each:

```bash
uv run accelerate launch --mixed_precision bf16 -m jepalib benchmark imagenet100 ijepa \
    --experiment_name       "ijepa" \
    --path_to_data          "data/imagenet100" \
    --working_directory     "work_dir"

uv run jepalib compare work_dir
```

- The encoder is a ViT-S/14 at 140x140. The images can be larger, they are cropped and resized while loading.
- The budget is 1e17 operations per seed, counted on real batches before training. That is about 80 epochs of I-JEPA and 18 of LeJEPA, because LeJEPA encodes 10 crops of every image. Equal epochs would hand it more than four times the compute.
- Stopping is fine. The same command continues from the last checkpoint and skips finished seeds.
- `compare` refuses to mix results from different protocols or images.
- Lower `--per_gpu_batch_size` if it does not fit. The learning rate is not adjusted for you.
- One GPU only, and image variants only. V-JEPA needs a video version of this.

**Tuning.** Give every variant the same number of trials and rank them on `dev`: `jepalib sweep ... --val_split dev`, with `--img_size 140 --patch_size 14 --encoder_embed_dim 384 --encoder_num_heads 6`. Then run the benchmark once with the winner.

**Read the gain, not the accuracy.** An untrained encoder with a good probe already scores far above chance, so every table has its row too. A run only counts as learned if it beats its own untrained start with every probe and every seed.

**Checks before training.** Most mistakes in a JEPA do not crash. Before spending hours, the benchmark trains a copy for two steps and stops if attention has no effect, a parameter gets no gradient, the loss is not finite, or training never reaches the encoder that gets evaluated.

**Does it work?** So far only on a small scale: the `smoke` protocol, a tiny ViT on Imagenette, on a CPU. ImageNet-100 has not been run.

| Top-1, mean of 2 seeds | Epochs | k-NN | Linear | Attentive | Learned |
| --- | --- | --- | --- | --- | --- |
| untrained | 0 | 27.4% | 36.6% | 54.6% | |
| I-JEPA | 17 | 28.1% | 44.9% | 52.4% | no (k-NN, attentive) |
| LeJEPA | 6 | 44.9% | 55.4% | 59.8% | yes |

This does not say that LeJEPA is the better method. It says that I-JEPA needs more than 17 short epochs on 9,000 images.

I also planted five bugs that do not crash (`benchmarks/planted_bugs.py`, one seed each):

| Bug | Final loss | What the benchmark says |
| --- | --- | --- |
| block outputs thrown away, `token = block(tokens)` | not trained | stopped before training |
| target encoder never updated | not trained | stopped before training |
| LeJEPA without SIGReg | 0.0001 | worse than untrained with every probe |
| EMA momentum the wrong way around | 0.1235 | worse than untrained with every probe |
| I-JEPA context block sees the targets | 0.0071 | worse than untrained with every probe |

The healthy runs ended at a loss of 0.05 to 0.08 for I-JEPA and 0.70 for LeJEPA. Two of the last three bugs are far below that, so the loss alone would have picked the broken models. The two I-JEPA ones are weaker evidence, because the healthy run did not pass either at this size. What separates them is the linear probe: 8 points up when healthy, 1 to 2 points down with a bug.

## What did it learn?

These models output vectors, so you cannot ask them. You can test them though. `benchmarks/inspect_vjepa.py` asks a V-JEPA trained by `moving_squares.py` three questions where the right answer is known, because the clips are generated:

| Question | How | What it does not prove |
| --- | --- | --- |
| What can be read from the features? | a linear probe for position, direction, size and brightness, after every block (`score_states`) | that the model uses any of it |
| Can it tell two clips of the same kind apart? | find the same scene again under different noise, scored in bits (`score_retrieval`) | that it knows what makes them different |
| Does it notice when something impossible happens? | the square jumps or turns around halfway (`score_surprise`) | that it understands physics |

```bash
uv run python benchmarks/inspect_vjepa.py work_dir/moving_squares_*/vjepa_*/checkpoint_19 --output work_dir/inspection.json
```

Things that would fool you, and what is done about them:

- An untrained encoder already knows a lot, so every checkpoint is shown next to one.
- Impossible clips can just be harder to predict. Here two normal clips swap their endings, so every beginning and ending shows up once on each side.
- Being surprised by a change is not the same as being surprised by something impossible. `recolor` changes the brightness and breaks no law of motion, and `copying` is what you get by predicting that nothing changes.
- Predicting the future is not what V-JEPA trains on. It fills in patches that are hidden in every frame.
- A class probe can look great on features that only keep the class. [This paper](https://arxiv.org/abs/2608.20516) has one at 87% with 0 bits.

What came out for three tiny V-JEPAs (3 blocks, 64 dimensions, 4,000 steps on a CPU), last block, untrained copy in brackets:

| | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| Direction, R² | 0.48 (0.15) | 0.55 (0.23) | 0.75 (0.17) |
| Position, R² | 0.85 (0.80) | 0.90 (0.81) | 0.89 (0.82) |
| Same scene, of 8.5 bits | 7.4 (8.2) | 7.3 (8.1) | 8.2 (8.3) |
| Surprised by a jump, chance is 50% | 85% (59%) | 64% (59%) | 80% (50%) |
| Surprised by a turn | 49% (48%) | 57% (45%) | 60% (49%) |
| Surprised by a new brightness | 61% (54%) | 95% (66%) | 93% (59%) |

So training taught it motion, which is the point of V-JEPA. The surprise says much less: two of the three seeds react more to a new brightness than to a jump, so mostly it notices that something changed. The models are tiny, so this tests the tests more than it tests V-JEPA.

The three scores only need tensors, so they work for the other variants too. For your own video model you need something like `VJEPA.surprise`.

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
| Training loss, last epoch of Meta's log | 0.1823 | 0.181 ± 0.003 (256 Imagenette images) |
| Training loss, first step of Meta's log | 0.471 | 0.476 (64 Imagenette images, random weights) |
| CIFAR-100, linear probe (Table 3) | 87.5% | 84.5% |
| CIFAR-100, k-NN | not reported | 72.2% |

So the encoder is right, and the probe lands 3 points below the paper. Theirs trains on random crops and flips and takes the best of several heads, including one on the last 4 layers. Mine sees every image once and only uses the last layer. That is probably the gap, but I have not tested it.

ImageNet is the bigger test, 79.3% (Table 1), with `jepalib evaluate`. Not run yet.

The weights are non-commercial (CC BY-NC 4.0). They are not in this repo, and neither is anything converted from them.

The two losses come from the same code that `train` runs, so the loss, the masks and the starting point agree with theirs. That is not a full training run, which is still to do.

## First results

Does LeJEPA learn something, and is SIGReg what prevents collapse? I trained it on Imagenette with SIGReg (λ = 0.05) and without (λ = 0), three seeds each. The pass marks were fixed before the first run.

k-NN accuracy on frozen features, 100 training and 50 validation images per class:

| Seed | Untrained | λ = 0.05 | λ = 0 |
| --- | --- | --- | --- |
| 0 | 26.6% | **80.0%** | 30.8% |
| 1 | 27.4% | **81.0%** | 28.6% |
| 2 | 24.8% | **80.8%** | 20.6% |

Last epoch, about the same for every seed:

| | Expected | λ = 0.05 | λ = 0 |
| --- | --- | --- | --- |
| `embedding_std` | 0.8 to 1.2 with SIGReg, below 0.05 without | 0.95 to 0.96 | 0.0008 |
| SIGReg loss | below 10 with SIGReg, about 105 without | 2.5 | 104.7 |

With all images instead of 100 and 50 per class, λ = 0.05 gets 82.5% to 82.9%.

- ViT-S/8 at 128x128 with 48 pixel small crops, batch size 256, 100 epochs, bf16, on an RTX 3060 with 12 GB. About 2.8 hours per run.
- Batch size 256 only fit with activation checkpointing, which was in my test script. It is `--checkpoint_activations` now.
- This was the code of commit `4adb4f7`, before the defaults moved to the official recipe: 15 warmup epochs instead of 1, gradient clipping at 1, and no stochastic depth. The new defaults have not been run like this.
- Imagenette is 10 easy classes. This shows that the training works, not how good LeJEPA is.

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

Trials are ranked by k-NN accuracy, not by loss. A collapsed JEPA can have a very low loss and useless features. Each trial trains once per seed, so 20 trials x 3 seeds is 60 runs. `sweep.json` has the best one, all of its settings under `winner`, and every trial under `trials`.

The ranking uses the labels of the images it scores, so report final numbers on images the sweep never saw. `jepalib prepare` sets a `dev` split aside for that: sweep with `--val_split dev`, then score the winner with `jepalib evaluate CHECKPOINT --path_to_data /path/to/data --val_split val`.

`scripts/sweep_imagenette.sh TRIALS EPOCHS` does this for LeJEPA on Imagenette, with 150 training images per class as the `dev` split. It searches the learning rate, the warmup, the weight of SIGReg and the stochastic depth. It only brings back the settings and scores, not the weights, so train the winner again, with the settings under `winner` in `sweep.json`, using `scripts/imagenette.sh EPOCHS SEED... -- FLAGS` before scoring it on `val`.

## Studies

A study answers one question, like "does tuning beat the published settings?", in seven steps. Each one stays locked until the one before it has passed.

| Step | What has to be there |
| --- | --- |
| `match` | loss, gradients, inputs and schedule side by side with the official code, within tolerances fixed beforehand, and a list of every difference that remains |
| `match_review` | somebody else read the sources and ran the comparison again, and got the same numbers |
| `short` | at least two epochs: the loss falls, nothing collapses, the sweep starts, and the rest fits the planned hours |
| `sweep` | the same number of trials for every tuned arm, ranked on the `dev` split |
| `confirm` | the best setting trained again with seeds that were never used, scored on `val` |
| `rescore` | another process loads every saved model of the sweep and the confirmation and gets the same scores |
| `final_review` | somebody else recomputed the numbers from the raw files |

Everything is decided in `studies/<name>/plan.json` before the first run: the question, the result I expect and what would prove me wrong, the arms, the metric, the smallest gain that matters, trials, seeds, and what each step may cost.

Once `short` has passed, run the sweep, confirmation, and rescore in order. Commit and push the
study evidence before each rental so the machine can read the earlier steps from the checkout.

```bash
uv run jepalib study status studies/my-study
# Commit and push the study with its passing short evidence.
uv run --no-project scripts/vast.py run --name my_sweep --study studies/my-study --step sweep
uv run jepalib study add studies/my-study sweep vast_runs/my_sweep/results/sweep.json
# Commit and push the sweep evidence.
uv run --no-project scripts/vast.py run --name my_confirm --study studies/my-study --step confirm
uv run jepalib study add studies/my-study confirm vast_runs/my_confirm/results/confirm.json
# Commit and push the confirmation evidence.
# Put the saved sweep and confirmation models in my_models,
# along with any earlier models named by the plan.
uv run --no-project scripts/vast.py run --name again --study studies/my-study --step rescore --upload my_models
uv run jepalib study add studies/my-study rescore vast_runs/again/results/rescore.json
uv run jepalib study report studies/my-study
```

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:65858470a151ef128415fdf57000a7dfdf5877281b47c33a87c6a1ab21a58caa -->

- Status is computed from the evidence files every time. Changing the plan or an earlier step reopens the steps that follow. The code stamp covers package Python files, the study's `compare.py` and the training script. It excludes `study/__init__.py`, `study/gate.py` and `study/report.py` because checks and reports run again each time.
- Rentals install dependencies from `uv.lock`, but changes to that file do not reopen evidence. If a dependency change could affect results, use `redo` to repeat the affected steps.

<!-- /coderabbit-ai-generated:v1 -->
- `vast.py` rents nothing for a step that may not start. Command, hours and cost come from the plan.
- `add` refuses a sweep or a confirmation if a model it names is not in the `models` folder next to the file.
- `redo` repeats a step. It needs a reason, which the report shows, and moves the old files to `superseded/`, where I can compare them with the new ones.
- One arm only counts as better if the gain is large enough and an exact permutation test gives p = 0.05 or less. With three seeds each, that means every seed has to win. If the other arm wins by the same rules, the verdict is "worse". Everything else is "no clear difference".
- An arm that was not tuned is allowed, the report says so next to its score.
- The report also lists the trials that failed, the licence and bias of the data, and how the result could be misused.

A score I type in does not count. The plan has no field for one, not even for older runs, only for the SHA-256 of their weights. `sweep` and `confirm` save every model in `results/models`, and `rescore` finds each one by its hash, builds it with the settings of the plan, and scores it on images with the same fingerprint. If a score is off by more than `max_rescore_gap`, the step fails. The report only uses the scores from `rescore`.

What still gets through: a file of `rescore` that somebody writes by hand to match the other invented files, and a model that was trained in another way than the study says, for example longer or on `val`. Whoever has the saved models can run `rescore` again, which exposes the first one. Only training again exposes the second.

The steps come from Google's [tuning playbook](https://github.com/google-research/tuning_playbook), [autoresearch](https://github.com/karpathy/autoresearch), and GraphCast, which [froze every choice before testing](https://arxiv.org/abs/2212.12794). Comparing with the official code number by number and confirming on new seeds are my own additions.

## Papers

Papers and reports live in `papers/`, one folder each, and become PDFs with [Typst](https://typst.app). `papers/first-results` is a short sample built from the numbers in this README and the V-JEPA motion test.

```bash
uv run --no-project scripts/paper.py papers/first-results
```

The PDF lands in `papers/build`. Nothing else to install, the script brings its own Typst.

The paper itself does not know what it will look like, so the template can change at any time:

| Template | When |
| --- | --- |
| `lapreprint`, the default | preprints and reports. A side column for the date, status and links. Color, font and logo go in `options` |
| `jmlr` | the look of the Journal of Machine Learning Research. Add `--template jmlr` |
| your own | pass a function: `template: (paper, body) => ...`. `paper` holds the title, authors, abstract and the rest |

[LaPreprint](https://github.com/rowanc1/LaPreprint) does not compile on current Typst versions, so `papers/templates/lapreprint.typ` is an updated copy. [classic-jmlr](https://typst.app/universe/package/classic-jmlr/) is downloaded the first time you use it. It breaks on figure captions and puts a CC BY license on every paper, `papers/templates/jmlr.typ` works around both.

To write a new one, copy `papers/first-results`. `papers/template.typ` lists every field.

## How it is organized

| Folder | What is in it |
| --- | --- |
| `base.py` | `JEPAModel` and `Recipe`, what every variant has to provide |
| `registry.py` | `create`, `list_variants`, `register` |
| `nn/` | image and video Transformers and their parts, predictor, EMA target, SIGReg |
| `data/` | image and video transforms, video reading |
| `training/` | config, schedules, training loop, checkpoints |
| `evaluation/` | k-NN, linear and attentive probe, collapse metrics, state probe, retrieval, surprise |
| `tuning/` | sweeps |
| `study/` | the steps of a study, what each one needs, runner, report |
| `benchmark/` | protocols, checks before training, runner, comparison |
| `variants/ijepa/` | config, masking, model, recipe, reader for the official weights |
| `variants/lejepa/` | config, crops, model, recipe |
| `variants/vjepa/` | config, masking, model, recipe |

The training loop knows nothing about the variants. It asks the model for a loss, takes a step, then calls `on_step_end`. That is where I-JEPA and V-JEPA update their EMA target encoder, and LeJEPA moves on to new random directions.

## Adding a variant

1. Write the model as a `JEPAModel`: `forward` returns the loss, `encode` returns features, `trainable_parameters` lists what the optimizer gets. Set `max_feature_layers` too if `encode` only has the last few blocks to offer.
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

**Reviews.** CodeRabbit only reviews public repositories by itself from 10 stars on. Until then, comment `@coderabbitai review` on the pull request, and again after pushing changes. What it looks for is in `.coderabbit.yaml`.

**Versions.** Small steps that stay in 0.x: 0.1.0, 0.1.1, 0.1.2. The second number goes up when something breaks for people using the library, like old checkpoints or renamed flags. `uv version --bump patch` changes `pyproject.toml` and `uv.lock`, the number under [Status](#status) is changed by hand.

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
- [Intuitive physics in V-JEPA] https://arxiv.org/abs/2502.11831
- [Retrieval in bits] https://arxiv.org/abs/2608.20516

## License

[MIT](LICENSE).
