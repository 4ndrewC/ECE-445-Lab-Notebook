# Lab notebook: Andrew Cheng (ac158), AI subsystem

ECE 445, Fall 2026, Project 57: Digital Audio Player with Onboard AI Equalization.
Team: Siddharth Salapaka (hardware, power), Advaith Anand (playback firmware), Andrew Cheng (AI subsystem).

This notebook covers only my part: the model that chooses the EQ, its data, training, compression for the
microcontroller, and verification. FFT internals, playback firmware, and hardware are in my teammates' notebooks and
in the project log `REPORT.md`.

**Conventions.** Each entry is dated and starts with its objectives. Figures (Fig. N), equations (Eq. N) and tables
(Table N) are numbered across the whole notebook. References are [N], listed at the end. "Test" means data the model
was never trained or tuned on. Accuracy means **song accuracy** (window predictions averaged per song) unless it says
"window". Raw outputs (logs, per-run JSON) are in `ml/results/`.

**AI-generated code.** Most of the code in `ml/`, `stm32-fft/tools/`, the C inference code (`stm32-fft/cnn.c`,
`genre.c`, `melspec.c`) and `esp32-genre/player/main/classify.c` was written by an AI coding assistant (Claude Code)
from my instructions, then run and checked by me against the tests in each entry. Where an entry says "I wrote" or
"I changed", the code was produced this way. The design choices, experiments and acceptance tests are mine.

## Contents

| Date | Entry |
|---|---|
| 9/15–11/20 | [TA meeting notes](#ta-meeting-notes) |
| 2026-10-11 | [EQ filters, tonal-balance metric, oracle](#2026-10-11-eq-filters-tonal-balance-metric-and-oracle) |
| 2026-10-12 | [First genre classifier (notebook)](#2026-10-12-first-genre-classifier-notebook-prototype) |
| 2026-10-30 | [Review of the notebook, honest split, training scripts](#2026-10-30-review-honest-data-split-training-scripts) |
| 2026-10-31 | [Baseline results; shrinking and quantizing for the STM32](#2026-10-31-baseline-results-shrinking-and-quantizing-the-model-for-the-stm32) |
| 2026-11-01 | [Tuning round 1: augmentation, FMA data, distillation](#2026-11-01-tuning-round-1-augmentation-fma-data-distillation) |
| 2026-11-02 | [Tuning results; the 6.4 KB model; C version on the STM32F103](#2026-11-02-tuning-results-the-64-kb-model-and-the-c-version-on-the-stm32f103) |
| 2026-11-04 | [Progress report: status and plan](#2026-11-04-individual-progress-report-status-and-plan) |
| 2026-11-18 | [Whole-clip training and song-level models](#2026-11-18-whole-clip-training-and-song-level-models) |
| 2026-11-28 | [Training moved to the GPU cluster; whole-song study design](#2026-11-28-training-moved-to-the-gpu-cluster-whole-song-study) |
| 2026-11-29 | [Study results; new search with a pretrained teacher](#2026-11-29-study-results-a-search-with-a-pretrained-teacher) |
| 2026-11-30 | [Search results; STM32 too slow, move to the ESP32-S3](#2026-11-30-search-results-stm32-too-slow-move-to-the-esp32-s3) |
| 2026-12-01 | [New model quantized and deployed; round 2](#2026-12-01-new-model-quantized-and-deployed-round-2) |
| 2026-12-02 | [Model in the player: board vs PC, genre EQ](#2026-12-02-the-model-in-the-player-board-vs-pc-genre-eq) |
| | [Final verification summary](#final-verification-summary-ai-subsystem) · [References](#references) |

---

## TA meeting notes

We only met a couple times this semester in total.

**9/15:** During our first meeting, we went over our idea, and how we would validate whether or not the idea actually
works in the end.

**9/29:** During our second meeting, we had audio playing on a breadboard from an SD card with no other functionality.
This meeting was mostly just a progress check.

**11/20:** This was our mock demo with our TA. Unfortunately half of our parts were lost in customs, so we discussed
what potential next steps we could do to recover. We complained about the delay being unfair to our team since there
was absolutely nothing we could do about it. We will order more parts asap, but given how long it took our other parts
to arrive, we don't think it is possible to fully recover. I think we might end up falling back onto our breadboard
version. We will have to port over the code to work on that.

---

## Version control and dating of entries

The machine learning part of the project was kept on my laptop and was not under version control during the
semester, so there is no commit history for it. The entry dates come from these dated records:

- The work logs kept during the project: `ml/REPORT.md` (one dated section per session) and `REPORT.md` (firmware).
- File modification dates of the training scripts, results and generated model files.

---

## 2026-10-11: EQ filters, tonal-balance metric, and oracle

**Objectives.** (1) Fix the EQ filter design. (2) Define a number that says how close a song's tonal balance is to a
target, so EQ settings can be compared without judging by ear. (3) Check whether a fixed preset helps or hurts.

**EQ filters.** Peaking biquads at fixed center frequencies; only the gains G change. Coefficients from the Audio EQ
Cookbook [1], with gain G (dB), center f₀, quality factor Q and sample rate f_s:

    A = 10^(G/40),   ω₀ = 2π f₀ / f_s,   α = sin(ω₀) / (2Q)                                   (Eq. 1)

**Tonal-balance metric.** Energy per band B_b from the FFT, in dB, minus the mean over the bands so loudness does
not count:

    s_b = 10 log₁₀ Σ_{k∈B_b} |X[k]|²  −  (1/5) Σ_j 10 log₁₀ Σ_{k∈B_j} |X[k]|²     [dB]         (Eq. 2)

The target is a shape T_b (dB). The error is the RMS difference:

    e = sqrt( (1/5) Σ_b (s_b − T_b)² )  [dB]                                                     (Eq. 3)

**Oracle.** Searches 5 gains (60 Hz, 200 Hz, 1 kHz, 4 kHz, 12 kHz; each within ±6 dB), runs the real filters on the
audio and keeps the gains with the lowest e. Simply setting each gain to T_b − s_b ("naive subtraction") misses,
because neighboring filters overlap. The oracle is too slow for a microcontroller; it is only a reference.

Table 1. Tonal-balance error e (dB) for a "more bass" target. Fixed preset: +4 dB low, +1.5 dB low-mid.

| Track | No EQ | Fixed preset | Naive subtraction | Oracle |
|---|---|---|---|---|
| Thin (lacks bass) | 3.90 | 2.84 | 1.04 | 0.49 |
| Already bass-heavy | 2.73 | 4.01 | 1.85 | 0.92 |
| Real song (DEAM [2] #46) | 5.27 | 5.74 | 2.29 | 2.13 |

Inference: the fixed preset makes the bass-heavy track and the real song *worse*, because it adds bass whatever the
music. That is the problem the project addresses: the EQ should depend on what is playing.

## 2026-10-12: First genre classifier (notebook prototype)

**Objective.** Let the EQ depend on what the song sounds like: classify the genre, then blend per-genre preset curves
by the genre probabilities.

**Design** (`ai_eq_genre.ipynb`):
- Data: GTZAN [3], 10 genres × 100 clips × 30 s, 22,050 Hz mono.
- Features: each clip is cut into ten 3 s windows. Each window becomes a log-mel spectrogram, 128 mel bands × 130
  frames (FFT 2048, hop 512), in dB relative to the window's peak, floored at −80 dB, then standardized:

      x = (10 log₁₀ M − max(10 log₁₀ M)) clipped at −80 dB,     x̂ = (x − μ) / σ                (Eq. 4)

  M is the mel power spectrogram; μ, σ are the training-set mean and standard deviation (final model: μ = −40.5 dB,
  σ = 15.5 dB).
- Model: 4 blocks of 3×3 conv → BatchNorm → ReLU → 2×2 max-pool (32/64/128/256 channels), global mean+max pooling,
  linear layer to 10 genres. 393,450 parameters.
- Song prediction: average of the window probabilities,

      P(genre | song) = (1/N) Σ_{n=1..N} softmax(z_n)                                             (Eq. 5)

- EQ: 10 hand-tuned 10-band presets (31 Hz–16 kHz), blended by P, applied as peaking biquads (Eq. 1).

```mermaid
flowchart LR
  A["audio, 22,050 Hz mono"] --> B["3 s window<br/>66,150 samples"]
  B --> C["log-mel 128 x 130<br/>dB re window peak, -80 dB floor (Eq. 4)"]
  C --> D["CNN<br/>10 genre logits"]
  D --> E["softmax, average<br/>over windows (Eq. 5)"]
  E --> F["blend 10 genre presets<br/>-> 10 EQ gains"]
  F --> G["peaking biquads<br/>(Eq. 1)"]
```

Fig. 1. Genre-to-EQ pipeline. The same blocks later ran on the microcontroller (front end and CNN in integer C).

**Result:** 85.1 % window / 91.3 % song accuracy on a random test split. (This turns out to be wrong; see the next
entry.)

## 2026-10-30: Review, honest data split, training scripts

**Objectives.** Check whether 91 % is real; move from the notebook to scripts that can run on a GPU cluster.

**Problems found in the notebook:**
1. The GTZAN archive has 1,012 macOS `._*` files, which the notebook counted as clips. They failed to load and were
   skipped, but the split was computed over the wrong list. Fixed by filtering them out.
2. **Artist leakage.** A random split puts the same artists, sometimes the same songs, in training and test. A player
   hears music it has never heard, so 91 % will not carry over.

**Decision: data split.** Options: (a) random split (inflated); (b) the "fault-filtered" GTZAN split of Kereliuk,
Sturm and Larsen [4] (443 train / 197 val / 290 test, no artist overlap, repeats removed); (c) a bigger dataset, FMA
[5] (`fma_small` has vague genres such as Experimental; `fma_medium` is 22 GB and very unbalanced). Chose **(b)**:
it is honest, and GTZAN's genres match the EQ presets. FMA is the next step for more data.

**Implementation** (scripts in `ml/`): `aieq/config.py` (paths, genres, feature settings), `aieq/features.py`
(log-mel), `aieq/data.py` (download, splits, cached features), `aieq/model.py` (CNN with configurable widths),
`aieq/eq.py` (presets, blend, biquads), `train.py`, `predict.py`, and a Slurm job file. Checkpoints hold the weights,
config, μ, σ and genre list.

**Size check for the microcontroller** (notebook-size model):

| | value |
|---|---|
| parameters | 393 K → 1.6 MB fp32, ~0.4 MB int8 |
| multiply-accumulates (MACs) per 3 s window | 232 M |
| peak activations | 2.2 MB fp32 / ~0.55 MB int8 |

Inference: far too big for the STM32F103 board (20 KB RAM, 128 KB flash). Ways to shrink: int8 quantization, fewer
channels, depthwise-separable convolutions [6], fewer mel bands, pooling the input.

Submitted two training jobs (fault-filtered split and random split, for comparison).

## 2026-10-31: Baseline results; shrinking and quantizing the model for the STM32

**Objectives.** Read the baseline results; find a model that fits the STM32F103 next to the audio front end.

Table 2. Baseline results (393 K parameters, ~1 min on one A100).

| split | best epoch | train acc (window) | val (window / song) | test (window / song) |
|---|---|---|---|---|
| fault-filtered (honest) | 13 | 0.757 | 0.610 / 0.655 | 0.563 / **0.621** (290 songs) |
| random (notebook-style) | 9 | 0.806 | 0.831 / 0.880 | 0.726 / 0.760 (100 songs) |

![Fig. 2](figures/fig2_baseline_curve.png)

Fig. 2. Training curve on the honest split. Validation accuracy jumps between 0.45 and 0.65 while training accuracy
keeps rising: the model overfits the 443 training songs.

Observations:
- **Honest accuracy is ~62 %** (chance 10 %). Rock 12 %, pop 30 %, blues 35 % recall; classical, metal, hiphop and
  reggae are good.
- The random split gives 76 %, not 91 %: 100 test songs vary by ±5–10 points, and leakage inflates it further.
- Validation is noisy, so early stopping stopped too early. Next: weight averaging (EMA), several seeds, mixup, random
  crops, more data.

**Memory budget on the STM32F103.** The chip has 20 KB RAM and 128 KB flash, shared with the audio front end:
- The model needs dB values relative to the window's peak (Eq. 4), known only at the end of the window. Storing the
  whole spectrogram takes 66 KB, more than the chip has. So the front end runs **twice** (pass 1 finds the peak,
  pass 2 feeds the network), and the network must run **streaming**, one time column at a time.
- A streaming separable CNN keeps only the last 3 input columns of each layer. RAM for channel widths c₁..c₄ and
  frequency size f (64 after input pooling):

      RAM = Σ_layers [ 3 · c_in · (f + 2) + c_out · f/2 ],  f halves after each layer,  + 5 · c₄  [bytes]   (Eq. 6)

  For 16-32-64-64 this is 7,590 B, leaving ~1.8 KB after the front end's buffers.
- Weights share flash with the code, tables and a test clip (~84 KB), so the model should be about 10 KB or less.
- Result: a limit of **~12.5 K parameters** on this chip.

**Changes to the model** (`train.py` options): `--separable` (depthwise-separable blocks after the first conv),
`--in-pool 2` (average-pool the 128×130 input to 64×65: 4× less compute and RAM), `--ema 0.995`.

![Fig. 3](figures/fig3_size_vs_acc.png)

Fig. 3. Size vs accuracy (float models, honest split). Under the 12.5 K limit the best is ds16-32-64-64 (9,674
parameters, 2 M MACs per window, 100× fewer than the baseline), at a cost of ~9 points.

**Quantization** (`quantize.py`). Fold BatchNorm into the convolutions, then quantize weights per output channel o
with b bits:

    scale_o = max |w_o| / (2^(b−1) − 1),     w_q = round(w / scale_o)                           (Eq. 7)

Activations are 8-bit, with scales calibrated on training windows. Fine-tune 20 epochs with the rounding in place
(quantization-aware training [7]), pack into `model.bin`, then **reload the packed bytes and re-evaluate**, so the
test covers the packing too. On the chip each layer is requantized with integers only:

    y_o = clamp( (acc_o · m_o + b_o + 2^(s−1)) >> s, 0, 255 )                                    (Eq. 8)

acc_o is channel o's 32-bit accumulator, m_o and b_o its integer scale and bias, s a shift; the clamp at 0 is the
ReLU.

![Fig. 4](figures/fig4_quantization.png)

Fig. 4. Bit width vs size and accuracy for ds16-32-64-64. Down to 4 bits, quantization costs nothing measurable
(noise is ±3 points with 290 songs). Without fine-tuning, 2-bit fails (10–19 %).

**Decision:** 4-bit pointwise/head + 8-bit depthwise/first conv: **6.4 KB, 53 % test**. Fallback: ds8-16-32-64 at
2/4/4/4 bits, 2.4 KB, 50 %.

## 2026-11-01: Tuning round 1: augmentation, FMA data, distillation

**Objective.** Win back the ~9 points lost by shrinking, without growing the model.

**Changes tried:** random 3 s crops; mixup [8]; more SpecAugment masks [9]; random mel shift; **4,588 extra FMA clips**
[5] whose tags map to exactly one GTZAN genre (fetched from the 100 GB archive with HTTP range requests, 4.2 GB);
distillation from a bigger model. GTZAN val/test stay the only evaluation sets. Settings chosen on validation, 3 seeds
each.

Table 3. Round 1 (60 epochs, test song accuracy, mean of 3 seeds).

| config | val | test |
|---|---|---|
| reference (fixed windows) | 0.621 | 0.545 ± 0.006 |
| random crop + mixup 0.4 | 0.621 | 0.553 |
| everything combined | 0.607 | 0.532 |
| crop + mixup, 3× longer epochs | 0.640 | 0.585 ± 0.019 |
| same + 25 % FMA per batch | 0.670 | 0.591 |

Inference: augmentation alone is within noise, and stacking all of it hurts. The tiny model is **too small, not
overfitting**. Longer training and more data help.

Problem: the laptop ran out of memory and crashed. Cut RAM per run from 1.6 GB to 0.55 GB and resumed from the last
checkpoints.

## 2026-11-02: Tuning results; the 6.4 KB model and the C version on the STM32F103

**Objectives.** Finish round 1; pick the model for the board; check the C version against Python.

Table 4. Round 1 results (winners by validation; test mean ± sd of 3 seeds).

| stage | best config | val | test |
|---|---|---|---|
| previous tiny model | old recipe | 0.624 | 0.534 |
| more FMA | 75 % FMA per batch | 0.682 | 0.598 ± 0.010 |
| distillation | weight 0.8, T 4 | 0.679 | 0.605 ± 0.006 |
| learning rate | 75 % FMA + lr 3×10⁻³ | 0.689 | **0.638 ± 0.006** |
| quantized, 6.4 KB | lr 3×10⁻³, 3 seeds | 0.694 | **0.647** |

Deployed: seed 2 (best on validation), 6,363 bytes, **65.5 % test**. +11 points over the previous tiny model at the
same size, and better than the 393 K original (62.1 %). Rock (25 % recall) is still the weakest.

**C version on the STM32F103** (model-related parts only):
- The network runs one time column at a time, ~7 KB RAM instead of ~70 KB (Eq. 6).
- `stm32-fft/tools/gen_genre.py` turns `model.bin` into C tables.
- **Bug in my export:** `model.bin` stored the last layer's multiplier against the wrong scale, so logits came out
  1.3× too small. Found by comparing C and Python logits; fixed in the generator.
- Whole classifier build: RAM 18.6 of 20 KB; flash ~115 of 128 KB (~84 KB of it is the test clip).

Verification (PC build of the same C files vs PyTorch, GTZAN test songs): 99.65 % of model inputs identical, the rest
off by 1; logits within 0.03; same top genre on 98 % of windows. On the board: `metal.00012` → metal 96.3 % (PyTorch
96.3 %), `classical.00011` → classical 80.0 % (PyTorch 80.2 %).

**Timing on the board** (per 3 s window): front end 2 × 1.45 s + CNN 0.56 s = **3.5 s**. The requirement is under
3 s, so the F103 **misses it**, and the front end, not the network, takes most of the time.

## 2026-11-04: Individual progress report: status and plan

**Objective.** Write up the AI subsystem's status (IPR) and plan the rest.

Status: genre classifier 6.4 KB at 65.5 %; C version fits the F103. Quantized vs float: 64.7 % vs 63.8 % ± 0.6 %
(mean of 3 seeds), so quantization costs nothing.

Plan: improve accuracy further; check the C version against Python on the board; meet the 3 s per window
requirement on the final microcontroller.

## 2026-11-18: Whole-clip training and song-level models

**Objective.** The model only sees 3 s at a time. Does training on whole 30 s clips, or a small layer that reads all
of a song's windows, beat averaging windows (Eq. 5)?

**Test 1: whole-clip training** (8 random windows per clip, one loss per clip; 3 seeds):

| config | val | test |
|---|---|---|
| current window training | 0.689 ± 0.002 | 0.638 ± 0.006 |
| clip, pooled features, from scratch | 0.592 ± 0.019 | 0.524 ± 0.015 |
| clip, averaged probabilities, from scratch | 0.648 ± 0.016 | 0.594 ± 0.038 |
| clip, pooled, fine-tuned from current | 0.692 ± 0.005 | 0.647 ± 0.018 |

From scratch it is worse (8× fewer labeled examples per epoch); fine-tuned it ties.

**Test 2: song-level layers** on top of the window CNN (attention, GRU [10], temporal conv). The best on validation
(temporal conv, 0.704) was **1.5 points worse on test** (0.623). All test differences are within ±2 points.

Inference: 30 s clips have little song structure to learn. **Decision:** keep the window CNN + averaging. Testing
full-length songs needs more data than the laptop can hold.

## 2026-11-28: Training moved to the GPU cluster; whole-song study

**Objectives.** Move training to NCSA Delta (Slurm, A40 GPUs) so data size is no longer limited; design a fair test
of full-length songs.

- Restructured `ml/` following `CLUSTER_PIPELINE.md`: push code, train in Slurm jobs, pull back finished results. The
  laptop never trains (`aieq/guard.py` refuses).
- **New data:** 9,123 full-length FMA songs [5] (588 h; tags mapping to one GTZAN genre; ≤ 10 per artist, ≤ 1,500 per
  genre). ~68 GB of mp3 fetched on the cluster; only uint8 log-mels kept (~12 GB). Split by artist 80/10/10.
- FMA genres are unbalanced (disco 138 training songs, pop 1,199), so FMA results also use **balanced accuracy**:

      balanced acc = (1/10) Σ_g  (correct songs of genre g) / (songs of genre g)                     (Eq. 9)

- **Study:** window CNN trained on `base` (GTZAN + FMA clips) vs `full` (+ full songs), with song-level parts on top:
  `pool` (running mean/max), `attn` (+129 params), `gru` (+2,734 params). All must stream on the STM32 and stay
  ≤ 12.5 K parameters.
- **Model selection score** (validation only, used for every later decision):

      score = ( GTZAN val song accuracy + FMA full-length val balanced accuracy ) / 2                (Eq. 10)

- Literature: Won et al. [11] found that a CNN on short chunks with averaged predictions beat models given 29 s inputs,
  so averaging is a strong baseline.
- Cost: Delta charges 0.5 SU per A40 GPU-hour.

## 2026-11-29: Study results; a search with a pretrained teacher

**Study results** (30 runs, ~0.6 SU): no song-level part clearly beats averaging. Attention had the best validation
(0.594 vs 0.582) but ties on GTZAN. The GRU is 6–7 points worse.

**My mistake:** the sampler drew full-length songs uniformly, so half of every `full` batch had FMA's skewed genre mix.
Plain FMA accuracy rose (0.482 → 0.520) but balanced accuracy fell (0.490 → 0.458) and disco recall went to 0. So
"does full-length data help?" was not answered. Fix: genre-balanced sampling.

**New plan: search for a better training recipe** (same chip limits):
- **Distillation from a strong pretrained teacher.** Pretrained audio models reach ~0.79 on GTZAN with a simple probe
  (MERT [12]); our earlier teacher reached only 0.71. Teacher = MERT-95M layers 5, 8, 11 + AST [13] embeddings with a
  small probe. Student loss [14]:

      L = (1 − λ) · CE(y_smooth, softmax(z))  +  λ · T² · CE(softmax(z_teacher / T), softmax(z / T))  (Eq. 11)

  λ is the distillation weight and T the temperature.
- **BC-ResNet-1** [15] (< 10 K params) as an alternative network.
- **Freq-MixStyle and random EQ** augmentation against GTZAN/FMA recording differences; **balanced sampling**.

**Protocol against picking a lucky model:** stage 1, 183 configurations × 1 seed, validation only; final round, the top
configurations and the old recipe on 5 new seeds; the winner is chosen by mean validation; only then is test run, with
a paired bootstrap over songs. 39 unit tests (streaming equality, causality, chip limits) pass before submitting.

## 2026-11-30: Search results; STM32 too slow, move to the ESP32-S3

**Search stage 1** (183 runs, 9.7 GPU-hours, ~5 SU). Teacher: GTZAN val 0.787. Best run 0.662 validation (old recipe
0.582). Largest effects: learning rate 5×10⁻³ (+2.2), random EQ (+1.5), Freq-MixStyle (+1.4), 200 epochs (+1.4).

**Final round** (80 runs, ~2.6 SU). Winner: ds16-32-64-64 (same network), distillation λ 0.8, 25 % GTZAN / 75 % FMA
clips, balanced sampling. The three song-level parts (`pool` 0.6684, `attn` 0.6674, plain average 0.6666) tie within
0.002, less than the seed spread, so **the gain comes from the training recipe, not from reading the whole song**.

Table 5. New recipe vs old on test (float, 5 fresh seeds each).

| | old recipe | new recipe | difference (95 % CI, bootstrap) |
|---|---|---|---|
| GTZAN test, 290 songs | 0.632 ± 0.017 | **0.728 ± 0.019** | +9.6 points (+5.3 to +13.8) |
| FMA full-length test, 1,028 songs | 0.495 | 0.523 | +2.8 (+0.7 to +4.8) |
| FMA balanced (Eq. 9) | 0.523 | 0.571 | |

Recall, old → new: disco .62 → .95, jazz .59 → .93, country .49 → .75, hiphop .64 → .81, rock .12 → .31; pop got
worse, .81 → .57. Caveat: the teacher's pretrained models may have heard GTZAN audio.

**Decision: song-level part.** All three tie; plain averaging needs no new firmware code, so I chose it.

**Decision: microcontroller.** The F103 took 3.5 s per 3 s window (2026-11-02), over the limit. The team moved the
player to an **Adafruit Feather ESP32-S3** (2 × 240 MHz, 512 KB RAM, 8 MB flash). The same C files compile for it; the
only model-related change is a `GENRE_ONE_PASS` option that keeps the 66 KB spectrogram in RAM, so the front end runs
once instead of twice.

Measured on the ESP32-S3 (one fixed clip + 10 GTZAN test windows):

| per 3 s window | STM32F103 | ESP32-S3 |
|---|---|---|
| front end | 2.9 s (2 passes) | 287 ms (1 pass) |
| CNN | 0.56 s | 90.8 ms |
| **total** | **3.5 s (fails)** | **378 ms (passes, 8× margin)** |
| RAM free while running | 1.4 KB | 300 KB |

Results bit-identical to the PC build on 11 of 11 windows. The ESP32-S3 removes the memory limit that set the 12.5 K
parameter cap, so the model could grow (~30 M MACs would still fit in 3 s), but I kept the current size to finish
deployment first.

## 2026-12-01: New model quantized and deployed; round 2

**Objectives.** Quantize the new recipe; test which parts of the recipe matter; put the model on the board.

**Quantization** (`ml/quant_search.py`): 5 seeds × 2 bit layouts, 30 epochs of quantization-aware fine-tuning each,
chosen by validation on the reloaded bytes.

| layout | size | validation (5 seeds) |
|---|---|---|
| 4/8/8/4 bits | 6,363 B | 0.657–0.675 |
| 8-bit | 10,331 B | 0.664–0.684 (better on every seed) |

The smaller layout mattered on the STM32; on the ESP32-S3 the 4 KB difference does not (the C tables store every
weight as int8 either way). **Chose 8-bit**, seed 11 (validation 0.684).

Table 6. Chosen model: float vs quantized (same checkpoint).

| metric | float | 8-bit | difference |
|---|---|---|---|
| GTZAN test (290 songs) | 73.4 % | **75.5 %** | +2.1 (6 songs; within noise) |
| FMA full test (1,028 songs) | 52.2 % | 52.3 % | +0.1 |
| FMA balanced | 58.2 % | 57.9 % | −0.3 |

Quantization is lossless here. Expected accuracy of this recipe is ~73 % (seeds ranged 70–75 %); 75.5 % is one seed.

![Fig. 5](figures/fig5_progress.png)

Fig. 5. GTZAN test song accuracy across the semester (error bars: ±1 sd over seeds).

![Fig. 6](figures/fig6_recall.png)

Fig. 6. Per-genre recall, Nov 2 model vs Dec 1 model.

![Fig. 7](figures/fig7_confusion.png)

Fig. 7. Confusion matrix of the deployed model on the 290 GTZAN test songs. Rock is spread over blues, country, disco
and metal; pop is confused with disco and hiphop.

**Round 2** (111 runs, ~4.4 SU): starting from the new recipe, change one setting at a time, 3 seeds, validation only.

![Fig. 8](figures/fig8_round2.png)

Fig. 8. Effect of each single change on the validation score (Eq. 10), mean of 3 seeds; yellow band ≈ seed noise.

Inference: **nothing beats the recipe** by more than +0.004 (noise ±0.015). Removing parts hurts: Freq-MixStyle
(−2.7 points), balanced sampling (−2.1), distillation (−1.6), random EQ (−1.3). Other networks within 12.5 K, longer
training and other learning rates: no gain. **Decision:** no retraining.

**Deployment.** Regenerated `stm32-fft/genre_model.c` from the new `model.bin` (`make -C stm32-fft genre-model`).

Verification (PC build of the C pipeline vs Python, all 290 test songs, 2,899 windows; `make host-genre`):

```
model input (int8, 65x64): identical 99.66 % of values, max |diff| 1
logits C (16-bit PCM) vs Python: mean max |diff| 0.038
window top-1 agreement with Python: 16-bit PCM 99.3 %, board format 99.1 %, mu-law 89.6 %
song accuracy (test split):
  Python (librosa + PyTorch quantized model)   0.755
  C, 16-bit PCM                                0.755
  C, board clip format                         0.755
  C, 8-bit mu-law                              0.714
```

Size: 9,674 parameters; 41,000 B as float32; `model.bin` 10,331 B; weights and constants in firmware 11,592 B.

## 2026-12-02: The model in the player: board vs PC, genre EQ

**Objectives.** Confirm the classifier inside the music player matches the PC; make the genre EQ audible.

**Classifier in the player** (`esp32-genre/player/main/classify.c`): classifies consecutive 3 s windows as the song
plays, on core 1 at low priority; the song's genre is the running average (Eq. 5).

Test: Feather ESP32-S3, volume 0. `tools/player_model_check.py` makes the board send the exact 66,150 samples of a
window it classified, and the PC runs the same C code on them. Result: **logits identical on 7 of 7 windows** over
3 runs. Per window: 312–357 ms of front-end work spread over the 3 s, 107–139 ms for the CNN at the window's end.
Whole song (131.75 s) with everything on: 43 windows classified, 0 audio underruns.

**Genre EQ** (from `ml/aieq/eq.py`): 10 peaking filters (31 Hz–16 kHz, Q 1.41), gains = the 10 genre presets blended
by the song's average probabilities:

    G_b = clip( k · Σ_g P(g | song) · preset_g[b],  −G_max, +G_max ),   pre-gain = −max_f |H(f)|_dB   (Eq. 12)

k is the strength and G_max the limit. The pre-gain lowers the song by the response's peak so it cannot clip; gains
move at most 0.25 dB per 11.6 ms block. Checked against `eq.py`: within 0.30 dB on all 10 presets.

Problem: the EQ was hard to hear. The presets are mostly ±1–3 dB, the blend shrinks them when the model is unsure, and
the pre-gain lowers everything. Change: strength k = 1×–4× (default 3×), G_max = ±12 dB, and an option to use only the
top genre's preset. On the board, a hiphop clip (hiphop 91–93 %) at 3× reached +12.0, +11.7, +5.8, 0.0, −3.0, … dB.

Board check of a GTZAN test clip: `blues_00062` → blues 48 % after 2–4 windows; the EQ reached its target 3 s later.

---

## Final verification summary (AI subsystem)

| Requirement | Target | Result | Status |
|---|---|---|---|
| Genre accuracy, 290 artist-separated GTZAN test songs | ≥ 70 % | 75.5 % (chance 10 %) | Pass |
| Quantization keeps accuracy | no measurable loss | 75.5 % vs 73.4 % float | Pass |
| C code agrees with Python | ≥ 99 % of windows | 99.3 % | Pass |
| Board gives the same result as the PC | identical | 7 of 7 windows identical logits | Pass |
| Each 3 s window classified in < 3 s | < 3 s | 0.38 s on ESP32-S3 (3.5 s on STM32F103) | Pass on ESP32-S3 |
| Model size | under 10 KB | 10,331 B (8-bit); 6,363 B (4-bit) | 8-bit is just over |

Compute used on Delta: ~13 SU (A40, 0.5 SU per GPU-hour).

## References

1. R. Bristow-Johnson and R. Toy, "Audio EQ Cookbook," W3C Working Group Note, 2021.
2. A. Aljanaki, Y.-H. Yang, and M. Soleymani, "Developing a benchmark for emotional analysis of music," PLoS ONE,
   vol. 12, no. 3, e0173392, 2017 (DEAM).
3. G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," IEEE Trans. Speech and Audio
   Processing, 2002 (GTZAN).
4. C. Kereliuk, B. L. Sturm, and J. Larsen, "Deep learning and music adversaries," IEEE Trans. Multimedia, vol. 17,
   no. 11, pp. 2059–2071, 2015 (fault-filtered split).
5. M. Defferrard et al., "FMA: A Dataset for Music Analysis," ISMIR, 2017.
6. A. G. Howard et al., "MobileNets: Efficient convolutional neural networks for mobile vision applications,"
   arXiv:1704.04861, 2017.
7. B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference,"
   CVPR, 2018.
8. H. Zhang et al., "mixup: Beyond empirical risk minimization," ICLR, 2018.
9. D. S. Park et al., "SpecAugment: A simple data augmentation method for automatic speech recognition,"
   Interspeech, 2019.
10. K. Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation,"
    EMNLP, 2014 (GRU).
11. M. Won et al., "Evaluation of CNN-based automatic music tagging models," arXiv:2006.00751, 2020.
12. Y. Li et al., "MERT: Acoustic music understanding model with large-scale self-supervised training,"
    arXiv:2306.00107, 2023.
13. Y. Gong, Y.-A. Chung, and J. Glass, "AST: Audio Spectrogram Transformer," Interspeech, 2021.
14. G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015.
15. B. Kim et al., "Broadcasted residual learning for efficient keyword spotting," Interspeech, 2021
    (BC-ResNet, arXiv:2106.04140).
