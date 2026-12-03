<p align="center">
  <a href="https://github.com/leeoisaboy/disentangle-acoustic-print">
    <img src="docs/assets/title_banner.en.png" alt="Disentangle-Acoustic-Print: Cross-Voice Temporal Disentanglement & 4-Track White-Box Acoustic Print Studio" />
  </a>
</p>

<p align="center">
  <a href="README.md"><img alt="中文 README" src="https://img.shields.io/badge/中文-README-2f81f7?style=flat-square"></a>
  <a href="https://leeoisaboy.github.io/disentangle-acoustic-print/"><img alt="Live Studio" src="https://img.shields.io/badge/Live_Studio-Acoustic_Print_Studio-0ea5e9?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/Leeoisaboy/audiollm-latent-kws-bench"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Benchmark%20Dataset-FFD21E?style=flat-square"></a>
  <img alt="Version" src="https://img.shields.io/badge/version-0.4.0-6366f1?style=flat-square">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square">
  <img alt="Tests" src="https://img.shields.io/badge/tests-30%20passing-2ea44f?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-555555?style=flat-square">
</p>

<h1 align="center">Disentangle-Acoustic-Print (v0.4)</h1>

<p align="center"><strong>Zero model training. Pure NumPy and geometric signal processing to separate speaker timbre from speaking rate, extracting interpretable acoustic fingerprints in real time on a plain CPU.</strong></p>

Getting a machine to tell whether two recordings say the same word usually breaks down in two places. First, **timbre**: when a man, a woman, or speakers of different ages say the same word, differences in vocal folds and vocal tract resonance reshape the spectrogram dramatically. Second, **speaking rate**: even for the same speaker, rushing a phrase squashes it in time while drawing out a vowel stretches it out of shape.

The standard industry answer is to collect hundreds or thousands of hours of labeled multi-speaker recordings and train an ASR or neural keyword-spotting model on GPUs so the network learns to ignore speaker and tempo variations by brute force. That works great for high-resource languages like Mandarin and English—but the moment you move to a regional dialect or let a user record one or two custom wake-words on the spot, you are back to collecting data, labeling, and retraining a black box that is hard to debug.

I started this project to test a lighter, completely transparent alternative. If we drop neural training altogether and rely only on pure-NumPy geometry—projecting out the directions that capture *who is speaking* and resampling along *how far the sound has actually moved* to flatten speaking rate—can we extract a stable, cross-speaker acoustic fingerprint directly?

Earlier versions only validated the idea on synthetic trajectories. **v0.4** puts the entire pipeline through strict real-audio blind testing, continuous streaming validation, and honest failure-mode audits across three public speech corpora (Shanghainese, multi-dialect Chinese, and English) and three feature frontends of different sizes. What worked stayed; what failed and where the ceiling lies are documented just as plainly.

This repository is the first piece of the **White-Box Speech Retrieval Trilogy**, covering low-level speaker/tempo disentanglement, ultra-low-latency on-device coarse recall, and real-time acoustic diagnostics.

| Repository | Core Scenario | Underlying Approach & Highlights |
| --- | --- | --- |
| **[Disentangle-Acoustic-Print](https://github.com/leeoisaboy/disentangle-acoustic-print)** *(this repo)* | Fast on-device coarse recall, cross-voice disentanglement & visual diagnostics | Zero training, pure NumPy, `0.013–0.045 s` per second of audio on 1 CPU core, local 4-track real-time oscilloscope |
| **[AudioLLM-Latent-KWS](https://github.com/leeoisaboy/audiollm-latent-kws)** | Record 1–3 spoken examples for high-precision cross-dialect localization | Frozen AudioLLM latent spotting & contextual reranking for strict low-FA/hr continuous streams |
| **[Dialect-CrossModal-Align](https://github.com/leeoisaboy/dialect-crossmodal-align)** | No audio enrollment—find new dialect words directly from phoneme/IPA spelling | Zero-shot cross-modal alignment with unlabeled online domain calibration |

---

## 1. How the 4-Layer Pipeline Separates Timbre and Tempo

<p align="center">
  <img src="docs/assets/pipeline_architecture.jpg" alt="Disentangle-Acoustic-Print v0.4 4-Layer Pure-NumPy Pipeline" width="1080" />
</p>

To keep the toolkit easy to reason about and easy to swap parts in and out, the core code is organized into a clean four-layer pipeline. Raw audio enters at the left and passes through framing, speaker & tempo disentanglement, single-vector fingerprinting, and calibrated streaming search to emit clean keyword spans.

### Layer 1: Feature Frontend

You cannot run geometric math directly on raw waveform samples. First, we slice the audio every 10 ms (100 frames/sec) and convert each frame into an 80-dimensional Log-Mel spectrum describing energy across low, mid, and high frequencies. The built-in `MelDeltaExtractor` is pure NumPy with zero deep-learning dependencies.

One subtle streaming detail matters a lot here. Classic speech pipelines apply utterance-level mean-variance normalization (CMVN) to cancel microphone volume shifts. In a live continuous stream, however, the system only sees a rolling window whose length and content keep changing—normalizing each chunk separately causes the feature baseline to drift back and forth. We intentionally turn off per-utterance normalization by default (`normalize_utterance=False`) and handle global offsets more cleanly in Layer 3. The payoff is **exact numerical parity** between live chunked streaming and offline full-stream scanning.

Because every frontend implements the same `FeatureFrontend` contract returning `(frames, frame_rate_hz)`, you can swap the 100 Hz on-device Mel frontend for 50 Hz `WavLM-Large` or `Whisper-tiny` hidden states without touching a single line downstream.

### Layer 2: Dual Geometric Disentanglement

Once we have frame-by-frame trajectories, Layer 2 strips out speaker identity first and flattens speaking rate second.

- **Removing speaker timbre (`SpeakerSubspaceProjector`)**: Every person's vocal tract is different, yet stays fairly constant while they speak. In feature space, those speaker-to-speaker differences concentrate in just a handful of dominant directions. Using unlabeled background speech and enrollment speakers (never test speakers), we estimate the top 2–4 speaker-variation directions as a low-rank nuisance subspace. When new audio arrives, we softly attenuate its projection onto those directions (`shrinkage=0.75`) rather than zeroing them out brutally. This removes most voice mismatch without training a speaker network—and without slicing away phonetic content.
- **Flattening speaking rate (`arc_length_resample`)**: The textbook way to align fast and slow speech is Dynamic Time Warping (DTW), which builds a 2D dynamic-programming table for every template comparison. DTW is accurate, but running it continuously across dozens of templates quickly saturates a plain CPU. We take a geometric shortcut instead: treat the frame sequence as a curve moving through high-dimensional space, measure how far the feature vector moves from frame to frame, and accumulate those step lengths into total *arc length*. When someone drags out a vowel for 30 frames, adjacent frames barely change, so the step lengths are near zero and the extra duration adds almost no arc length. Resampling the curve at equal increments of arc length automatically compresses held vowels and expands rushed syllables onto the exact same ruler—with zero 2D dynamic programming.

### Layer 3: Multi-View Single-Vector Fingerprint

Even after tempo normalization, keeping only static spectral averages still leaves residual channel and speaker offsets, while keeping only frame-to-frame motion throws away vowel identity.

`fingerprint(..., preset="content")` therefore combines three complementary views from the resampled trajectory:
- **45% Static profile**: the speaker-projected centroid capturing *what* sounds are present.
- **35% Mean-centered residual**: each frame minus the segment's own mean, canceling cross-voice and cross-mic offsets with simple subtraction (without dividing by noisy variance).
- **20% First-order delta**: frame-to-frame motion capturing consonant bursts and articulatory transitions.

Concatenating the weighted views and L2-normalizing yields a single fixed-length unit vector. Comparing any two segments then reduces to one fast cosine similarity (a single dot product), keeping CPU cost tiny.

### Layer 4: Background Calibration & Continuous Streaming

Single-vector fingerprints work smoothly on isolated words, but drop them straight into an unsegmented continuous stream and a very real problem appears immediately: **hubness**. Certain acoustically smooth keywords naturally score higher against everyday chatter and background noise than others, drowning out the keywords that were actually spoken.

To fix this, `EnrollmentBank.calibrate_background()` scans a short unlabeled background stream once after enrollment to measure each keyword's own background mean and spread. At runtime, instead of comparing raw cosine scores across keywords, the matcher scores each keyword by how many standard deviations it rises above *its own* background baseline (per-keyword Z-Norm), putting every keyword back on a fair footing.

`OnlineMatcher` then slides windows across the stream—automatically sized to each keyword's median template duration at `0.75×`, `1.0×`, and `1.25×` scales to catch fast and slow utterances—and merges adjacent overlapping triggers with Temporal IoU Non-Maximum Suppression (NMS) into clean start/end spans.

---

## 2. Blind Testing Across 3 Public Corpora and 3 Frontends

Synthetic trajectories are fine for unit tests, not for real-world claims. Every number in v0.4 comes from three public speech benchmarks covering a low-resource dialect, nationwide multi-dialect Chinese, and English: **MagicHub Shanghainese (L1)**, **KeSpeech Multi-Dialect (L2)**, and **LibriPhrase English (L3)**.

All evaluations enforce **zero speaker overlap**: `SpeakerSubspaceProjector` is fitted strictly on unlabeled background and enrollment speakers and never sees a single test speaker. The exact same audio is evaluated across three frontends of different compute budgets. Full raw JSON reports are saved in [reports/real_data_benchmark_v04.json](reports/real_data_benchmark_v04.json) and [reports/release_gate_verdict_v04.json](reports/release_gate_verdict_v04.json).

| Frontend Track | Feature Source | Frame Rate & Dim | Locked Configuration & Role |
| --- | --- | --- | --- |
| **Edge Lightweight** | Pure-NumPy Log-Mel | 100 Hz / 80-dim | Zero deep-learning deps, utterance CMVN off for drift-free streaming |
| **Universal SSL** | `microsoft/wavlm-large` | 50 Hz / 1024-dim | Layer probe locks mid-layer L14; deep layer L21 kept as control |
| **Cross-Lingual Encoder** | `openai/whisper-tiny` Encoder | 50 Hz / 384-dim | Layer probe locks top layer L4; strongest zero-training cross-lingual separation |

---

## 3. Pick the Right Layer, Subtract the Mean, Project Lightly

<p align="center">
  <img src="docs/assets/layer_probe_and_projector_pareto.png" alt="Study 1 Layer Probe and Study 2C Speaker Subspace Rank Pareto" width="1080" />
</p>

Three empirical laws emerged from the three-corpus ablation and directly shaped v0.4's defaults:

1. **Deeper is not always better in speech foundation models (Study 1)**: Shallow layers carry raw recording and timbre details, while the deepest layers drift toward contextual prediction and speaking habits. Sweeping all 24 layers of `WavLM-Large` with `layerwise_probe`, the content-to-speaker variance ratio peaks in the middle at **L14 (`0.956`)** and drops back to `0.817` at **L21**. On L3 English cross-speaker retrieval, L14 hits **`88.1%`** Top-1 versus only `61.9%` for L21. On 4-layer `Whisper-tiny`, separation climbs monotonically to **L4 (`1.927`)**.
2. **Subtracting the segment mean is the strongest single defense against speaker shift (Study 2A)**: Head-to-head across the four trajectory views on raw Mel and WavLM features, the mean-centered **residual** beats static centroids by **10 to 25 percentage points** (`32.2%` vs `16.7%` on L1 WavLM; `35.0%` vs `9.4%` on L2 Mel). Meanwhile, a 1D speed profile alone only gets `4%–9%` Top-1—which is why Layer 3 defaults to `45% static + 35% residual + 20% delta`.
3. **Speaker projection works best with a light touch (Study 2C)**: Speaker identity and phonetic content are not cleanly orthogonal. Removing just the top **2–4** speaker directions with soft shrinkage (`shrinkage=0.75`) consistently lowers Equal Error Rate (EER, lower is better) across all three corpora. Pushing the rank up to 16 or 32 starts carving out phonetic content and error rebounds immediately.

| Public Corpus (0 Speaker Overlap) | WavLM L14 Static Mean EER | Raw Fingerprint EER (`r=0`) | Best Low-Rank Projection EER (`r=2..5`) | EER Drop vs Baseline | Whisper L4 Zero-Training (Top-1 / EER) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **L1 Shanghainese (MagicHub)** | 41.7% | 37.2% | **32.2%** (`r=2`) | **-9.5 pp** | **56.1% / 20.0%** |
| **L2 Multi-Dialect (KeSpeech)** | 27.2% | 25.0% | **20.7%** (`r=2`, Top-1 +11.1 pp) | **-6.5 pp** | **61.1% / 13.9%** |
| **L3 English (LibriPhrase)** | 12.5% / 18.2% | 18.2% | **15.5%** (`r=2`, Top-1 +5.7 pp) | **-2.7 pp** | **96.0% / 1.6%** |

---

## 4. Honest Failure Audits & Real Continuous-Stream Boundaries

<p align="center">
  <img src="docs/assets/evidence_audit_and_tempo_guard.png" alt="Study 3 Evidence Weight Negative Audit and Study 2B Tempo/Noise Guard Gain" width="1080" />
</p>

It is tempting to assume that stacking more handcrafted physical features always helps. Real-audio blind testing poured cold water on two intuitions. Instead of hiding them, v0.4 archives both findings and fixes them in code.

- **Pitfall 1 — Mixing auxiliary kinematic evidence into online scores hurts everywhere (Study 3)**: We originally hoped that blending instantaneous speed, dual peaks, zero-mean CUSUM change points, and turning angles into cosine scores would sharpen rankings. In reality, across all 3 corpora × 3 frontends × clean and noisy splits, raising `evidence_weight` above `0.0` monotonically degraded Top-1 and EER (on L3 Whisper clean, Top-1 fell from `90.9%` at `w=0.0` to `87.5% → 67.0% → 30.7%` at `w=0.50`). Real speech contains breaths, pauses, and micro-jitter that make 1D curves far noisier than high-dimensional trajectories. v0.4 therefore locks default `evidence_weight = 0.0` and keeps `extract_evidence()` strictly for white-box debugging and Studio visualization.
- **Pitfall 2 — Background noise creates "false arc length" (Study 2B)**: Under `0.6×` slow speech, `1.5×` fast speech, or 150 ms of 10 dB noisy silence padding, unguarded `arc_length_resample()` suffers badly. Random noise jitters back and forth in feature space; summing those tiny jitter steps fools the resampler into thinking the voice moved a huge distance, squeezing actual speech into a corner. Adding lightweight endpoint trimming (`trim_silence=True`) and bidirectional 1st-order smoothing (`smooth_alpha=0.5`) recovers **+6.1 to +12.8 pp Top-1** across tempo-shifted and noisy sets (`13.3% → 24.4%` on L1 `0.6×`, `6.1% → 18.9%` on L2 noisy).

| Audit Item | What Broke on Real Audio | v0.4 Engineering Fix | Measured Impact |
| --- | --- | --- | --- |
| **Study 3: Evidence Weighting** | Mixing CUSUM/peaks/turning angles into scores monotonically lowered accuracy | Locked default `evidence_weight = 0.0`; kept `extract_evidence()` for diagnostics only | L3 Whisper clean Top-1 drops `90.9% → 30.7%` at `w=0.50` |
| **Study 2B: Arc-Length Noise Guard** | Noisy edges injected false chord length and warped the resampling ruler | Built-in endpoint trimming (`trim_silence=True`) + bidirectional smoothing (`smooth_alpha=0.5`) | Recovers **+6.1 to +12.8 pp Top-1** under `0.6×`/`1.5×` & 10 dB noise |

On unsegmented continuous streams (Studies 4 & 5), background calibration makes a night-and-day difference: Event AUC @ IoU≥0.5 jumps from `0.017–0.028` (uncalibrated) to **`0.7509` (L1)**, **`0.8103` (L2)**, and **`0.6267` (L3)**. Meanwhile, 100 ms incremental streaming matches offline full-stream scoring with **Pearson `r = 1.0000`**, `0.0` max error, `0` peak frame offset, and single-core CPU RTF of **`0.0135` (Mel80)** / **`0.0437` (WavLM 1024-dim)**.

Just as importantly, we state the ceiling plainly: under a strict **≤ 1–2 false alarms per hour** gate on 40-keyword continuous speech, single-vector cosine alone only recalls `7.2%–12.2%` at IoU≥0.5 (well below an 80% production gate). Compressing a variable-length word into one vector is great for ultra-fast coarse recall and candidate ranking, not for guarding a strict low-FA/hr gate solo. For strict wake-word precision, pair this repo as the fast on-device front-stage filter with [AudioLLM-Latent-KWS](https://github.com/leeoisaboy/audiollm-latent-kws) for frame-level verification.

| Release Gate (`python benchmarks/verify_release_gates.py`) | Criterion | Measured Result | Verdict |
| --- | --- | --- | :---: |
| **Gate 1: Cross-Speaker Generalization** | Lower EER vs static mean on ≥ 2 public corpora | L1 `-9.5 pp`, L2 `-6.6 pp` (2/3 vs static mean; L3 `-2.7 pp` vs `r=0`) | **PASS** |
| **Gate 2: Strict Continuous-Stream Recall** | Recall@IoU≥0.5 ≥ 80% at FA/hr ≤ 2 | Event AUC `0.751–0.810` after calibration; strict Recall@0.5 `7.2%–8.9%` | **BOUNDARY** |
| **Gate 3: Streaming Parity & Latency** | Offline/online `r ≥ 0.99`, 1-core CPU RTF `< 0.2` | `r = 1.0000`, `0` frame error, RTF `0.0135–0.0450` | **PASS** |
| **Gate 4: Zero-Intrusion Generality** | 3 languages × 3 frontends with 0 core edits + 100% tests | 3 × 3 verified, **30/30 unit tests passing** | **PASS** |

---

## 5. Local White-Box Oscilloscope, Quickstart & Scope

Because every layer performs concrete geometric transforms, static tables only tell half the story. The [studio/](studio) folder ships [Acoustic Print Studio](https://leeoisaboy.github.io/disentangle-acoustic-print/), a 60 FPS browser oscilloscope that runs 100% locally with zero audio upload—turn on your mic and watch speed-colored waveforms, stripped speaker energy, equal-arc-length ticks, and the 4-partition fingerprint barcode update live.

<p align="center">
  <a href="https://leeoisaboy.github.io/disentangle-acoustic-print/">
    <img src="docs/assets/studio-demo.gif" alt="Acoustic Print Studio 4-track real-time oscilloscope" width="1100" />
  </a>
</p>

<p align="center"><strong><a href="https://leeoisaboy.github.io/disentangle-acoustic-print/">▶ Open Live Acoustic Print Studio</a></strong></p>

| Track | What You See on Screen | Backing Module |
| --- | --- | --- |
| **Track 1** | Speed-colored waveform, match highlights, and NMS-deduplicated spans | `OnlineMatcher`, `decompose().speed` |
| **Track 2** | Instantaneous speed, dual peaks, zero-mean CUSUM change point & turning angle (diagnostic only) | `extract_evidence`, `compute_cusum_curve` |
| **Track 3** | Linear vs equal-arc-length ruler ticks + live speaker-energy stripping gauge | `arc_length_resample`, `SpeakerSubspaceProjector` |
| **Track 4** | Continuous 4-partition acoustic fingerprint barcode (Static, Delta, Speed, Accel) | `fingerprint`, `decompose_fingerprint_barcode` |

### Install & 4-Step Minimal Example

```bash
# Pure-NumPy core SDK
pip install -e .

# Optional: 4-track white-box Studio (FastAPI + HTML5 Canvas)
pip install -e ".[studio]"

# Optional: ONNX or PyTorch pretrained speech encoder adapters
pip install -e ".[onnx]"
pip install -e ".[torch]"
```

```python
from disentangle_acoustic_print import (
    EnrollmentBank,
    MelDeltaExtractor,
    OnlineMatcher,
    SpeakerSubspaceProjector,
)

# Layer 1: Frame-rate-agnostic frontend (swap for ONNX or PyTorch SSL with zero downstream changes)
frontend = MelDeltaExtractor(
    n_mels=80,
    hop_ms=10.0,
    include_delta=False,
    normalize_utterance=False,  # keeps chunked streaming numerically identical to offline
)
enroll_frames, fps = frontend.extract_with_rate(enroll_wav, sample_rate=16000)

# Layer 2: Low-rank soft speaker projection (fit ONLY on background + enrollment speakers)
projector = SpeakerSubspaceProjector.fit(
    bg_trajectories,
    bg_speaker_ids,
    variance_threshold=0.80,
    max_rank=4,
    shrinkage=0.75,
)

# Layers 3–4: Multi-view single-vector fingerprint + unlabeled background calibration
bank = EnrollmentBank(
    projector=projector,
    preset="content",  # 45% static + 35% mean-centered residual + 20% delta
    trim_silence=True,
    smooth_alpha=0.5,
)
bank.enroll("open-light", [enroll_frames])
bank.calibrate_background(unlabeled_bg_streams, target_fa_per_hour=1.0, frame_rate_hz=fps)

# Multi-scale streaming localization with Temporal IoU NMS
matcher = OnlineMatcher(
    bank,
    window_length="auto",
    hop_ms=40.0,
    frame_rate_hz=fps,
    scales=(0.75, 1.0, 1.25),
    iou_threshold=0.4,
    use_calibration=True,
)
matches = matcher.match(stream_frames, top_k=3)
```

### Run Tests & Launch Local Studio

```bash
pytest -v                                   # 30/30 unit & contract tests
python benchmarks/verify_release_gates.py   # automated 4-gate verification
acoustic-print-studio --mode fastapi --port 8000
```

See [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) and [docs/MODULE_MAP.md](docs/MODULE_MAP.md) for array contracts and module boundaries.

In short, this repository answers how far cross-voice, cross-tempo acoustic fingerprinting can go with **zero training, pure CPU math, and full white-box inspectability**. Use it for fast on-device coarse recall, continuous-stream candidate ranking, and trajectory debugging; when you need far-field noise resilience or strict ≤ 1–2 FA/hr precision, use it as the lightweight front-stage filter in front of [AudioLLM-Latent-KWS](https://github.com/leeoisaboy/audiollm-latent-kws).

*Strip away timbre and tempo distortion, and the structure of speech itself emerges.*
