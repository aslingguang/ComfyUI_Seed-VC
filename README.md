[中文](README-CN.md) | [English](README.md)

# ComfyUI's Seed-VC Voice Conversion Node

Very quickly convert `speech` or `singing` into another person's voice, without changing the content rhythm.

> **Maintenance status:** This repository was created because the upstream source project is no longer being maintained. It independently maintains the ComfyUI integration and compatibility fixes so that Seed-VC can continue to run in current ComfyUI environments.

## 📣 Updates

[2026-12-02]⚒️: Released v1.0.1.

## Usage

![image](https://github.com/aslingguang/ComfyUI_Seed-VC/blob/main/images/20261202_073916.png)

### Node Guide

This custom node package provides two Seed-VC-related nodes:

| Node | Function |
|---|---|
| `Seed-VC 语音转换` | Converts source speech or singing toward a reference voice, with timbre strength, reference segment, random seed, and output level controls. |
| `Seed-VC 立体声恢复` | Optionally restores the original stereo side signal around the converted voice. This is signal processing, not AI-generated stereo. |

### Minimal workflow

The default [workflow-examples/Seed-VC音色转换.json](workflow-examples/Seed-VC音色转换.json) contains only source audio, target reference audio, Seed-VC conversion, preview, and save nodes:

```text
Load source audio ─────────┐
                           ├─ Seed-VC voice conversion ─┬─ Preview
Load target voice reference┘                            └─ Save as FLAC
```

The source can be speech or singing. For singing, enable “启用基频条件” on the Seed-VC node. Use a clean, single-speaker reference clip of about 5-15 seconds. This workflow does not include separation, mixing, or other external processing nodes.

### Parameters

| Parameter | Default | Recommended use | Effect |
|---|---:|---|---|
| Source audio | Required | A clear clip with little background noise | Determines the text, melody, timing, and source phrasing. |
| Reference audio | Required | A clean, 5-15 second target voice clip | Determines the target timbre and speaking/singing style. |
| Diffusion steps | `30` | `30` for most cases; `10-20` for preview; `40-60` for quality | More steps usually improve detail and stability, but increase generation time. Range: 1-200. |
| Speed | `1.0` | Keep `1.0` unless duration must change | `< 1.0` shortens and speeds up; `> 1.0` lengthens and slows down. Range: 0.5-2.0. |
| Inference CFG | `0.7` | `0.7` for balanced results | Lower values preserve the source more; higher values follow the reference timbre more strongly. Range: 0-1. |
| Timbre strength | `1.0` | `1.0` for full reference identity; try `0.4-0.8` for a blend | Interpolates source and reference speaker embeddings. Values below 1 require an extra source-speaker analysis and run slightly slower. |
| Reference seconds | `10.0` | Use `5-15` seconds of clean, consistent speech | Selects the most energetic continuous segment from longer reference audio, up to 25 seconds. Longer references can reduce per-chunk source context and increase runtime. |
| F0 condition | `false` | Off for speech; on for singing | Preserves pitch/melody information; must be enabled for best singing conversion. |
| Auto F0 adjust | `true` | Keep enabled for natural results | Adjusts the reference pitch range to match the source. |
| Pitch shift | `0` | `0` when no manual transposition is needed | Shifts pitch by semitones. `+12` raises one octave and `-12` lowers one octave. Range: -24 to 24. |
| Seed | `0` | Keep fixed to reproduce a result; change to explore alternatives | Controls stochastic generation. ComfyUI's after-generate control can increment/randomize it between runs. |
| Output gain | `0 dB` | Adjust only when the result is too quiet/loud | Applies a post-conversion level change; it does not alter model behavior. Range: -24 to +12 dB. |
| Peak protection | `true` | Keep enabled for safe export | Scales the complete output down only if it exceeds the ceiling; no compression or hard limiting is applied. |
| Peak ceiling | `-1 dBFS` | `-1 dBFS` is a safe default | Maximum output peak when protection is enabled. Range: -12 to 0 dBFS. |
| Unload model | `true` | Keep enabled on low-VRAM systems | Releases the model and CUDA cache after execution. Disable only when repeated runs should keep the model resident in memory. |

**Recommended presets**

- **Speech:** 30 steps, speed 1.0, CFG 0.7, timbre 1.0, reference 10 seconds, F0 off, Auto F0 on, pitch shift 0.
- **Singing:** 30-50 steps, speed 1.0, CFG 0.7, timbre 1.0, reference 10-20 seconds, F0 on, Auto F0 on, pitch shift adjusted to the desired key.
- **Fast preview:** 10-20 steps, speed 1.0, CFG 0.7. Reuse a fixed seed when comparing parameter changes.

**Output:** `Seed-VC 语音转换` returns ComfyUI `AUDIO` with the converted waveform and sample rate. The default workflow connects it directly to preview and FLAC-save nodes. Add `Seed-VC 立体声恢复` manually when stereo ambience restoration is needed.

### Stereo Restore parameters

| Parameter | Default | Effect |
|---|---:|---|
| Stereo width | `100%` | `0%` is dual-mono; `100%` restores the original side level; above 100% exaggerates width. |
| Center leak reduction | `100%` | Suppresses original center-correlated sound in the side signal. Reduce if ambience or instruments lose too much body. |
| Side high-pass | `100 Hz` | Filters low frequencies from the recovered side only; set to 0 to disable. |
| Side low-pass | `18 kHz` | Reduces high-frequency noise in the recovered side only. |
| Peak protection / ceiling | `true` / `-1 dBFS` | Scales both output channels together if either exceeds the ceiling. |

When the original audio is mono, the stereo node returns dual-mono. For stereo, it reconstructs `L = converted + Side` and `R = converted - Side`; folding the output to mono therefore preserves the converted center.

## Installation

```
cd ComfyUI/custom_nodes
git clone https://github.com/aslingguang/ComfyUI_Seed-VC.git
cd ComfyUI_Seed-VC
pip install -r requirements.txt

# python_embeded
./python_embeded/python.exe -m pip install -r requirements.txt
```

## Model Download

Manually download the models to the `ComfyUI\models\TTS\Seed-VC` path:

- [DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth](https://huggingface.co/Plachta/Seed-VC/blob/main/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth)
- [DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth](https://huggingface.co/Plachta/Seed-VC/blob/main/DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth)
- [campplus_cn_common.bin](https://huggingface.co/funasr/campplus/blob/main/campplus_cn_common.bin)
- [rmvpe.pt](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/rmvpe.pt)

```
.
    campplus_cn_common.bin
    DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth
    DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth
    rmvpe.pt
```

Manually download the folders to the `ComfyUI\models\TTS` path:

- [bigvgan_v2_22khz_80band_256x](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_256x/tree/main) Only the `bigvgan_generator.pt` file and parameter file are needed.

```
    .
    │  bigvgan_generator.pt
    │  config.json
```

- [bigvgan_v2_44khz_128band_512x](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/tree/main) Only the `bigvgan_generator.pt` file and parameter file are needed.

```
    .
    │  bigvgan_generator.pt
    │  config.json
```

- [whisper-small](https://huggingface.co/openai/whisper-small/tree/main) Only the `model.safetensors` file and `.json`, parameter files are needed.

```
.
    added_tokens.json
    config.json
    generation_config.json
    merges.txt
    model.safetensors
    normalizer.json
    preprocessor_config.json
    special_tokens_map.json
    tokenizer.json
    tokenizer_config.json
    vocab.json
```

## Original Project

- [Seed-VC](https://github.com/Plachtaa/seed-vc) — the upstream project on which this ComfyUI integration is based.
