[中文](README-CN.md) | [English](README.md)

# ComfyUI's Seed-VC Voice Conversion Node

Very quickly convert `speech` or `singing` into another person's voice, without changing the content rhythm.

> **Maintenance status:** This repository was created because the upstream source project is no longer being maintained. It independently maintains the ComfyUI integration and compatibility fixes so that Seed-VC can continue to run in current ComfyUI environments.

## 📣 Updates

[2025-06-05]⚒️: Released v1.0.0.

## Usage

![image](https://github.com/billwuhao/ComfyUI_Seed-VC/blob/main/images/2025-06-05_01-43-33.png)

### Node Guide

This custom node package provides one node:

| Node | Function |
|---|---|
| `Seed Voice Conversion` | Converts a source voice into the timbre of a reference voice while preserving the source speech or singing content. |

Connect the source and reference outputs of `LoadAudio` to the node, then connect `audio` to an audio save or preview node.

### Parameters

| Parameter | Default | Recommended use | Effect |
|---|---:|---|---|
| Source audio | Required | A clear clip with little background noise | Determines the text, melody, timing, and source phrasing. |
| Reference audio | Required | A clean, 3-10 second target voice clip | Determines the target timbre and speaking/singing style. |
| Diffusion steps | `30` | `30` for most cases; `10-20` for preview; `40-60` for quality | More steps usually improve detail and stability, but increase generation time. Range: 1-200. |
| Speed | `1.0` | Keep `1.0` unless duration must change | `< 1.0` shortens and speeds up; `> 1.0` lengthens and slows down. Range: 0.5-2.0. |
| Inference CFG | `0.7` | `0.7` for balanced results | Lower values preserve the source more; higher values follow the reference timbre more strongly. Range: 0-1. |
| F0 condition | `false` | Off for speech; on for singing | Preserves pitch/melody information; must be enabled for best singing conversion. |
| Auto F0 adjust | `true` | Keep enabled for natural results | Adjusts the reference pitch range to match the source. |
| Pitch shift | `0` | `0` when no manual transposition is needed | Shifts pitch by semitones. `+12` raises one octave and `-12` lowers one octave. Range: -24 to 24. |
| Unload model | `true` | Keep enabled on low-VRAM systems | Releases the model and CUDA cache after execution. Disable only when repeated runs should keep the model resident in memory. |

**Recommended presets**

- **Speech:** 30 steps, speed 1.0, CFG 0.7, F0 off, Auto F0 on, pitch shift 0.
- **Singing:** 30-50 steps, speed 1.0, CFG 0.7, F0 on, Auto F0 on, pitch shift adjusted to the desired key.
- **Fast preview:** 10-20 steps, speed 1.0, CFG 0.7.

**Output:** `AUDIO` containing the converted waveform and sample rate. Connect it to an audio save/preview node.

## Installation

```
cd ComfyUI/custom_nodes
git clone https://github.com/billwuhao/ComfyUI_Seed-VC.git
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
