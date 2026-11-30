[中文](README-CN.md) | [English](README.md)

# ComfyUI 的 Seed-VC 变声节点

非常快速地将 `语音` 或 `歌声` 变成另一个人的声音, 不改变内容节奏.

> **维护说明：** 本仓库是因为原始源码项目已停止维护而新建的独立维护仓库，主要负责持续修复兼容性问题，并保持 Seed-VC 能够在当前 ComfyUI 环境中正常运行。

## 📣 更新

[2025-06-05]⚒️: 发布 v1.0.0.

## 使用

![image](https://github.com/billwuhao/ComfyUI_Seed-VC/blob/main/images/2025-06-05_01-43-33.png)

### 节点说明

本插件提供一个节点：

| 节点 | 功能 |
|---|---|
| `Seed Voice Conversion` | 将源音频中的语音或歌声内容转换为参考音频的音色，同时尽量保留源音频的内容、节奏和旋律。 |

将 `LoadAudio` 的源音频和参考音频分别连接到本节点，再将 `音频` 输出连接到保存或试听节点。

### 参数说明

| 参数 | 默认值 | 推荐用法 | 对生成结果的影响 |
|---|---:|---|---|
| 源音频 | 必填 | 使用内容清晰、背景噪声少的音频 | 决定转换后的文字、旋律、时长与源音频说话节奏。 |
| 参考音频 | 必填 | 建议使用干净、长度约 3-10 秒的目标声音 | 决定目标音色和说话、演唱风格。 |
| 扩散步数 | `30` | 普通生成用 `30`；快速预览用 `10-20`；追求质量用 `40-60` | 步数越多通常细节与稳定性越好，但生成时间越长；范围为 1-200。 |
| 音频倍速 | `1.0` | 不需要改变时长时保持 `1.0` | 小于 1.0 缩短并加快；大于 1.0 拉长并放慢；范围为 0.5-2.0。 |
| 推理 CFG | `0.7` | 通常保持 `0.7` | 数值越低越保留源音频特征；数值越高越贴近参考音色；范围为 0-1。 |
| 基频调整 | `false` | 语音关闭，演唱开启 | 保留并利用音高、旋律信息；转换唱歌时建议开启。 |
| 自动基频调整 | `true` | 一般保持开启 | 自动匹配参考音色与源音频的音高范围，使结果更自然。 |
| 升降调 | `0` | 不手动移调时保持 `0` | 按半音升降音高；`+12` 升高八度，`-12` 降低八度；范围为 -24 到 24。 |
| 释放模型 | `true` | 显存较小或切换重型节点时保持开启 | 执行后释放模型和 CUDA 缓存；连续快速多次运行可关闭以复用显存中的模型。 |

**推荐预设**

- **语音转换：** 30 步，倍速 1.0，CFG 0.7，基频关闭，自动基频开启，升降调 0。
- **歌声转换：** 30-50 步，倍速 1.0，CFG 0.7，基频开启，自动基频开启，升降调按目标调性调整。
- **快速预览：** 10-20 步，倍速 1.0，CFG 0.7。

**输出：** 返回 ComfyUI `AUDIO` 格式的转换后波形和采样率，可连接保存或试听节点。

## 安装

```
cd ComfyUI/custom_nodes
git clone https://github.com/billwuhao/ComfyUI_Seed-VC.git
cd ComfyUI_Seed-VC
pip install -r requirements.txt

# python_embeded
./python_embeded/python.exe -m pip install -r requirements.txt
```

## 模型下载

手动下载放到 `ComfyUI\models\TTS\Seed-VC` 路径下的模型:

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

手动下载 **文件夹** 放到 `ComfyUI\models\TTS` 路径下:

- [bigvgan_v2_22khz_80band_256x](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_256x/tree/main) 只需要 `bigvgan_generator.pt` 文件和参数文件.

```
    .
    │  bigvgan_generator.pt
    │  config.json
```

- [bigvgan_v2_44khz_128band_512x](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/tree/main) 只需要 `bigvgan_generator.pt` 文件和参数文件.

```
    .
    │  bigvgan_generator.pt
    │  config.json
```

- [whisper-small](https://huggingface.co/openai/whisper-small/tree/main) 只需要 `model.safetensors` 文件和 `.json`, 参数小文件.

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

## 原项目

- [Seed-VC](https://github.com/Plachtaa/seed-vc) — 本 ComfyUI 集成基于的上游项目。
