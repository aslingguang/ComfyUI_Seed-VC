[中文](README-CN.md) | [English](README.md)

# ComfyUI 的 Seed-VC 变声节点

非常快速地将 `语音` 或 `歌声` 变成另一个人的声音, 不改变内容节奏.

> **维护说明：** 本仓库是因为原始源码项目已停止维护而新建的独立维护仓库，主要负责持续修复兼容性问题，并保持 Seed-VC 能够在当前 ComfyUI 环境中正常运行。

## 📣 更新

[2026-12-02]⚒️: 发布 v1.0.1.

## 使用

![image](https://github.com/aslingguang/ComfyUI_Seed-VC/blob/main/images/20261202_073916.png)

### 节点说明

本插件提供两个 Seed-VC 相关节点：

| 节点 | 功能 |
|---|---|
| `Seed-VC 语音转换` | 将源语音或歌声转换为参考音色，支持音色强度、参考片段、随机种子和输出电平控制。 |
| `Seed-VC 立体声恢复` | 可选地将原音频的立体声侧声道恢复到转换后的人声周围；这是信号处理，不是 AI 生成立体声。 |

### 最简工作流

默认示例 [workflow-examples/Seed-VC音色转换.json](workflow-examples/Seed-VC音色转换.json) 只包含源音频、目标参考音频、Seed-VC 转换、试听和保存节点：

```text
载入源音频 ───────────────┐
                         ├─ Seed-VC 语音转换 ──┬─ 试听
载入目标音色参考 ─────────┘                    └─ 保存为 FLAC
```

源音频可以是语音或歌声；如转换歌声，请在 Seed-VC 节点中开启“启用基频条件”。参考音频建议使用干净、单人的 5-15 秒片段。此工作流不包含分离、混音或其他外部处理节点。

### 参数说明

| 参数 | 默认值 | 推荐用法 | 对生成结果的影响 |
|---|---:|---|---|
| 源音频 | 必填 | 使用内容清晰、背景噪声少的音频 | 决定转换后的文字、旋律、时长与源音频说话节奏。 |
| 参考音频 | 必填 | 建议使用干净、长度约 5-15 秒的目标声音 | 决定目标音色和说话、演唱风格。 |
| 扩散步数 | `30` | 普通生成用 `30`；快速预览用 `10-20`；追求质量用 `40-60` | 步数越多通常细节与稳定性越好，但生成时间越长；范围为 1-200。 |
| 音频倍速 | `1.0` | 不需要改变时长时保持 `1.0` | 小于 1.0 缩短并加快；大于 1.0 拉长并放慢；范围为 0.5-2.0。 |
| 推理 CFG | `0.7` | 通常保持 `0.7` | 数值越低越保留源音频特征；数值越高越贴近参考音色；范围为 0-1。 |
| 音色强度 | `1.0` | 完全模仿参考音色用 `1.0`；混合效果可试 `0.4-0.8` | 混合源音色和参考音色的说话人特征。小于 1 时会额外分析源音色，速度略慢。 |
| 参考音频时长 | `10.0` 秒 | 建议选择干净、稳定的 `5-15` 秒 | 长参考音频会自动选取能量较高的连续片段，最多 25 秒；过长会缩短源音频每个分块的可用上下文并降低速度。 |
| 基频调整 | `false` | 语音关闭，演唱开启 | 保留并利用音高、旋律信息；转换唱歌时建议开启。 |
| 自动基频调整 | `true` | 一般保持开启 | 自动匹配参考音色与源音频的音高范围，使结果更自然。 |
| 升降调 | `0` | 不手动移调时保持 `0` | 按半音升降音高；`+12` 升高八度，`-12` 降低八度；范围为 -24 到 24。 |
| 随机种子 | `0` | 固定种子便于复现；更换种子可尝试其他效果 | 控制随机采样；可使用 ComfyUI 的生成后种子控制在多次运行间递增或随机改变。 |
| 输出增益 | `0 dB` | 仅在输出偏小或偏大时调整 | 在模型转换后改变音量，不改变模型内部生成效果；范围为 -24 到 +12 dB。 |
| 峰值保护 | `true` | 建议保持开启 | 峰值超过上限时整体降低音量，不做压缩或硬限幅。 |
| 峰值上限 | `-1 dBFS` | 推荐 `-1 dBFS` | 峰值保护启用时的最大输出电平，范围 -12 到 0 dBFS。 |
| 释放模型 | `true` | 显存较小时保持开启 | 执行后释放模型和 CUDA 缓存；连续快速多次运行可关闭以复用显存中的模型。 |

**推荐预设**

- **语音转换：** 30 步，倍速 1.0，CFG 0.7，音色强度 1.0，参考音频 10 秒，基频关闭，自动基频开启，升降调 0。
- **歌声转换：** 30-50 步，倍速 1.0，CFG 0.7，音色强度 1.0，参考音频 10-20 秒，基频开启，自动基频开启，升降调按目标调性调整。
- **快速预览：** 10-20 步，倍速 1.0，CFG 0.7；比较参数时保持随机种子不变。

**输出：** `Seed-VC 语音转换` 返回包含转换波形和采样率的 ComfyUI `AUDIO`；默认工作流将结果直接连接到试听和 FLAC 保存节点。需要恢复立体声空间信息时，可自行添加 `Seed-VC 立体声恢复` 节点。

### 立体声恢复参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| 立体声宽度 | `100%` | `0%` 为双单声道；`100%` 恢复原声场宽度；大于 100% 会加宽。 |
| 中置泄漏抑制 | `100%` | 抑制原录音中与中置相关的声音泄漏到侧声道；若环境声或乐器变薄，可降低此值。 |
| 侧声道高通 | `100 Hz` | 仅过滤恢复侧声道的低频；设为 0 可关闭。 |
| 侧声道低通 | `18 kHz` | 仅过滤恢复侧声道的高频噪声。 |
| 峰值保护 / 上限 | `true` / `-1 dBFS` | 任一声道超限时同步降低左右声道，保持立体声平衡。 |

如果原音频是单声道，立体声恢复节点会输出双单声道。对于立体声输入，按 `L = 转换后中置 + Side`、`R = 转换后中置 - Side` 重建，因此折叠为单声道后仍保留转换后的中心人声。

## 安装

```
cd ComfyUI/custom_nodes
git clone https://github.com/aslingguang/ComfyUI_Seed-VC.git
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
