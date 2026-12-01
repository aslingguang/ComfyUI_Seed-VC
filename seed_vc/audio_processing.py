from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio


def select_active_section(
    waveform: torch.Tensor,
    sample_rate: int,
    maximum_seconds: float,
    minimum_seconds: float = 1.0,
) -> torch.Tensor:
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    if maximum_seconds <= 0 or minimum_seconds <= 0:
        raise ValueError("Audio section durations must be positive.")

    waveform = torch.nan_to_num(waveform.detach().float().cpu().reshape(-1))
    minimum_samples = int(math.ceil(minimum_seconds * sample_rate))
    if waveform.numel() < minimum_samples:
        raise ValueError(
            f"Audio must contain at least {minimum_seconds:g} seconds of samples."
        )

    maximum_samples = max(minimum_samples, int(maximum_seconds * sample_rate))
    if waveform.numel() <= maximum_samples:
        return waveform

    frame_size = max(1, int(0.02 * sample_rate))
    hop_size = max(1, frame_size // 2)
    energy = F.avg_pool1d(
        waveform.square()[None, None, :],
        kernel_size=frame_size,
        stride=hop_size,
        ceil_mode=True,
    )[0, 0]
    threshold = max(1e-8, float(energy.max()) * 0.01)
    active = torch.nonzero(energy >= threshold).flatten()
    if active.numel():
        start = max(0, int(active[0]) * hop_size - int(0.1 * sample_rate))
        end = min(
            waveform.numel(),
            int(active[-1]) * hop_size + frame_size + int(0.1 * sample_rate),
        )
        waveform = waveform[start:end]

    if waveform.numel() <= maximum_samples:
        return waveform

    stride = max(1, sample_rate // 2)
    starts = torch.arange(0, waveform.numel() - maximum_samples + 1, stride)
    last_start = waveform.numel() - maximum_samples
    if int(starts[-1]) != last_start:
        starts = torch.cat((starts, starts.new_tensor([last_start])))
    cumulative_energy = F.pad(waveform.square().cumsum(dim=0), (1, 0))
    scores = cumulative_energy[starts + maximum_samples] - cumulative_energy[starts]
    best_start = int(starts[int(scores.argmax())])
    return waveform[best_start : best_start + maximum_samples]


def apply_output_level(
    waveform: torch.Tensor,
    gain_db: float = 0.0,
    peak_protection: bool = True,
    peak_ceiling_db: float = -1.0,
) -> torch.Tensor:
    if not math.isfinite(gain_db):
        raise ValueError("gain_db must be finite.")
    if not math.isfinite(peak_ceiling_db) or peak_ceiling_db > 0:
        raise ValueError("peak_ceiling_db must be finite and at most 0 dBFS.")

    output = torch.nan_to_num(waveform.detach().float())
    output = output * (10.0 ** (gain_db / 20.0))
    if not peak_protection or output.numel() == 0:
        return output

    batch_dims = tuple(range(1, output.ndim))
    if not batch_dims:
        batch_dims = (0,)
    peaks = output.abs().amax(dim=batch_dims, keepdim=True)
    ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    scale = torch.minimum(
        torch.ones_like(peaks),
        ceiling / peaks.clamp_min(torch.finfo(output.dtype).eps),
    )
    return output * scale


def _normalize_audio(audio: dict[str, Any]) -> tuple[torch.Tensor, int]:
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("Expected a ComfyUI AUDIO object with waveform and sample_rate.")
    waveform = audio["waveform"]
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform)
    if waveform.ndim == 1:
        waveform = waveform[None, None, :]
    elif waveform.ndim == 2:
        waveform = waveform[None, :, :]
    elif waveform.ndim != 3:
        raise ValueError(
            f"AUDIO waveform must have 1, 2, or 3 dimensions; got {waveform.ndim}."
        )
    if waveform.shape[-1] == 0:
        raise ValueError("AUDIO waveform is empty.")
    sample_rate = int(audio["sample_rate"])
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    return torch.nan_to_num(waveform.detach().float()).cpu(), sample_rate


def _fit_length(waveform: torch.Tensor, length: int) -> torch.Tensor:
    if waveform.shape[-1] > length:
        return waveform[..., :length]
    if waveform.shape[-1] < length:
        return F.pad(waveform, (0, length - waveform.shape[-1]))
    return waveform


def _filter_side(
    side: torch.Tensor,
    sample_rate: int,
    highpass_hz: float,
    lowpass_hz: float,
) -> torch.Tensor:
    nyquist = sample_rate / 2.0
    highpass_hz = min(max(highpass_hz, 0.0), nyquist * 0.95)
    lowpass_hz = min(max(lowpass_hz, highpass_hz + 1.0), nyquist)
    if highpass_hz <= 0 and lowpass_hz >= nyquist:
        return side

    spectrum = torch.fft.rfft(side, dim=-1)
    frequencies = torch.fft.rfftfreq(
        side.shape[-1], d=1.0 / sample_rate, device=side.device
    )
    response = torch.ones_like(frequencies)
    if highpass_hz > 0:
        safe_frequencies = frequencies.clamp_min(torch.finfo(frequencies.dtype).eps)
        response *= torch.rsqrt(1 + (highpass_hz / safe_frequencies).pow(4))
        response[0] = 0
    if lowpass_hz < nyquist:
        response *= torch.rsqrt(1 + (frequencies / lowpass_hz).pow(4))
    return torch.fft.irfft(spectrum * response, n=side.shape[-1], dim=-1)


def restore_stereo(
    converted_audio: dict[str, Any],
    original_audio: dict[str, Any],
    stereo_width_percent: float = 100.0,
    center_leak_reduction_percent: float = 100.0,
    side_highpass_hz: float = 100.0,
    side_lowpass_hz: float = 18000.0,
    peak_protection: bool = True,
    peak_ceiling_db: float = -1.0,
) -> tuple[dict[str, Any], str]:
    if not 0 <= stereo_width_percent <= 200:
        raise ValueError("stereo_width_percent must be between 0 and 200.")
    if not 0 <= center_leak_reduction_percent <= 100:
        raise ValueError("center_leak_reduction_percent must be between 0 and 100.")
    for name, value in (
        ("side_highpass_hz", side_highpass_hz),
        ("side_lowpass_hz", side_lowpass_hz),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    converted, output_rate = _normalize_audio(converted_audio)
    original, original_rate = _normalize_audio(original_audio)
    original_channel_count = original.shape[1]
    if original_rate != output_rate:
        original = torchaudio.functional.resample(original, original_rate, output_rate)

    converted = converted.mean(dim=1, keepdim=True)
    if converted.shape[0] != original.shape[0]:
        if converted.shape[0] == 1:
            converted = converted.expand(original.shape[0], -1, -1)
        elif original.shape[0] == 1:
            original = original.expand(converted.shape[0], -1, -1)
        else:
            raise ValueError(
                "Converted and original audio batches must match, or one batch must contain one item."
            )
    original = _fit_length(original, converted.shape[-1])

    if original_channel_count >= 2:
        left, right = original[:, :1], original[:, 1:2]
        original_mid = (left + right) * 0.5
        side = (left - right) * 0.5
        denominator = original_mid.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        coefficient = (side * original_mid).sum(dim=-1, keepdim=True) / denominator
        coefficient = coefficient.clamp(-2.0, 2.0)
        side = side - coefficient * original_mid * (
            center_leak_reduction_percent / 100.0
        )
        side = _filter_side(
            side, output_rate, side_highpass_hz, side_lowpass_hz
        )
        side = side * (stereo_width_percent / 100.0)
    else:
        side = torch.zeros_like(converted)

    stereo = torch.cat((converted + side, converted - side), dim=1)
    stereo = apply_output_level(
        stereo,
        gain_db=0.0,
        peak_protection=peak_protection,
        peak_ceiling_db=peak_ceiling_db,
    )
    side_rms = float(side.square().mean().sqrt())
    center_rms = float(converted.square().mean().sqrt())
    side_to_center_db = 20 * math.log10(
        max(side_rms, 1e-12) / max(center_rms, 1e-12)
    )
    report = (
        "Original stereo side recovered."
        if original_channel_count >= 2
        else "Original audio was mono; output is dual-mono."
    )
    report += (
        f" Width: {stereo_width_percent:.0f}%; "
        f"Side/center: {side_to_center_db:.1f} dB."
    )
    return {"waveform": stereo, "sample_rate": output_rate}, report
