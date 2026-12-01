import unittest
import torch

from seed_vc.audio_processing import (
    apply_output_level,
    restore_stereo,
    select_active_section,
)


class AudioProcessingTests(unittest.TestCase):
    def test_select_active_section_chooses_loudest_window(self):
        sample_rate = 1000
        waveform = torch.cat(
            (
                torch.zeros(sample_rate * 3),
                torch.full((sample_rate * 2,), 0.1),
                torch.zeros(sample_rate * 3),
                torch.full((sample_rate * 2,), 0.8),
                torch.zeros(sample_rate * 2),
            )
        )

        selected = select_active_section(waveform, sample_rate, maximum_seconds=1.5)

        self.assertEqual(selected.numel(), 1500)
        self.assertGreater(selected.abs().mean().item(), 0.7)

    def test_select_active_section_rejects_too_short_audio(self):
        with self.assertRaisesRegex(ValueError, "at least 1 seconds"):
            select_active_section(torch.zeros(500), 1000, maximum_seconds=2.0)

    def test_output_level_gain_and_peak_protection(self):
        waveform = torch.full((1, 1, 32), 2.0)

        output = apply_output_level(
            waveform, gain_db=6.0, peak_protection=True, peak_ceiling_db=-1.0
        )

        self.assertAlmostEqual(output.max().item(), 10 ** (-1 / 20), places=6)

    def test_stereo_restore_keeps_converted_center(self):
        converted = torch.tensor([[[0.1, -0.2, 0.3, -0.4]]])
        original = torch.tensor([[[0.5, 0.2, -0.3, -0.1], [-0.1, 0.4, 0.1, -0.5]]])

        stereo, _ = restore_stereo(
            {"waveform": converted, "sample_rate": 16000},
            {"waveform": original, "sample_rate": 16000},
            center_leak_reduction_percent=0,
            side_highpass_hz=0,
            side_lowpass_hz=8000,
            peak_protection=False,
        )

        torch.testing.assert_close(
            stereo["waveform"].mean(dim=1, keepdim=True), converted
        )

    def test_mono_source_produces_dual_mono_even_with_width(self):
        converted = {
            "waveform": torch.tensor([[[0.2, -0.3, 0.4]]]),
            "sample_rate": 16000,
        }
        original = {
            "waveform": torch.tensor([[[0.1, 0.2, 0.3]]]),
            "sample_rate": 16000,
        }

        stereo, report = restore_stereo(
            converted, original, stereo_width_percent=150
        )

        torch.testing.assert_close(
            stereo["waveform"][:, :1], stereo["waveform"][:, 1:]
        )
        self.assertIn("mono", report)

    def test_stereo_restore_rejects_incompatible_batches(self):
        converted = {"waveform": torch.zeros(2, 1, 16), "sample_rate": 16000}
        original = {"waveform": torch.zeros(3, 2, 16), "sample_rate": 16000}

        with self.assertRaisesRegex(ValueError, "batches must match"):
            restore_stereo(converted, original)

