import torch
import torchaudio
import librosa
import numpy as np
import yaml
import math
import gc
import logging
from transformers import AutoFeatureExtractor, WhisperModel
import folder_paths
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from seed_vc.modules.commons import build_model, load_checkpoint, recursive_munch
from seed_vc.modules.campplus.DTDNN import CAMPPlus
from seed_vc.modules.bigvgan import bigvgan
from seed_vc.modules.audio import mel_spectrogram
from seed_vc.modules.rmvpe import RMVPE
from seed_vc.audio_processing import (
    apply_output_level,
    restore_stereo,
    select_active_section,
)

cache_dir = folder_paths.get_temp_directory()
models_dir = folder_paths.models_dir
model_path = os.path.join(models_dir, "TTS", "Seed-VC")
logger = logging.getLogger(__name__)


class SeedVCWrapper:
    def __init__(self, device=None):
        """
        Initialize the Seed-VC wrapper with all necessary models and configurations.

        Args:
            device: torch device to use. If None, will be automatically determined.
        """
        # Set device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device

        # Load base model and configuration
        self._load_base_model()

        # Load F0 conditioned model
        self._load_f0_model()

        # Load additional modules
        self._load_additional_modules()

        # Set streaming parameters
        self.overlap_frame_len = 16
        self.bitrate = "320k"

    def _load_base_model(self):
        """Load the base DiT model for voice conversion."""
        dit_checkpoint_path = os.path.join(model_path, "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth")
        dit_config_path = os.path.join(current_dir, "configs", "config_dit_mel_seed_uvit_whisper_small_wavenet.yml")

        config = yaml.safe_load(open(dit_config_path, 'r'))
        model_params = recursive_munch(config['model_params'])
        self.model = build_model(model_params, stage='DiT')
        self.hop_length = config['preprocess_params']['spect_params']['hop_length']
        self.sr = config['preprocess_params']['sr']

        # Load checkpoints
        self.model, _, _, _ = load_checkpoint(
            self.model, None, dit_checkpoint_path,
            load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for key in self.model:
            self.model[key].eval()
            self.model[key].to(self.device)
        self.model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        # Set up mel spectrogram function
        mel_fn_args = {
            "n_fft": config['preprocess_params']['spect_params']['n_fft'],
            "win_size": config['preprocess_params']['spect_params']['win_length'],
            "hop_size": config['preprocess_params']['spect_params']['hop_length'],
            "num_mels": config['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": self.sr,
            "fmin": 0,
            "fmax": None,
            "center": False
        }
        self.to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

        # Load whisper model
        whisper_name = os.path.join(models_dir, "TTS", "whisper-small")
        self.whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float16).to(self.device)
        del self.whisper_model.decoder
        self.whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

    def _load_f0_model(self):
        """Load the F0 conditioned model for voice conversion."""
        dit_checkpoint_path = os.path.join(model_path, "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth")
        dit_config_path = os.path.join(current_dir, "configs", "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")

        config = yaml.safe_load(open(dit_config_path, 'r'))
        model_params = recursive_munch(config['model_params'])
        self.model_f0 = build_model(model_params, stage='DiT')
        self.hop_length_f0 = config['preprocess_params']['spect_params']['hop_length']
        self.sr_f0 = config['preprocess_params']['sr']

        # Load checkpoints
        self.model_f0, _, _, _ = load_checkpoint(
            self.model_f0, None, dit_checkpoint_path,
            load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for key in self.model_f0:
            self.model_f0[key].eval()
            self.model_f0[key].to(self.device)
        self.model_f0.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        # Set up mel spectrogram function for F0 model
        mel_fn_args_f0 = {
            "n_fft": config['preprocess_params']['spect_params']['n_fft'],
            "win_size": config['preprocess_params']['spect_params']['win_length'],
            "hop_size": config['preprocess_params']['spect_params']['hop_length'],
            "num_mels": config['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": self.sr_f0,
            "fmin": 0,
            "fmax": None,
            "center": False
        }
        self.to_mel_f0 = lambda x: mel_spectrogram(x, **mel_fn_args_f0)

    def _load_additional_modules(self):
        """Load additional modules like CAMPPlus, BigVGAN, and RMVPE."""
        # Load CAMPPlus
        campplus_ckpt_path = os.path.join(model_path, "campplus_cn_common.bin")
        self.campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        self.campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
        self.campplus_model.eval()
        self.campplus_model.to(self.device)

        # Load BigVGAN models
        bigvgen_ckpt_path = os.path.join(models_dir, "TTS", "bigvgan_v2_22khz_80band_256x")
        self.bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgen_ckpt_path, use_cuda_kernel=False)
        self.bigvgan_model.remove_weight_norm()
        self.bigvgan_model = self.bigvgan_model.eval().to(self.device)

        bigvgen_ckpt_path_44k = os.path.join(models_dir, "TTS", "bigvgan_v2_44khz_128band_512x")
        self.bigvgan_44k_model = bigvgan.BigVGAN.from_pretrained(bigvgen_ckpt_path_44k, use_cuda_kernel=False)
        self.bigvgan_44k_model.remove_weight_norm()
        self.bigvgan_44k_model = self.bigvgan_44k_model.eval().to(self.device)

        # Load RMVPE for F0 extraction
        rmvpe_model_path = os.path.join(model_path, "rmvpe.pt")
        self.rmvpe = RMVPE(rmvpe_model_path, is_half=False, device=self.device)

    @staticmethod
    def adjust_f0_semitones(f0_sequence, n_semitones):
        """Adjust F0 values by a number of semitones."""
        factor = 2 ** (n_semitones / 12)
        return f0_sequence * factor

    @staticmethod
    def crossfade(chunk1, chunk2, overlap):
        """Apply crossfade between two audio chunks."""
        fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
        fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
        if len(chunk2) < overlap:
            chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
        else:
            chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
        return chunk2

    def _stream_wave_chunks(self, vc_wave, processed_frames, vc_target, overlap_wave_len,
                           generated_wave_chunks, previous_chunk, is_last_chunk, sr):
        """
        Helper method to handle streaming wave chunks.

        Args:
            vc_wave: The current wave chunk
            processed_frames: Number of frames processed so far
            vc_target: The target mel spectrogram
            overlap_wave_len: Length of overlap between chunks
            generated_wave_chunks: List of generated wave chunks
            previous_chunk: Previous wave chunk for crossfading
            is_last_chunk: Whether this is the last chunk
            sr: Sample rate

        Returns:
            Tuple of (processed_frames, previous_chunk, should_break, mp3_bytes, full_audio)
            where should_break indicates if processing should stop
            mp3_bytes is the MP3 bytes if streaming, None otherwise
            full_audio is the full audio if this is the last chunk, None otherwise
        """

        if processed_frames == 0:
            if is_last_chunk:
                output_wave = vc_wave[0].cpu().numpy()
                generated_wave_chunks.append(output_wave)

                return processed_frames, previous_chunk, True, np.concatenate(generated_wave_chunks)

            output_wave = vc_wave[0, :-overlap_wave_len].cpu().numpy()
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - self.overlap_frame_len

        elif is_last_chunk:
            output_wave = self.crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            processed_frames += vc_target.size(2) - self.overlap_frame_len

            return processed_frames, previous_chunk, True, np.concatenate(generated_wave_chunks)

        else:
            output_wave = self.crossfade(previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - self.overlap_frame_len

        return processed_frames, previous_chunk, False, None

    def _process_whisper_features(self, audio_16k, is_source=True):
        """Process audio through Whisper model to extract features."""
        if audio_16k.size(-1) <= 16000 * 30:
            # If audio is short enough, process in one go
            inputs = self.whisper_feature_extractor(
                [audio_16k.squeeze(0).cpu().numpy()],
                return_tensors="pt",
                return_attention_mask=True,
                sampling_rate=16000
            )
            input_features = self.whisper_model._mask_input_features(
                inputs.input_features, attention_mask=inputs.attention_mask
            ).to(self.device)
            outputs = self.whisper_model.encoder(
                input_features.to(self.whisper_model.encoder.dtype),
                head_mask=None,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            features = outputs.last_hidden_state.to(torch.float32)
            features = features[:, :audio_16k.size(-1) // 320 + 1]
        else:
            # Process long audio in chunks
            overlapping_time = 5  # 5 seconds
            features_list = []
            buffer = None
            traversed_time = 0
            while traversed_time < audio_16k.size(-1):
                if buffer is None:  # first chunk
                    chunk = audio_16k[:, traversed_time:traversed_time + 16000 * 30]
                else:
                    chunk = torch.cat([
                        buffer,
                        audio_16k[:, traversed_time:traversed_time + 16000 * (30 - overlapping_time)]
                    ], dim=-1)
                inputs = self.whisper_feature_extractor(
                    [chunk.squeeze(0).cpu().numpy()],
                    return_tensors="pt",
                    return_attention_mask=True,
                    sampling_rate=16000
                )
                input_features = self.whisper_model._mask_input_features(
                    inputs.input_features, attention_mask=inputs.attention_mask
                ).to(self.device)
                outputs = self.whisper_model.encoder(
                    input_features.to(self.whisper_model.encoder.dtype),
                    head_mask=None,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                chunk_features = outputs.last_hidden_state.to(torch.float32)
                chunk_features = chunk_features[:, :chunk.size(-1) // 320 + 1]
                if traversed_time == 0:
                    features_list.append(chunk_features)
                else:
                    features_list.append(chunk_features[:, 50 * overlapping_time:])
                buffer = chunk[:, -16000 * overlapping_time:]
                traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
            features = torch.cat(features_list, dim=1)

        return features


    @torch.no_grad()
    def convert_voice(
        self,
        source,
        target,
        diffusion_steps=30,
        length_adjust=1.0,
        inference_cfg_rate=0.7,
        f0_condition=False,
        auto_f0_adjust=True,
        pitch_shift=0,
        timbre_strength=1.0,
        reference_seconds=10.0,
        seed=0,
        progress_callback=None,
    ):
        """
        Convert both timbre and voice from source to target.

        Args:
            source: Path to source audio file
            target: Path to target audio file
            diffusion_steps: Number of diffusion steps (default: 30)
            length_adjust: Length adjustment factor (default: 1.0)
            inference_cfg_rate: Inference CFG rate (default: 0.7)
            f0_condition: Whether to use F0 conditioning (default: False)
            auto_f0_adjust: Whether to automatically adjust F0 (default: True)
            pitch_shift: Pitch shift in semitones (default: 0)
            timbre_strength: Blend from source timbre (0) to reference timbre (1).
            reference_seconds: Maximum active reference duration, up to 25 seconds.
            seed: Random seed for repeatable diffusion sampling.
            progress_callback: Optional callback invoked after each generated chunk.

        Returns:
            the full audio as a numpy array
        """
        # Select appropriate models based on F0 condition
        inference_module = self.model if not f0_condition else self.model_f0
        mel_fn = self.to_mel if not f0_condition else self.to_mel_f0
        bigvgan_fn = self.bigvgan_model if not f0_condition else self.bigvgan_44k_model
        sr = 22050 if not f0_condition else 44100
        hop_length = 256 if not f0_condition else 512
        max_context_window = sr // hop_length * 30
        overlap_wave_len = self.overlap_frame_len * hop_length

        if not 1 <= diffusion_steps <= 200:
            raise ValueError("diffusion_steps must be between 1 and 200.")
        if not 0.5 <= length_adjust <= 2.0:
            raise ValueError("length_adjust must be between 0.5 and 2.0.")
        if not 0.0 <= inference_cfg_rate <= 1.0:
            raise ValueError("inference_cfg_rate must be between 0 and 1.")
        if not 0.0 <= timbre_strength <= 1.0:
            raise ValueError("timbre_strength must be between 0 and 1.")
        if not 1.0 <= reference_seconds <= 25.0:
            raise ValueError("reference_seconds must be between 1 and 25 seconds.")

        # Load audio
        source_audio = librosa.load(source, sr=sr)[0]
        ref_audio = librosa.load(target, sr=sr)[0]

        # Process audio
        source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(self.device)
        ref_audio = select_active_section(
            torch.from_numpy(ref_audio), sr, reference_seconds
        ).unsqueeze(0).to(self.device)

        # Resample to 16kHz for feature extraction
        ref_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)
        converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)

        # Extract Whisper features
        S_alt = self._process_whisper_features(converted_waves_16k, is_source=True)
        S_ori = self._process_whisper_features(ref_waves_16k, is_source=False)

        # Compute mel spectrograms
        mel = mel_fn(source_audio.to(self.device).float())
        mel2 = mel_fn(ref_audio.to(self.device).float())

        # Set target lengths
        target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

        # Compute style features
        feat2 = torchaudio.compliance.kaldi.fbank(
            ref_waves_16k,
            num_mel_bins=80,
            dither=0,
            sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self.campplus_model(feat2.unsqueeze(0))
        if timbre_strength < 1.0:
            source_reference = select_active_section(
                source_audio[0].detach(), sr, reference_seconds
            ).unsqueeze(0)
            source_reference_16k = torchaudio.functional.resample(
                source_reference, sr, 16000
            )
            source_style_features = torchaudio.compliance.kaldi.fbank(
                source_reference_16k,
                num_mel_bins=80,
                dither=0,
                sample_frequency=16000,
            )
            source_style_features = source_style_features - source_style_features.mean(
                dim=0, keepdim=True
            )
            source_style = self.campplus_model(
                source_style_features.unsqueeze(0).to(self.device)
            )
            style2 = torch.lerp(source_style, style2, float(timbre_strength))

        # Process F0 if needed
        if f0_condition:
            F0_ori = torch.as_tensor(
                self.rmvpe.infer_from_audio(ref_waves_16k[0], thred=0.03),
                dtype=torch.float32,
                device=self.device,
            )[None]
            F0_alt = torch.as_tensor(
                self.rmvpe.infer_from_audio(converted_waves_16k[0], thred=0.03),
                dtype=torch.float32,
                device=self.device,
            )[None]

            voiced_F0_ori = F0_ori[F0_ori > 1]
            voiced_F0_alt = F0_alt[F0_alt > 1]
            shifted_f0_alt = F0_alt.clone()
            if auto_f0_adjust and voiced_F0_ori.numel() and voiced_F0_alt.numel():
                median_log_f0_ori = torch.log(voiced_F0_ori + 1e-5).median()
                median_log_f0_alt = torch.log(voiced_F0_alt + 1e-5).median()
                voiced_mask = F0_alt > 1
                shifted_f0_alt[voiced_mask] = torch.exp(
                    torch.log(F0_alt[voiced_mask] + 1e-5)
                    - median_log_f0_alt
                    + median_log_f0_ori
                )
            if pitch_shift != 0:
                voiced_mask = F0_alt > 1
                shifted_f0_alt[voiced_mask] = self.adjust_f0_semitones(
                    shifted_f0_alt[voiced_mask], pitch_shift
                )
        else:
            F0_ori = None
            F0_alt = None
            shifted_f0_alt = None

        # Length regulation
        cond, _, codes, commitment_loss, codebook_loss = inference_module.length_regulator(
            S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt
        )
        prompt_condition, _, codes, commitment_loss, codebook_loss = inference_module.length_regulator(
            S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori
        )

        # Process in chunks for streaming
        max_source_window = max_context_window - mel2.size(2)
        if max_source_window <= self.overlap_frame_len:
            raise ValueError(
                "Reference audio leaves too little room for conversion. "
                "Use a shorter reference (up to 25 seconds)."
            )
        processed_frames = 0
        generated_wave_chunks = []
        previous_chunk = None

        progress_bar = None
        try:
            from comfy.utils import ProgressBar

            total_chunks = max(
                1, math.ceil(cond.size(1) / max_source_window)
            )
            progress_bar = ProgressBar(total_chunks)
        except ImportError:
            pass

        cuda_devices = []
        if self.device.type == "cuda":
            cuda_devices = [
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            ]
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(int(seed))
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(int(seed))
            # Generate chunk by chunk and stream the output.
            while processed_frames < cond.size(1):
                chunk_cond = cond[
                    :, processed_frames : processed_frames + max_source_window
                ]
                is_last_chunk = (
                    processed_frames + max_source_window >= cond.size(1)
                )
                cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.device.type in {"cuda", "mps"},
                ):
                    vc_target = inference_module.cfm.inference(
                        cat_condition,
                        torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                        mel2,
                        style2,
                        None,
                        diffusion_steps,
                        inference_cfg_rate=inference_cfg_rate,
                    )
                    vc_target = vc_target[:, :, mel2.size(-1) :]

                vc_wave = bigvgan_fn(vc_target.float())[0]
                (
                    processed_frames,
                    previous_chunk,
                    should_break,
                    full_audio,
                ) = self._stream_wave_chunks(
                    vc_wave,
                    processed_frames,
                    vc_target,
                    overlap_wave_len,
                    generated_wave_chunks,
                    previous_chunk,
                    is_last_chunk,
                    sr,
                )
                if progress_bar is not None:
                    progress_bar.update(1)
                if progress_callback is not None:
                    progress_callback()
                if should_break:
                    return full_audio, sr

        return np.concatenate(generated_wave_chunks), sr


from typing import Optional
import tempfile

def cache_audio_tensor(
    cache_dir,
    audio_tensor: torch.Tensor,
    sample_rate: int,
    filename_prefix: str = "cached_audio_",
    audio_format: Optional[str] = ".wav"
) -> str:
    temp_filepath = None
    first_error = None

    try:
        with tempfile.NamedTemporaryFile(
            prefix=filename_prefix,
            suffix=audio_format,
            dir=cache_dir,
            delete=False
        ) as tmp_file:
            temp_filepath = tmp_file.name

        if audio_format.lower() != ".wav":
            torchaudio.save(temp_filepath, audio_tensor, sample_rate)
            return temp_filepath

        tensor = audio_tensor.detach().to(device="cpu", dtype=torch.float32)
        if tensor.ndim == 1:
            audio_data = tensor.numpy()
        elif tensor.ndim == 2:
            if tensor.shape[0] <= 8 and tensor.shape[1] > tensor.shape[0]:
                audio_data = tensor.T.contiguous().numpy()
            else:
                audio_data = tensor.contiguous().numpy()
        else:
            audio_data = tensor.squeeze().contiguous().numpy()
            if audio_data.ndim == 1:
                pass
            elif audio_data.ndim == 2 and audio_data.shape[0] <= 8 and audio_data.shape[1] > audio_data.shape[0]:
                audio_data = audio_data.T

        audio_data = np.nan_to_num(audio_data, copy=False)

        try:
            import soundfile as sf
            sf.write(temp_filepath, audio_data, sample_rate, subtype="PCM_16")
            return temp_filepath
        except Exception as sf_error:
            first_error = sf_error

        try:
            torchaudio.save(temp_filepath, audio_tensor, sample_rate)
            return temp_filepath
        except Exception as ta_error:
            if first_error is None:
                first_error = ta_error

        try:
            from scipy.io import wavfile

            pcm = np.clip(audio_data, -1.0, 1.0)
            if pcm.ndim == 1:
                pcm = pcm
            else:
                pcm = pcm.reshape(-1, pcm.shape[-1])
            wavfile.write(temp_filepath, sample_rate, (pcm * 32767).astype(np.int16))
            return temp_filepath
        except Exception as scipy_error:
            raise Exception(
                "Unable to cache audio. "
                f"soundfile: {first_error}; scipy: {scipy_error}"
            )
    except Exception as e:
        if temp_filepath and os.path.exists(temp_filepath):
            try:
                os.unlink(temp_filepath)
            except OSError:
                pass
        raise Exception(f"Error caching audio tensor: {e}")


SEEDVC = None
class SeedVCRun:
    """
    将源语音或歌声转换为参考音色，同时尽量保留源音频内容与节奏。

    推荐起始设置：扩散步数 30、时长倍率 1.0、CFG 0.7；
    语音关闭基频条件，歌声开启基频条件，自动基频调整开启，音高偏移为 0。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_audio": ("AUDIO", {
                    "display_name": "源音频",
                    "tooltip": "选择要转换的语音或歌声。它决定转换结果的内容、旋律和节奏；建议使用清晰、背景噪声少的音频。"
                }),
                "ref_audio": ("AUDIO", {
                    "display_name": "目标音色参考",
                    "tooltip": "选择希望模仿的目标音色。建议使用干净、单人、约 5-15 秒的音频；音色和演唱/说话风格会影响结果。"
                }),
                "steps": ("INT", {
                    "display_name": "扩散步数",
                    "default": 30,
                    "min": 1,
                    "max": 200,
                    "step": 1,
                    "tooltip": "推荐 30。增加步数通常会改善细节与稳定性，但会延长生成时间；快速预览可试 10-20，追求质量可试 40-60。范围 1-200。"
                }),
                "speed": ("FLOAT", {
                    "display_name": "时长倍率",
                    "default": 1.0,
                    "min": 0.5,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "推荐 1.0 以保持源音频时长。小于 1.0 会缩短并加快，大于 1.0 会拉长并放慢；范围 0.5-2.0。"
                }),
                "inference_cfg_rate": ("FLOAT", {
                    "display_name": "推理引导强度",
                    "default": 0.7,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "tooltip": "推荐 0.7。数值较低时更保留源音频特征，数值较高时更贴近参考音色；范围 0-1。"
                }),
                "f0_condition": ("BOOLEAN", {
                    "display_name": "启用基频条件",
                    "default": False,
                    "tooltip": "普通语音建议关闭；转换歌声或需要保留旋律、音高变化时建议开启。"
                }),
                "auto_f0_adjust": ("BOOLEAN", {
                    "display_name": "自动基频调整",
                    "default": True,
                    "tooltip": "推荐开启，使参考音色的音高范围更自然地匹配源音频。关闭后可更多依赖手动升降调。"
                }),
                "pitch_shift": ("INT", {
                    "display_name": "音高偏移（半音）",
                    "default": 0,
                    "min": -24,
                    "max": 24,
                    "step": 1,
                    "tooltip": "单位为半音，默认 0。+12 升高八度，-12 降低八度；范围 -24 到 24，主要配合基频条件使用。"
                }),
                "unload_model": ("BOOLEAN", {
                    "display_name": "任务后释放模型",
                    "default": True,
                    "tooltip": "推荐开启。任务完成后释放 Seed-VC 模型和 CUDA 缓存；关闭可加快连续运行，但会占用更多显存。"
                }),
                "timbre_strength": ("FLOAT", {
                    "display_name": "目标音色强度",
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "1.0 完全使用参考音色，0.0 偏向源音色，中间值混合两者。低于 1.0 时需要额外分析源音色，推理会稍慢。"
                }),
                "reference_seconds": ("FLOAT", {
                    "display_name": "参考片段时长（秒）",
                    "default": 10.0,
                    "min": 1.0,
                    "max": 25.0,
                    "step": 1.0,
                    "tooltip": "从参考音频中截取能量较高的连续片段，范围 1-25 秒。建议 5-15 秒；过长会减少每个推理分块可用的源音频上下文并降低速度。"
                }),
                "seed": ("INT", {
                    "display_name": "随机种子",
                    "default": 0,
                    "min": 0,
                    "max": 9223372036854775807,
                    "control_after_generate": True,
                    "tooltip": "固定种子可复现相同输入的采样结果；若结果有局部瑕疵，可更换种子重试。"
                }),
                "output_gain_db": ("FLOAT", {
                    "display_name": "输出增益（dB）",
                    "default": 0.0,
                    "min": -24.0,
                    "max": 12.0,
                    "step": 0.5,
                    "tooltip": "在转换后调整音量，不改变模型内部音色；范围 -24 到 +12 dB。"
                }),
                "peak_protection": ("BOOLEAN", {
                    "display_name": "峰值保护",
                    "default": True,
                    "tooltip": "若输出峰值超过上限，则整体降低音量以避免削波；不使用压缩或硬限幅。"
                }),
                "peak_ceiling_db": ("FLOAT", {
                    "display_name": "峰值上限（dBFS）",
                    "default": -1.0,
                    "min": -12.0,
                    "max": 0.0,
                    "step": 0.1,
                    "tooltip": "峰值保护启用时的最大电平；推荐 -1 dBFS，为导出留出余量。"
                }),
                },
        }

    CATEGORY = "音频/语音转换/Seed-VC"
    DESCRIPTION = "将源语音或歌声转换为参考音色。可调节音色强度、参考片段、采样种子和输出电平。"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("转换音频",)
    OUTPUT_TOOLTIPS = (
        "Seed-VC 转换后的音频。",
    )
    FUNCTION = "run"

    def run(
        self,
        source_audio,
        ref_audio,
        steps,
        speed,
        inference_cfg_rate,
        f0_condition,
        auto_f0_adjust,
        pitch_shift,
        unload_model,
        timbre_strength=1.0,
        reference_seconds=10.0,
        seed=0,
        output_gain_db=0.0,
        peak_protection=True,
        peak_ceiling_db=-1.0,
    ):
        global SEEDVC
        if SEEDVC is None:
            SEEDVC = SeedVCWrapper()

        source_path = None
        ref_path = None
        try:
            for name, audio_input in (
                ("source_audio", source_audio),
                ("ref_audio", ref_audio),
            ):
                waveform = audio_input.get("waveform")
                if not isinstance(waveform, torch.Tensor):
                    raise ValueError(f"{name} must contain a Torch waveform tensor.")
                if waveform.ndim == 3 and waveform.shape[0] != 1:
                    raise ValueError(
                        f"{name} batch size must be 1; received {waveform.shape[0]}."
                    )

            source_path = cache_audio_tensor(
                cache_dir,
                source_audio["waveform"].squeeze(0),
                source_audio["sample_rate"],
            )
            ref_path = cache_audio_tensor(
                cache_dir,
                ref_audio["waveform"].squeeze(0),
                ref_audio["sample_rate"],
            )
            audio, sr = SEEDVC.convert_voice(
                source=source_path,
                target=ref_path,
                diffusion_steps=steps,
                length_adjust=speed,
                inference_cfg_rate=inference_cfg_rate,
                f0_condition=f0_condition,
                auto_f0_adjust=auto_f0_adjust,
                pitch_shift=pitch_shift,
                timbre_strength=timbre_strength,
                reference_seconds=reference_seconds,
                seed=seed,
            )
            output = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)
            output = apply_output_level(
                output,
                gain_db=output_gain_db,
                peak_protection=peak_protection,
                peak_ceiling_db=peak_ceiling_db,
            )
            return ({"waveform": output, "sample_rate": sr},)
        finally:
            for audio_path in (source_path, ref_path):
                if audio_path and os.path.exists(audio_path):
                    try:
                        os.unlink(audio_path)
                    except OSError as cleanup_error:
                        logger.warning(
                            "Could not remove temporary Seed-VC audio %s: %s",
                            audio_path,
                            cleanup_error,
                        )
            if unload_model:
                SEEDVC = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


class SeedVCRestoreStereo:
    DESCRIPTION = (
        "将原音频的立体声侧声道恢复到转换后的人声周围。"
        "这是确定性的中侧声道处理，不是 AI 生成的立体声。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "converted_audio": ("AUDIO", {
                    "display_name": "转换后音频",
                    "tooltip": "连接 Seed-VC 的转换结果；其中心声道将作为新的人声。"
                }),
                "original_audio": ("AUDIO", {
                    "display_name": "原始源音频",
                    "tooltip": "连接转换前的原始音频，用左右声道差恢复立体声空间信息。"
                }),
                "stereo_width": ("FLOAT", {
                    "display_name": "立体声宽度（%）",
                    "default": 100.0,
                    "min": 0.0,
                    "max": 200.0,
                    "step": 5.0,
                    "tooltip": "0% 输出双单声道，100% 保持原侧声道电平；高于 100% 会加宽声场。"
                }),
                "center_leak_reduction": ("FLOAT", {
                    "display_name": "中置泄漏抑制（%）",
                    "default": 100.0,
                    "min": 0.0,
                    "max": 100.0,
                    "step": 5.0,
                    "tooltip": "抑制原始中置声音泄漏到侧声道；若环境声或乐器变薄，可降低此值。"
                }),
                "side_highpass_hz": ("FLOAT", {
                    "display_name": "侧声道高通（Hz）",
                    "default": 100.0,
                    "min": 0.0,
                    "max": 1000.0,
                    "step": 10.0,
                    "tooltip": "仅过滤恢复侧声道的低频；设为 0 可保留低频立体声信息。"
                }),
                "side_lowpass_hz": ("FLOAT", {
                    "display_name": "侧声道低通（Hz）",
                    "default": 18000.0,
                    "min": 1000.0,
                    "max": 22050.0,
                    "step": 100.0,
                    "tooltip": "仅过滤恢复侧声道的高频，可用于减少高频噪声。"
                }),
                "peak_protection": ("BOOLEAN", {
                    "display_name": "峰值保护",
                    "default": True,
                    "tooltip": "若输出超限则同步降低左右声道音量，避免削波。"
                }),
                "peak_ceiling_db": ("FLOAT", {
                    "display_name": "峰值上限（dBFS）",
                    "default": -1.0,
                    "min": -12.0,
                    "max": 0.0,
                    "step": 0.1,
                    "tooltip": "峰值保护启用时的最大电平；推荐 -1 dBFS。"
                }),
            }
        }

    CATEGORY = "音频/语音转换/Seed-VC"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("立体声音频", "处理说明")
    OUTPUT_TOOLTIPS = (
        "包含转换后人声和恢复空间信息的立体声音频。",
        "立体声恢复结果说明。",
    )
    FUNCTION = "restore"

    def restore(
        self,
        converted_audio,
        original_audio,
        stereo_width,
        center_leak_reduction,
        side_highpass_hz,
        side_lowpass_hz,
        peak_protection,
        peak_ceiling_db,
    ):
        return restore_stereo(
            converted_audio=converted_audio,
            original_audio=original_audio,
            stereo_width_percent=stereo_width,
            center_leak_reduction_percent=center_leak_reduction,
            side_highpass_hz=side_highpass_hz,
            side_lowpass_hz=side_lowpass_hz,
            peak_protection=peak_protection,
            peak_ceiling_db=peak_ceiling_db,
        )


NODE_CLASS_MAPPINGS = {
    "SeedVCRun": SeedVCRun,
    "SeedVCRestoreStereo": SeedVCRestoreStereo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SeedVCRun": "Seed-VC 语音转换",
    "SeedVCRestoreStereo": "Seed-VC 立体声恢复",
}
