import typing
from typing import List

import torch
from audiotools import AudioSignal, STFTParams
from torch import nn


class L1Loss(nn.L1Loss):
    def __init__(self, attribute: str = "audio_data", weight: float = 1.0, **kwargs):
        self.attribute = attribute
        self.weight = weight
        super().__init__(**kwargs)

    def forward(self, x: AudioSignal, y: AudioSignal):
        if isinstance(x, AudioSignal):
            x = getattr(x, self.attribute)
            y = getattr(y, self.attribute)
        return super().forward(x, y)


class SISDRLoss(nn.Module):
    def __init__(
        self,
        scaling: int = True,
        reduction: str = "mean",
        zero_mean: int = True,
        clip_min: int = None,
        weight: float = 1.0,
    ):
        self.scaling = scaling
        self.reduction = reduction
        self.zero_mean = zero_mean
        self.clip_min = clip_min
        self.weight = weight
        super().__init__()

    def forward(self, x: AudioSignal, y: AudioSignal):
        eps = 1e-8
        if isinstance(x, AudioSignal):
            references = x.audio_data
            estimates = y.audio_data
        else:
            references = x
            estimates = y

        nb = references.shape[0]
        references = references.reshape(nb, 1, -1).permute(0, 2, 1)
        estimates = estimates.reshape(nb, 1, -1).permute(0, 2, 1)

        if self.zero_mean:
            mean_reference = references.mean(dim=1, keepdim=True)
            mean_estimate = estimates.mean(dim=1, keepdim=True)
        else:
            mean_reference = 0
            mean_estimate = 0

        _references = references - mean_reference
        _estimates = estimates - mean_estimate

        references_projection = (_references**2).sum(dim=-2) + eps
        references_on_estimates = (_estimates * _references).sum(dim=-2) + eps

        scale = (
            (references_on_estimates / references_projection).unsqueeze(1)
            if self.scaling
            else 1
        )

        e_true = scale * _references
        e_res = _estimates - e_true

        signal = (e_true**2).sum(dim=1)
        noise = (e_res**2).sum(dim=1)
        sdr = -10 * torch.log10(signal / noise + eps)

        if self.clip_min is not None:
            sdr = torch.clamp(sdr, min=self.clip_min)

        if self.reduction == "mean":
            sdr = sdr.mean()
        elif self.reduction == "sum":
            sdr = sdr.sum()
        return sdr


class MultiScaleSTFTLoss(nn.Module):
    def __init__(
        self,
        window_lengths: List[int] = [2048, 512],
        loss_fn: typing.Callable = nn.L1Loss(),
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
        weight: float = 1.0,
        match_stride: bool = False,
        window_type: str = None,
    ):
        super().__init__()
        self.stft_params = [
            STFTParams(
                window_length=w,
                hop_length=w // 4,
                match_stride=match_stride,
                window_type=window_type,
            )
            for w in window_lengths
        ]
        self.loss_fn = loss_fn
        self.log_weight = log_weight
        self.mag_weight = mag_weight
        self.clamp_eps = clamp_eps
        self.weight = weight
        self.pow = pow

    def forward(self, x: AudioSignal, y: AudioSignal):
        loss = 0.0
        for s in self.stft_params:
            x_i = x.clone()
            y_i = y.clone()
            x_i.stft(s.window_length, s.hop_length, s.window_type)
            y_i.stft(s.window_length, s.hop_length, s.window_type)
            loss += self.log_weight * self.loss_fn(
                x_i.magnitude.clamp(self.clamp_eps).pow(self.pow).log10(),
                y_i.magnitude.clamp(self.clamp_eps).pow(self.pow).log10(),
            )
            loss += self.mag_weight * self.loss_fn(x_i.magnitude, y_i.magnitude)
        return loss


class MelSpectrogramLoss(nn.Module):
    def __init__(
        self,
        n_mels: List[int] = [150, 80],
        window_lengths: List[int] = [2048, 512],
        loss_fn: typing.Callable = nn.L1Loss(),
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
        weight: float = 1.0,
        match_stride: bool = False,
        mel_fmin: List[float] = [0.0, 0.0],
        mel_fmax: List[float] = [None, None],
        window_type: str = None,
    ):
        super().__init__()
        self.stft_params = [
            STFTParams(
                window_length=w,
                hop_length=w // 4,
                match_stride=match_stride,
                window_type=window_type,
            )
            for w in window_lengths
        ]
        self.n_mels = n_mels
        self.loss_fn = loss_fn
        self.clamp_eps = clamp_eps
        self.log_weight = log_weight
        self.mag_weight = mag_weight
        self.weight = weight
        self.mel_fmin = mel_fmin
        self.mel_fmax = mel_fmax
        self.pow = pow

    def forward(self, x: AudioSignal, y: AudioSignal):
        loss = 0.0
        for n_mels, fmin, fmax, s in zip(
            self.n_mels, self.mel_fmin, self.mel_fmax, self.stft_params
        ):
            x_i = x.clone()
            y_i = y.clone()
            kwargs = {
                "window_length": s.window_length,
                "hop_length": s.hop_length,
                "window_type": s.window_type,
            }
            x_mels = x_i.mel_spectrogram(n_mels, mel_fmin=fmin, mel_fmax=fmax, **kwargs)
            y_mels = y_i.mel_spectrogram(n_mels, mel_fmin=fmin, mel_fmax=fmax, **kwargs)

            loss += self.log_weight * self.loss_fn(
                x_mels.clamp(self.clamp_eps).pow(self.pow).log10(),
                y_mels.clamp(self.clamp_eps).pow(self.pow).log10(),
            )
            loss += self.mag_weight * self.loss_fn(x_mels, y_mels)
        return loss


class MultiScaleMFCCLoss(nn.Module):
    """Multi-scale MFCC distance used by the reconstruction evaluation.

    Each scale is an L1 distance. The distance is divided by the mean absolute
    value of the second signal, then the scales are averaged.
    """

    def __init__(
        self,
        n_mfcc: List[int] = [13, 20, 40],
        window_lengths: List[int] = [512, 1024, 2048],
        n_mels: List[int] = [40, 80, 128],
        loss_fn: typing.Callable = nn.L1Loss(),
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 0.0,
        pow: float = 1.0,
        mel_fmin: List[float] = None,
        mel_fmax: List[float] = None,
        normalize: bool = True,
        normalize_eps: float = 1e-7,
        log_offset: float = 1e-6,
        match_stride: bool = False,
        window_type: str = None,
    ):
        super().__init__()
        hop_lengths = [window // 4 for window in window_lengths]
        if mel_fmin is None:
            mel_fmin = [0.0] * len(window_lengths)
        if mel_fmax is None:
            mel_fmax = [None] * len(window_lengths)
        self.stft_params = [
            STFTParams(
                window_length=window,
                hop_length=hop,
                match_stride=match_stride,
                window_type=window_type,
            )
            for window, hop in zip(window_lengths, hop_lengths)
        ]
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.mel_fmin = mel_fmin
        self.mel_fmax = mel_fmax
        self.loss_fn = loss_fn
        self.clamp_eps = clamp_eps
        self.log_weight = log_weight
        self.mag_weight = mag_weight
        self.pow = pow
        self.normalize = normalize
        self.normalize_eps = normalize_eps
        self.log_offset = log_offset

    def forward(self, x: AudioSignal, y: AudioSignal):
        loss = 0.0
        for n_mfcc, n_mels, fmin, fmax, params in zip(
            self.n_mfcc, self.n_mels, self.mel_fmin, self.mel_fmax, self.stft_params
        ):
            kwargs = {
                "window_length": params.window_length,
                "hop_length": params.hop_length,
                "window_type": params.window_type,
            }
            x_mfcc = x.clone().mfcc(
                n_mfcc,
                n_mels,
                log_offset=self.log_offset,
                mel_fmin=fmin,
                mel_fmax=fmax,
                **kwargs,
            )
            y_mfcc = y.clone().mfcc(
                n_mfcc,
                n_mels,
                log_offset=self.log_offset,
                mel_fmin=fmin,
                mel_fmax=fmax,
                **kwargs,
            )
            if self.log_weight > 0:
                loss = loss + self.log_weight * self.loss_fn(
                    x_mfcc.abs().clamp(self.clamp_eps).pow(self.pow).log10(),
                    y_mfcc.abs().clamp(self.clamp_eps).pow(self.pow).log10(),
                )
            if self.mag_weight > 0:
                mag_loss = self.mag_weight * self.loss_fn(x_mfcc, y_mfcc)
                if self.normalize:
                    mag_loss = mag_loss / y_mfcc.abs().mean().clamp_min(self.normalize_eps)
                loss = loss + mag_loss
        if self.normalize and len(self.stft_params) > 0:
            loss = loss / len(self.stft_params)
        return loss
