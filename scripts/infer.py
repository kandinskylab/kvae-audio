from pathlib import Path

import argbind
import torch
from audiotools import AudioSignal
from audiotools.core import util
from tqdm import tqdm

from kvae_audio import KVAEAudio


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(weights_path: str, device: torch.device) -> KVAEAudio:
    weights_path = Path(weights_path)
    print(f"Loading weights from {weights_path.resolve()}")
    generator = KVAEAudio.load(str(weights_path), map_location="cpu")
    generator = generator.to(device)
    generator.eval()
    return generator


def match_model_channels(audio_data: torch.Tensor, model_channels: int) -> torch.Tensor:
    """Make [B, C, T] match the model width.

    A mono file into a wider model is duplicated. Extra channels are dropped.
    """
    channels = audio_data.shape[1]
    if channels == model_channels:
        return audio_data
    if channels == 1 and model_channels > 1:
        return audio_data.repeat(1, model_channels, 1)
    if channels > model_channels:
        return audio_data[:, :model_channels]
    pad = audio_data[:, -1:].repeat(1, model_channels - channels, 1)
    return torch.cat([audio_data, pad], dim=1)


@torch.no_grad()
def infer_signal(
    signal: AudioSignal,
    device: torch.device,
    generator: KVAEAudio,
) -> AudioSignal:
    audio = signal.audio_data.to(device)
    batch, num_input_channels, length = audio.shape
    model_channels = generator.num_channels
    # Mono model + stereo: encode each channel, glue on write.
    batched_channels = model_channels == 1 and num_input_channels > 1
    # Stereo model + mono: duplicate to L/R, average on write.
    average_channels = model_channels > 1 and num_input_channels == 1
    if batched_channels:
        audio = audio.reshape(batch * num_input_channels, 1, length)
    else:
        audio = match_model_channels(audio, model_channels)
    output = generator(audio)["audio"]
    if batched_channels:
        output = output.reshape(batch, num_input_channels, -1)
    elif average_channels:
        output = output.mean(dim=1, keepdim=True)
    recons = AudioSignal(output.cpu(), signal.sample_rate)
    return recons.normalize(signal.cpu().loudness())


@argbind.bind(without_prefix=True)
@torch.no_grad()
def main(
    weights_path: str = "kvae-audio-stereo.pt",
    input_path: str = "input_samples",
    output_path: str = "output_samples",
):
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")
    generator = load_model(weights_path, device)

    audio_files = util.find_audio(input_path)
    for audio_file in tqdm(audio_files, desc="Infer"):
        signal = AudioSignal(audio_file)
        recons = infer_signal(signal, device, generator)
        recons.write(output_dir / audio_file.name)


if __name__ == "__main__":
    args = argbind.parse_args()
    with argbind.scope(args):
        main()
