"""FocalCodec-Stream speech IDs and waveform decoding for VoxTLM v2."""

import argparse
from pathlib import Path

SAMPLE_RATE = 16000
OUTPUT_RATE = 24000
HOP_LENGTH = 320
CODEBOOK_SIZE = 2048


def load_codec(config_path, device):
    import torch
    from focalcodec import FocalCodec

    if not config_path.with_suffix(".safetensors").is_file():
        raise FileNotFoundError(config_path.with_suffix(".safetensors"))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = FocalCodec.from_pretrained(str(config_path)).to(device).eval()
    if (model.sample_rate_input, model.sample_rate_output) != (SAMPLE_RATE, OUTPUT_RATE):
        raise ValueError("This recipe requires the FocalCodec-Stream 16 kHz → 24 kHz checkpoint")
    if not model.causal or model.quantizer.codebook_size != CODEBOOK_SIZE:
        raise ValueError("This recipe requires the causal 2,048-code FocalCodec checkpoint")
    return model


def encode(model, device, path, samples):
    import numpy as np
    import soundfile as sf
    import torch

    wave, sr = sf.read(path, dtype="float32")
    if sr != SAMPLE_RATE or wave.ndim != 1 or len(wave) != samples or not np.isfinite(wave).all():
        raise ValueError(f"Invalid Stage 2 audio: {path} (rate={sr}, shape={wave.shape}, expected={samples})")
    with torch.inference_mode():
        ids = model.sig_to_toks(torch.from_numpy(wave).unsqueeze(0).to(device))
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.numel() == 0:
            raise ValueError(f"Expected one token stream: {path}")
        if abs(ids.numel() - samples / HOP_LENGTH) > 2:
            raise ValueError(f"Unexpected codec frame rate: {path} ({ids.numel()} frames)")
        out = ids[0].cpu().tolist()
    if min(out) < 0 or max(out) >= CODEBOOK_SIZE:
        raise ValueError(f"Token IDs outside the FocalCodec codebook: {path}")
    return out


def decode(model, device, ids):
    import torch

    if not ids or min(ids) < 0 or max(ids) >= CODEBOOK_SIZE:
        raise ValueError("Expected a nonempty sequence of IDs in [0, 2047]")
    with torch.inference_mode():
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        return model.toks_to_sig(tokens)[0].float().cpu().numpy()


def decode_file(args):
    import numpy as np
    import soundfile as sf

    model = load_codec(args.model, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    seen = set()
    with args.tokens.open() as stream:
        for line in stream:
            utt, *values = line.split()
            if Path(utt).name != utt or utt in {".", ".."} or utt in seen:
                raise ValueError(f"Invalid or duplicate utterance ID: {utt}")
            seen.add(utt)
            wav = decode(model, args.device, [int(value) for value in values])
            if wav.ndim != 1 or not wav.size or not np.isfinite(wav).all():
                raise ValueError(f"Invalid reconstruction: {utt}")
            sf.write(args.output / f"{utt}.wav", wav, OUTPUT_RATE, subtype="PCM_16")
    if not seen:
        raise ValueError(f"No token rows in {args.tokens}")
    print(f"Decoded {len(seen)} utterances at {OUTPUT_RATE} Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, required=True, help="Stage 10 score_tts/hyp.tok")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("downloads/focalcodec/config.json"))
    parser.add_argument("--device", default="cuda")
    decode_file(parser.parse_args())
