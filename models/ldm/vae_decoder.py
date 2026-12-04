"""Fine-tuned SD VAE decoder (decoder pilot A, PROJE_GUNLUGU 12.17).

Only `vae.decoder` and `vae.post_quant_conv` are fine-tuned; the encoder (and `quant_conv`) stay frozen, so the
latent space -- and every LDM trained on it (v12, v16, the no-prior ablation) -- is unchanged. A fine-tuned decoder
is stored as a small state file {"decoder": ..., "post_quant_conv": ..., "meta": ...} and swapped into any
AutoencoderKL built from stabilityai/sd-vae-ft-mse.
"""

import torch

VAE_ID = "stabilityai/sd-vae-ft-mse"
SCALING = 0.18215  # LDM latent scale used by v12 / v16 (latents are divided by it before decoding)


def decoder_state(vae, meta=None):
    return {"decoder": {k: v.detach().cpu() for k, v in vae.decoder.state_dict().items()},
            "post_quant_conv": {k: v.detach().cpu() for k, v in vae.post_quant_conv.state_dict().items()},
            "meta": dict(meta or {})}


def load_decoder(vae, path_or_state):
    """Load a fine-tuned decoder into `vae` in place (strict). Returns the stored meta dict."""
    sd = torch.load(path_or_state, map_location="cpu") if isinstance(path_or_state, str) else path_or_state
    vae.decoder.load_state_dict(sd["decoder"], strict=True)
    vae.post_quant_conv.load_state_dict(sd["post_quant_conv"], strict=True)
    return sd.get("meta", {})


def build_vae(device, decoder_path=None):
    """Frozen AutoencoderKL in eval mode; optionally with a fine-tuned decoder."""
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(VAE_ID, local_files_only=True)
    if decoder_path is not None:
        load_decoder(vae, decoder_path)
    vae.requires_grad_(False)
    return vae.to(device).eval()


def apply_benchmark_decoder(vae):
    """Swap the adopted decoder into `vae` for final-round outputs (val selection stage, test round, controls).

    benchmark_config.VAE_DECODER is set only by the pre-registered decision of decoder pilot A (PROJE_GUNLUGU 12.17);
    while it is None this is a no-op. Returns the decoder path used (None = original SD VAE decoder)."""
    from src import benchmark_config as BC
    if BC.VAE_DECODER:
        load_decoder(vae, BC.VAE_DECODER)
    return BC.VAE_DECODER
