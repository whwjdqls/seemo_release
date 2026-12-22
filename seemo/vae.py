import torch


def make_pipeline():
    from cosmos_framework.data.generator.action.utils.transforms import VideoResize

    # Only the spatial stage is needed. Edge's action-task planner does not
    # accept Nano's image2video mode, and must not rewrite Phase-3 conditioning.
    return VideoResize(pad_keys=["video"], keep_aspect_ratio=True)


def load_vae(vae_path, resolution, num_frames, device):
    from cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16 import Wan2pt2VAEInterface

    if device != "cuda" or str(resolution) != "256" or num_frames != 97:
        raise ValueError("This Phase-3 recipe requires CUDA, resolution tier 256 and T97")
    return Wan2pt2VAEInterface(
        bucket_name="",
        vae_path=str(vae_path),
        chunk_duration=93,
        keep_decoder_cache=False,
        use_streaming_encode=False,
        encode_chunk_frames={"256": 68, "480": 24, "720": 12},
        encode_exact_durations=[97],
        spatial_compression_factor=16,
        temporal_compression_factor=4,
    )


@torch.no_grad()
def encode_window(vae, pipe, resolution, frames, device):
    # Same resize/pad, pixel normalization and latent crop as the training cache.
    transformed = pipe(
        {
            "video": torch.from_numpy(frames).permute(3, 0, 1, 2).contiguous(),
            "mode": "image2video",
            "ai_caption": "",
        },
        resolution,
    )
    pixels = transformed["video"][None].to(device=device, dtype=torch.float32) / 127.5 - 1.0
    latent = vae.encode(pixels)[0]
    image_size = transformed["image_size"].float()
    h = max(int(image_size[2].item()) // vae.spatial_compression_factor, 1)
    w = max(int(image_size[3].item()) // vae.spatial_compression_factor, 1)
    return latent[:, :, :h, :w].contiguous().half().cpu().numpy(), image_size.cpu().numpy()
