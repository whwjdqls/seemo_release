"""Single-clip UniPC sampler with a bridge-disabled guidance reference."""

import torch


@torch.no_grad()
def sample(
    model, scheduler, *, mode, neutral, video, motion=None, caption="", seed=0, guidance=None
):
    reconstruct = mode == "video2motion"
    if mode not in ("video2motion", "motimg2video"):
        raise ValueError(mode)
    if reconstruct and motion is not None:
        raise ValueError("Reconstruction accepts no target motion")
    if not reconstruct and (motion is None or caption):
        raise ValueError("Video generation requires motion and no caption")
    device = video.device
    if guidance is None:
        guidance = 1.5 if reconstruct else 1.1
    scheduler.set_timesteps(35, device=device, shift=3.0 if reconstruct else 10.0)
    rng = torch.Generator(device=device).manual_seed(seed)
    key = "motion" if reconstruct else "video"
    state = torch.randn(
        (1, 97, 283) if reconstruct else (1, 48, 25, 16, 16),
        device=device,
        dtype=torch.float32,
        generator=rng,
    )
    if not reconstruct:
        state[:, :, 0] = video[:, :, 0]

    for i, t in enumerate(scheduler.timesteps):
        sigma = t.float().reshape(1) / 1000.0
        inputs = {
            "motion": state if reconstruct else motion,
            "video": video if reconstruct else state,
            "neutral": neutral,
            "motion_sigma": sigma if reconstruct else sigma * 0,
            "video_sigma": sigma * 0 if reconstruct else sigma,
            "captions": [caption],
            "modes": [mode],
        }
        pred = model(**inputs)[key].float()
        if guidance != 1:
            ref = model(**inputs, bridges_enabled=False)[key].float()
            pred = ref + guidance * (pred - ref)
        if reconstruct:
            # The motion expert predicts x0. The video expert predicts velocity.
            actual = scheduler.sigmas[i].to(device=device, dtype=torch.float32).clamp_min(1e-6)
            pred = (state - pred) / actual
        state = scheduler.step(pred, t, state, return_dict=False)[0].float()
        if not reconstruct:
            state[:, :, 0] = video[:, :, 0]
    if not torch.isfinite(state).all():
        raise FloatingPointError("Sampler produced non-finite values")
    return state
