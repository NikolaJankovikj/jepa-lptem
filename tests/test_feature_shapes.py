"""Step 6 extraction: pure alignment logic locally, encoder shape check on GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from extract_features import TUBELET, crop_and_align_gt, load_processor, window_starts


def test_window_starts_plan_default_covers_100_frames():
    # 100-frame videos, window 64, stride 36 -> exactly frames 0-63 and 36-99.
    assert window_starts(100, 64, 36) == [0, 36]
    assert window_starts(48, 48, 48) == [0]
    assert window_starts(40, 64, 36) == []  # too short -> skipped, not padded


def test_crop_and_align_gt_shifts_samples_and_zeroes_outside():
    # One particle drifting right across a 512 frame; centre crop 256 -> offset 128.
    t_total = 8
    pos = np.zeros((1, t_total, 2))
    pos[0, :, 0] = 256.0                       # row: centre of the frame
    pos[0, :, 1] = np.linspace(120, 400, t_total)  # col: enters and exits the crop
    rad = np.full((1, t_total), 5.0)
    p, r = crop_and_align_gt(pos, rad, start=0, window=t_total,
                             full_size=512, crop=256)
    assert p.shape == (1, t_total // TUBELET, 2)
    # sampled at even frames, shifted by 128
    assert np.allclose(p[0, :, 1], pos[0, ::TUBELET, 1] - 128.0)
    inside = (p[0, :, 1] >= 0) & (p[0, :, 1] < 256)
    assert np.all(r[0, inside] == 5.0)
    assert np.all(r[0, ~inside] == 0.0)
    assert (~inside).any() and inside.any()  # the case actually exercises both


def test_crop_and_align_gt_respects_window_start():
    pos = np.zeros((1, 10, 2))
    pos[0, :, 0] = np.arange(10) + 200.0  # distinct value per frame
    pos[0, :, 1] = 256.0
    rad = np.ones((1, 10))
    p, _ = crop_and_align_gt(pos, rad, start=4, window=4, full_size=512, crop=256)
    assert np.allclose(p[0, :, 0], np.array([204.0, 206.0]) - 128.0)  # frames 4, 6


def test_processor_passes_the_crop_through_unscaled():
    # The ground truth is in crop coordinates, so the pixel the encoder sees at
    # (r, c) must be the crop's (r, c). The processor's defaults would move this
    # dot to (210, 28) -- resize 256 -> 292, then centre-crop 256.
    vid = np.zeros((2, 256, 256, 3), dtype=np.uint8)
    vid[:, 200, 40] = 255
    x = load_processor()(list(vid), return_tensors="pt")["pixel_values_videos"]
    assert tuple(x.shape) == (1, 2, 3, 256, 256)
    img = x[0, 0, 0].numpy()
    assert np.unravel_index(img.argmax(), img.shape) == (200, 40)


@pytest.mark.gpu
def test_encoder_shape_64_frames():
    """The plan's Step-6 smoke: 64 frames at 256^2 -> (1, 32*16*16, 1024)."""
    import torch
    from transformers import VJEPA2Model

    from extract_features import MODEL_NAME
    model = VJEPA2Model.from_pretrained(MODEL_NAME).eval().cuda()
    proc = load_processor()
    vid = np.random.randint(0, 255, (64, 256, 256, 3), dtype=np.uint8)
    with torch.no_grad():
        out = model(**proc(list(vid), return_tensors="pt").to("cuda"))
    assert out.last_hidden_state.shape == (1, 32 * 16 * 16, 1024)


@pytest.mark.gpu
def test_per_frame_latents_see_only_their_own_tubelet():
    from extract_features import make_encoder, pick_device

    encode = make_encoder(pick_device(), per_frame=True)
    frames = np.random.default_rng(0).integers(0, 255, (6, 256, 256), dtype=np.uint8)
    whole = encode(frames).astype(np.float32)
    changed = frames.copy()
    changed[4:] = 255 - changed[4:]  # alter only the last tubelet
    after = encode(changed).astype(np.float32)
    assert whole.shape == (6 // TUBELET, 256, 1024)
    assert np.allclose(whole[:2], after[:2], atol=1e-2)  # earlier latents untouched
    assert not np.allclose(whole[2], after[2], atol=1e-2)


def test_causal_extract_clip_writes_one_window_from_the_first_full_past(tmp_path):
    """--causal 8 on a 20-frame clip: one file __w006 with latents 3..9, and the
    encoder is handed every frame from 0 so the first latent has its 8-frame past."""
    import json
    from types import SimpleNamespace

    from extract_features import extract_clip

    t, size = 20, 32
    pos = np.zeros((1, t, 2))
    pos[0, :, 0] = np.arange(t) + 10.0  # row = frame index + 10: shows which frames
    pos[0, :, 1] = 16.0
    clip = tmp_path / "clip_0000_static_physics.npz"
    np.savez(clip, frames=np.zeros((t, size, size), np.uint8), positions=pos,
             radii=np.ones((1, t)), drift=np.zeros(2), D=np.float64(1.0))
    seen = []

    def encode(win):
        seen.append(len(win))
        return np.zeros(((len(win) - 8) // TUBELET + 1, 256, 4), np.float16)

    args = SimpleNamespace(out=tmp_path, causal=8, lora=None, window=64, stride=36, crop=size,
                           per_frame=False)
    assert extract_clip(clip, args, encode) == 1
    assert seen == [t]
    z = np.load(tmp_path / "clip_0000_static_physics__w006.npz")
    assert z["features"].shape == (7, 256, 4)  # latents 3..9
    assert np.allclose(z["positions"][0, :, 0], np.arange(6, t, TUBELET) + 10.0)
    meta = json.loads(str(z["meta"]))
    assert (meta["start"], meta["causal"]) == (6, 8)
    assert extract_clip(clip, args, encode) == 0  # resumable: cached, not redone


@pytest.mark.gpu
def test_causal_latents_never_see_later_frames():
    from extract_features import make_encoder, pick_device

    encode = make_encoder(pick_device(), causal=4)
    frames = np.random.default_rng(0).integers(0, 255, (8, 256, 256), dtype=np.uint8)
    before = encode(frames)
    changed = frames.copy()
    changed[6:] = 255 - changed[6:]  # alter only the last tubelet
    after = encode(changed)
    assert before.shape == (3, 256, 1024)  # windows ending at frames 4, 6, 8
    assert np.array_equal(before[:2], after[:2])  # bit-identical: no look-ahead
    assert not np.allclose(before[2], after[2], atol=1e-2)


@pytest.mark.gpu
def test_causal_2_equals_per_frame():
    from extract_features import make_encoder, pick_device

    frames = np.random.default_rng(1).integers(0, 255, (6, 256, 256), dtype=np.uint8)
    a = make_encoder(pick_device(), causal=2)(frames).astype(np.float32)
    b = make_encoder(pick_device(), per_frame=True)(frames).astype(np.float32)
    cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    assert cos.min() > 0.999


def _saved_lora_reader(tmp_path, scale):
    """A LoRA encoder with its B matrices set to ``scale`` x noise, saved the way
    ``train_encoder_compare.save`` keeps a Reader's encoder weights."""
    import torch
    from train_encoder_compare import LoraVJEPA

    enc = LoraVJEPA()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in enc.named_parameters():
            if "lora_B" in name:
                p.copy_(scale * torch.randn(p.shape, generator=gen))
    keep = {f"encoder.{k}": v for k, v in enc.state_dict().items() if "lora_" in k}
    torch.save(keep, tmp_path / "reader.pt")
    return enc, tmp_path / "reader.pt"


@pytest.mark.gpu
def test_lora_extraction_equals_the_trained_lora_encoder(tmp_path):
    """Step 17: the merged encoder in the extraction path gives the tokens the
    Reader's own LoRA encoder gives on the same tubelets."""
    import torch

    from extract_features import make_encoder, pick_device

    enc, path = _saved_lora_reader(tmp_path, 0.01)
    frames = np.random.default_rng(2).integers(0, 255, (4, 256, 256), dtype=np.uint8)
    got = make_encoder(pick_device(), per_frame=True, lora=path)(frames).astype(np.float32)
    with torch.no_grad():
        want = enc.eval()(torch.from_numpy(frames).reshape(2, TUBELET, 256, 256)).numpy()
    want = want.reshape(got.shape)
    base = make_encoder(pick_device(), per_frame=True)(frames).astype(np.float32)
    cos = (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)
    assert cos.min() > 0.999
    assert np.abs(got - base).mean() > 10 * np.abs(got - want).mean()  # LoRA changed it


@pytest.mark.gpu
def test_zero_lora_extraction_equals_the_frozen_encoder(tmp_path):
    from extract_features import make_encoder, pick_device

    _, path = _saved_lora_reader(tmp_path, 0.0)
    frames = np.random.default_rng(3).integers(0, 255, (4, 256, 256), dtype=np.uint8)
    a = make_encoder(pick_device(), per_frame=True, lora=path)(frames).astype(np.float32)
    b = make_encoder(pick_device(), per_frame=True)(frames).astype(np.float32)
    assert np.abs(a - b).max() < 1e-2
