"""Shape and masking checks for DreamTeam4D that need no data or body model."""

import torch

from dreamteam4d import DreamTeam4D


def _inputs(b=2, p=4, t=12):
    motion = torch.randn(b, p, t, 147)
    gaze = torch.nn.functional.normalize(torch.randn(b, p, t, 2), dim=-1)
    invalid = torch.zeros(b, p, t, dtype=torch.bool)
    invalid[0, -1] = True        # one fully missing player
    invalid[1, 0, :5] = True     # one player entering late
    return motion, gaze, invalid


def _small_model(t=12, f=4):
    return DreamTeam4D(
        input_steps=t, future_steps=f, hidden_dim=32, num_heads=4,
        pre_context_encoder_layers=1, post_context_encoder_layers=1, num_decoder_layers=2,
    ).eval()


def test_forward_shape():
    model = _small_model()
    motion, gaze, invalid = _inputs()
    with torch.no_grad():
        out, aux = model(motion, gaze, invalid_mask=invalid, return_aux=True)
    assert out.shape == (2, 4, 4, 147)
    assert torch.isfinite(out).all()
    assert aux["encoder_gaze_attention"].shape == (2, 12, 4, 4, 4)


def test_teacher_forcing_replaces_masked_player():
    model = _small_model()
    motion, gaze, invalid = _inputs()
    target = torch.randn(2, 4, 4, 147)
    mask = torch.zeros(2, 4, 4, dtype=torch.bool)
    mask[:, 1] = True
    with torch.no_grad():
        out = model(motion, gaze, invalid_mask=invalid, teacher_force_motion=target, teacher_force_mask=mask)
    assert torch.allclose(out[:, 1], target[:, 1])


def test_backward():
    model = _small_model().train()
    motion, gaze, invalid = _inputs()
    model(motion, gaze, invalid_mask=invalid).square().mean().backward()
    assert model.dec_gaze_attn[0].beta_angle_raw.grad is not None
