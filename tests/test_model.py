"""Shape, masking and latent checks for DreamTeam4D that need no data or body model."""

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


def test_latent_prior_mean_is_deterministic_and_samples_differ():
    model = _small_model()
    motion, gaze, invalid = _inputs()
    with torch.no_grad():
        # Make the latent matter (its output layer starts near zero).
        for layer in model.dec_cvae:
            torch.nn.init.normal_(layer.z_decoder[-1].weight, std=0.5)
        mean_a = model(motion, gaze, invalid_mask=invalid)
        mean_b = model(motion, gaze, invalid_mask=invalid)
        sample = model(motion, gaze, invalid_mask=invalid, temperature=1.0)
    assert torch.equal(mean_a, mean_b)
    assert not torch.allclose(mean_a, sample)


def test_posterior_kl():
    model = _small_model().train()
    motion, gaze, invalid = _inputs()
    future = torch.randn(2, 4, 4, 147)
    out, aux = model(motion, gaze, invalid_mask=invalid, future_motion=future, return_aux=True)
    assert out.shape == (2, 4, 4, 147)
    assert aux["kl"].ndim == 0 and aux["kl"] >= 0
    (out.square().mean() + aux["kl"]).backward()
    assert model.gt_feat_proj.weight.grad is not None
    assert model.dec_cvae[0].posterior_enc[0].weight.grad is not None


def test_keypoint_representation():
    model = DreamTeam4D(
        input_steps=12, future_steps=4, hidden_dim=32, num_heads=4,
        pre_context_encoder_layers=1, post_context_encoder_layers=1, num_decoder_layers=2,
        pose_representation="keypoints", pose_dim=45, facing_left_joints=(1, 9), facing_right_joints=(4, 12),
    ).eval()
    _, gaze, invalid = _inputs()
    motion = torch.randn(2, 4, 12, 48)   # 15 joints x 3 + translation
    with torch.no_grad():
        out = model(motion, gaze, invalid_mask=invalid)
    assert out.shape == (2, 4, 4, 48)
    assert torch.isfinite(out).all()
