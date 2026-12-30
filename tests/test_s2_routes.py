"""Check that reward learning can change the policy without updating its CRL member."""

import numpy as np
import pytest
import torch

from scripts.goal_conditioned_rl.s2_online import GOALS, DirectCRL, cfg_env
from scripts.goal_conditioned_rl.s2_route_search import AffineAdapter, optimize
from scripts.goal_conditioned_rl.s2_routes import (
    STATE,
    TARGETS,
    CommandQ,
    Routes,
    ShortPolicy,
    load_policy,
    rollout,
)


@pytest.mark.parametrize("method", ["goal", "residual", "hybrid"])
def test_routes_identical_at_init_and_gradients(method, tmp_path):
    torch.manual_seed(78)
    net = Routes(DirectCRL(), method)
    x = torch.randn(17, STATE)
    a, goal, correction = net.components(x)
    assert torch.equal(a, net.base.get_action(x[:, :32]))
    assert torch.equal(goal, torch.tensor(GOALS[17]).expand(len(x), -1))
    assert correction.count_nonzero() == 0
    a.sum().backward()
    assert all(p.grad is None and not p.requires_grad for p in net.base.parameters())
    assert net.output.weight.grad.abs().sum(dim=1).min() > 0
    with torch.no_grad():
        net.output.bias.fill_(10.0)
        a, g, r = net.components(x)
        assert a.abs().max() <= 1 and r.abs().max() <= 0.15
        assert ((g[:, 0] < 0) & (g[:, 0] > -0.9652)).all()
        assert g[:, 1].abs().max() <= 0.4318 - 0.03175
        assert torch.count_nonzero(g[:, 2:]) == 0
        assert (not torch.equal(g, goal)) == (method != "residual")
        assert bool(r.count_nonzero()) == (method != "goal")
    file = tmp_path / "actor.pt"
    torch.save({"actor": net.state_dict(), "route": net.config}, file)
    assert torch.equal(a, load_policy(file).get_action(x))


def test_replay_alignment_and_critic_queue():
    env = cfg_env(TARGETS["s2_0"])
    try:
        rows = rollout(env, ShortPolicy(DirectCRL()), 128, 40, 0.1)
    finally:
        env.close()
    s, a = rows[:, :STATE], rows[:, STATE : STATE + 2]
    y = rows[:, STATE + 4 : -2]
    np.testing.assert_array_equal(s[1:], y[:-1])
    np.testing.assert_array_equal(y[:, 30:32], a)
    np.testing.assert_array_equal(y[:, -2:], a)
    np.testing.assert_array_equal(y[1:, -10:-8], a[:-1])
    assert np.count_nonzero(s[0, 30:32]) == 0
    assert np.count_nonzero(s[0, -10:-8]) == 0
    assert rows[-1, -2] == 1 and not rows[:-1, -2].any()
    x, cmd = torch.from_numpy(s), torch.from_numpy(a)
    net = CommandQ()
    q = net(x, cmd)
    assert q.shape == (len(rows), 1)
    x2 = x.clone()
    x2[:, -10:-8] += 1
    assert not torch.equal(q, net(x2, cmd))


@pytest.mark.parametrize("method", ["goal", "residual", "hybrid"])
def test_affine_boundaries(method, tmp_path):
    actor = AffineAdapter(DirectCRL(), method)
    x = torch.randn(17, STATE)
    assert torch.equal(actor.get_action(x), actor.base.get_action(x[:, :32]))
    actor.theta.uniform_(-0.8, 0.8)
    a = actor.get_action(x)
    assert a.abs().max() <= 1
    assert not torch.equal(a, actor.base.get_action(x[:, :32]))
    file = tmp_path / "actor.pt"
    torch.save({"actor": actor.state_dict(), "affine": {"method": method}}, file)
    assert torch.equal(a, load_policy(file).get_action(x))


def test_search_counts_selection():
    costs = []

    def play(theta, cap, generation, candidate):
        costs.append(min(cap, 67))
        return costs[-1], 20 / (1 + abs(theta).sum()), cap >= 67

    theta, history = optimize(6, 40_000, np.random.default_rng(11), play)
    assert sum(costs) == history[-1]["t"] == 40_000
    assert len(history) == 5
    assert history[-1]["winner"] == 0 and not theta.any()


@pytest.mark.parametrize("method", ["goal", "residual", "hybrid"])
def test_project_uses_allowed_commands_and_residual_limit(method, tmp_path):
    from scripts.goal_conditioned_rl.s2_project import Projected
    from scripts.goal_conditioned_rl.s2_strike import candidates

    actor = DirectCRL()
    cfg = {"method": method, "radius": 0.15, "guide": candidates("track")[1]}
    net = Projected(actor, **cfg)
    x = torch.randn(4, STATE)
    a, idx, proposal, guide = net.components(x)
    torch.testing.assert_close(
        proposal, actor.get_action(x[:, :32], torch.tensor(GOALS)[idx]), rtol=0, atol=1e-5
    )
    if method == "goal":
        assert torch.equal(a, proposal)
    if method == "residual":
        assert (idx == 17).all()
    else:
        errors = torch.stack(
            [
                (actor.get_action(x[:, :32], g.expand(len(x), -1)) - guide).square().sum(1)
                for g in torch.tensor(GOALS)
            ]
        )
        assert torch.equal(errors.argmin(0), idx)
    assert (a - proposal).abs().max() <= 0.150001
    assert ((a - guide).abs() <= (proposal - guide).abs() + 1e-6).all()
    file = tmp_path / "actor.pt"
    torch.save({"actor": net.state_dict(), "project": cfg}, file)
    assert torch.equal(a, load_policy(file).get_action(x))


def test_prediction_does_not_cross_resets_or_use_reward():
    from scripts.goal_conditioned_rl.s2_lead import fit
    from scripts.goal_conditioned_rl.s2_routes import WIDTH

    rng = np.random.default_rng(1)
    rows = rng.normal(size=(50, WIDTH)).astype(np.float32)
    rows[:, -2] = 0
    rows[9::10, -2] = 1
    assert fit(rows, 0).count_nonzero() == 0
    prediction = fit(rows, 4)
    assert prediction.count_nonzero() and not prediction[:, 2::3].count_nonzero()
    rows[:, STATE:-2] = np.nan
    # These frames are neither input nor output in a 6-step forecast of
    # a ten-step sequence. Fitting across resets would incorrectly use them.
    rows[4::10, :STATE] = np.nan
    rows[5::10, :STATE] = np.nan
    assert torch.isfinite(fit(rows, 6)).all()


def test_replay_extension_rebuilds_all_histories():
    from scripts.goal_conditioned_rl.s2_routes import expand_replay

    env = cfg_env(TARGETS["proxy"])
    try:
        rows = np.concatenate([rollout(env, None, i, k, 0.1) for i, k in enumerate([1, 31, 200, 50])])
    finally:
        env.close()
    compact = np.c_[rows[:, :32], rows[:, STATE : STATE + 36], rows[:, -2:]]
    assert np.array_equal(rows, expand_replay(compact))


@pytest.mark.parametrize("mode", ["tracker", "goal", "hybrid"])
def test_steering_gain_roundtrip(mode, tmp_path):
    from scripts.goal_conditioned_rl.s2_project import Projected, calibration

    cfg = {"method": mode, "radius": 0.15, "guide": calibration()[2]}
    assert len(calibration()) == 12
    actor = Projected(DirectCRL(), **cfg)
    x = torch.randn(12, STATE)
    y, _, _, suggestion = actor.components(x)
    assert suggestion[:, 1].abs().max() <= cfg["guide"]["side_gain"]
    if mode == "tracker":
        assert actor.base is None and torch.equal(y, suggestion)
    file = tmp_path / "actor.pt"
    torch.save({"actor": actor.state_dict(), "project": cfg}, file)
    assert torch.equal(y, load_policy(file).get_action(x))


@pytest.mark.parametrize("use_strike", [False, True])
def test_lead_roundtrip(use_strike, tmp_path):
    from scripts.goal_conditioned_rl.s2_lead import make_policy
    from scripts.goal_conditioned_rl.s2_strike import Strike, candidates

    choice = {"lead": 2, "gain": 1.0}
    if use_strike:
        choice["strike"] = candidates("crl")[1]
    base = DirectCRL()
    actor = make_policy(base, torch.zeros(43, 30), choice)
    x = torch.randn(12, STATE)
    out = actor.get_action(x)
    if use_strike:
        assert torch.equal(Strike(base, **choice["strike"]).get_action(x), out)
    else:
        assert torch.equal(out, base.get_action(x[:, :32]))
    file = tmp_path / "actor.pt"
    torch.save({"actor": actor.state_dict(), "lead": choice}, file)
    assert torch.equal(out, load_policy(file).get_action(x))


@pytest.mark.parametrize("method", ["goal", "residual", "hybrid", "direct"])
def test_forecast_search_init_and_roundtrip(method, tmp_path):
    from scripts.goal_conditioned_rl.s2_lead import Lead

    cfg = {"method": method, "forecast": method != "direct"}
    base = None if method == "direct" else DirectCRL()
    actor = AffineAdapter(base, **cfg)
    x = torch.randn(19, STATE)
    if method == "direct":
        assert not actor.get_action(x).any()
        assert actor.base is None
    else:
        actor.predictor.normal_(0, 0.01)
        before = Lead(base, actor.predictor, 1.0)
        assert torch.equal(actor.get_action(x), before.get_action(x))
    actor.theta.normal_()
    a = actor.get_action(x)
    assert a.count_nonzero() and a.abs().max() <= 1
    file = tmp_path / "actor.pt"
    torch.save({"actor": actor.state_dict(), "affine": cfg}, file)
    assert torch.equal(a, load_policy(file).get_action(x))


def test_export_from_projected_step_uses_observations_and_previous_command(tmp_path):
    from scripts.goal_conditioned_rl.s2_project import Projected, calibration
    from scripts.goal_conditioned_rl.s2_routes_export import Step

    actor = Projected(DirectCRL(), "hybrid", 0.15, calibration()[0])
    step = Step(actor)
    x = torch.randn(7, 432)
    path = tmp_path / "policy.ts"
    torch.jit.save(torch.jit.trace(step, (x[0, :30], x[0, 30:32])), str(path))
    live = torch.jit.load(str(path))
    for row in x:
        assert torch.equal(live(row[:30], row[30:32]), actor.get_action(row[None])[0])
    with pytest.raises(TypeError):
        Step(Routes(None, "scratch"))


def test_probe_counts_components_on_ragged_episodes():
    from scripts.goal_conditioned_rl.s2_project import Projected, calibration
    from scripts.goal_conditioned_rl.s2_routes_ablation import Probe

    policy = Projected(DirectCRL(), "hybrid", 0.15, calibration()[4])
    probe = Probe(policy)
    states = torch.randn(7, 432)
    for row in states:
        assert torch.equal(policy.get_action(row[None]), probe.get_action(row[None]))
    counts = probe.stats()
    assert 0 <= counts["off_center"] <= len(states)
    assert 0 <= counts["switches"] < len(states)
    assert 0 <= counts["correction_abs"] <= 2 * len(states) * 0.150001
    assert probe.stats() == {}
