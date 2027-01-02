"""The GPU learner against stable-baselines3, and on a toy environment.

  python3 -m pytest --confcutdir=src/training/gpu src/training/gpu/test_ppo.py
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from export import fold, load_sb3, save_sb3, widths
from ppo import Learner
from rollout import load_policy

torch.set_num_threads(2)
CPU_POLICY = HERE.parents[2] / "data/pi_02_0200"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no GPU"))]
NUM_ENVS, N_STEPS, NUM_OBS, NUM_ACTIONS = 8, 64, 7, 3


class ScriptedEnv(VecEnv):
    """Random observations, rewards and episode ends, whatever the actions."""

    def __init__(self, steps):
        rng = np.random.default_rng(0)
        self.obs = rng.normal(2, 3, (steps + 1, NUM_ENVS, NUM_OBS)).astype(np.float32)
        self.final_obs = rng.normal(2, 3, (steps, NUM_ENVS, NUM_OBS)).astype(np.float32)
        self.reward = rng.normal(1, 2, (steps, NUM_ENVS)).astype(np.float32)
        end = rng.random((steps, NUM_ENVS))
        self.terminated, self.truncated = end < 0.05, (end > 0.04) & (end < 0.1)
        self.t = 0
        super().__init__(NUM_ENVS, gym.spaces.Box(-np.inf, np.inf, (NUM_OBS,), np.float32),
                         gym.spaces.Box(-1, 1, (NUM_ACTIONS,), np.float32))

    def reset(self):
        return self.obs[0]

    def step_async(self, actions):
        pass

    def step_wait(self):
        t, self.t = self.t, self.t + 1
        infos = [{"terminal_observation": self.final_obs[t, i],
                  "TimeLimit.truncated": self.truncated[t, i] and not self.terminated[t, i]}
                 for i in range(NUM_ENVS)]
        return self.obs[t + 1], self.reward[t], self.terminated[t] | self.truncated[t], infos

    def torch_step(self, t, device):
        return [torch.as_tensor(x, device=device) for x in (
            self.obs[t + 1], self.reward[t], self.terminated[t], self.truncated[t],
            self.final_obs[t])]

    def close(self): pass
    def get_attr(self, name, indices=None): return [None] * NUM_ENVS
    def set_attr(self, name, value, indices=None): pass
    def env_method(self, name, *args, indices=None, **kwargs): pass
    def env_is_wrapped(self, wrapper, indices=None): return [False] * NUM_ENVS


class NoCallback(BaseCallback):
    def _on_step(self):
        return True


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("learning_rate, stops", [(1e-5, False), (3e-3, True)])
def test_rollout_and_update_match_sb3(device, learning_rate, stops, monkeypatch):
    """Two rounds next to SB3's PPO and VecNormalize with the settings of
    common/utils.py: rollout data, returns, losses, early stop and weights. The
    second round has a lower learning rate and a lower limit of the std."""
    rounds, std_max = 2, [0.3005]   # low, so that the clamp acts
    script = ScriptedEnv(rounds * N_STEPS)
    torch.manual_seed(0)
    sb3 = PPO("MlpPolicy", VecNormalize(script, clip_reward=10.0), device="cpu",
              learning_rate=learning_rate, clip_range=0.1, target_kl=0.01, n_steps=N_STEPS,
              batch_size=128, n_epochs=10, gamma=0.995, gae_lambda=0.97, max_grad_norm=0.1,
              ent_coef=0.01, vf_coef=1.0, clip_range_vf=0.2,
              policy_kwargs=dict(activation_fn=torch.nn.Tanh, log_std_init=np.log(0.30),
                                 net_arch=dict(pi=[256, 128], vf=[256, 128])))
    sb3.set_logger(Logger(None, []))
    log_std = sb3.policy.log_std
    sb3.policy.optimizer.register_step_post_hook(
        lambda *_: log_std.data.clamp_(np.log(0.05), np.log(std_max[-1])))
    _, callback = sb3._setup_learn(rounds * N_STEPS * NUM_ENVS, NoCallback())

    learner = Learner(NUM_ENVS, NUM_OBS, NUM_ACTIONS, device, n_steps=N_STEPS, batch_size=128,
                      learning_rate=learning_rate, std_max=std_max[0])
    learner.policy.load_state_dict(sb3.policy.state_dict())
    learner.start(torch.as_tensor(script.reset(), device=device))

    def close(ours, theirs, atol):
        np.testing.assert_allclose(ours.detach().cpu().numpy(), theirs, rtol=1e-4, atol=atol)

    for i in range(rounds):
        if i == 1:
            std_max.append(0.2990)
            sb3.lr_schedule = lambda _: learning_rate / 2
            learner.set_limits(learning_rate / 2, std_max[-1])
        sb3.collect_rollouts(sb3.env, callback, sb3.rollout_buffer, N_STEPS)
        theirs, ours = sb3.rollout_buffer, learner.rollout
        for t in range(N_STEPS):
            learner.act()
            learner.record(*script.torch_step(i * N_STEPS + t, device))
        # The two sample different actions: continue with SB3's.
        ours.actions.copy_(torch.as_tensor(theirs.actions))
        ours.log_probs.copy_(torch.as_tensor(theirs.log_probs))
        data = {name: getattr(theirs, name).copy() for name in (
            "rewards", "values", "advantages", "returns")}
        close(ours.obs, theirs.observations, 1e-5)

        # The same minibatches; SB3 numbers the transitions robot by robot.
        orders = [np.random.default_rng(e).permutation(N_STEPS * NUM_ENVS) for e in range(10)]
        with monkeypatch.context() as patch:
            sb3_queue = iter(orders)
            patch.setattr(np.random, "permutation", lambda n: (
                lambda order: order % NUM_ENVS * N_STEPS + order // NUM_ENVS)(next(sb3_queue)))
            sb3.train()
            our_queue = iter(orders)
            patch.setattr(torch, "randperm", lambda n, device: torch.as_tensor(
                next(our_queue), device=device))
            stats = learner.update()

        for name, value in data.items():
            close(getattr(ours, name), value, 2e-4)
        logged = sb3.logger.name_to_value
        for name, value in (("policy_gradient_loss", stats["policy_loss"]),
                            ("value_loss", stats["value_loss"]),
                            ("entropy_loss", -stats["entropy"]), ("approx_kl", stats["kl"]),
                            ("explained_variance", stats["explained_variance"]),
                            ("clip_fraction", stats["clip_fraction"]), ("std", stats["std"])):
            assert value == pytest.approx(logged[f"train/{name}"], rel=1e-3, abs=2e-5), name
        steps = [optimizer.state[policy.log_std]["step"].item() for optimizer, policy in (
            (learner.optimizer, learner.policy), (sb3.policy.optimizer, sb3.policy))]
        assert steps[0] == steps[1]
        assert (steps[0] < (i + 1) * 40) == stops
        for name, weight in sb3.policy.state_dict().items():
            close(learner.policy.state_dict()[name], weight.numpy(), 2e-5)

    for name in ("obs_rms", "ret_rms"):
        ours, theirs = getattr(learner.normalizer, name), getattr(sb3.env, name)
        close(ours.mean, theirs.mean, 1e-5)
        close(ours.var, theirs.var, 1e-5)
        assert ours.count == pytest.approx(theirs.count)


def test_act():
    """Sampling, log probability and clipping, which the test above takes from SB3."""
    learner = Learner(4096, NUM_OBS, NUM_ACTIONS, "cpu", n_steps=1, batch_size=4096)
    torch.nn.init.normal_(learner.policy.action_net.weight, std=0.1)    # some means near the limits
    learner.start(torch.randn(4096, NUM_OBS))
    sent, data = learner.act(), learner.rollout
    normal = torch.distributions.Normal(learner.policy.mean(data.obs[0]), 0.30)
    noise = data.actions[0] - normal.mean
    assert abs(noise.mean()) < 0.01 and abs(noise.std() - 0.30) < 0.01
    torch.testing.assert_close(data.log_probs[0], normal.log_prob(data.actions[0]).sum(1),
                               atol=1e-4, rtol=1e-4)
    assert data.actions.abs().max() > 1 and torch.equal(sent, data.actions[0].clamp(-1, 1))


class PointEnv:
    """Points that drift away from the origin and fall beyond 2; the policy pushes them back."""

    num_obs = actor_obs = num_actions = 2
    history = (0, 0)
    ground = None

    def __init__(self, num_envs, device, seed, **options):
        self.num_envs = num_envs
        self.rng = torch.Generator(device).manual_seed(seed)

    def push_ceiling(self):
        return 1.0

    def mirror(self):
        return ((torch.tensor([0, 1]), torch.tensor([-1.0, 1.0])),) * 2

    def check(self):
        return 0

    def _starts(self):
        return 2 * torch.rand(self.num_envs, 2, generator=self.rng) - 1

    def reset(self):
        self.x, self.t = self._starts(), torch.zeros(self.num_envs)
        return self.x

    def step(self, actions):
        self.t += 1
        final_obs = 1.1 * self.x + 0.3 * actions
        distance = final_obs.norm(dim=1)
        terminated, truncated = distance > 2, self.t >= 50
        done = terminated | truncated
        self.x = torch.where(done[:, None], self._starts(), final_obs)
        self.t *= ~done
        return self.x, 2 - distance, terminated, truncated, final_obs, {}


def test_train_script_learns_a_toy_task(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gpu.env", types.SimpleNamespace(GpuEnv=PointEnv))
    monkeypatch.setenv("ULA_COMMIT", "test")    # the image has no git
    spec = importlib.util.spec_from_file_location("gpu_train", HERE / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    out = tmp_path / "run"
    args = ["--purpose", "toy", "--out", str(out), "--device", "cpu", "--num-envs", "64",
            "--total-timesteps", "50000", "--checkpoint-freq", "30000", "--batch-size", "256",
            "--learning-rate", "1e-3", "--learning-rate-final", "2e-4", "--std-final", "0.2", "--mirror"]
    train.main(args)

    rows = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
    assert rows[-1]["steps"] >= 50000
    assert rows[0]["fall_share"] > 0.9 and rows[-1]["fall_share"] < 0.1
    assert rows[-1]["ep_length"] > 45
    assert rows[-1]["std"] < 0.21
    assert "- status: finished\n- purpose: toy\n- commit: " in (out / "RUN.md").read_text()
    manifest = json.loads((out / "quadruped_ppo_model_manifest.json").read_text())
    assert (manifest["args"]["obs_blocks"], manifest["args"]["contact_flags"]) == ("", "schedule")
    assert manifest["git"]["ula"]["head"]
    assert len(list(out.glob("quadruped_ppo_model_ckpt_*.zip"))) == 1
    assert load_policy(str(out))(np.ones((1, 2), np.float32)).max() < -0.1
    with pytest.raises(FileExistsError):
        train.main(args)
    # A run that starts from this one is good at once.
    more = tmp_path / "more"
    train.main([*args[:3], str(more), *args[4:], "--start-from", str(out), "--total-timesteps", "4096"])
    assert json.loads((more / "progress.jsonl").read_text().splitlines()[-1])["fall_share"] < 0.1
    for bad in (["--std-final", "0"], ["--std-final", "0.01"], ["--learning-rate", "-1e-5"],
                ["--mirror", "--history-frames", "50"]):
        bad_out = tmp_path / f"bad_{bad[1]}"
        with pytest.raises(SystemExit):
            train.main(["--purpose", "bad", "--out", str(bad_out), *bad])
        assert not bad_out.exists()


def saved_actions(learner, obs, truth, directory):
    """The learner's actions, which its files must give too: through rollout.py and, without the
    last `truth` inputs, through load_sb3. An H100 rounds convolutions to three digits."""
    near = 1e-5 if obs.device.type == "cpu" else 1e-3
    torch.nn.init.normal_(learner.policy.action_net.weight, std=0.1)
    path = directory / "quadruped_ppo_model"
    save_sb3(path, learner, types.SimpleNamespace(num_obs=obs.shape[1], num_actions=len(learner.policy.log_std)))
    policy, normalizer = load_sb3(path)
    with torch.no_grad():
        ours = learner.policy.mean(learner.normalizer.normalize_obs(obs)).clamp(-1, 1).cpu().numpy()
        again = policy.mean(normalizer.normalize_obs(obs.cpu()[:, :-truth])).clamp(-1, 1).numpy()
    np.testing.assert_allclose(ours, again, atol=near)
    np.testing.assert_allclose(ours, load_policy(str(directory))(obs.cpu().numpy()), atol=near)
    return ours


def test_mirror(tmp_path):
    """With a mirror the policy and the value are their own image, in a learner that went on with an
    ordinary policy too. The files hold an ordinary policy that does the same, and a learner that goes
    on with them is no wider than the first."""
    truth = 4
    seen = torch.cat((torch.arange(NUM_OBS).flip(0), NUM_OBS + torch.arange(truth).flip(0)))
    sign, (acts, act_sign) = torch.ones(NUM_OBS + truth), (torch.tensor([1, 0, 2]), torch.tensor([1.0, 1.0, -1.0]))
    sign[[0, NUM_OBS - 1]] = -1
    plain, learner = (Learner(64, NUM_OBS + truth, 3, "cpu", actor_obs=NUM_OBS, mirror=mirror, n_steps=8, batch_size=128,
                              learning_rate=1e-3) for mirror in (None, ((seen, sign), (acts, act_sign))))
    for each in (plain, learner):
        if each is learner:
            learner.go_on(plain.policy.state_dict(), plain.normalizer)
        each.start(1 + torch.randn(64, NUM_OBS + truth))
        for _ in range(8):
            each.act()
            each.record(1 + torch.randn(64, NUM_OBS + truth), torch.randn(64), *torch.zeros((2, 64), dtype=torch.bool),
                        1 + torch.randn(64, NUM_OBS + truth))
        each.update()
    obs = 1 + torch.randn(64, NUM_OBS + truth)
    with torch.no_grad():
        (mean, value), (image_mean, image_value) = ((learner.policy.mean(x), learner.policy.value(x)) for x in (
            learner.normalizer.normalize_obs(x) for x in (obs, obs[:, seen] * sign)))
    torch.testing.assert_close(image_mean, mean[:, acts] * act_sign, atol=1e-5, rtol=0)
    torch.testing.assert_close(image_value, value, atol=1e-5, rtol=0)
    ours = saved_actions(learner, obs, truth, tmp_path)
    policy, normalizer = load_sb3(tmp_path / "quadruped_ppo_model")
    weights = fold(policy.state_dict())
    assert (widths(policy.state_dict()), widths(weights)) == ([512, 256], [256, 128])
    plain = Learner(64, NUM_OBS + truth, 3, "cpu", actor_obs=NUM_OBS, mirror=learner.policy.mirror, n_steps=8, batch_size=128)
    plain.go_on(weights, normalizer)
    with torch.no_grad():
        again = plain.policy.mean(plain.normalizer.normalize_obs(obs)).clamp(-1, 1).numpy()
    np.testing.assert_allclose(ours, again, atol=1e-5)
    assert plain.policy.log_std.exp().allclose(torch.tensor(0.30))


def test_save_sb3(tmp_path):
    """The files give the learner's actions, also in a continuation with another number of
    environments. The last 10 inputs are the critic's: they change the value but not the actions."""
    learner = Learner(16, 54, 25, "cpu", actor_obs=44, n_steps=2, batch_size=32)
    learner.start(3 + 5 * torch.randn(16, 54))
    obs, seen = 3 + 8 * torch.randn(1000, 54), torch.randn(100, 54)
    ours = saved_actions(learner, obs, 10, tmp_path)
    assert ours.max() == 1 and np.abs(ours).min() < 0.01
    other = torch.cat([seen[:, :44], torch.randn(100, 10)], 1)
    assert torch.equal(learner.policy.mean(seen), learner.policy.mean(other))
    assert (learner.policy.value(seen) != learner.policy.value(other)).all()

    class Spaces(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (54,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (25,), np.float32)
    env = VecNormalize.load(tmp_path / "quadruped_ppo_model_vecnormalize.pkl", DummyVecEnv([Spaces] * 4))
    model = PPO.load(tmp_path / "quadruped_ppo_model", env=env, device="cpu")
    theirs, _ = model.predict(env.normalize_obs(obs.numpy()), deterministic=True)
    np.testing.assert_allclose(ours, theirs, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_history(device, tmp_path):
    """What only the critic sees is a value that the history shows too: the history network learns
    to predict it, and the saved policy acts like the learner."""
    now, frames, size, truth = 6, 50, 5, 60
    learner = Learner(64, now + frames * size + truth, 2, device, actor_obs=now, history=(frames, size),
                      n_steps=16, batch_size=256, learning_rate=1e-3)

    def observe():
        value = torch.randn(64, 1, device=device)
        return torch.cat([torch.randn(64, now, device=device), value.expand(-1, frames * size),
                          value.expand(-1, truth)], 1)
    learner.start(observe())
    going, explained = torch.zeros(64, dtype=torch.bool, device=device), []
    for _ in range(15):
        for _ in range(16):
            learner.record(observe(), -learner.act().square().sum(1), going, going, observe())
        explained.append(learner.update()["history_explains"])
    assert explained[0] < 0.6 and explained[-1] > 0.8
    saved_actions(learner, observe(), truth, tmp_path)


@pytest.mark.skipif(not CPU_POLICY.is_dir(), reason="needs data/pi_02_0200")
def test_load_sb3():
    """A policy of ULA's CPU training gives the same actions as in SB3."""
    policy, normalizer = load_sb3(CPU_POLICY / "quadruped_ppo_model.zip")
    obs = (normalizer.obs_rms.mean + 2 * normalizer.obs_rms.var.sqrt()
           * torch.randn(1000, 105, dtype=torch.float64)).float()
    with torch.no_grad():
        ours = policy.mean(normalizer.normalize_obs(obs)).clamp(-1, 1).numpy()
    np.testing.assert_allclose(ours, load_policy(str(CPU_POLICY))(obs.numpy()), atol=1e-5)
