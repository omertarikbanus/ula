import numpy as np, envpool, sys
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
sys.path.insert(0, "/app/src/training")
ck = sys.argv[1]
e = envpool.make("QuadrupedWBC-v1", env_type="gymnasium", num_envs=1, seed=11,
                 sim_config_path="/app/src/controller/config/robots/sim/envpool_curr_probe.toml")
m = PPO.load(ck, device="cpu")
try:
    vn = VecNormalize.load(ck.replace(".zip", "_vecnormalize.pkl"), None)
    mean, var, eps = vn.obs_rms.mean, vn.obs_rms.var, vn.epsilon
    clip = vn.clip_obs
except Exception as exc:
    print("no vecnorm:", exc); mean = None
o = e.reset()
print("PROBE raw reset:", type(o).__name__, [getattr(el,'shape',None) for el in o] if isinstance(o,tuple) else o.shape, flush=True)
if isinstance(o, tuple): o = o[0]
print("PROBE after unwrap:", np.asarray(o).shape, flush=True)
for i in range(25000):
    x = o if mean is None else np.clip((o - mean) / np.sqrt(var + eps), -clip, clip)
    if i == 0:
        print("DEBUG obs shape", np.asarray(x).shape, "model space", m.observation_space.shape, flush=True)
    a, _ = m.predict(x.astype(np.float32), deterministic=True)
    r = e.step(a.astype(np.float32))
    o = r[0]
print("done")
