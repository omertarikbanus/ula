"""PPO policy whose critic receives simulator-only privileged observations.

An observation is the policy's inputs, then optionally past frames of them
(history_frames of the environment), then the privileged inputs. The actor reads
the first two parts and the critic the first and the last.
"""

import torch as th
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


DEFAULT_ACTOR_OBSERVATION_DIM = 54


class HistoryEncoder(nn.Module):
    """Past frames -> a short summary: a linear layer per frame, then convolutions
    over time, about the layout of RMA's adaptation module (Kumar et al. 2021).

    ``predict`` guesses the privileged inputs from the summary. Only
    HistoryPredictionCallback uses it, so that the summary learns to hold them.
    """

    def __init__(self, frames, frame_dim, latent_dim, privileged_dim):
        super().__init__()
        self.frames, self.frame_dim = frames, frame_dim
        self.per_frame = nn.Sequential(nn.Linear(frame_dim, 32), nn.ELU())
        convs = nn.Sequential(nn.Conv1d(32, 32, 8, stride=4), nn.ELU(),
                              nn.Conv1d(32, 32, 5), nn.ELU(), nn.Flatten())
        width = convs(th.zeros(1, 32, frames)).shape[1]
        self.over_time = nn.Sequential(*convs, nn.Linear(width, latent_dim), nn.ELU())
        self.predict = nn.Linear(latent_dim, privileged_dim) if privileged_dim else None

    def forward(self, history):
        frames = history.reshape(-1, self.frames, self.frame_dim)
        return self.over_time(self.per_frame(frames).transpose(1, 2))


class AsymmetricMlpExtractor(nn.Module):
    """Separate actor and critic MLPs with different input widths."""

    def __init__(self, feature_dim, actor_feature_dim, net_arch,
                 activation_fn, device, history_frames=0, history_frame_dim=0,
                 history_latent_dim=32):
        super().__init__()
        self.history_end = actor_feature_dim + history_frames * history_frame_dim
        if not 0 < actor_feature_dim <= self.history_end <= feature_dim:
            raise ValueError(
                "actor_feature_dim must be positive and, with the history, no "
                "larger than the full observation dimension")
        if (isinstance(net_arch, list) and len(net_arch) == 1
                and isinstance(net_arch[0], dict)):
            net_arch = net_arch[0]
        if isinstance(net_arch, dict):
            pi_layers = net_arch.get("pi", [])
            vf_layers = net_arch.get("vf", [])
        else:
            pi_layers = vf_layers = net_arch

        self.history_encoder = None
        actor_inputs = actor_feature_dim
        critic_inputs = feature_dim - self.history_end + actor_feature_dim
        if history_frames:
            self.history_encoder = HistoryEncoder(
                history_frames, history_frame_dim, history_latent_dim,
                feature_dim - self.history_end).to(device)
            actor_inputs += history_latent_dim
        self.policy_net, self.latent_dim_pi = self._build(
            actor_inputs, pi_layers, activation_fn, device)
        self.value_net, self.latent_dim_vf = self._build(
            critic_inputs, vf_layers, activation_fn, device)
        self.actor_feature_dim = actor_feature_dim

    @staticmethod
    def _build(input_dim, layer_dims, activation_fn, device):
        layers = []
        last_dim = input_dim
        for width in layer_dims:
            layers.extend((nn.Linear(last_dim, width), activation_fn()))
            last_dim = width
        return nn.Sequential(*layers).to(device), last_dim

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features):
        now = features[..., :self.actor_feature_dim]
        if self.history_encoder is not None:
            now = th.cat((now, self.encode_history(features)), dim=-1)
        return self.policy_net(now)

    def forward_critic(self, features):
        if self.history_encoder is not None:
            features = th.cat((features[..., :self.actor_feature_dim],
                               features[..., self.history_end:]), dim=-1)
        return self.value_net(features)

    def encode_history(self, features):
        return self.history_encoder(features[..., self.actor_feature_dim:self.history_end])


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """Keep privileged trailing observations out of every actor code path."""

    def __init__(self, *args,
                 actor_obs_dim=DEFAULT_ACTOR_OBSERVATION_DIM, history_frames=0,
                 history_frame_dim=0, **kwargs):
        self.actor_obs_dim = actor_obs_dim
        self.history_frames = history_frames
        self.history_frame_dim = history_frame_dim
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = AsymmetricMlpExtractor(
            self.features_dim,
            self.actor_obs_dim,
            self.net_arch,
            self.activation_fn,
            self.device,
            self.history_frames,
            self.history_frame_dim,
        )
