"""PPO policy with the same action network as SAC, so both can start equal."""
import torch
from stable_baselines3.common.policies import ActorCriticPolicy


class TanhPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = torch.nn.Sequential(self.action_net, torch.nn.Tanh())
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def policy_parameters(self):
        return [*self.mlp_extractor.policy_net.parameters(),
                *self.action_net.parameters(), self.log_std]

    def copy_sac_actor(self, actor, log_std):
        def linears(net):
            return [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
        source = [*linears(actor.latent_pi), actor.mu]
        target = [*linears(self.mlp_extractor.policy_net), *linears(self.action_net)]
        assert len(source) == len(target)
        for a, b in zip(source, target):
            b.load_state_dict(a.state_dict())
        with torch.no_grad():
            self.log_std.fill_(log_std)
