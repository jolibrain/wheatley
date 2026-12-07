import torch


def quantile_collate_rollout(data, agent=None):
    (
        obs,
        logprobs,
        actions,
        advantages,
        quantile_advantages,
        returns,
        quantile_returns,
        values,
        quantile_values,
        actions_masks,
    ) = zip(*data)

    return (
        agent.preprocess(obs),
        torch.stack(logprobs),
        torch.stack(actions),
        torch.stack(advantages),
        torch.stack(quantile_advantages),
        torch.stack(returns),
        torch.stack(quantile_returns),
        torch.stack(values),
        torch.stack(quantile_values),
        torch.stack(actions_masks),
    )


def collate_rollout(data, agent=None):
    obs, logprobs, actions, advantages, returns, values, actions_masks = zip(*data)

    return (
        agent.preprocess(obs),
        torch.stack(logprobs),
        torch.stack(actions),
        torch.stack(advantages),
        torch.stack(returns),
        torch.stack(values),
        torch.stack(actions_masks),
    )


class RolloutDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        agent,
        obs,
        logprobs,
        actions,
        advantages,
        returns,
        values,
        actions_masks,
        sigma,
        obstype,
    ):
        self.agent = agent
        self.obs = obs
        self.logprobs = logprobs
        self.actions = actions
        self.advantages = advantages
        self.returns = returns
        self.values = values
        self.actions_masks = actions_masks
        self.sigma = sigma
        self.obstype = obstype

    def __len__(self):
        return self.logprobs.shape[0]

    def __getitem__(self, idx):
        return (
            self.agent.get_obs(self.obs, [idx], self.obstype)[0],
            self.logprobs[idx],
            self.actions[idx],
            self.advantages[idx],
            self.returns[idx],
            self.values[idx],
            self.actions_masks[idx],
        )


class QuantileRolloutDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        agent,
        obs,
        logprobs,
        actions,
        advantages,
        quantile_advantages,
        returns,
        quantile_returns,
        values,
        quantile_values,
        actions_masks,
        sigma,
        obstype,
    ):
        self.agent = agent
        self.obs = obs
        self.logprobs = logprobs
        self.actions = actions
        self.advantages = advantages
        self.quantile_advantages = quantile_advantages
        self.returns = returns
        self.quantile_returns = quantile_returns
        self.values = values
        self.quantile_values = quantile_values
        self.actions_masks = actions_masks
        self.sigma = sigma
        self.obstype = obstype

    def __len__(self):
        return self.logprobs.shape[0]

    def __getitem__(self, idx):
        return (
            self.agent.get_obs(self.obs, [idx], self.obstype)[0],
            self.logprobs[idx],
            self.actions[idx],
            self.advantages[idx],
            self.quantile_advantages[idx],
            self.returns[idx],
            self.quantile_returns[idx],
            self.values[idx],
            self.quantile_values[idx],
            self.actions_masks[idx],
        )
