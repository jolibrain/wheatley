import torch


def quantile_value_loss(newvalue, target, reduction):
    num_q = newvalue.shape[-1]
    quantile_tau = torch.tensor(
        [(2 * i - 1) / (2 * num_q) for i in range(1, num_q + 1)],
        dtype=newvalue.dtype,
        device=newvalue.device,
    ).view(1, 1, num_q, 1)

    quantile_returns_exp = target.unsqueeze(-1).transpose(-1, -2)
    quantile_preds_exp = newvalue.unsqueeze(-1)
    td_error = quantile_returns_exp - quantile_preds_exp

    error_sign = (td_error.detach() < 0).float()
    qweight = (quantile_tau - error_sign).abs()
    huber = torch.nn.functional.huber_loss(
        quantile_preds_exp, quantile_returns_exp, delta=1.0, reduction="none"
    )
    loss_pair = qweight * huber
    loss_mat = loss_pair.mean(dim=-1).mean(dim=-1)
    quantile_loss = 0.5 * loss_mat
    return quantile_loss
