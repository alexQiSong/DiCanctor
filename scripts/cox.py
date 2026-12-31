"""Stratified elastic-net Cox regression (Breslow ties) on the GPU."""
import torch


class StratifiedCox:
    """Negative Breslow partial log-likelihood per event, with risk sets within strata."""

    def __init__(self, time: torch.Tensor, event: torch.Tensor, strata: torch.Tensor):
        # order by stratum, then by descending time, so each risk set is a prefix of its stratum
        order = torch.argsort(time, descending=True, stable=True)
        order = order[torch.argsort(strata[order], stable=True)]
        _, sizes = torch.unique_consecutive(strata[order], return_counts=True)
        row = torch.repeat_interleave(torch.arange(len(sizes), device=time.device), sizes)
        col = torch.arange(len(time), device=time.device) - (sizes.cumsum(0) - sizes)[row]
        # tied times share the risk set that ends at the last patient of the tie
        _, ties = torch.unique_consecutive(torch.stack([row, time[order].long()]), dim=1, return_counts=True)
        self.end = col[torch.repeat_interleave(ties.cumsum(0) - 1, ties)]
        self.order, self.row, self.col = order, row, col
        self.event = event[order].to(torch.float64)
        self.shape = (len(sizes), int(sizes.max()))

    def __call__(self, log_risk: torch.Tensor) -> torch.Tensor:
        """Loss for one log-risk score per patient."""
        eta = log_risk[self.order]
        grid = eta.new_full(self.shape, -torch.inf).index_put((self.row, self.col), eta)
        # exclude padding from the cumulative sum's gradient by using a very negative finite value
        grid = grid.clamp(min=-1e30)
        log_sum = torch.logcumsumexp(grid, dim=1)[self.row, self.end]
        return -((eta - log_sum) * self.event).sum() / self.event.sum()


def fit_elastic_net(x, loss_fn, alpha, l1_ratio, penalty, beta, max_iter=2000, tol=1e-7):
    """Minimize loss + alpha*penalty*(l1_ratio*|b| + (1-l1_ratio)/2*b^2) by FISTA.

    x: patients x features; penalty: per-feature factor (0 = unpenalized); beta: warm start.
    Returns (coefficients, converged).
    """
    l1, l2 = alpha * l1_ratio * penalty, alpha * (1 - l1_ratio) * penalty

    def smooth(b):
        """Loss plus ridge term and its gradient."""
        b = b.detach().requires_grad_()
        value = loss_fn(x @ b) + 0.5 * (l2 * b**2).sum()
        value.backward()
        return value.item(), b.grad

    point, momentum, step, last = beta, 1.0, 1.0, float("inf")
    for _ in range(max_iter):
        value, grad = smooth(point)
        step *= 1.5
        while True:  # backtracking line search
            z = point - step * grad
            new = z.sign() * (z.abs() - step * l1).clamp(min=0)
            diff = new - point
            with torch.no_grad():
                new_value = (loss_fn(x @ new) + 0.5 * (l2 * new**2).sum()).item()
            if new_value <= value + (grad @ diff).item() + (diff @ diff).item() / (2 * step) + 1e-12:
                break
            step *= 0.5
        total = new_value + (l1 * new.abs()).sum().item()
        if total > last:  # restart momentum when the objective rises
            point, momentum = beta, 1.0
            last = float("inf")
            continue
        next_momentum = (1 + (1 + 4 * momentum**2) ** 0.5) / 2
        point = new + (momentum - 1) / next_momentum * (new - beta)
        beta, momentum = new, next_momentum
        if last - total < tol * abs(total):
            return beta, True
        last = total
    return beta, False
