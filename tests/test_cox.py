"""Check the stratified Cox loss against torchsurv and the elastic-net fit on synthetic data."""
import torch
from torchsurv.loss.cox import neg_partial_log_likelihood

from cox import StratifiedCox, fit_elastic_net


def make_data(n=300):
    """Survival times with ties, three strata, one informative feature."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 5, generator=g, dtype=torch.float64)
    time = torch.ceil(-torch.log(torch.rand(n, generator=g, dtype=torch.float64)) / x[:, 0].exp() * 5)
    event = torch.rand(n, generator=g) < 0.7
    strata = torch.randint(0, 3, (n,), generator=g)
    return x, time, event, strata


def test_loss_matches_torchsurv():
    x, time, event, strata = make_data()
    eta = x[:, 1].float().requires_grad_()
    ours = StratifiedCox(time, event, strata)(eta)
    theirs = neg_partial_log_likelihood(eta, event, time.float(), strata=strata, ties_method="breslow",
                                        reduction="sum") / event.sum()
    assert torch.isclose(ours, theirs.double(), rtol=1e-4)
    ga, = torch.autograd.grad(ours, eta, retain_graph=True)
    gb, = torch.autograd.grad(theirs, eta)
    assert torch.allclose(ga, gb, atol=1e-5)


def test_elastic_net_reaches_optimum():
    x, time, event, strata = make_data()
    loss_fn, alpha, l1_ratio = StratifiedCox(time, event, strata), 0.1, 0.9
    beta, converged = fit_elastic_net(x, loss_fn, alpha, l1_ratio, torch.ones(5, dtype=torch.float64),
                                      torch.zeros(5, dtype=torch.float64), tol=1e-12)
    b = beta.clone().requires_grad_()
    loss_fn(x @ b).backward()
    grad, zero = b.grad + alpha * (1 - l1_ratio) * beta, beta == 0
    # optimality: gradient cancels the L1 subgradient
    assert converged and zero.any() and beta[0] > 0.3
    assert (grad[zero].abs() <= alpha * l1_ratio + 1e-5).all()
    assert torch.allclose(grad[~zero], -alpha * l1_ratio * beta[~zero].sign(), atol=1e-4)
