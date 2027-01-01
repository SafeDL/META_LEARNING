"""Online training interventions for the frozen collision-only Laplace posterior."""
import torch

from .posterior import Model, adaptation_due, derivatives, mode, mv


def loss_weights(m, coupling, omega=None):
    if coupling not in ("J0", "J1", "J2"):
        raise ValueError(coupling)
    if omega is None:
        omega = torch.full((m,), 1 / max(m, 1), dtype=torch.double)
    omega = torch.as_tensor(omega, dtype=torch.double)
    if omega.shape != (m,) or (m and (omega.min() < 0 or not abs(omega.sum()-1) < 1e-12)):
        raise ValueError("Historical weights must form a probability vector")
    if coupling == "J0":
        return omega.new_ones(m+2)
    a = .5 if coupling == "J1" else 1.
    return torch.cat([a*omega, omega.new_tensor([a, 1.])])


def adam_step(optimizer, loss, n, group):
    params = [p for g in optimizer.param_groups for p in g["params"]]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before = torch.stack(params).detach()
    grad = torch.stack([p.grad for p in params])
    norm = torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
    clipped = torch.stack([p.grad for p in params])
    optimizer.step()
    after = torch.stack(params).detach()
    step = after-before
    return dict(paid=n, group=group, pre=float(norm), post=float(clipped.norm()),
                grad=grad.tolist(), clipped=clipped.tolist(), delta=step.tolist(),
                step=step.norm(dim=1).tolist(), params=after.tolist(),
                adam=[{k: v.tolist() for k, v in optimizer.state[p].items()} for p in params])


class CoupledModel(Model):
    """J2 keeps Model's E/R state entirely separate from the H batch.

    For J2 the inherited prior and covariance operate on the target pair only.
    The public extra matrix remains aligned with all historical leaves.
    """
    def __init__(self, base, x, sources, coupling, omega=None):
        super().__init__(base, x, sources)
        self.coupling = coupling
        self.weights = loss_weights(self.m, coupling, omega)
        self.trace = []
        if coupling == "J2":
            self.initial_H = self.initial[:-2].clone()
            self.initial = self.initial[-2:].clone()
            self.history_params = self.shared_params.detach().clone().requires_grad_(True)
            self.history_optimizer = torch.optim.Adam([self.history_params], lr=.003)
            self.group = [0, 1]

    def prior(self, ix):
        if self.coupling != "J2":
            return super().prior(ix)
        loc = self.params()[:, 0, None]
        return loc.expand(2, len(ix)).clone(), self.extra.new_zeros(2, len(ix))

    @property
    def initial_T(self):
        return self.initial

    def history_covariance(self, d):
        from .posterior import matern
        _, scale, length = self.history_params
        return (2*scale).exp() * (self.q[0]*matern(d, length)
                                  + (1-self.q[0])*matern(d, self.private[0]))

    def _solve(self, ix, y, d, steps, history):
        initial = self.initial_H if history else self.initial
        for i in range(steps+1):
            with torch.set_grad_enabled(i < steps):
                if history:
                    mean = self.history_params[0] + self.offset[:, ix]
                    k = self.history_covariance(d[0]) + torch.diag_embed(self.extra[:, ix])
                else:
                    mean, extra = self.prior(ix)
                    k = self.covariance(d)[self.group] + torch.diag_embed(extra)
                state = mode(mean, k, y, initial)
                initial = state[0]
                if i == steps:
                    break
                dm, dk = derivatives(k, y, state)
                if history or self.coupling == "J1":
                    parts = (mean * dm).sum(1) + (k * dk).sum((1, 2))
                    loss = parts @ self.weights[:len(parts)]
                else:
                    loss = (mean * dm).sum() + (k * dk).sum()
                optimizer = self.history_optimizer if history else self.optimizer
                group = "H" if history else "T" if self.coupling == "J2" else "global"
                self.trace.append(adam_step(optimizer, loss, len(ix), group))
        if history:
            self.initial_H = initial
        else:
            self.initial = initial
        return state

    def fit(self, paid, labels, *, warmup):
        n = len(paid)
        if not n:
            return None
        ix = torch.tensor(paid)
        y = self.offset.new_tensor(labels)
        d = self.distance[:, ix[:, None], ix]
        steps = (10 if n == warmup else 1) if adaptation_due(n, self.last, warmup) else 0
        target = self._solve(ix, y, d, steps, False)
        if steps:
            self.last = n
        if self.coupling == "J2" and self.m:
            return self._solve(ix, y, d, steps, True), target
        return target

    @torch.no_grad()
    def predict(self, ix, paid, state):
        if self.coupling != "J2" or not self.m:
            return super().predict(ix, paid, state)
        hist, target = state if state is not None else (None, None)
        mt, vt = super().predict(ix, paid, target)
        mean = self.history_params[0] + self.offset[:, ix]
        var = self.extra[:, ix] + (2*self.history_params[1]).exp()
        if hist is not None:
            alpha, root, factor = hist
            cross = self.history_covariance(self.distance[0, torch.tensor(paid)[:, None], ix])
            mean += mv(cross.T, alpha)
            solved = torch.linalg.solve_triangular(factor, root[:, :, None]*cross, upper=False)
            var -= solved.square().sum(1)
        if not torch.isfinite(mean+var).all() or var.min() < -1e-8:
            raise FloatingPointError("Invalid historical moments")
        return torch.cat([mean, mt]), torch.cat([var.clamp_min(0), vt])

