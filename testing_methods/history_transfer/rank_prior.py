"""Fixed finite-pool historical bases with paid-only Laplace updates."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import rankdata

from testing_methods.common.classification import torch_moments
from testing_methods.common.gp_laplace import laplace


def basis(probabilities, kind="rank"):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or not all(p.shape) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Expected finite candidate by source probabilities")
    if kind == "rank":
        z = (2*rankdata(p, method="average", axis=0)-len(p)-1)/len(p)
    elif kind == "probability":
        z = p-p.mean(axis=0,keepdims=True)
    else:
        raise ValueError(kind)
    common = z.mean(axis=1)
    # Enforce exact zero when all sources give the same ordering.
    identical = np.ptp(z,axis=1) == 0
    common[identical] = z[identical,0]
    return z, common, (z-common[:,None])/np.sqrt(z.shape[1])


@dataclass(frozen=True)
class Prior:
    a0: float
    tau_c: float
    tau_d: float
    kind: str = "rank"

    def features(self, probabilities, *, direct=False):
        if self.a0 <= 0 or min(self.tau_c,self.tau_d) < 0:
            raise ValueError("Invalid historical coefficient prior")
        z, c, d = basis(probabilities,self.kind)
        if direct:
            if self.tau_c != self.tau_d:
                raise ValueError("Direct source form requires equal variances")
            return self.a0*c, self.tau_c*z/np.sqrt(z.shape[1])
        return self.a0*c, np.column_stack((self.tau_c*c,self.tau_d*d))


class RankGP:
    """Physical features must use fixed public bounds, including for strict target."""

    def __init__(self, x, *, length, amplitude, bias, bias_sd, prior=None, probabilities=None,
                 direct=False, rss_loading=0., rss_noise=.3):
        if (prior is None) != (probabilities is None):
            raise ValueError("Strict target cannot receive history or a historical basis")
        self.x = torch.as_tensor(x,dtype=torch.float64).clone()
        if self.x.ndim != 2 or not torch.isfinite(self.x).all() or not len(self.x):
            raise ValueError("Invalid public coordinates")
        if min(length,amplitude,bias_sd,rss_noise)<=0 or abs(rss_loading)>1:
            raise ValueError("Invalid physical kernel parameters")
        self.mean = self.x.new_full((len(x),),bias)
        self.factor = self.x.new_full((len(x),1),bias_sd)
        if prior is not None:
            mean, loadings = prior.features(probabilities,direct=direct)
            if len(mean) != len(x):
                raise ValueError("Historical predictions must cover the full public pool")
            self.mean += torch.from_numpy(mean)
            self.factor = torch.cat((self.factor,torch.from_numpy(loadings)),dim=1)
        self.x /= length
        self.amplitude = amplitude
        self.rss_loading = rss_loading
        self.rss_noise = rss_noise

    @torch.no_grad()
    def predict(self, paid, labels, *, rss=None):
        ids = torch.as_tensor(paid,dtype=torch.long)
        y = torch.as_tensor(labels,dtype=torch.float64)
        if (ids.ndim!=1 or y.shape!=ids.shape or len(set(ids.tolist()))!=len(ids)
                or (ids<0).any() or (ids>=len(self.x)).any() or not ((y==0)|(y==1)).all()):
            raise ValueError("Invalid paid prefix")
        if rss is not None:
            margins = torch.as_tensor(rss,dtype=torch.float64)
            if margins.shape != y.shape or not torch.isfinite(margins).all():
                raise ValueError("RSS must be aligned to paid observations")
        elif self.rss_loading and len(paid):
            raise ValueError("Missing paid RSS")
        variance = self.amplitude**2 + self.factor.square().sum(1)
        mu = self.mean
        if len(ids):
            # Condition on RSS only through the physical GP. The collision marginal
            # kernel is fixed across online RSS settings and prior comparisons.
            kernel = (-.5*torch.cdist(self.x,self.x[ids]).square()).exp()
            cross = self.amplitude**2*kernel + self.factor @ self.factor[ids].T
            if self.rss_loading:
                chol = torch.linalg.cholesky(kernel[ids]+self.rss_noise**2*torch.eye(len(ids),dtype=mu.dtype))
                fr = (self.amplitude*self.rss_loading)*kernel
                solved = torch.linalg.solve_triangular(chol,fr.T,upper=False)
                mu = mu + fr @ torch.cholesky_solve(margins[:,None],chol)[:,0]
                variance = variance-solved.square().sum(0)
                cross = cross-solved.T @ solved[:,ids]
            fit = laplace(mu[ids],cross[ids],y)
            mu = mu + cross @ fit.alpha
            projected = torch.linalg.solve_triangular(fit.factor,fit.root[:,None]*cross.T,upper=False)
            variance = variance-projected.square().sum(0)
        return torch_moments(mu,variance)[0].numpy()


def history_split(lineages, held, coordinates, train_indices, test_indices):
    """Select training sources and coordinates before fitting any historical model."""
    if held not in lineages:
        raise KeyError(held)
    train = [a for a in lineages if lineages[a] != lineages[held]]
    a,b = list(train_indices),list(test_indices)
    if not train or not a or not b or any(i<0 or i>=len(coordinates) for i in a+b):
        raise ValueError("Insufficient independent histories or invalid split")
    if len({tuple(coordinates[i]) for i in a+b}) != len(a)+len(b):
        raise ValueError("Training and evaluation must be physically disjoint")
    return train,a,b
