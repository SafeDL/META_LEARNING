import numpy as np
import pytest

from testing_methods.history_transfer.rank_prior import basis, history_split, Prior, RankGP


def test_rank_basis():
    x = np.array([[0,.4],[.5,.4],[.5,.4],[1,.4]])
    z,c,d = basis(x)
    np.testing.assert_array_equal(z[:,0],[-.75,0,0,.75])
    np.testing.assert_array_equal(z[:,1],0)
    np.testing.assert_array_equal(basis(np.tile(x[:,:1],(1,3)))[2],0)
    np.testing.assert_allclose(d@d.T,z@z.T/2-np.outer(c,c),atol=1e-14)
    np.testing.assert_allclose(basis(x,"probability")[0].mean(axis=0),0,atol=1e-14)


def test_grouped_holdout():
    groups = {"teacher":0,"student":0,"unrelated":1}
    assert history_split(groups,"teacher",[[1],[2]],[0],[1]) == (["unrelated"],[0],[1])
    with pytest.raises(ValueError):
        history_split(groups,"student",[[1],[1]],[0],[1])


def test_laplace_equivalence():
    rng = np.random.default_rng(581)
    x = rng.random((120,5))
    p = rng.random((120,4))
    params = dict(length=.3, amplitude=1.5, bias=-2.,bias_sd=1.)
    for loading in (0.,-.5):
        cfg = dict(**params, prior=Prior(1.,1.5,1.5), probabilities=p,rss_loading=loading)
        left,right = RankGP(x,**cfg),RankGP(x,**cfg,direct=True)
        for n in (0,5,20,50):
            idx = rng.permutation(len(x))[:n]
            y = rng.binomial(1,.1,n)
            rss = rng.normal(size=n)
            a,b = [model.predict(idx,y,rss=rss) for model in (left,right)]
            assert np.max(np.abs(a-b)) < 1e-12
            assert np.argmax(a) == np.argmax(b)
    strict = RankGP(x,**params)
    idx = [1,3,6]
    np.testing.assert_array_equal(strict.predict(idx,[0,0,0]),strict.predict(idx,[0,0,0],rss=[3,-2,1]))
    with pytest.raises(ValueError):
        RankGP(x,**params,probabilities=p)
    with pytest.raises(ValueError):
        strict.predict([1,1],[0,0])
    with pytest.raises(ValueError):
        strict.predict(idx,[0,1,0],rss=[0])
