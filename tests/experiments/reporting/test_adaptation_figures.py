"""Scientific contracts for the paired and sequential results in Figs. 7–13."""
import json

import numpy as np

from experiments.plotting.manuscript import AUDITS_DIR


def figure(stem):
    return json.loads((AUDITS_DIR / f"{stem}.json").read_text(encoding="utf8"))


def test_transfer_components_and_ranking():
    from experiments.plotting.manuscript.ablations_mismatch import transfer_components

    d = figure("ablations_and_contest_data")
    assert d == transfer_components()
    assert d["feedback_count"] == 20 and d["holdout"] == {"HighwayEnv": 1800, "MetaDrive": 1100}
    np.testing.assert_allclose(d["rss_sparse"]["aurc"], [.5819, .5696, .5053], atol=.00005)
    np.testing.assert_allclose(d["rss_sparse"]["nll"], [.1099, .1198, .3061], atol=.00005)
    np.testing.assert_allclose(list(d["top20"]["74"].values()),
                               [16.2525, 15.6825, 15.0575, 14.595, 14.2325, 13.4575])
    np.testing.assert_allclose(list(d["top20"]["43"].values()),
                               [15.69, 14.91, 14.37, 13.95, 12.26, 10.71], atol=.005)
    rows = list(d["effects_pp"].values())
    np.testing.assert_allclose([[s["estimate"] for s in r.values()] for r in rows],
                               [[2.12, .58], [1.72, -.24], [1.82, 1.23], [3.50, 1.95], [2.07, -1.98]],
                               atol=.005)
    assert rows[-1]["raw_residual_with_source_prior"]["interval"][0] > 0
    assert rows[-1]["embed_only_no_source_prior"]["interval"][1] < 0
    lo, hi = rows[1]["embed_only_no_source_prior"]["interval"]
    assert lo < 0 < hi


def test_gating_comparisons():
    d = figure("dilution_and_mismatch_data")
    w = np.array(d["weights_before_query"])
    assert (d["tasks"], d["ads"], d["paired_seeds"]) == (18, 5, 90)
    assert w.shape == (2, 180, 3)
    np.testing.assert_allclose(w.sum(axis=-1), 1)
    np.testing.assert_allclose(w[:, 0], [[.5, .25, .25]]*2)
    np.testing.assert_allclose(w[:, [20, 59, 99, 179], 0],
                               [[.77105, .62760, .47409, .45242], [.52377, .24918, .20455, .20633]], atol=5e-6)
    assert d["denominators"] == [74, 56, 18]
    assert d["losses"] == [[14, 13, 8, 8], [5, 5, 2, 2], [9, 8, 6, 6]]
    advantage = np.subtract(*[d["end_to_end"][a] for a in ("manifold", "flat_uniform")])
    assert advantage[0] < 0 < advantage[-1] and d["single_source"]["estimate"] < 0


def test_query_paths_and_bonus():
    d = figure("acquisition_tradeoff_data")
    case = figure("acquisition_case")
    assert case["seed"] == 11 and case["new_physical_calls"] == 0
    truth = np.array(case["collision"])
    assert len(truth) == 2000 and truth.sum() == 151
    for key, arm, hits, found in [("latent_greedy", "Greedy", 75, 11), ("full_var_lq", "Full-Variance", 74, 9),
                                  ("prob_ucb", "Probability-UCB", 74, 11), ("manifold", "Ours", 75, 10)]:
        q = case["queries"][key]
        assert len(q) == len(set(q)) == 200 and q[:20] == case["queries"]["manifold"][:20]
        assert truth[q[:100]].sum() == hits
        reached = [bool(set(q[:100]).intersection(g)) for g in case["clusters"]]
        assert d["coverage"][arm] == reached and sum(reached) == found
    assert len(d["center"]) == len(d["bonus"]) == 180
    np.testing.assert_allclose([np.mean(t) for t in np.split(d["bonus"], [30, 80])], [.94881, .64869, .31483],
                               atol=5e-6)
    assert d["sparse"]["Probability-UCB"][1] > d["sparse"]["Ours"][1]


def test_changed_policy_and_denominators():
    d = figure("cross_platform_regression_data")
    assert np.bincount(d["case"]["status"]).tolist() == [1667, 200, 56, 77]
    a, b = [d["platforms"][n] for n in ("HighwayEnv", "MetaDrive")]
    assert a["tasks"] == b["tasks"] == 18 and (a["lineages"], b["lineages"]) == (3, 5)
    for x in (a, b):
        ours, rf = x["retained_new"]
        assert ours[0] > rf[0] and ours[1] < rf[1]
    assert b["q90"][2] < b["q90"][0] < b["q90"][1]


def test_naturalistic_counts_and_cold_curves():
    v = figure("naturalistic_datasets_and_results_data")
    grids = figure("naturalistic_counts")
    for k, n in [("highD_CutIn", 344), ("exiD_Merging", 121498)]:
        assert np.sum(grids[k]["counts"], axis=(1, 2)).tolist() == v["sizes"][k] == [n, 1200, 1200]
    for pair in v["paired"].values():
        assert pair["tasks"] == 21 and pair["ours"] > pair["reference"]
    d = figure("naturalistic_exposure_data")
    assert d["fixed_holdout"] == 1100 and d["cold"]["n"] == 100 and d["cold"]["zero"] == 72
    np.testing.assert_allclose(d["nll"]["manifold"], [.2716, .2379, .2179], atol=.00005)
    hit = d["cold"]["hits"]
    assert hit["manifold"][:6] == hit["hyperbo"][:6]
    np.testing.assert_allclose([hit[a][-1] for a in ("manifold", "hyperbo")], [48.283333, 42.504762])
    assert [(v["tasks"], v["n_ads"]) for v in d["paired"]] == [(42, 8), (20, 7)]
    np.testing.assert_allclose([v["estimate"] for v in d["paired"]], [.0286, .0656], atol=5e-5)


def test_label_noise_pairs_and_irrelevant_dimensions():
    from experiments.plotting.manuscript.naturalistic_robustness import stress_data

    d = figure("robustness_and_highdim_data")
    assert d == stress_data()
    assert d["paired"]["nll"].keys() == d["paired"]["aurc"].keys()
    nll = np.array(list(d["paired"]["nll"].values()))
    assert nll.shape == (43, 2) and (nll[:, 1] > nll[:, 0]).all()
    change = np.diff(list(d["paired"]["aurc"].values()), axis=1)
    assert [(change < 0).sum(), (change == 0).sum(), (change > 0).sum()] == [36, 2, 5]
    for metric, expected in (("aurc", [-1.03, -1.12, -2.51]), ("nll", [7.96, 6.17, 11.89])):
        np.testing.assert_allclose([100*p["estimate"] for p in d["changes"][metric].values()],
                                   expected, atol=.005)
    assert np.asarray(d["gradient"]["per_dimension"]).shape == (4, 21)
    assert d["compared_21d"]["6D"]["ci_hi"] < 0
    rf = d["compared_21d"]["huang_bo_rf"]
    assert rf["ci_lo"] < rf["estimate"] < 0 < rf["ci_hi"]
