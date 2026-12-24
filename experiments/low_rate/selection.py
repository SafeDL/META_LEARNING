"""Selector process. No bank, target identifier, trace or evaluator is provided."""
from functools import partial
import time

import numpy as np
import torch

from experiments.costs import measure_resources
from testing_methods.baselines import rgpe
from testing_methods.baselines.response_baselines import standardized_gp as gp
from testing_methods.baselines import joint_selection as joint
from testing_methods.history_transfer.joint_likelihood import (
    MarginScale, StandardizedJointKernel, raw_kernel, starting_mixture, components, mixture_components)
from testing_methods.baselines.static_prior import select_static

ARMS = ("joint","strict","gp50","pooled","rgpe_mean","static","scenario_fuzz","random",
        "binary","offline","online","frozen","greedy")
FIXED = (5,10,20,40,50,60,100)
RSS = {"joint","strict","gp50","pooled","rgpe_mean","online","frozen","greedy"}


def permutation(n,seed):
    return np.random.default_rng(seed).permutation(n).tolist()


@torch.no_grad()
def static_prior(base,sources,x):
    raw = raw_kernel(base,joint=True)
    reference,tensors,w = starting_mixture(sources,base)
    moments = components(base,raw,x,tensors,reference,base.features(x),raw.features(x),
                         [],[],[],list(range(len(x))))
    return mixture_components(w[:,None],moments)[0].cpu().numpy()


def arm_inputs(arm,dim,models):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=="strict":
        return dict(pretrained=StandardizedJointKernel(dim,deep=False).double(),
                    margin_scale=MarginScale(0.,1.),sources=None)
    if arm=="random":
        return {}
    if arm in ("scenario_fuzz","rgpe_mean","static"):
        return models[arm]
    if arm in ("gp50","pooled"):
        base = models["joint"]["pretrained"]
        return dict(pretrained=base if arm=="pooled" else raw_kernel(base,joint=True),
                    margin_scale=models["joint"]["margin_scale"],
                    history=models["pooled"] if arm=="pooled" else None)
    inputs = models["binary" if arm in ("binary","online") else "joint"].copy()
    if arm=="online":
        model = StandardizedJointKernel(dim).double()
        model.load_state_dict(inputs["pretrained"].state_dict())
        inputs.update(pretrained=model.eval().requires_grad_(False),margin_scale=MarginScale(0.,1.))
    return inputs


@measure_resources
def fixed_scores(oracle,candidates,order,probabilities,counts):
    rows,snapshots = [],[]
    for t,i in enumerate(order,1):
        f = oracle.query(i,purpose="initial" if t<=20 else "target")
        rows.append(dict(query=t,index=i,feedback=f.to_dict(),selection_s=0.,adaptation_s=0.,
                         prequery_probability=None if probabilities is None else float(probabilities[i])))
        if t in counts and probabilities is not None:
            snapshots.append(dict(paid_queries=t,observed_indices=order[:t],probabilities=probabilities.tolist()))
    return dict(selected_indices=order,queries=rows,prediction_snapshots=snapshots)


@measure_resources
def fuzz(oracle,candidates,domain,initial_indices,budget,seed,counts,order,classifier,routes,graph_fn,definition):
    from testing_methods.baselines.scenario_fuzz import pool
    graph = partial(graph_fn,routes=routes)
    if counts:
        start = time.perf_counter()
        probs = pool.probabilities(classifier,candidates,graph_fn=graph)
        elapsed = time.perf_counter()-start
        result = fixed_scores(oracle,candidates,order,probs,counts)
        result["model_inference_s"] = elapsed
        return result
    return pool.run(candidates,oracle,classifier=classifier,initial_indices=initial_indices,
                    budget=budget,seed=seed,domain=domain,graph_fn=graph,graph_definition=definition)


def select(oracle,candidates,domain,arm,mode,seed,inputs):
    torch.set_num_threads(1)
    if mode not in ("prediction","discovery") or arm not in ARMS:
        raise ValueError((mode,arm))
    sequence = permutation(len(candidates),seed)
    counts = FIXED if mode=="prediction" else ()
    budget = 100 if counts else 180
    order = sequence[:budget] if counts else None
    shared = dict(candidates=candidates,oracle=oracle,initial_indices=sequence[:20],budget=budget)
    if arm=="random":
        if counts:
            raise ValueError("Random order has no probabilistic model")
        return fixed_scores(oracle,candidates,sequence[:budget],None,())
    if arm=="static":
        if counts:
            return fixed_scores(oracle,candidates,order,inputs["probabilities"],counts)
        return select_static(**shared,**inputs)
    if arm=="scenario_fuzz":
        return fuzz(**shared,domain=domain,seed=seed,counts=counts,order=order,**inputs)
    kwargs = dict(**shared,domain=domain,query_order=order,snapshot_counts=counts,**inputs)
    if arm=="rgpe_mean":
        return rgpe.select(**kwargs,seed=seed,acquisition="mean")
    if arm in ("gp50","pooled"):
        return gp.select(**kwargs,device="cuda" if arm=="pooled" else "cpu",lambda_r=.1)
    return joint.select(**kwargs,joint_online=arm in RSS,raw_only=arm=="strict",
                        update_source_weights=arm!="frozen",ucb=arm not in ("greedy","strict"),
                        lambda_r=.1,lambda_w=.1)
