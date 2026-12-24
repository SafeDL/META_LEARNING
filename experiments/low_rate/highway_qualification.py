"""Revalidate the actual drivers in the pinned simulator before admission."""

import time
from concurrent.futures import ProcessPoolExecutor

from controllers.highway.catalog import BY_ID
from controllers.highway.contracts import runtime_contract
from experiments.collection.interactive.highway_scenes import _ensure_highway_paths, load_highway_ads
from experiments.parallel import initialize_worker, prepare_processes
from experiments.qualification import qualify, course_contract
from experiments.storage import freeze, read_json, write_json
from .design import OUT, HW_H, HW_T, register

DIRECTORY = OUT/"qualification/highway"


def identity(ads):
    _ensure_highway_paths()
    if ads in BY_ID:
        sut = BY_ID[ads]
        return dict(runtime=runtime_contract(sut), lineage=sut.lineage, training=sut.training_run,
                    view="native visible world", license="in-project implementation")
    from controllers.highway.public_agents import runtime_contract as public_contract
    return dict(runtime=public_contract(ads), lineage="dqn" if ads=="decision_transformer" else ads,
                training="target_dqn demonstrations" if ads=="decision_transformer" else "published PPO + Maude",
                view="original clipped kinematics, see_behind=False", license="see upstream revision, no redistribution")


def check(ads):
    directory = DIRECTORY/ads
    contract = freeze(directory/"registration.json", dict(actor=identity(ads), criteria=course_contract()))
    path = directory/"qualification.json"
    if not path.exists():
        start = time.perf_counter()
        report = qualify(lambda: load_highway_ads(ads), save_root=directory)
        write_json(path, dict(**report, wall_s=time.perf_counter()-start, actor=contract["actor"]))
    report = read_json(path)
    if report["actor"] != contract["actor"]:
        raise ValueError(ads)
    return ads, report["qualified"], [c["course"] for c in report["courses"] if not c["passed"]]


if __name__ == "__main__":
    register()
    prepare_processes()
    with ProcessPoolExecutor(6, initializer=initialize_worker) as pool:
        for result in pool.map(check, HW_H+HW_T):
            print(result, flush=True)
