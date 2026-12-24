"""Independent controller admission. Development cases are excluded from all banks."""

import math
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np

from controllers.highway import low_rate_planners as drivers
from experiments.collection.metadrive.gate_zero import initialize_runtime
from experiments.parallel import prepare_processes
from experiments.qualification import qualify, course_contract
from experiments.storage import freeze, read_json, sha256_file, write_json
from driving_envs.highway.observation import VehicleState, VisibleWorld
from .design import ROOT, OUT, MD, native_key, draw, register
from .metadrive import NeighborsMPC, Ramp, PLANNER_ID, ROLES
from .md_cold import COLD, DIRECTORY

DEST = OUT/"qualification/planners"


class RoutePlanner(NeighborsMPC):
    def __init__(self, env, name, lanes):
        super().__init__(env)
        self.driver = drivers.create(name,speed=16.)
        self.lanes = lanes

    def act(self,ego,tick,obs):
        if tick%2 == 0:
            point = self.route.projection(ego.position,ego.heading_theta)
            state = VehicleState("ego",point.s_m,point.lateral_m,ego.speed,
                                 point.heading_error,ego.LENGTH,ego.WIDTH)
            traffic = self.visible_neighbor(ego,obs)
            control = self.driver.act(VisibleWorld(tick/10,state,traffic,self.lanes,30.))
            throttle = control.acceleration / (3 if control.acceleration>=0 else 8)
            wheelbase = ego.FRONT_WHEELBASE + ego.REAR_WHEELBASE
            curvature = self.route.curvature_at_s(point.s_m+.1*ego.speed)
            steer = control.steering + math.atan(wheelbase*curvature)
            self.action = np.clip([steer/math.radians(ego.max_steering),throttle],-1,1)
        return self.action


class PlannerRamp(Ramp):
    def __init__(self,name,course="merge"):
        super().__init__(PLANNER_ID)
        self.profile = name
        self.course = course

    def setup(self):
        super().setup()
        if self.course in ("brake","change"):
            # Closed-course obstacle is a cruising vehicle on the original lane.
            self.routes = {i:replace(r,traffic=r.ego,traffic_conflict_m=r.ego_conflict_m)
                           for i,r in self.routes.items()}

    def make_policy(self):
        lanes = (0.,) if self.course=="brake" else (0.,3.5,7.)
        policy = RoutePlanner(self.env,self.profile,lanes)
        return lambda obs,tick:policy.act(self.env.agent,tick,obs),policy


def specification():
    old = register()
    blocked = {native_key(MD,x) for bank in list(old["banks"].values())[2:] for d in bank.values()
               for x in d["coordinates"]}
    blocked.update(native_key(MD,x) for x in read_json(COLD/"registration.json")["rows"])
    blocked.update(native_key(MD,x) for x in read_json(DIRECTORY/"development.json"))
    rows,_ = draw(MD,"base",9,71303,blocked)
    # Ego 42 m from reference station, slow car 12 m from it (30 m head start).
    leader = [0,42.,10.,5.,-1.8,18.,3.]
    paths = [Path(__file__).resolve(),Path(drivers.__file__).resolve(),
             ROOT/"experiments/low_rate/metadrive.py",ROOT/"controllers/metadrive/planner_transfer.py",
             ROOT/"controllers/highway/control.py",ROOT/"controllers/highway/decision_interface.py"]
    return freeze(DEST/"registration.json",dict(parent=sha256_file(OUT/"registration.json"),
        code={str(p.relative_to(ROOT)):sha256_file(p) for p in paths},
        drivers=drivers.PLANNERS,license="local analytic implementation, no external weights",
        history="none",hw=course_contract(),view="HW visible world. MD 267 including two 4-value slots",
        hz=5, hw_speed=29, md_speed=16, seed=71303, rows=rows, leader=leader,
        criteria="HW all five courses and repeat. MD >=5/9 empty crossings, no early empty exits, "
        ">=5/9 visible dual, exact reversed role repeat. No crash or offroad on leader tests. "
        "Single lane demand brake below -0.05. Open road reach lane 1 for >=10 contiguous ticks."))


def qualify_hw(name):
    root = DEST/"highway"/name
    if (root/"qualification.json").exists():
        return read_json(root/"qualification.json")
    start = time.perf_counter()
    report = qualify(lambda:drivers.create(name),save_root=root)
    replay = qualify(lambda:drivers.create(name),save_root=root/"repeat")
    if report != replay:
        raise ValueError("Repeat course drift")
    for course in report["courses"]:
        path = root/(course["course"]+".json.gz")
        if read_json(path) != read_json(root/"repeat"/path.name):
            raise ValueError("Repeat actions or trajectory drift")
    return freeze(root/"qualification.json",dict(**report,wall_s=time.perf_counter()-start,executions=10))


def qualify_md(job):
    name, spec = job
    root = DEST/"metadrive"/name
    def case(key, row, roles, course="merge"):
        path = root/f"{key}.json.gz"
        if not path.exists():
            env = PlannerRamp(name,course)
            try:
                result = env.run(row,roles)
                route = env.routes[row[0]].ego
                result["lateral"] = [float(route.projection(f["ego"][:2], f["ego"][4]).lateral_m)
                                     for f in result["trace"]]
                write_json(path,result)
            finally:
                env.close()
        return read_json(path)
    crossings = exits = seen = 0
    stable = False
    for i,row in enumerate(spec["rows"]):
        empty = case(f"empty_{i}",row,())
        dual = case(f"dual_{i}",row,ROLES)
        crossings += empty["progress_m"] >= row[1]+5
        exits += empty["noncollision_offroad"] and empty["progress_m"] < row[1]+5
        seen += all(v is not None for v in dual["first_visible"].values())
        if not i:
            rev = case("reverse",row,ROLES[::-1])
            stable = all(rev[k]==dual[k] for k in ("trace","actions","contacts","events"))
    brake = case("brake",spec["leader"],ROLES[:1],"brake")
    change = case("change",spec["leader"],ROLES[:1],"change")
    normal = all(not r["noncollision_offroad"] and not r["collision"] for r in (brake,change))
    braking = min(a[1] for a in brake["actions"]) < -.05
    on_lane = np.abs(np.array(change["lateral"])-3.5)<1
    changed = bool(np.max(np.convolve(on_lane,np.ones(10)))>=10)
    passed = crossings>=5 and not exits and seen>=5 and stable and normal and braking and changed
    return freeze(root/"qualification.json",dict(qualified=passed,crossings=crossings,early_exits=exits,
        visible=seen,repeat=stable,normal=normal,braking=braking,changed=changed,executions=21))


if __name__=="__main__":
    spec = specification()
    prepare_processes()
    for name in drivers.PLANNERS:
        print(name,"highway",qualify_hw(name)["qualified"],flush=True)
    with ProcessPoolExecutor(2,initializer=initialize_runtime) as pool:
        for name,result in zip(drivers.PLANNERS,pool.map(qualify_md,[(a,spec) for a in drivers.PLANNERS])):
            print(name,result,flush=True)
