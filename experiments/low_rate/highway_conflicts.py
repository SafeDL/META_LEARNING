"""Scheduled HW-S3 through HW-S5 conflicts. Domain admission belongs to the joint registration."""
import time
from highway_env.envs.common.abstract import AbstractEnv
from controllers.highway.low_rate_planners import PLANNERS,create
from experiments.collection.interactive.highway_scenes import (
    InteractiveCollisionWorld,ENVIRONMENT_SEED,LANES,load_highway_ads)
from experiments.rss import pair_margin,trajectory_margin
from experiments.schema import Scenario
from driving_envs.highway.reactive_traffic import ReactiveCutInVehicle

WEAVING = "wide_weaving_gap_negotiation"
DOUBLE = "wide_reactive_double_cutin"
CUTOUT = "wide_cutout_emergency_evasion"
ROLES = {WEAVING:("weaving_cutin","counter_weaver","rear_guard"),
         DOUBLE:("first_cutin","second_cutin","flank_guard"),
         CUTOUT:("lead_cutout","revealed_braker","evasion_flank")}
COMMON = ["ego_speed_mps","front_gap_m","closing_mps","intervehicle_gap_m","delay_s",
          "rear_gap_m","rear_gain_mps"]
FIELDS = {WEAVING:COMMON+["counter_lag_s"],DOUBLE:COMMON+["reaction_lag_s"],
          CUTOUT:COMMON+["braking_lag_s","deceleration_mps2"]}


def scenario(kind,x,identifier):
    if kind not in ROLES or x[0] not in ("left","right"):
        raise ValueError("Unregistered role or entry side")
    return Scenario(identifier,kind,dict(zip(FIELDS[kind],x[1:],strict=True)),{"side":x[0]})


def script(kind,x):
    p = scenario(kind,x,"public").parameters
    side = 0. if x[0]=="left" else 8.
    v = p["ego_speed_mps"]
    u = v-p["closing_mps"]
    near = 105.+p["front_gap_m"]
    far = near+5+p["intervehicle_gap_m"]
    t = p["delay_s"]
    rear = 95.-p["rear_gap_m"]
    gain = p["rear_gain_mps"]
    if min(v,u,v+gain)<=0 or max(v,u,v+gain)>40 or min(p["front_gap_m"],p["rear_gap_m"],
            p["intervehicle_gap_m"],t)<=0:
        raise ValueError("Invalid initial state")
    if kind==WEAVING:
        tasks = [(near,side,u,t,4.),(far,8.-side,u,t+p["counter_lag_s"],4.),(rear,8.-side,v+gain,None,None)]
    elif kind==DOUBLE:
        tasks = [(far,side,u,t,4.),(near,8.-side,u,None,4.),(rear,side,v+gain,None,None)]
    else:
        tasks = [(near,4.,u,t,side),(far,4.,u,None,None),(rear,8.-side,v+gain,None,None)]
    return dict(zip(ROLES[kind],tasks,strict=True))


class ConflictWorld(InteractiveCollisionWorld):
    def __init__(self,kind,x):
        self.row = x
        self.scenario = scenario(kind,x,"blind")
        self.environment_seed = ENVIRONMENT_SEED
        self.duration_s = 10.
        self.lane_centers = LANES
        AbstractEnv.__init__(self,config=None,render_mode=None)

    def _create_traffic(self):
        self.handoff = None
        self.second_start = None
        p = self.scenario.parameters
        for role,(x,y,v,onset,to) in script(self.scenario.kind,self.row).items():
            if role=="first_cutin":
                car = ReactiveCutInVehicle(self.road,x,y,v,event_time=onset,destination_y=to,
                                            duration=2.,settle_time_s=.2)
                car.actor_id = role
                self.actors[role] = car
            else:
                schedule = {}
                if onset is not None:
                    schedule.update(lane_change_time=onset,destination_y=to,duration=2.)
                if role=="revealed_braker":
                    schedule.update(brake_time=p["delay_s"]+p["braking_lag_s"],
                                    deceleration=p["deceleration_mps2"],ramp=.5)
                self.add(role,x,y,v,**schedule)

    def _record(self):
        super()._record()
        if self.scenario.kind==DOUBLE:
            first = self.actors["first_cutin"]
            if first.merge_complete and self.handoff is None:
                self.handoff = (self.tick-1)/20
                self.second_start = self.handoff+self.scenario.parameters["reaction_lag_s"]
                second = self.actors["second_cutin"]
                second.destination_y = 4.
                second.lane_change_time = self.second_start
            self.trace[-1]["reactive"] = first.merge_complete


def exposure(kind,trace,handoff,second_start):
    def first(condition):
        return next((f["time_s"] for f in trace if condition(f)),None)
    def centered(j):
        return first(lambda f:abs(f["actors"][j]["y"]-4.)<2.)
    events = {"rear_visible":first(lambda f:ROLES[kind][2] in f["visible_ids"]),
              "rear_abeam":first(lambda f:f["actors"][3]["x"]>=f["actors"][0]["x"])}
    if kind==CUTOUT:
        events.update(lead_clear=first(lambda f:abs(f["actors"][1]["y"]-4.)>=2.),
                      reveal=first(lambda f:"revealed_braker" in f["visible_ids"]),
                      brake=first(lambda f:f["background_controls"]["revealed_braker"]["acceleration_mps2"]<0))
    else:
        events.update(first_lane_entry=centered(1),second_lane_entry=centered(2))
        if kind==DOUBLE:
            events.update(reactive_handoff=handoff,
                          second_command=first(lambda f:second_start is not None and f["time_s"]>second_start))
    return events


def execute(kind,a,x):
    start = time.perf_counter()
    driver = create(a) if a in PLANNERS else load_highway_ads(a)
    world = ConflictWorld(kind,x)
    try:
        world.reset(seed=ENVIRONMENT_SEED)
        while not world.terminal:
            world.advance(driver.act(world.visible_world()))
        trace = world.trace
        if (len(trace)!=4*world.decisions+1 or
                any(f["time_s"]!=i/20 or [s["actor_id"] for s in f["actors"]]!=["ego",*ROLES[kind]]
                    for i,f in enumerate(trace))):
            raise ValueError("Clock or role order drift")
        hits = [f for f in trace if f["collision"]]
        collision = bool(world.ego.crashed)
        if collision!=bool(hits) or collision!=(world.collision_partner in ROLES[kind]):
            raise ValueError("Native event attribution failed")
        contacts = {k:getattr(v,"_crash_partner",None) for k,v in world.actors.items() if v.crashed}
        margins = {k:min(pair_margin(f["actors"][0],f["actors"][j])["margin"] for f in trace)
                   for j,k in enumerate(ROLES[kind],1)}
        rss = trajectory_margin(trace)["minimum_margin"]
        error = abs(min(margins.values())-rss)
        if not error<1e-12:
            raise ValueError("Global and pairwise RSS disagree")
        return dict(coordinate=x,ads=a,trace=trace,collision=collision,partner=world.collision_partner,
                    first_collision_s=hits[0]["time_s"] if hits else None,contacts=contacts,
                    noncollision_offroad="road_departure" in world.violations and not collision,
                    background_contact=any(k!="ego" and other!="ego" for k,other in contacts.items()),
                    steps=world.decisions,seconds=world.tick/20,rss=rss,margins=margins,error=error,
                    exposure=exposure(kind,trace,world.handoff,world.second_start),
                    wall_s=time.perf_counter()-start)
    finally:
        world.close()
