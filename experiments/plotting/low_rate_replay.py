"""Recorded pilot failure case. Rendering has no policy or physics steps."""
from math import cos, sin
from types import SimpleNamespace

import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from experiments.low_rate.design import OUT, ROOT, SEEDS
from experiments.low_rate.pilot_results import checked
from experiments.storage import read_json, sha256_file, write_json

from .replays.artwork import EGO, OTHER, TRAFFIC, add_vehicles, paint_map, update_vehicles
from .replays.metadrive_camera import distinguish_traffic, place_wheel_meshes
from .style import REPLAY_FRAME_SIZE, STYLE, WIDTH, plt

PILOT = OUT/"pilot/ramp_arrival_strata"
ADS = "md_ppo_hist"
INDEX = 108


def source():
    cells = checked(PILOT,["cpu"])["discovery"]
    outside = read_json(PILOT/"evaluation/cpu/roles.json")["cells"][ADS]["ramp_merger"]["outside"]
    record = read_json(PILOT/"target/trials.json.gz")[ADS][INDEX]
    if sha256_file(PILOT/"target/trials.json.gz")!=read_json(PILOT/"target/verification.json")["trials"]:
        raise ValueError("Pilot records changed")
    path = PILOT/"target/native"/ADS/f"{INDEX:04d}.json.gz"
    native = read_json(path)
    if (record["file_sha256"]!=sha256_file(path) or native["ads"]!=ADS or native["coordinate"]!=record["coordinate"]
            or not native["collision"] or native["contacts"][0][1]!=["ramp_merger"]
            or native["registration"]!=sha256_file(PILOT/"registration.json")):
        raise ValueError("Invalid native record")
    scene = read_json(PILOT/"registration.json")["scene"]
    times = np.arange(len(native["trace"]))/10.
    tick = native["contacts"][0][0]
    if times[tick]!=native["first_collision_s"] or tick!=native["steps"] or tick!=len(times)-1:
        raise ValueError("Time mismatch")
    actors = {a:np.array([frame[a] for frame in native["trace"]])[:,[0,1,4,5,6]]
              for a in ("ego","ramp_merger","adj_passer")}
    data = dict(target=ADS,index=INDEX,native=record["file_sha256"],coordinate=native["coordinate"],
        collision_s=times[tick],selection="Post hoc missed outside-support merger contact, five seeds.",
        paired={},native_file=path.relative_to(ROOT).as_posix())
    for seed in SEEDS:
        if outside["arms"]["strict"][str(seed)]["180"]["only_reference"]!=[INDEX]:
            raise ValueError("Changed diagnostic")
        results = {}
        for arm in ("joint","strict","gp50","binary","offline"):
            receipt = PILOT/f"evaluation/paid/{ADS}/s{seed}/discovery/{arm}.json.gz"
            trial = cells[scene,ADS,seed][arm]
            paid = read_json(receipt)["query_ledger"]
            hit = [q["call"] for q in paid if q["index"]==INDEX and q["feedback"]["collision"]]
            if sha256_file(receipt)!=trial["receipt"] or len(hit)>1:
                raise ValueError("Paid trace mismatch")
            results[arm] = dict(receipt=trial["receipt"],query=hit[0] if hit else None,
                                curve=trial["curve"],file=receipt.relative_to(ROOT).as_posix())
        data["paired"][str(seed)] = results
    replay = SimpleNamespace(actors=actors,scene=scene,scenario_actor="ramp_merger",
                             partner="ramp_merger",times=times,collision=tick)
    return replay,data


def capture(replay,indices):
    from experiments.metadrive_transfer.gate_zero import SEED, initialize_runtime, road_config
    from experiments.metadrive_transfer.scenes import HORIZON
    initialize_runtime()
    from direct.task import Task
    from metadrive import MetaDriveEnv
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
    from panda3d.core import Material

    config = road_config("SrS",HORIZON)
    config.update(image_observation=True,sensors={"rgb_camera":(RGBCamera,*REPLAY_FRAME_SIZE)},
                  random_spawn_lane_index=False,show_interface=False,window_size=(64,64),multi_thread_render=False)
    config["vehicle_config"].update(image_source="rgb_camera",show_navi_mark=False,show_dest_mark=False,
                                    show_line_to_dest=False,show_line_to_navi_mark=False)
    env = MetaDriveEnv(config)
    try:
        env.reset(seed=SEED)
        engine = env.engine
        start = env.episode_step
        features = env.current_map.get_map_features(interval=.5).values()
        replay.surfaces = [np.asarray(f["polygon"])[:,:2] for f in features if f["type"].startswith("LANE_SURFACE_")]
        replay.sidewalks = [np.asarray(f["polygon"])[:,:2] for f in features if f["type"]=="ROAD_EDGE_SIDEWALK"]
        replay.markings = [(np.asarray(f["polyline"])[:,:2],False,"YELLOW" in f["type"])
                           for f in features if f["type"].startswith("ROAD_LINE_SOLID_")]
        for feature in env.current_map.get_boundary_line_vector(interval=2).values():
            if feature["type"].startswith("ROAD_LINE_BROKEN_"):
                p = np.asarray(feature["polyline"])[:,:2]
                replay.markings.extend((p[i:i+2],True,"YELLOW" in feature["type"]) for i in range(0,len(p)-1,2))
        sensor = engine.get_sensor("rgb_camera")
        cam = sensor.get_cam()
        cam.reparentTo(engine.render)
        sensor.get_lens().setFov(76.)
        engine.cam.node().setLens(sensor.get_lens())
        cars = {"ego":env.agent}
        for a in ("ramp_merger","adj_passer"):
            p = replay.actors[a][0]
            obj = engine.spawn_object(TrafficDefaultVehicle,position=p[:2],heading=float(p[2]),
                                      vehicle_config={"navigation_module":None})
            distinguish_traffic(obj)
            if a=="adj_passer":
                paint = obj.origin.find("**/body_carpaint_0")
                material = Material(paint.getMaterial())
                material.setBaseColor((.24,.28,.30,1))
                paint.setMaterial(material,1)
            cars[a] = obj
        heights = {a:place_wheel_meshes(v) for a,v in cars.items()}
        frames = []
        for i in indices:
            for a,car in cars.items():
                x,y,yaw,length,width = map(float,replay.actors[a][i])
                if abs(length-car.LENGTH)+abs(width-car.WIDTH)>1e-6:
                    raise ValueError("Vehicle geometry mismatch")
                car.set_position((x,y),height=heights[a])
                car.set_heading_theta(yaw)
            x,y,yaw = map(float,replay.actors["ego"][i,:3])
            cam.setPos(x-12*cos(yaw),y-12*sin(yaw),5.6)
            cam.lookAt(x+5*cos(yaw),y+5*sin(yaw),.55)
            engine.camera.setPos(cam.getPos())
            engine.camera.setHpr(cam.getHpr())
            engine.pssm.update(Task)
            engine.graphicsEngine.renderFrame()
            image = sensor.perceive(to_float=False)[...,::-1]
            if image.shape!=(*REPLAY_FRAME_SIZE[::-1],3) or np.ptp(image)<16 or env.episode_step!=start:
                raise ValueError("Native rendering failed")
            frames.append(image.copy())
        return frames
    finally:
        env.close()


def run():
    replay,data = source()
    indices = [replay.collision-n for n in (22,10,0)]
    frames = capture(replay,indices)
    dest = ROOT/"figures/low_rate/metadrive/replay.png"
    dest.parent.mkdir(parents=True,exist_ok=True)
    labels = ["Approach","Merge","First contact"]
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH,4.5))
        for n,(i,rgb) in enumerate(zip(indices,frames,strict=True)):
            x0 = .043+.321*n
            ax = fig.add_axes((x0,.631,.303,.274))
            ax.imshow(rgb)
            ax.axis("off")
            ax.set_title(f"({chr(97+n)})   {labels[n]}  ·  {replay.times[i]:.1f} s",loc="left",pad=4,fontsize=8.5)
            top = fig.add_axes((x0,.443,.303,.173))
            paint_map(top,replay)
            update_vehicles(replay,i,add_vehicles(top,replay))
            x = replay.actors["ego"][i,0]
            top.set(xlim=(x-24,x+10),ylim=(-6.,6.))
            top.set_aspect("equal")
            top.plot([x-22,x-17],[-4.8,-4.8],color="#24323D",lw=1.2)
            top.text(x-19.5,-4.05,"5 m",ha="center",fontsize=6.,
                     bbox=dict(facecolor="#F4F7F9",edgecolor="none",pad=.4))
        legend = [
            Patch(color=EGO, label="Ego"),
            Patch(color=TRAFFIC, label="Ramp merger"),
            Patch(color=OTHER, label="Adjacent passer"),
        ]
        fig.legend(handles=legend,ncol=3,loc="lower center",bbox_to_anchor=(.5,.361),frameon=False)
        ax = fig.add_axes((.076,.127,.89,.186))
        ax.set_title("(d)   Cumulative collisions  ↑   ·   seed 11",loc="left",fontsize=8.2,pad=3)
        ax.set(xlim=(0,180),ylim=(-1,57),xticks=[0,20,60,100,140,180],yticks=[0,25,50])
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.4,color="#CED9DF")
        ax.axvline(20,ls=":",lw=.7,color="#55636E")
        for name,title,color,ls in [("joint","Ours","#006A78","-"),("strict","Strict target only","#BC5D2C","--"),
                                    ("gp50","GP50","#364584","-."),("binary","Collision only","#905C8B",":")]:
            row = data["paired"]["11"][name]
            q = row["query"]
            text = str(q) if q else "unqueried"
            ax.step(range(1,181),row["curve"],label=f"{title} ({text})",color=color,ls=ls,where="post",lw=1.15)
            if q:
                ax.plot(q,row["curve"][q-1],"D",color=color,ms=3.7)
        ax.set_xlabel("Paid queries",labelpad=1)
        handles,labels = ax.get_legend_handles_labels()
        fig.legend(handles,labels,ncol=4,loc="lower center",frameon=False,bbox_to_anchor=(.5,-.01))
        fig.savefig(dest,dpi=300)
        plt.close(fig)
    with Image.open(dest) as png:
        if png.size!=(2160,1350) or abs(png.info["dpi"][0]-300)>.01:
            raise ValueError("Incorrect replay format")
    write_json(OUT/"figures/ramp_replay.json",dict(**data,frames=indices,sha256=sha256_file(dest),
         notes="Native pose replay only. No stepping. Positions at 10 Hz, 50 Hz physics. Diamond marks case 108."))


if __name__=="__main__":
    run()
