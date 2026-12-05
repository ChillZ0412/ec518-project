"""Collect expert driving data in CARLA (synchronous mode).

Each episode saves RGB / semantic segmentation / depth from three cameras that share
one pose, plus speed, navigation command and expert control. The output layout follows
docs/interface.md.

The expert is CARLA's BehaviorAgent (PythonAPI/carla/agents). Works with the 0.9.10 agents
API (our setup: CARLA 0.9.10.1, Python 3.7) and with 0.9.12+; see set_destination,
route_done and update_agent for the version differences.

Usage (start CarlaUE4.exe first, in the conda env "carla"):
    python collect_data.py --town Town01 --weather ClearNoon --frames 1200 --seed 0
    python collect_data.py --seed 10 --noise 0.25      # with steering noise (see SteerNoise)
"""
import argparse
import csv
import json
import math
import os
import queue
import random
import sys

import numpy as np
from PIL import Image

import carla

CARLA_ROOT = os.environ.get("CARLA_ROOT", r"D:\WindowsNoEditor")
sys.path.append(os.path.join(CARLA_ROOT, "PythonAPI", "carla"))
from agents.navigation.behavior_agent import BehaviorAgent  # noqa: E402

# Camera settings: keep these identical to the evaluation agent (eval/project_agent.py).
W, H, FOV = 320, 240, 90
CAM_X, CAM_Z = 1.5, 2.4  # TODO: change to the camera pose your HW1 agent used, if different

FPS_SIM = 20  # simulation tick rate (fixed_delta_seconds = 0.05), same as the leaderboard


def to_bgra(image):
    """carla.Image -> uint8 array of shape (H, W, 4) in BGRA order."""
    return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)


def decode_depth(bgra):
    """CARLA depth camera (raw BGRA encoding) -> depth in meters, float32."""
    b = bgra[:, :, 0].astype(np.float32)
    g = bgra[:, :, 1].astype(np.float32)
    r = bgra[:, :, 2].astype(np.float32)
    return (r + g * 256.0 + b * 65536.0) / (256.0 ** 3 - 1.0) * 1000.0


def get_frame(q, frame, timeout=5.0):
    """Pop sensor messages until the one for `frame` arrives."""
    while True:
        data = q.get(timeout=timeout)
        if data.frame == frame:
            return data


def set_destination(agent, ego, location):
    """Plan a route from the ego's current position. Call only after at least one world.tick():
    in synchronous mode a freshly spawned actor reports location (0, 0, 0) until the first tick."""
    if hasattr(agent, "done"):
        agent.set_destination(location)  # CARLA >= 0.9.12: set_destination(end, start=None)
    else:
        agent.set_destination(ego.get_location(), location, clean=True)  # 0.9.10 / 0.9.11


def _queue(agent):
    lp = agent._local_planner
    q = getattr(lp, "waypoints_queue", None)  # 0.9.10 / 0.9.11
    if q is None:
        q = getattr(lp, "_waypoints_queue", [])
    return q


def route_done(agent):
    """True when the expert needs more route. 0.9.10's BehaviorAgent looks a few waypoints
    ahead in the queue every step and crashes once the queue is empty, so extend it early."""
    if hasattr(agent, "done"):
        return agent.done()  # CARLA >= 0.9.12
    return len(_queue(agent)) < 20


def extend_route(agent, ego, location):
    """Append a route to `location`, continuing from the end of the current one."""
    if hasattr(agent, "done"):
        agent.set_destination(location)  # CARLA >= 0.9.12
        return
    q = _queue(agent)
    if len(q) > 0:
        start = q[-1][0].transform.location
        agent.set_destination(start, location, clean=False)  # 0.9.10: appends to the queue
    else:
        agent.set_destination(ego.get_location(), location, clean=True)


class _WorldShim(object):
    """0.9.9-style update_information(world) only needs world.player."""
    def __init__(self, ego):
        self.player = ego


def update_agent(agent, ego):
    """CARLA 0.9.10/0.9.11 BehaviorAgent needs update_information() before every run_step();
    0.9.12+ does it inside run_step() and has no public update_information."""
    if not hasattr(agent, "update_information"):
        return
    try:
        agent.update_information()
    except TypeError:
        agent.update_information(_WorldShim(ego))


def current_command(agent):
    """Navigation command as an int (CARLA RoadOption): 1 LEFT, 2 RIGHT, 3 STRAIGHT,
    4 LANEFOLLOW, 5 CHANGELANELEFT, 6 CHANGELANERIGHT. VOID/unknown -> 4."""
    opt = getattr(agent._local_planner, "target_road_option", None)
    if opt is None or opt.value < 1:
        return 4
    return int(opt.value)


class SteerNoise(object):
    """DART / CIL-style noise injection (Laskey et al. 2017; Codevilla et al. 2018).

    Now and then a triangular steering offset (0.5-1.5 s, peak 0.10-0.30) is added to the
    control that is *applied* to the car. The saved label is still the expert's own control,
    so the data shows the expert steering back to the lane center: the recovery behavior that
    plain behavior cloning never sees. `rate` is the target fraction of ticks with noise on.
    """

    def __init__(self, rate, rng, min_ticks=10, max_ticks=30, min_amp=0.10, max_amp=0.30):
        self.rate, self.rng = rate, rng
        self.min_ticks, self.max_ticks = min_ticks, max_ticks
        self.min_amp, self.max_amp = min_amp, max_amp
        mean_ticks = 0.5 * (min_ticks + max_ticks)
        self.p_start = rate / (mean_ticks * (1.0 - rate)) if 0 < rate < 1 else 0.0
        self.t, self.length, self.peak = 0, 0, 0.0

    def __call__(self, speed):
        """Offset to add to the expert's steer at this tick."""
        if self.length == 0:
            # only start a new event while driving, never while stopped at a light
            if speed > 2.0 and self.rng.random() < self.p_start:
                self.length = self.rng.randint(self.min_ticks, self.max_ticks)
                self.peak = self.rng.uniform(self.min_amp, self.max_amp) * self.rng.choice((-1, 1))
                self.t = 0
            else:
                return 0.0
        half = self.length / 2.0
        offset = self.peak * (1.0 - abs(self.t - half) / half)
        self.t += 1
        if self.t >= self.length:
            self.length = 0
        return offset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default="Town01")
    p.add_argument("--weather", default="ClearNoon", help="name in carla.WeatherParameters")
    p.add_argument("--vehicles", type=int, default=50, help="background traffic")
    p.add_argument("--frames", type=int, default=1200, help="simulation ticks (20 Hz)")
    p.add_argument("--save_every", type=int, default=2, help="2 -> saved data is 10 Hz")
    p.add_argument("--warmup", type=int, default=40, help="ticks to skip at the start")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="dataset")
    p.add_argument("--noise", type=float, default=0.0,
                   help="fraction of ticks with steering noise injected, e.g. 0.2 (0 = clean expert)")
    p.add_argument("--noise_amp", type=float, nargs=2, default=[0.04, 0.10],
                   help="min/max peak steer offset. 0.10-0.30 made the 0.9.10 expert oscillate and crash")
    p.add_argument("--noise_ticks", type=int, nargs=2, default=[6, 16],
                   help="min/max event length in 20 Hz ticks")
    p.add_argument("--stop_on_collision", action="store_true",
                   help="end the episode at the first collision (frames after it are never used)")
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)

    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    world = client.load_world(a.town)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / FPS_SIM
    world.apply_settings(settings)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    if hasattr(tm, "set_random_device_seed"):
        tm.set_random_device_seed(a.seed)
    world.set_weather(getattr(carla.WeatherParameters, a.weather))

    bp_lib = world.get_blueprint_library()
    spawns = world.get_map().get_spawn_points()
    random.shuffle(spawns)

    actors, sensors = [], []
    ep_name = f"{a.town.lower()}_{a.weather.lower()}_v{a.vehicles}_seed{a.seed}"
    if a.noise > 0:
        ep_name += "_noise"
    noiser = SteerNoise(a.noise, random.Random(a.seed + 12345), min_ticks=a.noise_ticks[0],
                        max_ticks=a.noise_ticks[1], min_amp=a.noise_amp[0], max_amp=a.noise_amp[1])
    ep_dir = os.path.join(a.out, ep_name)
    for d in ("rgb", "seg", "depth"):
        os.makedirs(os.path.join(ep_dir, d), exist_ok=True)

    try:
        # the blueprint id is "mkz2017" in CARLA 0.9.10 and "mkz_2017" in newer versions
        ego_ids = [b.id for b in bp_lib.filter("vehicle.lincoln.mkz*")]
        ego_bp = bp_lib.find(ego_ids[0]) if ego_ids else bp_lib.filter("vehicle.*")[0]
        ego_bp.set_attribute("role_name", "hero")
        ego = world.spawn_actor(ego_bp, spawns[0])
        actors.append(ego)

        for sp in spawns[1:1 + a.vehicles]:
            v = world.try_spawn_actor(random.choice(bp_lib.filter("vehicle.*")), sp)
            if v is not None:
                v.set_autopilot(True, tm.get_port())
                actors.append(v)

        cam_tf = carla.Transform(carla.Location(x=CAM_X, z=CAM_Z))
        queues = {}
        for name, bp_id in [("rgb", "sensor.camera.rgb"),
                            ("seg", "sensor.camera.semantic_segmentation"),
                            ("depth", "sensor.camera.depth")]:
            cbp = bp_lib.find(bp_id)
            cbp.set_attribute("image_size_x", str(W))
            cbp.set_attribute("image_size_y", str(H))
            cbp.set_attribute("fov", str(FOV))
            s = world.spawn_actor(cbp, cam_tf, attach_to=ego)
            q = queue.Queue()
            s.listen(q.put)
            sensors.append(s)
            queues[name] = q

        collisions = []
        col = world.spawn_actor(bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        col.listen(lambda e: collisions.append(e.frame))
        sensors.append(col)

        # one tick so the ego (and everything just spawned) has its real transform
        world.tick()
        agent = BehaviorAgent(ego, behavior="normal")
        set_destination(agent, ego, random.choice(spawns[1:]).location)

        rows, idx = [], 0
        for t in range(a.frames):
            frame = world.tick()
            imgs = {k: get_frame(q, frame) for k, q in queues.items()}

            if route_done(agent):
                extend_route(agent, ego, random.choice(spawns[1:]).location)
            try:
                update_agent(agent, ego)
                command = current_command(agent)
                control = agent.run_step()
            except (AttributeError, IndexError) as e:
                # expert lost its route: replan from where the car is, brake, don't save this tick
                print(f"expert error at tick {t} ({e}); replanning")
                set_destination(agent, ego, random.choice(spawns[1:]).location)
                ego.apply_control(carla.VehicleControl(brake=1.0))
                continue
            vel = ego.get_velocity()
            speed = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
            offset = noiser(speed) if t >= a.warmup else 0.0
            if offset != 0.0:
                applied = carla.VehicleControl(
                    throttle=control.throttle, brake=control.brake, hand_brake=control.hand_brake,
                    steer=float(np.clip(control.steer + offset, -1.0, 1.0)))
                ego.apply_control(applied)
            else:
                ego.apply_control(control)

            if t < a.warmup or t % a.save_every != 0:
                continue

            tf = ego.get_transform()

            rgb = np.ascontiguousarray(to_bgra(imgs["rgb"])[:, :, 2::-1])  # BGRA -> RGB
            seg = np.ascontiguousarray(to_bgra(imgs["seg"])[:, :, 2])      # tag lives in R channel
            depth = decode_depth(to_bgra(imgs["depth"])).astype(np.float16)

            Image.fromarray(rgb).save(os.path.join(ep_dir, "rgb", f"{idx:06d}.png"))
            Image.fromarray(seg).save(os.path.join(ep_dir, "seg", f"{idx:06d}.png"))
            np.save(os.path.join(ep_dir, "depth", f"{idx:06d}.npy"), depth)

            rows.append({
                "frame": idx, "speed": round(speed, 4), "command": command,
                "steer": round(float(control.steer), 5), "throttle": round(float(control.throttle), 5),
                "brake": round(float(control.brake), 5),
                "x": round(tf.location.x, 3), "y": round(tf.location.y, 3), "yaw": round(tf.rotation.yaw, 3),
                "collision": int(len(collisions) > 0),
                "noise": round(float(offset), 4),  # steer offset applied to the car (label is clean)
            })
            idx += 1
            if idx % 100 == 0:
                print(f"saved {idx} frames")
            if a.stop_on_collision and collisions:
                print(f"collision at saved frame {idx - 1}; ending episode")
                break

        if not rows:
            print(f"no frames saved for {ep_dir} (collision during warmup?); skipping")
            return
        with open(os.path.join(ep_dir, "measurements.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        meta = {
            "carla_version": client.get_server_version(),
            "town": a.town, "weather": a.weather, "vehicles": a.vehicles, "seed": a.seed,
            "fps_saved": FPS_SIM / a.save_every, "num_frames": idx,
            "camera": {"x": CAM_X, "y": 0.0, "z": CAM_Z, "pitch": 0.0, "fov": FOV, "width": W, "height": H},
            "num_collisions": len(collisions),
            "noise_rate": a.noise,
            "noisy_frames": int(sum(1 for r in rows if r["noise"] != 0.0)),
        }
        with open(os.path.join(ep_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"done: {ep_dir}, {idx} frames, collisions={len(collisions)}")

    finally:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
        for s in sensors:
            s.stop()
            s.destroy()
        for v in actors:
            v.destroy()


if __name__ == "__main__":
    main()
