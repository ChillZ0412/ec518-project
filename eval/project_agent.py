"""Leaderboard agent for closed-loop evaluation of any Policy (see policy/policy_interface.py).

Put this next to your HW1 test_agent.py (leaderboard/team_code/) and run the leaderboard with
    --agent=leaderboard/team_code/project_agent.py
    --agent-config=dummy            (or the path to a checkpoint)

Environment variables:
    PROJECT_ROOT     path to the ec518-project repo (so `policy` can be imported)
    PROJECT_WEATHER  optional, e.g. HardRainNoon -> overrides the route weather
    PROJECT_LOG      optional, json file that receives per-route timing stats
    PROJECT_CHASE_CAM  optional, 1 -> the simulator window follows the car from behind (for screen
                     recording a demo with Win+Alt+R)
    PROJECT_RECORD_DIR optional, folder -> save the camera input with an overlay every 2nd step
                     (turn into a video with eval/make_video.py)
    PROJECT_POLICY_SERVER  optional, e.g. 127.0.0.1:5555 -> run the policy in eval/policy_server.py
                     (needed for the VFM variants; see eval/run_grid.py)
"""
import json
import os
import sys
import time

import numpy as np

import carla
from leaderboard.autoagents import autonomous_agent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

sys.path.append(os.environ.get("PROJECT_ROOT", "."))
from policy.policy_interface import load_policy  # noqa: E402

# Keep identical to collect/collect_data.py
W, H, FOV = 320, 240, 90
CAM_X, CAM_Z = 1.5, 2.4

# Post-processing applied identically to every variant (set PROJECT_POSTPROC=0 to disable):
#  - brake is binarized at 0.5 and throttle is zeroed while braking (same as the HW2 il_agent)
#  - anti-stall "creep": after STUCK_STEPS ticks below 0.1 m/s, force CREEP_THROTTLE for
#    CREEP_STEPS ticks. Behavior cloning learns "speed 0 -> brake" because the expert mostly
#    stands still at red lights (inertia problem); creep events are counted in PROJECT_LOG.
POSTPROC = os.environ.get("PROJECT_POSTPROC", "1") != "0"
STUCK_STEPS = int(os.environ.get("PROJECT_STUCK_STEPS", "100"))  # 5 s at 20 Hz
CREEP_STEPS, CREEP_THROTTLE = 20, 0.5
DEBUG = os.environ.get("PROJECT_DEBUG", "0") == "1"
CHASE_CAM = os.environ.get("PROJECT_CHASE_CAM", "0") == "1"
RECORD_DIR = os.environ.get("PROJECT_RECORD_DIR")


def get_entry_point():
    return "ProjectAgent"


class ProjectAgent(autonomous_agent.AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.policy = load_policy(path_to_conf_file, device="cuda")
        self.policy.reset()
        self._route = None
        self._weather_set = False
        self._act_ms, self._step_ms = [], []
        self._t_last = None
        self.step = -1  # the course leaderboard's statistics_manager reads agent.step
        self._stopped, self._creep, self._n_creep = 0, 0, 0
        self._raw_brake_stopped = []

    def sensors(self):
        cam = {"x": CAM_X, "y": 0.0, "z": CAM_Z, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
               "width": W, "height": H, "fov": FOV}
        s = [dict(cam, type="sensor.camera.rgb", id="rgb"),
             {"type": "sensor.speedometer", "reading_frequency": 20, "id": "speed"}]
        if getattr(self.policy, "needs_gt", False):
            # GT-Explicit only. If the leaderboard says "Illegal sensor used", add these two
            # types to the allowed sensor list in leaderboard/autoagents/agent_wrapper.py.
            s.append(dict(cam, type="sensor.camera.semantic_segmentation", id="seg"))
            s.append(dict(cam, type="sensor.camera.depth", id="depth"))
        return s

    # -- navigation command from the route the leaderboard gives us --------------
    # The command must be timed like in training. There it is the road option of the expert's
    # local-planner target, a few meters ahead: LEFT/RIGHT appear only for the ~15-25 m of the
    # junction itself. The leaderboard's _global_plan_world_coord is downsampled (every 50 m and
    # where the option changes), so "option of the next sparse point" announced a turn up to
    # 50 m early and policies turned into buildings before the junction. We keep the dense
    # (1 m) route instead and read the option COMMAND_LOOKAHEAD meters ahead.
    COMMAND_LOOKAHEAD = int(os.environ.get("PROJECT_CMD_LOOKAHEAD", "5"))

    def set_global_plan(self, global_plan_gps, global_plan_world_coord, wp=None):
        super(ProjectAgent, self).set_global_plan(global_plan_gps, global_plan_world_coord, wp)
        self._dense = list(global_plan_world_coord)
        self._dense_i = 0

    def _command(self):
        dense = getattr(self, "_dense", None)
        if not dense:
            return 4
        loc = CarlaDataProvider.get_hero_actor().get_location()
        window = dense[self._dense_i:self._dense_i + 50]
        dists = [tf.location.distance(loc) for tf, _ in window]
        self._dense_i += int(np.argmin(dists))
        j = min(self._dense_i + self.COMMAND_LOOKAHEAD, len(dense) - 1)
        value = int(dense[j][1].value)
        return value if value in (1, 2, 3) else 4

    def run_step(self, input_data, timestamp):
        t0 = time.perf_counter()
        self.step += 1
        if not self._weather_set:
            w = os.environ.get("PROJECT_WEATHER")
            if w:
                CarlaDataProvider.get_world().set_weather(getattr(carla.WeatherParameters, w))
            self._weather_set = True

        obs = {
            "rgb": np.ascontiguousarray(input_data["rgb"][1][:, :, 2::-1]),  # BGRA -> RGB
            "speed": float(input_data["speed"][1]["speed"]),
            "command": self._command(),
        }
        if "seg" in input_data:
            obs["seg"] = np.ascontiguousarray(input_data["seg"][1][:, :, 2])
            d = input_data["depth"][1].astype(np.float32)
            obs["depth"] = (d[:, :, 2] + d[:, :, 1] * 256.0 + d[:, :, 0] * 65536.0) / (256.0 ** 3 - 1.0) * 1000.0

        ta = time.perf_counter()
        steer, throttle, brake = self.policy.act(obs)
        self._act_ms.append((time.perf_counter() - ta) * 1000.0)

        speed = obs["speed"]
        if speed < 0.1:
            self._raw_brake_stopped.append(float(brake))
        if POSTPROC:
            brake = 1.0 if brake > 0.5 else 0.0
            if brake > 0:
                throttle = 0.0
            self._stopped = self._stopped + 1 if speed < 0.1 else 0
            if self._creep > 0:
                throttle, brake = CREEP_THROTTLE, 0.0
                self._creep -= 1
            elif self._stopped >= STUCK_STEPS:
                self._creep, self._stopped = CREEP_STEPS, 0
                self._n_creep += 1
        if DEBUG and self.step % 20 == 0:
            print(f"step {self.step} speed {speed:.2f} cmd {obs['command']} "
                  f"steer {steer:+.3f} throttle {throttle:.2f} brake {brake:.2f}", flush=True)

        if CHASE_CAM:
            self._chase()
        if RECORD_DIR and self.step % 2 == 0:
            self._record(obs, steer, throttle, brake)

        control = carla.VehicleControl()
        control.steer = float(np.clip(steer, -1.0, 1.0))
        control.throttle = float(np.clip(throttle, 0.0, 1.0))
        control.brake = float(np.clip(brake, 0.0, 1.0))
        self._step_ms.append((time.perf_counter() - t0) * 1000.0)
        return control

    def _chase(self):
        hero = CarlaDataProvider.get_hero_actor()
        if hero is None:
            return
        tf = hero.get_transform()
        fwd = tf.get_forward_vector()
        loc = tf.location + carla.Location(x=-7.0 * fwd.x, y=-7.0 * fwd.y, z=3.5)
        rot = carla.Rotation(pitch=-15.0, yaw=tf.rotation.yaw)
        CarlaDataProvider.get_world().get_spectator().set_transform(carla.Transform(loc, rot))

    def _record(self, obs, steer, throttle, brake):
        from PIL import Image, ImageDraw
        if not hasattr(self, "_rec_dir"):
            name = "%s_%s_%s" % (os.environ.get("PROJECT_CONDITION", "run"),
                                 getattr(self.policy, "variant", "policy"), time.strftime("%H%M%S"))
            self._rec_dir = os.path.join(RECORD_DIR, name)
            os.makedirs(self._rec_dir, exist_ok=True)
        img = Image.fromarray(obs["rgb"]).resize((640, 480))
        d = ImageDraw.Draw(img)
        cmd = {1: "LEFT", 2: "RIGHT", 3: "STRAIGHT"}.get(obs["command"], "FOLLOW")
        text = "%s  |  %s  |  %.1f m/s  |  cmd %s  |  steer %+.2f  thr %.2f  brk %.0f" % (
            getattr(self.policy, "variant", ""), os.environ.get("PROJECT_CONDITION", ""),
            obs["speed"], cmd, steer, throttle, brake)
        d.rectangle([0, 0, 640, 22], fill=(0, 0, 0))
        d.text((6, 5), text, fill=(255, 255, 255))
        img.save(os.path.join(self._rec_dir, "%06d.jpg" % self.step), quality=85)

    def destroy(self):
        log = os.environ.get("PROJECT_LOG")
        if log and self._act_ms:
            stats = {"condition": os.environ.get("PROJECT_CONDITION"),
                     "variant": getattr(self.policy, "variant", None),
                     "steps": len(self._act_ms),
                     "policy_ms_mean": float(np.mean(self._act_ms)),
                     "policy_ms_p95": float(np.percentile(self._act_ms, 95)),
                     "agent_ms_mean": float(np.mean(self._step_ms)),
                     "postproc": POSTPROC,
                     "creep_events": self._n_creep,
                     "raw_brake_mean_when_stopped": (float(np.mean(self._raw_brake_stopped))
                                                     if self._raw_brake_stopped else None)}
            server_ms = getattr(self.policy, "server_ms", None)
            if server_ms:
                stats["server_policy_ms_mean"] = float(np.mean(server_ms))
            os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
            with open(log, "a") as f:
                f.write(json.dumps(stats) + "\n")
        if hasattr(self.policy, "close"):
            self.policy.close()
