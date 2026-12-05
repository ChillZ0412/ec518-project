"""Build the evaluation route files (eval/routes/*.xml) for the factorized OOD grid.

Source routes: carla_gym LeaderBoard Town01 / Town02 routes shipped with the course benchmark
(leaderboard/carla_gym/envs/scenario_descriptions/LeaderBoard/<town>/routes.xml). Each route is
cut to at most --max-m meters of waypoint polyline so one run takes a few minutes, and every
file gets an explicit <weather> tag: the leaderboard applies the route's weather, so it must
be pinned (the course validation route silently uses heavy rain).

    python eval/make_routes.py <benchmark>/leaderboard/carla_gym/envs/scenario_descriptions/LeaderBoard
"""
import argparse
import math
import os
import xml.etree.ElementTree as ET

WEATHER = {
    # CARLA 0.9.10 presets written out, so the route file fully defines the condition
    "clearnoon": dict(cloudiness=15, precipitation=0, precipitation_deposits=0, wind_intensity=0.35,
                      sun_azimuth_angle=0, sun_altitude_angle=75, wetness=0, fog_density=0),
    "hardrainnoon": dict(cloudiness=90, precipitation=60, precipitation_deposits=100, wind_intensity=1,
                         sun_azimuth_angle=90, sun_altitude_angle=75, wetness=0, fog_density=0),
    "night": dict(cloudiness=15, precipitation=0, precipitation_deposits=0, wind_intensity=0.35,
                  sun_azimuth_angle=0, sun_altitude_angle=-40, wetness=0, fog_density=0),
}

# name: (town, weather, background vehicles). One factor changes from "id" at a time.
CONDITIONS = {
    "id":      ("Town01", "clearnoon", 50),     # training distribution
    "town":    ("Town02", "clearnoon", 50),     # unseen town
    "weather": ("Town01", "hardrainnoon", 50),  # rain, puddles
    "time":    ("Town01", "night", 50),         # night, headlights on
    "traffic": ("Town01", "clearnoon", 120),    # dense traffic (leaderboard default for Town01)
}


def load_routes(path, n, max_m):
    routes = []
    for route in ET.parse(path).getroot().iter("route"):
        points = list(route.iter("waypoint"))
        kept, length = [points[0]], 0.0
        for a, b in zip(points, points[1:]):
            step = math.hypot(float(b.get("x")) - float(a.get("x")), float(b.get("y")) - float(a.get("y")))
            if length + step > max_m and len(kept) >= 3:
                break
            kept.append(b)
            length += step
        routes.append((kept, length))
        if len(routes) == n:
            break
    return routes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", help="folder with Town01/routes.xml and Town02/routes.xml")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "routes"))
    p.add_argument("--n", type=int, default=4, help="routes per condition")
    p.add_argument("--max-m", type=float, default=450.0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, (town, weather, _) in CONDITIONS.items():
        root = ET.Element("routes")
        for i, (points, length) in enumerate(load_routes(os.path.join(a.source, town, "routes.xml"), a.n, a.max_m)):
            r = ET.SubElement(root, "route", id=str(i), town=town)
            for w in points:
                ET.SubElement(r, "waypoint", {k: w.get(k) for k in ("pitch", "roll", "x", "y", "yaw", "z")})
            ET.SubElement(r, "weather", {k: str(v) for k, v in WEATHER[weather].items()}, id=weather)
            print(f"{name}: route {i} {town} {len(points)} waypoints ~{length:.0f} m")
        ET.indent(root) if hasattr(ET, "indent") else None
        ET.ElementTree(root).write(os.path.join(a.out, f"{name}.xml"), encoding="utf-8", xml_declaration=True)
    with open(os.path.join(a.out, "no_scenarios.json"), "w") as f:
        f.write('{\n\t"available_scenarios": [\n\t\t{\n\t\t}\n\t]\n}')  # same as the course file


if __name__ == "__main__":
    main()
