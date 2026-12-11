import atexit
import json
import math
import os
from typing import List
import numpy as np
import roar_py_interface
from LateralController import LatController
from SectionStats import SectionStats
from ThrottleController import ThrottleController
from WaypointLine import WaypointLine

useDebug = False
useDebugPrinting = False
debugData = {}
dbg_carLocations = []
dbg_wpsToFollow = []
dbg_str = []
dbg_str2 = []
dbg_steer = []


def _steer_sections():
    out = {}
    for part in os.environ.get("ROAR_STEER_SECTION", "").split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = float(v)
            except ValueError:
                pass
    return out


_STEER_SECTION = _steer_sections()

_NOSNAP = set()
for _p in os.environ.get("ROAR_NOSNAP", "0,9").split(","):
    if _p.strip().isdigit():
        _NOSNAP.add(int(_p))


def _int_sections(name):
    out = {}
    for part in os.environ.get(name, "").split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = int(float(v))
            except ValueError:
                pass
    return out


LOOKAHEAD_SCALE = float(os.environ.get("ROAR_LOOKAHEAD", 1.0))
AVG_SECTION = _int_sections("ROAR_AVG_SECTION")


def _float_sections(name):
    out = {}
    for part in os.environ.get(name, "").split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = float(v)
            except ValueError:
                pass
    return out


SHIFT_SECTION = _float_sections("ROAR_SHIFT_SECTION")


def _widen_primary_specs():
    out = []
    for part in os.environ.get("ROAR_WIDEN_PRIMARY", "2558:2594:-0.15,2582:2608:+0.22").split(","):
        bits = part.split(":")
        if len(bits) != 3:
            continue
        try:
            out.append((int(bits[0]), int(bits[1]), float(bits[2])))
        except ValueError:
            pass
    return out


def widen_waypoints(wps, specs):
    if not specs:
        return wps
    n = len(wps)
    locs = [np.array(w.location, dtype=float) for w in wps]
    out = [np.array(loc) for loc in locs]
    for start, end, amount in specs:
        span = end - start
        if span < 4:
            continue
        for k in range(span + 1):
            i = (start + k) % n
            tx = locs[(i + 1) % n][0] - locs[(i - 1) % n][0]
            ty = locs[(i + 1) % n][1] - locs[(i - 1) % n][1]
            norm = math.hypot(tx, ty)
            if norm < 1e-6:
                continue
            nx, ny = -ty / norm, tx / norm
            w = 0.5 * (1 - math.cos(2 * math.pi * k / span))
            out[i][0] += nx * amount * w
            out[i][1] += ny * amount * w
        print(f"WIDEN_PRIMARY {start}-{end} by {amount:+.2f} m")
    return [
        roar_py_interface.RoarPyWaypoint(out[i], wps[i].roll_pitch_yaw, wps[i].lane_width)
        for i in range(n)
    ]


WIDEN_PRIMARY = _widen_primary_specs()
LAUNCH_TICKS = int(float(os.environ.get("ROAR_LAUNCH_TICKS", 0)))
LAUNCH_THR = float(os.environ.get("ROAR_LAUNCH_THR", 1.0))
GEAR_DIV = float(os.environ.get("ROAR_GEAR_DIV", 60.0))
S3_BRAKE_SPD = float(os.environ.get("ROAR_S3_BRAKE_SPD", 162.0))
S3_SLOW_SPD = float(os.environ.get("ROAR_S3_SLOW_SPD", 160.0))
WP2381_SPD = float(os.environ.get("ROAR_WP2381_SPD", 257.0))

_LOOK_EDGES = (
    (90.0, 9.0, 11.0),
    (110.0, 11.0, 14.0),
    (130.0, 14.0, 18.0),
    (160.0, 18.0, 22.0),
    (180.0, 22.0, 26.0),
    (200.0, 26.0, 30.0),
    (250.0, 30.0, 35.0),
)
_S1_SPEED_KNOTS = np.array([80.0, 100.0, 120.0, 145.0, 170.0, 190.0, 225.0, 275.0])
_S1_DIST_KNOTS = np.array([9.0, 11.0, 14.0, 18.0, 22.0, 26.0, 30.0, 35.0]) * 2.04 * 0.995


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    w = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return w * w * (3.0 - 2.0 * w)


def dist_to_waypoint(location, waypoint: roar_py_interface.RoarPyWaypoint):
    return np.linalg.norm(location[:2] - waypoint.location[:2])


def filter_waypoints(
    location: np.ndarray,
    current_idx: int,
    waypoints: List[roar_py_interface.RoarPyWaypoint],
) -> int:
    for i in range(current_idx, len(waypoints) + current_idx):
        if dist_to_waypoint(location, waypoints[i % len(waypoints)]) < 3:
            return i % len(waypoints)
    min_dist = 1000
    min_ind = current_idx
    for i in range(0, 20):
        ind = (current_idx + i) % len(waypoints)
        d = dist_to_waypoint(location, waypoints[ind])
        if d < min_dist:
            min_dist = d
            min_ind = ind
    return min_ind


def findClosestIndex(location, waypoints: List[roar_py_interface.RoarPyWaypoint]):
    lowestDist = 100
    closestInd = 0
    for i in range(0, len(waypoints)):
        dist = dist_to_waypoint(location, waypoints[i % len(waypoints)])
        if dist < lowestDist:
            lowestDist = dist
            closestInd = i
    return closestInd % len(waypoints)


_SOLUTION = None


@atexit.register
def printRaceSummary():
    s = _SOLUTION
    if s is None or not getattr(s, "num_ticks", 0):
        return
    total = s.num_ticks * 0.05
    print("RACE  " + "=" * 58)
    print(f"RACE  FINAL: {total:.2f} s   top speed {s.best_speed:.1f} km/h")
    for i, t in enumerate(s.lap_times, 1):
        print(f"RACE    lap {i}: {t:7.2f} s")
    if len(s.lap_times) < 3:
        part = total - sum(s.lap_times)
        print(f"RACE    lap {len(s.lap_times)+1}: {part:7.2f} s (final lap)")
    print("RACE    reference 321.70 s  |  this code as given 321.25 s")
    print("RACE  " + "=" * 58)


@atexit.register
def saveDebugData():
    print("Saving...")
    fname = "\\debugData\\line.txt"
    os.makedirs(f"{os.path.dirname(__file__)}\\debugData", exist_ok=True)
    with open(f"{os.path.dirname(__file__)}{fname}", "w+") as outfile:
        outfile.write("\n--- Debug steer\n")
        for line in dbg_steer:
            outfile.write(f"{line}\n")
        outfile.write("\n--- Locatons\n")
        for line in dbg_carLocations:
            outfile.write(f"{line}\n")
        outfile.write("\n--- wpsToFollow\n")
        for line in dbg_wpsToFollow:
            outfile.write(f"{line}\n")
        outfile.write("\n--- Debug str\n")
        for line in dbg_str2:
            outfile.write(f"{line}\n")
        outfile.write("\n--- More Debug str\n")
        for line in dbg_str:
            outfile.write(f"{line}\n")
    print(f"Saved. {fname}")
    if useDebug:
        print("Saving debug data")
        jsonData = json.dumps(debugData, indent=4)
        with open(f"{os.path.dirname(__file__)}\\debugData\\debugData.json", "w+") as outfile:
            outfile.write(jsonData)
        print("Debug Data Saved")


class RoarCompetitionSolution:
    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle: roar_py_interface.RoarPyActor,
        camera_sensor: roar_py_interface.RoarPyCameraSensor = None,
        location_sensor: roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor: roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor: roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor: roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor: roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.camera_sensor = camera_sensor
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.occupancy_map_sensor = occupancy_map_sensor
        self.collision_sensor = collision_sensor
        self.lat_controller = LatController()
        self.throttle_controller = ThrottleController()
        self.section_stats = None
        self.section_indeces = []
        self.num_ticks = 0
        self.current_section = 0
        self.lapNum = 1
        self.previous_waypoint_to_follow = None
        self.max_radius = 10000
        self.previous_location = None
        self.total_dist = 0
        self.waypoint_line = WaypointLine()
        self.previous_brake = False
        self.s3_mult = 1
        self.lap_times = []
        self.lap_start_tick = 0
        self.best_speed = 0.0
        self._last_report_tick = 0
        self._wp_xyz = None
        self._line_xyz = None
        self._line_edges = None
        self._line_seg = None
        self._line_seg2 = None
        self._line_s = None
        self._line_len = 0.0
        global _SOLUTION
        _SOLUTION = self

    def _ensure_geometry_cache(self) -> None:
        if self._wp_xyz is None and self.maneuverable_waypoints:
            self._wp_xyz = np.asarray(
                [w.location for w in self.maneuverable_waypoints], dtype=float
            )
        if self._line_xyz is None:
            pts = np.asarray(self.waypoint_line.line_locations, dtype=float)
            self._line_xyz = pts
            self._line_edges = np.roll(pts[:, :2], -1, axis=0) - pts[:, :2]
            self._line_seg = np.maximum(np.linalg.norm(self._line_edges, axis=1), 1e-8)
            self._line_seg2 = self._line_seg * self._line_seg
            self._line_s = np.r_[0.0, np.cumsum(self._line_seg)]
            self._line_len = float(self._line_s[-1])

    def _continuous_wp_index(self, location: np.ndarray) -> float:
        n = len(self._wp_xyz)
        idx = self.current_waypoint_idx
        best_d2 = 1e18
        best_u = float(idx)
        px = float(location[0])
        py = float(location[1])
        for k in range(-3, 4):
            j = (idx + k) % n
            j_next = (j + 1) % n
            ax = float(self._wp_xyz[j, 0])
            ay = float(self._wp_xyz[j, 1])
            cx = float(self._wp_xyz[j_next, 0]) - ax
            cy = float(self._wp_xyz[j_next, 1]) - ay
            c2 = cx * cx + cy * cy
            f = 0.0 if c2 < 1e-8 else min(1.0, max(0.0, ((px - ax) * cx + (py - ay) * cy) / c2))
            dx = px - (ax + f * cx)
            dy = py - (ay + f * cy)
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_u = (idx + k) + f
        return best_u % n

    def _wp_at_frac(self, u: float) -> np.ndarray:
        n = len(self._wp_xyz)
        u = u % n
        i0 = int(math.floor(u)) % n
        f = u - math.floor(u)
        i1 = (i0 + 1) % n
        return self._wp_xyz[i0] + f * (self._wp_xyz[i1] - self._wp_xyz[i0])

    def _project_line_station(self, xy: np.ndarray) -> float:
        rel = xy[:2] - self._line_xyz[:, :2]
        t = np.clip(np.einsum("ij,ij->i", rel, self._line_edges) / self._line_seg2, 0.0, 1.0)
        err = rel - t[:, None] * self._line_edges
        j = int(np.argmin(np.einsum("ij,ij->i", err, err)))
        return float(self._line_s[j] + t[j] * self._line_seg[j])

    def _line_at_station(self, station: float) -> np.ndarray:
        s = station % self._line_len
        j = int(np.searchsorted(self._line_s, s, side="right")) - 1
        j = max(0, min(len(self._line_xyz) - 1, j))
        t = (s - self._line_s[j]) / self._line_seg[j]
        j_next = (j + 1) % len(self._line_xyz)
        return self._line_xyz[j] + t * (self._line_xyz[j_next] - self._line_xyz[j])

    async def initialize(self) -> None:
        self.maneuverable_waypoints = roar_py_interface.RoarPyWaypoint.load_waypoint_list(
            np.load(f"{os.path.dirname(__file__)}\\waypoints\\waypointsPrimary.npz")
        )[35:]
        self.maneuverable_waypoints = widen_waypoints(self.maneuverable_waypoints, WIDEN_PRIMARY)
        self.section_stats = SectionStats(
            self.maneuverable_waypoints, self.location_sensor, self.velocity_sensor
        )
        self.section_indeces = [2611, 322, 557, 739, 1158, 1317, 1516, 1881, 1944, 2359]
        print(f"True total length: {len(self.maneuverable_waypoints) * 3}")
        print(f"1 lap length: {len(self.maneuverable_waypoints)}")
        print(f"Section indexes: {self.section_indeces}")
        print("\nLap 1\n")
        vehicle_location = self.location_sensor.get_last_gym_observation()
        self.current_waypoint_idx = 0
        self.current_waypoint_idx = filter_waypoints(
            vehicle_location, self.current_waypoint_idx, self.maneuverable_waypoints
        )
        self.previous_location = vehicle_location
        self._ensure_geometry_cache()

    async def step(self) -> None:
        self.num_ticks += 1
        self.section_stats.step()
        self._ensure_geometry_cache()

        vehicle_location = self.location_sensor.get_last_gym_observation()
        vehicle_rotation = self.rpy_sensor.get_last_gym_observation()
        vehicle_velocity = self.velocity_sensor.get_last_gym_observation()
        vehicle_velocity_norm = np.linalg.norm(vehicle_velocity)
        current_speed_kmh = vehicle_velocity_norm * 3.6

        self.current_waypoint_idx = filter_waypoints(
            vehicle_location, self.current_waypoint_idx, self.maneuverable_waypoints
        )

        for i, section_ind in enumerate(self.section_indeces):
            if abs(self.current_waypoint_idx - section_ind) <= 2 and i != self.current_section:
                self.current_section = i
                if self.current_section == 0 and self.lapNum != 3:
                    self.lapNum += 1
                    lap_s = (self.num_ticks - self.lap_start_tick) * 0.05
                    self.lap_times.append(lap_s)
                    self.lap_start_tick = self.num_ticks
                    print(
                        f"RACE  >>> LAP {len(self.lap_times)} COMPLETE: "
                        f"{lap_s:7.2f} s   (total {self.num_ticks*0.05:7.2f} s)"
                        f"   top speed {self.best_speed:.1f} km/h"
                    )

        self.best_speed = max(self.best_speed, current_speed_kmh)
        if self.num_ticks - self._last_report_tick >= 20:
            self._last_report_tick = self.num_ticks
            total = self.num_ticks * 0.05
            lap_t = (self.num_ticks - self.lap_start_tick) * 0.05
            bar = "#" * int(current_speed_kmh / 10)
            print(
                f"RACE  lap {self.lapNum}  {lap_t:6.2f}s | total {total:7.2f}s"
                f" | sec {self.current_section} | {current_speed_kmh:6.1f} km/h {bar}"
            )

        nextWaypointIndex = self.get_lookahead_index(current_speed_kmh)
        u_car = self._continuous_wp_index(vehicle_location)
        waypoint_to_follow = self.next_waypoint_smooth(current_speed_kmh, vehicle_location, u_car)
        waypoint_to_follow_location = waypoint_to_follow.location
        snap_to_line_location = self.waypoint_line.get_next_waypoint_location(
            waypoint_to_follow.location
        )
        if self.current_section not in _NOSNAP:
            waypoint_to_follow_location = snap_to_line_location

        slip_gain = 0.0
        if self.current_section == 9 and 2584 < self.current_waypoint_idx < 2607:
            phase = math.pi * (self.current_waypoint_idx - 2584) / 23.0
            slip_gain = 0.07 * math.sin(phase) ** 2
        prev_locs = self.throttle_controller.prev_locations
        eff_rotation = self.lat_controller.adjust_yaw(
            vehicle_rotation,
            vehicle_location,
            prev_locs[0] if prev_locs else None,
            slip_gain,
        )

        steer_control, steer_debug = self.lat_controller.run(
            vehicle_location, eff_rotation, waypoint_to_follow_location, self.current_waypoint_idx
        )

        waypoints_for_throttle = (self.maneuverable_waypoints * 2)[
            nextWaypointIndex : nextWaypointIndex + 300
        ]
        num_points_before_lookahead = 9
        wp_len = len(self.maneuverable_waypoints)
        wp_ind_for_throttle = ((nextWaypointIndex + wp_len) - num_points_before_lookahead) % wp_len
        additional_waypoints = (self.maneuverable_waypoints * 2)[
            wp_ind_for_throttle : wp_ind_for_throttle + 300
        ]
        throttle, brake, gear, speed_data, throttle_debug_str = self.throttle_controller.run(
            waypoints_for_throttle,
            vehicle_location,
            current_speed_kmh,
            self.current_section,
            additional_waypoints,
        )

        steerMultiplier = round((current_speed_kmh + 0.001) / 120, 3)

        if self.current_waypoint_idx in [800, 801]:
            self.s3_mult = 0.85
            if current_speed_kmh >= S3_BRAKE_SPD:
                self.s3_mult = 0.95
                if not self.previous_brake:
                    throttle = 0
                    brake = 1
                    self.previous_brake = True
            if current_speed_kmh < S3_SLOW_SPD:
                self.s3_mult = 0.75
            print(f"spd {current_speed_kmh} mult{self.s3_mult} sec={self.current_section}")
        if self.current_waypoint_idx in [802, 803, 804]:
            self.previous_brake = False

        if self.current_section == 2:
            steerMultiplier *= 1.2
        if self.current_section in [3]:
            if self.current_waypoint_idx < 813:
                steerMultiplier *= self.s3_mult
            elif u_car < 841.0:
                steerMultiplier *= 1.45
            elif u_car <= 848.0:
                w = _smoothstep(841.0, 848.0, u_car)
                steerMultiplier *= (1.0 - w) * 1.45 + w * 1.0
            else:
                steerMultiplier *= 1.0
                self.s3_mult = 1

        if self.current_section == 4:
            steerMultiplier = min(1.45, steerMultiplier * 1.65)
        if self.current_section == 5:
            steerMultiplier *= 1.1
        if self.current_section in [6]:
            steerMultiplier = np.clip(steerMultiplier * 3.2, 3.1, 7)
        if self.current_section == 7:
            steerMultiplier *= 1.75

        if self.current_section == 9:
            if u_car < 2577.0:
                steerMultiplier = max(steerMultiplier, 1.5)
            elif u_car <= 2583.0:
                w = _smoothstep(2577.0, 2583.0, u_car)
                steerMultiplier = max(steerMultiplier, 1.5 + 0.25 * w)
            else:
                steerMultiplier = max(steerMultiplier, 1.75)

        if self.current_section in _STEER_SECTION:
            steerMultiplier *= _STEER_SECTION[self.current_section]

        steer_value = np.clip(steer_control * steerMultiplier, -1, 1)
        if 820 < self.current_waypoint_idx < 837:
            steer_value = np.clip(steer_control * steerMultiplier, -0.007, 1)
        if self.current_waypoint_idx in [2381, 2382] and current_speed_kmh > WP2381_SPD:
            if not self.previous_brake:
                throttle = 0
                brake = 1
                self.previous_brake = True
        if self.current_waypoint_idx in [2383, 2384, 2385]:
            self.previous_brake = False

        if LAUNCH_TICKS and self.num_ticks <= LAUNCH_TICKS:
            throttle = min(throttle, LAUNCH_THR)

        control = {
            "throttle": np.clip(throttle, 0, 1),
            "steer": steer_value,
            "brake": np.clip(brake, 0, 1),
            "hand_brake": 0,
            "reverse": 0,
            "target_gear": gear,
        }

        if useDebug:
            dbg_carLocations.append(f"{vehicle_location[0]}, {vehicle_location[1]}")
            dbg_wpsToFollow.append(
                f"{waypoint_to_follow_location[0]}, {waypoint_to_follow_location[1]}"
            )
            self.total_dist += np.linalg.norm(vehicle_location - self.previous_location)
            self.previous_location = vehicle_location
            s = f"{self.total_dist:.0f}, {current_speed_kmh:.0f}, {speed_data.recommended_speed_now:.0f}, {speed_data.name}, {brake*10:.2f}"
            dbg_str.append(s)
            wp_ind = (self.lapNum - 1) * 3000 + self.current_waypoint_idx
            s = f"{wp_ind:.0f}, {current_speed_kmh:.0f}, {speed_data.recommended_speed_now:.0f}, {speed_data.name}, {brake*10:.2f}"
            dbg_steer.append(s)
            wpl = waypoint_to_follow_location
            d = np.linalg.norm(waypoint_to_follow.location - vehicle_location)
            s = (
                f"d {self.total_dist:.0f} t {self.num_ticks} ind {self.current_waypoint_idx} "
                f"sp {current_speed_kmh:.2f} rec {speed_data.recommended_speed_now:.1f} "
                f"dif {(current_speed_kmh - speed_data.recommended_speed_now):.1f} "
                f"r={speed_data.r:.0f}: {throttle_debug_str}, t {control['throttle']:.3f} "
                f"br {control['brake']:.3f} st: {control['steer']:.10f}, {steer_control:.6f}, "
                f"{steerMultiplier:.6f} trgt wp:ind {nextWaypointIndex} "
                f"{nextWaypointIndex - self.current_waypoint_idx} {d:.1f} "
                f"loc: ({vehicle_location[0]:.2f}, {vehicle_location[1]:.2f}) "
                f"wp({wpl[0]:.1f}, {wpl[1]:.1f}) {steer_debug} section {self.current_section}"
            )
            dbg_str2.append(s)
            debugData[self.num_ticks] = {
                "loc": [
                    round(vehicle_location[0].item(), 3),
                    round(vehicle_location[1].item(), 3),
                ],
                "throttle": round(float(control["throttle"]), 3),
                "brake": round(float(control["brake"]), 3),
                "steer": round(float(control["steer"]), 10),
                "speed": round(current_speed_kmh, 3),
                "lap": self.lapNum,
            }

        await self.vehicle.apply_action(control)
        return control

    def get_lookahead_value(self, speed):
        speed_to_lookahead_dict = {
            90: 9,
            110: 11,
            130: 14,
            160: 18,
            180: 22,
            200: 26,
            250: 30,
            300: 35,
        }
        for speed_upper_bound, num_points in speed_to_lookahead_dict.items():
            if speed < speed_upper_bound:
                return max(1, int(round(num_points * LOOKAHEAD_SCALE)))
        return max(1, int(round(8 * LOOKAHEAD_SCALE)))

    def get_lookahead_index(self, speed):
        num_waypoints = self.get_lookahead_value(speed)
        return (self.current_waypoint_idx + num_waypoints) % len(self.maneuverable_waypoints)

    def get_smooth_lookahead_value(self, speed: float) -> float:
        hw = 6.0
        val = 35.0
        if speed < _LOOK_EDGES[0][0] - hw:
            val = 9.0
        else:
            for th, lo_v, hi_v in _LOOK_EDGES:
                if speed < th - hw:
                    val = lo_v
                    break
                if speed <= th + hw:
                    f = _smoothstep(th - hw, th + hw, speed)
                    val = lo_v + f * (hi_v - lo_v)
                    break
        return max(1.0, val * LOOKAHEAD_SCALE)

    def next_waypoint_smooth(
        self, current_speed: float, vehicle_location: np.ndarray, u_car: float = None
    ):
        if u_car is None:
            u_car = self._continuous_wp_index(vehicle_location)
        if self.current_section == 0 and (
            self.current_waypoint_idx >= 2609 or self.current_waypoint_idx <= 25
        ):
            distance = float(np.clip(0.28 * current_speed, 22.0, 70.0))
            location = self._line_at_station(
                self._project_line_station(vehicle_location) + distance
            )
            return self.new_RoarPyWaypoint(location)
        if self.current_section == 3:
            distance = float(np.clip(0.25 * current_speed, 44.0, 70.0))
            location, _ = self.waypoint_line.get_lookahead_location(vehicle_location, distance)
            return self.new_RoarPyWaypoint(location)
        if self.current_section == 5:
            distance = float(np.clip(0.25 * current_speed, 30.0, 70.0))
            location, _ = self.waypoint_line.get_lookahead_location(vehicle_location, distance)
            return self.new_RoarPyWaypoint(location)
        if self.current_section in [6]:
            distance = float(np.clip(0.28 * current_speed, 30.0, 70.0))
            location, _ = self.waypoint_line.get_lookahead_location(vehicle_location, distance)
            return self.new_RoarPyWaypoint(location)
        if self.current_section in [7]:
            distance = float(np.clip(0.25 * current_speed, 30.0, 70.0))
            location, _ = self.waypoint_line.get_lookahead_location(vehicle_location, distance)
            return self.new_RoarPyWaypoint(location)
        if current_speed > 70 and current_speed < 300:
            return self.average_point(current_speed, u_car)
        new_waypoint_index = self.get_lookahead_index(current_speed)
        return self.maneuverable_waypoints[new_waypoint_index]

    def new_RoarPyWaypoint(self, location):
        return roar_py_interface.RoarPyWaypoint(
            location, roll_pitch_yaw=np.ndarray([0, 0, 0]), lane_width=12.0
        )

    def average_point(self, current_speed: float, u_car: float = None):
        lookahead_value = self.get_smooth_lookahead_value(current_speed)
        if self.current_section == 9:
            if u_car is None:
                u_car = float(self.current_waypoint_idx)
            w_l = _smoothstep(2588.0, 2598.0, u_car)
            w_b = _smoothstep(2574.0, 2582.0, u_car)
            bias = (1.0 - w_b) * (-0.55) + w_b * (-0.38)
            center_u = u_car + bias + (lookahead_value - 1.0 * w_l)
            num_points = float(AVG_SECTION.get(9, 0))
            if num_points > 3:
                k_cnt = max(4, int(round(num_points)))
                half = num_points / 2.0
                pts = np.array(
                    [
                        self._wp_at_frac(center_u - half + (k + 0.5) * num_points / k_cnt)
                        for k in range(k_cnt)
                    ]
                )
                new_location = pts.mean(axis=0)
            else:
                new_location = self._wp_at_frac(center_u)
            return roar_py_interface.RoarPyWaypoint(
                location=new_location,
                roll_pitch_yaw=np.ndarray([0, 0, 0]),
                lane_width=0.0,
            )

        next_waypoint_index = self.get_lookahead_index(current_speed)
        lookahead_value = self.get_lookahead_value(current_speed)
        num_points = lookahead_value * 2
        if self.current_section == 0:
            num_points = round(lookahead_value * 1.5)
        if self.current_section == 3:
            next_waypoint_index = (self.current_waypoint_idx + 22) % len(self.maneuverable_waypoints)
            num_points = 35
        if self.current_section == 4:
            num_points = lookahead_value + 5
            next_waypoint_index = (self.current_waypoint_idx + 24) % len(self.maneuverable_waypoints)
        if self.current_section == 5:
            num_points = lookahead_value
        if self.current_section == 6:
            num_points = lookahead_value
            next_waypoint_index = (self.current_waypoint_idx + 28) % len(self.maneuverable_waypoints)
        if self.current_section == 7:
            num_points = round(lookahead_value * 1.25)
        if self.current_section in AVG_SECTION:
            num_points = AVG_SECTION[self.current_section]
        n_wps = len(self.maneuverable_waypoints)
        start_index_for_avg = (next_waypoint_index - (num_points // 2)) % n_wps
        next_waypoint = self.maneuverable_waypoints[next_waypoint_index]
        next_location = next_waypoint.location
        sample_points = [(start_index_for_avg + i) % n_wps for i in range(0, num_points)]
        if num_points > 3:
            new_location = np.mean(
                [self.maneuverable_waypoints[i].location for i in sample_points], axis=0
            )
            shift_distance = np.linalg.norm(next_location - new_location)
            max_shift_distance = SHIFT_SECTION.get(self.current_section, 2.0)
            if self.current_section == 1 and 1 not in SHIFT_SECTION:
                max_shift_distance = 0.2
            if shift_distance > max_shift_distance:
                uv = (new_location - next_location) / shift_distance
                new_location = next_location + uv * max_shift_distance
            return roar_py_interface.RoarPyWaypoint(
                location=new_location,
                roll_pitch_yaw=np.ndarray([0, 0, 0]),
                lane_width=0.0,
            )
        return self.maneuverable_waypoints[next_waypoint_index]
