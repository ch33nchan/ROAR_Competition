import numpy as np
import os
import csv
import math
from collections import deque
from typing import List, Tuple
from SpeedData import SpeedData
import roar_py_interface


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_sections(name):
    out = {}
    for part in os.environ.get(name, "").split(","):
        if ":" in part:
            k, _, v = part.partition(":")
            try:
                out[int(k.strip())] = float(v)
            except ValueError:
                pass
    return out


MU_SCALE = _env_float("ROAR_MU_SCALE", 1.0)
MU_SECTION = _env_sections("ROAR_MU_SECTION")
BRAKE_K = _env_float("ROAR_BRAKE_K", 825.0)

LIGHT_BRAKE = _env_float("ROAR_LIGHT_BRAKE", 0.6)
SPEED_CHG = _env_float("ROAR_SPEED_CHG", 2.4)
BRAKE_CAP = _env_float("ROAR_BRAKE_CAP", 8.0)
BRAKE_DIV = _env_float("ROAR_BRAKE_DIV", 3.0)
EARLY_THR = _env_float("ROAR_EARLY_THR", 2.5)


def distance_p_to_p(
    p1: roar_py_interface.RoarPyWaypoint, p2: roar_py_interface.RoarPyWaypoint
):
    return np.linalg.norm(p2.location[:2] - p1.location[:2])

def new_location_index(vehicle_location, current_idx, locations) -> int:
    for i in range(current_idx, len(locations) + current_idx):
        ind = i % len(locations)
        if np.linalg.norm(vehicle_location[:2] - locations[ind][:2]) < 3:
            return ind
    min_dist = 1000
    min_ind = current_idx
    for i in range(0, 20):
        ind = (current_idx + i) % len(locations)
        d = np.linalg.norm(vehicle_location[:2] - locations[ind][:2])
        if d < min_dist:
            min_dist = d
            min_ind = ind
    return min_ind


PEDAL_EXPONENT = 1 / 0.38
BRAKE_DECEL = 18.0
EXIT_DISTANCE = 60.0
DT = 0.05


class BrakeZone:
    def __init__(self, anchor, entry_kmh, pulses):
        self.anchor = anchor
        self.entry_speed = entry_kmh / 3.6
        self.pulses = [(gap, kmh / 3.6) for gap, kmh in pulses]
        self.reset()

    def reset(self):
        self.index = 0
        self.braking = False
        self.previous_gap = math.inf
        self.previous_speed = 0.0
        self.passed = False

    def step(self, location, current_speed):
        speed = current_speed / 3.6
        gap = math.hypot(location[0] - self.anchor[0], location[1] - self.anchor[1])
        step = max(speed * DT, 0.1)
        drop = min(1.0, max(0.1, self.previous_speed - speed))
        self.passed = self.passed or gap > self.previous_gap
        self.previous_gap = gap
        self.previous_speed = speed
        if gap > self.pulses[0][0] + EXIT_DISTANCE or (self.passed and gap > EXIT_DISTANCE):
            return None
        if self.index == len(self.pulses):
            return 0.0
        start_gap, release_speed = self.pulses[self.index]
        if self.braking:
            demand = min(1.0, max(0.0, (speed - release_speed) / drop))
            if demand < 1:
                self.index += 1
                self.braking = False
        else:
            if self.index == 0:
                start_gap += speed * (speed - self.entry_speed) / BRAKE_DECEL
            demand = min(1.0, max(0.0, (start_gap - gap + step) / step))
            self.braking = demand > 0
        return demand ** PEDAL_EXPONENT


def build_brake_zones():
    enabled = [part.strip() for part in os.environ.get("ROAR_BRAKE_ZONES", "2,3,4").split(",")]
    zones = {
        1: BrakeZone((338.79, 928.09), 246.0, ((130.2, 206.6), (58.0, 152.0))),
        2: BrakeZone((705.93, 1068.71), 188.5, ((59.2, 184.4),)),
        3: BrakeZone((757.90, 730.37), 186.0, ((73.0, 182.0),)),
        4: BrakeZone((-8.51, 95.18), 255.2, ((134.0, 220.3), (70.0, 186.5))),
        6: BrakeZone((-151.2, -1040.86), 256.4, ((138.0, 220.0),)),
    }
    return {section: zone for section, zone in zones.items() if str(section) in enabled}


class ThrottleController:
    display_debug = False
    debug_strings = deque(maxlen=1000)

    def __init__(self):
        self.max_radius = 10000
        self.max_speed = 300
        self.intended_distance_increment = [15] * 13
        self.dist_index = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        self.intended_target_distance = [0, 30, 60, 90, 120, 140, 170]
        self.target_distance = [0, 30, 60, 90, 120, 150, 180]
        self.close_index = 0
        self.mid_index = 1
        self.far_index = 2
        self.tick_counter = 0
        self.previous_speed = 1.0
        self.brake_ticks = 0
        self.prev_brake = deque([0]*20, maxlen=20)
        self.prev_throttle = deque([0]*20, maxlen=20)
        self.prev_locations = deque(maxlen=20)
        self.current_location_idx = 0
        self.brake_zones = build_brake_zones()
        self.active_section = -1
        self.location_and_radius = self.load_location_and_radius_data(
            f"{os.path.dirname(__file__)}\\waypoints\\location_with_radius")


    def run(
        self, waypoints, current_location, current_speed, current_section, additional_waypoints
    ) -> Tuple[float, float, int]:
        self.tick_counter += 1
        self.current_location_idx = new_location_index(
            current_location, self.current_location_idx, self.location_and_radius)

        if current_section in [3]:
            throttle, brake, speed_data, debug_str = self.get_throttle_and_brake_2(
                current_location, current_speed, current_section, additional_waypoints)
        else:
           throttle, brake, speed_data, debug_str = self.get_throttle_and_brake(
                current_location, current_speed, current_section, waypoints)

        gear = max(1, int(current_speed / _env_float("ROAR_GEAR_DIV", 60.0)))
        if throttle < 0:
            gear = -1


        self.prev_locations.appendleft(current_location)
        self.previous_speed = current_speed

        br_count = self.num_ticks_with_brake_on()
        speed_excess = current_speed - speed_data.recommended_speed_now
        if current_section == 3:
            if 0 < self.brake_ticks and self.brake_ticks < 5 and speed_excess < 8 and br_count > 5:
                throttle = 0.2
        elif current_section == 4:
            if 0 < self.brake_ticks and self.brake_ticks < 5 and speed_excess < 8 and br_count > 4:
                prev_throttle = max(0.3, self.prev_throttle[0])
                throttle = prev_throttle + 0.03
        elif current_section == 6:
            if 0 < self.brake_ticks and self.brake_ticks < 3 and speed_excess < 8 and br_count > 5:
                throttle = 0.3
        elif current_section == 9 and current_speed < 150:
            if 0 < self.brake_ticks and self.brake_ticks < 8 and speed_excess < 20 and br_count > 5:
                prev_throttle = max(0.3, self.prev_throttle[0])
                throttle = prev_throttle + 0.06
        elif 0 < self.brake_ticks and self.brake_ticks < 5 and speed_excess < 8 and br_count > 5:
            prev_throttle = max(0.3, self.prev_throttle[0])
            throttle = prev_throttle + 0.03

        if self.brake_ticks > 0 and brake > 0:
            self.brake_ticks -= 1

        self.prev_throttle.appendleft(throttle)
        self.prev_brake.appendleft(brake)
        if current_section != self.active_section:
            self.active_section = current_section
            if current_section in self.brake_zones:
                self.brake_zones[current_section].reset()
        zone = self.brake_zones.get(current_section)
        planned_brake = zone.step(current_location, current_speed) if zone else None
        if planned_brake is not None:
            throttle, brake = float(planned_brake == 0), planned_brake

        return throttle, brake, gear, speed_data, debug_str

    def num_ticks_with_brake_on(self):
        count = 0
        for b in self.prev_brake:
            if b > 0:
                count += 1
            else:
                return count
        return count

    def get_throttle_and_brake(
        self, current_location, current_speed, current_section, waypoints
    ):

        nextWaypoint = self.get_next_interesting_waypoints(current_location, waypoints)
        r1 = self.get_radius(nextWaypoint[self.close_index : self.close_index + 3])
        r2 = self.get_radius(nextWaypoint[self.mid_index : self.mid_index + 3])
        r3 = self.get_radius(nextWaypoint[self.far_index : self.far_index + 3])

        target_speed1 = self.get_target_speed(r1, current_section)
        target_speed2 = self.get_target_speed(r2, current_section)
        target_speed3 = self.get_target_speed(r3, current_section)

        close_distance = self.target_distance[self.close_index] + 3
        mid_distance = self.target_distance[self.mid_index]
        far_distance = self.target_distance[self.far_index]
        speed_data = []
        speed_data.append(
            self.speed_for_turn(1, r1, close_distance, target_speed1, current_speed)
        )
        speed_data.append(
            self.speed_for_turn(2, r2, mid_distance, target_speed2, current_speed)
        )
        speed_data.append(
            self.speed_for_turn(3, r3, far_distance, target_speed3, current_speed)
        )

        if current_speed > 100:
            if current_section != 9:
                r4 = self.get_radius(
                    [
                        nextWaypoint[self.mid_index],
                        nextWaypoint[self.mid_index + 2],
                        nextWaypoint[self.mid_index + 4],
                    ]
                )
                target_speed4 = self.get_target_speed(r4, current_section)
                speed_data.append(
                    self.speed_for_turn(4, r4, close_distance, target_speed4, current_speed)
                )

            r5 = self.get_radius(
                [
                    nextWaypoint[self.close_index],
                    nextWaypoint[self.close_index + 3],
                    nextWaypoint[self.close_index + 6],
                ]
            )
            target_speed5 = self.get_target_speed(r5, current_section)
            speed_data.append(
                self.speed_for_turn(5, r5, close_distance, target_speed5, current_speed)
            )

        update = self.select_speed(speed_data)

        self.print_speed(
            " -- SPEED: ",
            speed_data[0].recommended_speed_now,
            speed_data[1].recommended_speed_now,
            speed_data[2].recommended_speed_now,
            (0 if len(speed_data) < 4 else speed_data[3].recommended_speed_now),
            current_speed,
        )

        throttle, brake = self.speed_data_to_throttle_and_brake(update)
        self.dprint("--- throt " + str(throttle) + " brake " + str(brake) + "---")
        debug_str = ""
        for i, sd in enumerate(speed_data):
            debug_str += f"R{i}={speed_data[i].r:.0f} "

        return throttle, brake, update, debug_str

    def speed_data_to_throttle_and_brake(self, speed_data: SpeedData):


        percent_of_max = speed_data.current_speed / speed_data.recommended_speed_now
        avg_speed_change_per_tick = SPEED_CHG
        percent_change_per_tick = 0.075
        true_percent_change_per_tick = round(
            avg_speed_change_per_tick / (speed_data.current_speed + 0.001), 5
        )
        speed_up_threshold = 0.9
        throttle_decrease_multiple = 0.7
        throttle_increase_multiple = 1.25
        brake_threshold_multiplier = 1.0
        percent_speed_change = (speed_data.current_speed - self.previous_speed) / (
            self.previous_speed + 0.0001
        )
        speed_change = round(speed_data.current_speed - self.previous_speed, 3)

        if percent_of_max > 1:

            if percent_of_max > 1 + (
                brake_threshold_multiplier * true_percent_change_per_tick
            ):
                if self.brake_ticks > 0:
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: counter "
                        + str(self.brake_ticks)
                    )
                    return -1, 1

                if self.brake_ticks <= 0 and speed_change < EARLY_THR:
                    self.brake_ticks = round((speed_data.current_speed - speed_data.recommended_speed_now) / BRAKE_DIV)
                    self.brake_ticks = min(int(BRAKE_CAP), self.brake_ticks)
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: initiate counter "
                        + str(self.brake_ticks)
                    )
                    return -1, 1

                else:
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: throttle early1: sp_ch="
                        + str(percent_speed_change)
                    )
                    self.brake_ticks = 0
                    return 1, 0
            else:
                if speed_change >= EARLY_THR:
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: throttle early2: sp_ch="
                        + str(percent_speed_change)
                    )
                    self.brake_ticks = 0
                    return 1, 0

                throttle_to_maintain = self.get_throttle_to_maintain_speed(
                    speed_data.current_speed
                )

                if percent_of_max > 1.02 or percent_speed_change > (
                    -true_percent_change_per_tick / 2
                ):
                    self.dprint(
                        "tb: tick "
                        + str(self.tick_counter)
                        + " brake: throttle down: sp_ch="
                        + str(percent_speed_change)
                    )
                    return (1, LIGHT_BRAKE)
                else:
                    return (1, 0.1)
        else:
            self.brake_ticks = 0
            if speed_change >= EARLY_THR:
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle: full speed drop: sp_ch="
                    + str(percent_speed_change)
                )
                return 1, 0
            if percent_of_max < speed_up_threshold:
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle full: p_max="
                    + str(percent_of_max)
                )
                return 1, 0
            throttle_to_maintain = self.get_throttle_to_maintain_speed(
                speed_data.current_speed
            )
            if percent_of_max < 0.98 or true_percent_change_per_tick < -0.01:
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle up: sp_ch="
                    + str(percent_speed_change)
                )
                return throttle_to_maintain * throttle_increase_multiple, 0
            else:
                self.dprint(
                    "tb: tick "
                    + str(self.tick_counter)
                    + " throttle maintain: sp_ch="
                    + str(percent_speed_change)
                )
                return throttle_to_maintain, 0

    def isSpeedDroppingFast(self, percent_change_per_tick: float, current_speed):
        percent_speed_change = (current_speed - self.previous_speed) / (
            self.previous_speed + 0.0001
        )
        return percent_speed_change < (-percent_change_per_tick / 2)

    def select_speed(self, speed_data: List[SpeedData]):
        min_speed = 1000
        index_of_min_speed = -1
        for i, sd in enumerate(speed_data):
            if sd.recommended_speed_now < min_speed:
                min_speed = sd.recommended_speed_now
                index_of_min_speed = i

        if index_of_min_speed != -1:
            return speed_data[index_of_min_speed]
        else:
            return speed_data[0]

    def get_throttle_to_maintain_speed(self, current_speed: float):
        throttle = 0.75 + current_speed / 500
        return throttle

    def speed_for_turn(
        self, name, r, distance: float, target_speed: float, current_speed: float
    ):

        d = (1 / 675) * (target_speed**2) + distance
        max_speed = math.sqrt(BRAKE_K * d)
        return SpeedData(distance, current_speed, target_speed, max_speed, name, r)

    def get_next_interesting_waypoints(self, current_location, more_waypoints):

        points = []
        dist = []
        start = roar_py_interface.RoarPyWaypoint(
            current_location, np.ndarray([0, 0, 0]), 0.0
        )
        points.append(start)
        self.target_distance[0] = 0
        curr_dist = 0
        num_points = 0
        for p in more_waypoints:
            end = p
            num_points += 1
            curr_dist += distance_p_to_p(start, end)
            if curr_dist > self.intended_target_distance[len(points)]:
                self.target_distance[len(points)] = curr_dist
                points.append(end)
                dist.append(curr_dist)
            start = end
            if len(points) >= len(self.intended_target_distance):
                break

        self.dprint("wp dist " + str(dist))
        return points

    def get_radius(self, wp: List[roar_py_interface.RoarPyWaypoint]):

        point1 = (wp[0].location[0], wp[0].location[1])
        point2 = (wp[1].location[0], wp[1].location[1])
        point3 = (wp[2].location[0], wp[2].location[1])

        return self.get_radius_from_points(point1, point2, point3)

    def get_radius_from_points(self, point1, point2, point3):
        len_side_1 = round(math.dist(point1, point2), 3)
        len_side_2 = round(math.dist(point2, point3), 3)
        len_side_3 = round(math.dist(point1, point3), 3)

        small_num = 2

        if len_side_1 < small_num or len_side_2 < small_num or len_side_3 < small_num:
            return self.max_radius

        sp = (len_side_1 + len_side_2 + len_side_3) / 2

        area_squared = sp * (sp - len_side_1) * (sp - len_side_2) * (sp - len_side_3)
        if area_squared < small_num:
            return self.max_radius

        radius = (len_side_1 * len_side_2 * len_side_3) / (4 * math.sqrt(area_squared))

        return radius

    def get_radius_from_locations(self, loc1, loc2, loc3):
        point1 = (loc1[0], loc1[1])
        point2 = (loc2[0], loc2[1])
        point3 = (loc3[0], loc3[1])
        return self.get_radius_from_points(point1, point2, point3)

    def get_target_speed(self, radius: float, current_section: int):

        mu = 2.75

        if radius >= self.max_radius:
            return self.max_speed

        if current_section == 0:
            mu = 3.05
        if current_section == 1:
            mu = 2.97
        if current_section == 2:
            mu = 3.38
        if current_section == 3:
            mu = 3.36
        if current_section == 4:
            mu = 3.14
        if current_section == 5:
            mu = 2.98
        if current_section == 6:
            mu = 3.3
        if current_section == 7:
            mu = 2.85
        if current_section == 8:
            mu = 2.98
        if current_section == 9:
            mu = 2.1

        mu *= MU_SCALE
        if current_section in MU_SECTION:
            mu = MU_SECTION[current_section]

        target_speed = math.sqrt(mu * 9.81 * radius) * 3.6

        return max(
            20, min(target_speed, self.max_speed)
        )

    def print_speed(
        self, text: str, s1: float, s2: float, s3: float, s4: float, curr_s: float
    ):
        self.dprint(
            text
            + " s1= "
            + str(round(s1, 2))
            + " s2= "
            + str(round(s2, 2))
            + " s3= "
            + str(round(s3, 2))
            + " s4= "
            + str(round(s4, 2))
            + " cspeed= "
            + str(round(curr_s, 2))
        )

    def dprint(self, text):
        if self.display_debug:
            print(text)
            self.debug_strings.append(text)

    def get_throttle_and_brake_2(self, current_location, current_speed, current_section, waypoints):
        locations = self.sample_locations(current_location)
        speed_data = []
        num_radiuses = len(self.target_distance)-6
        radius = [0] * num_radiuses
        distances = [0] * num_radiuses
        for ind in range(num_radiuses):
            l1, l2, l3 = locations[ind], locations[ind+3], locations[ind+6]
            distances[ind] = self.target_distance[ind+3]
            radius[ind] = self.get_radius_from_locations(l1, l2, l3)

        break_early_d = 3
        for i in range(len(distances)):
            if distances[i] > break_early_d:
                distances[i] -= break_early_d

        debug_str = ""
        for ind in range(num_radiuses):
            target_speed = self.get_target_speed_new(radius[ind], current_section, current_location)
            speed_data.append(
              self.speed_for_turn_new(ind, radius[ind], distances[ind], target_speed, current_speed, current_section))
            debug_str += f"r{ind}={radius[ind]:.0f} "

        update = self.select_speed(speed_data)
        throttle, brake = self.speed_data_to_throttle_and_brake(update)
        return throttle, brake, update, debug_str

    def sample_locations(self, current_location):
        increments = [10] * 19
        points = []
        dist = []
        start = self.location_and_radius[self.current_location_idx]
        points.append(start)
        curr_dist = 0
        total_dist = 0
        self.target_distance = [0] * len(increments)

        for i in range(1000):
            ind = (self.current_location_idx + i) % len(self.location_and_radius)
            end = self.location_and_radius[ind]
            d = np.linalg.norm(end[:2] - start[:2])
            curr_dist += d
            total_dist += d
            if curr_dist > increments[len(points)]:
                self.target_distance[len(points)] = total_dist
                points.append(end)
                dist.append(curr_dist)
                curr_dist = 0
            start = end
            if len(points) >= len(increments):
                break

        prev_points = []
        prev_distances = []
        for d in [30, 20, 10]:
            point, actual_dist = self.get_previous_location_at_distance(current_location, d)
            if actual_dist > 0:
                prev_points.append(point)
                prev_distances.append(-actual_dist)

        points = prev_points + points
        self.target_distance = prev_distances + self.target_distance
        dist = prev_distances + dist
        return points

    def get_previous_location_at_distance(self, current_location, target_distance):
        if len(self.prev_locations) < 10:
            return current_location, 0
        accumulated_distance = 0
        start = current_location
        for i in range(len(self.prev_locations)):
            p1 = self.prev_locations[i]
            accumulated_distance += np.linalg.norm(p1[:2] - start[:2])
            if accumulated_distance > target_distance:
                return p1, accumulated_distance
            start = p1

        return current_location, 0

    def speed_for_turn_new(
        self, name, r, distance: float, target_speed: float, current_speed: float, current_section: int
    ):
        if distance <= 0:
            max_speed = target_speed
            return SpeedData(distance, current_speed, target_speed, max_speed, name, r)

        a = 170
        if current_speed > 230:
            a = 200
        elif current_speed > 210:
            a = 185
        ticks_without_speed_decrease = 6
        if current_section in [3]:
            ticks_without_speed_decrease = 26

        break_dist = distance - (ticks_without_speed_decrease / 20) * (current_speed / 3.6)
        if break_dist <= 0:
            max_speed = target_speed
        else:
            max_speed = math.sqrt(target_speed**2 + 2 * a * break_dist)
        return SpeedData(distance, current_speed, target_speed, max_speed, name, r)

    def get_target_speed_new(self, radius: float, current_section: int, current_location):
        mu = 2.75
        if radius >= self.max_radius:
            return self.max_speed

        if current_section == 3:
            mu = 3.6

        target_speed = math.sqrt(mu * 9.81 * radius) * 3.6
        return max(20, min(target_speed, self.max_speed))


    def load_location_and_radius_data(self, file_path):
        data = []
        with open(file_path, 'r') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                try:
                    numpy_array = np.array([float(x) for x in row])
                except ValueError:
                    numpy_array = np.array(row)
                data.append(numpy_array)
        return data
