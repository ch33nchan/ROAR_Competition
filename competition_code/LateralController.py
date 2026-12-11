import math
import numpy as np


def normalize_rad(rad: float):
    return rad % (2 * np.pi)


class LatController:
    def adjust_yaw(self, vehicle_rotation, vehicle_location, prev_location, slip_gain: float):
        if slip_gain == 0.0 or prev_location is None:
            return vehicle_rotation
        dx = float(vehicle_location[0]) - float(prev_location[0])
        dy = float(vehicle_location[1]) - float(prev_location[1])
        dist = math.hypot(dx, dy)
        if 0.2 < dist < 5.0:
            course = math.atan2(dy, dx)
            slip = math.remainder(course - float(vehicle_rotation[2]), 2.0 * math.pi)
            rot = vehicle_rotation.copy()
            rot[2] = float(vehicle_rotation[2]) - slip_gain * slip
            return rot
        return vehicle_rotation

    def run(self, vehicle_location, vehicle_rotation, next_waypoint_location, current_waypoint_idx):
        waypoint_vector = np.array(next_waypoint_location) - np.array(vehicle_location)
        distance_to_waypoint = np.linalg.norm(waypoint_vector)
        if distance_to_waypoint == 0:
            return 0.0, ""
        waypoint_vector_normalized = waypoint_vector / distance_to_waypoint
        alpha = normalize_rad(vehicle_rotation[2]) - normalize_rad(
            math.atan2(waypoint_vector_normalized[1], waypoint_vector_normalized[0])
        )
        debug_str = ""
        if 813 < current_waypoint_idx < 840:
            v_angle = normalize_rad(vehicle_rotation[2])
            d_angle = normalize_rad(
                math.atan2(waypoint_vector_normalized[1], waypoint_vector_normalized[0])
            )
            debug_str = f"a{alpha} rot{v_angle} {d_angle}"
        steering_command = 1.5 * math.atan2(
            2.0 * 4.7 * math.sin(alpha) / distance_to_waypoint, 1.0
        )
        return float(steering_command), debug_str
