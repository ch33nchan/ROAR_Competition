import numpy as np
import math


def normalize_rad(rad: float):
    return rad % (2 * np.pi)


class LatController:
    def run(self, vehicle_location, vehicle_rotation, next_waypoint_location, current_waypoint_idx) -> float:












                                                                 
        waypoint_vector = np.array(next_waypoint_location) - np.array(vehicle_location)

                                                                             
        distance_to_waypoint = np.linalg.norm(waypoint_vector)
        if distance_to_waypoint == 0:
            return 0                            

        waypoint_vector_normalized = waypoint_vector / distance_to_waypoint

                                    
        alpha = normalize_rad(vehicle_rotation[2]) - normalize_rad(
            math.atan2(waypoint_vector_normalized[1], waypoint_vector_normalized[0])
        )
        debug_str = ""
        if 813 < current_waypoint_idx < 840:
            v_angle = normalize_rad(vehicle_rotation[2])
            d_angle = normalize_rad(math.atan2(waypoint_vector_normalized[1], waypoint_vector_normalized[0]))
            debug_str = f"a{alpha} rot{v_angle} {d_angle}"

        steering_command = 1.5 * math.atan2(
            2.0 * 4.7 * math.sin(alpha) / distance_to_waypoint, 1.0
        )

        return float(steering_command), debug_str
