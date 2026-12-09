"""
Competition instructions:
Please do not change anything else but fill out the to-do sections.
"""

from typing import List, Tuple, Dict, Optional
import roar_py_interface
import numpy as np

def normalize_rad(rad : float):
    return (rad + np.pi) % (2 * np.pi) - np.pi

def filter_waypoints(location : np.ndarray, current_idx: int, waypoints : List[roar_py_interface.RoarPyWaypoint]) -> int:
    def dist_to_waypoint(waypoint : roar_py_interface.RoarPyWaypoint):
        return np.linalg.norm(
            location[:2] - waypoint.location[:2]
        )
    for i in range(current_idx, len(waypoints) + current_idx):
        if dist_to_waypoint(waypoints[i%len(waypoints)]) < 3:
            return i % len(waypoints)
    return current_idx

class RoarCompetitionSolution:
    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle : roar_py_interface.RoarPyActor,
        camera_sensor : roar_py_interface.RoarPyCameraSensor = None,
        location_sensor : roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor : roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor : roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor : roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor : roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.camera_sensor = camera_sensor
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.occupancy_map_sensor = occupancy_map_sensor
        self.collision_sensor = collision_sensor
    
    async def initialize(self) -> None:
        # TODO: You can do some initial computation here if you want to.
        self.straight_mps = 310.0 / 3.6

        locations = np.array([wp.location for wp in self.maneuverable_waypoints])
        center = locations[:, :2]
        widths = np.array([wp.lane_width for wp in self.maneuverable_waypoints])
        limit = np.minimum(2.4, widths / 2 - 1.2)
        yaw = np.array([wp.roll_pitch_yaw[2] for wp in self.maneuverable_waypoints])
        normal = np.column_stack((-np.sin(yaw), np.cos(yaw)))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.roll(center, -1, axis=0) - center, axis=1))]
        # Keep the mapped line around height jumps; the flat tire model cannot test these joins.
        z = locations[:, 2]
        for joint in arc[:-1][np.abs(np.roll(z, -1) - z) > 0.5]:
            distance = np.abs(arc[:-1] - joint)
            limit[np.minimum(distance, arc[-1] - distance) < 20.0] = 0.
        self.xy = center.copy()
        for span in (8, 4, 2, 1):
            before = (arc[:-1] - np.roll(arc[:-1], span)) % arc[-1]
            after = np.roll(before, -span)
            left = (after / (before + after))[:, None]
            right = 1.0 - left
            # Reduce changes in direction at several distances, including across the 15 m gap.
            for _ in range(40):
                bend = self.xy - left * np.roll(self.xy, span, axis=0) - right * np.roll(self.xy, -span, axis=0)
                gradient = bend - np.roll(left * bend, -span, axis=0) - np.roll(right * bend, span, axis=0)
                shift = self.xy - center - 0.22 * gradient
                offset = np.clip(np.sum(shift * normal, axis=1), -limit, limit)
                self.xy = center + offset[:, None] * normal
        # Carry exit speed through the two chicanes at 2.7 to 3.1 km.
        for station, span, shift in ((2757., 41., -.64), (2800., 24., .32), (2829., 27., -.32),
                                     (2944., 57., -1.36), (3003., 54., .72)):
            phase = np.minimum(np.abs(arc[:-1] - station) / span, 1.)
            offset += shift * np.cos(.5 * np.pi * phase)**3
        limit = np.where(limit > 0., np.minimum(3.1, widths / 2 - 1.2), 0.)
        self.xy = center + np.clip(offset, -limit, limit)[:, None] * normal
        edges = np.roll(self.xy, -1, axis=0) - self.xy
        self.ds = np.linalg.norm(edges, axis=1)
        self.s = np.r_[0.0, self.ds.cumsum()]
        self.tangent = edges / self.ds[:, None]
        # Measure turn radius over 10 m each side, including across the start line.
        closed = np.vstack((self.xy, self.xy[0]))
        def offset_xy(distance):
            at = (self.s[:-1] + distance) % self.s[-1]
            return np.column_stack([np.interp(at, self.s, column) for column in closed.T])
        incoming = self.xy - offset_xy(-10.0)
        outgoing = offset_xy(10.0) - self.xy
        lengths = (np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
                   * np.linalg.norm(incoming + outgoing, axis=1))
        cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
        curvature = 2.0 * np.abs(cross) / np.maximum(lengths, 1e-9)
        # Keep Rettifilo (5200..5617m) conservative at 24.2 m/s^2 so entry never understeers wide.
        corner_limit = np.interp(
            arc[:-1], (0., 1130., 1320., 1880., 2580., 2840., 2940., 3120., 3680., 4250., 5150., 5220., 5617.),
            (25.8, 25.8, 29.8, 29.8, 26.2, 26.2, 28.6, 28.6, 28.0, 28.0, 26.0, 24.3, 24.3),
        )
        self.corner_limits = np.r_[corner_limit, corner_limit[0]]
        speed_sq = np.minimum(self.straight_mps ** 2, corner_limit / np.maximum(curvature, 1e-9))
        # Net braking includes a speed-squared drag term except in Rettifilo (5200..5617m).
        braking = np.interp(
            arc[:-1], (0., 760., 920., 1060., 2470., 2680., 2800., 3700., 3890., 4010., 5180., 5220., 5520., 5617.),
            (14.5, 14.5, 15.0, 15.0, 14.5, 14.8, 14.8, 14.5, 14.4, 14.4, 14.4, 15.0, 15.0, 14.4),
        )
        drag_coeff = np.where(arc[:-1] >= 5180., 0.0, 0.00022)
        tightest = int(np.argmin(speed_sq))
        for offset in range(1, len(self.xy)):
            i = (tightest - offset) % len(self.xy)
            next_i = (i + 1) % len(self.xy)
            if speed_sq[i] > speed_sq[next_i]:
                next_sq = speed_sq[next_i]
                delta = 2.0 * (braking[i] + drag_coeff[i] * next_sq) * self.ds[i]
                bend = curvature[i] / corner_limit[i]
                scale = 1.0 + (delta * bend) ** 2
                allowed = (next_sq + delta * np.sqrt(max(0.0, scale - (next_sq * bend) ** 2))) / scale
                speed_sq[i] = min(speed_sq[i], allowed)
        self.speed_sq = np.r_[speed_sq, speed_sq[0]]
        xy = self.location_sensor.get_last_gym_observation()[:2]
        self.current_waypoint_idx = int(np.argmin(np.linalg.norm(self.xy - xy, axis=1)))

    async def step(
        self
    ) -> None:
        """
        This function is called every world step.
        Note: You should not call receive_observation() on any sensor here, instead use get_last_observation() to get the last received observation.
        You can do whatever you want here, including apply_action() to the vehicle.
        """
        # TODO: Implement your solution here.
        xy = self.location_sensor.get_last_gym_observation()[:2]
        yaw = self.rpy_sensor.get_last_gym_observation()[2]
        speed = np.linalg.norm(self.velocity_sensor.get_last_gym_observation())

        # Stock advances to the first point within 3 m. Reacquire after a respawn or gap.
        for offset in range(4):
            i = (self.current_waypoint_idx + offset) % len(self.xy)
            if np.linalg.norm(self.xy[i] - xy) < 3.0:
                break
        else:
            i = int(np.argmin(np.linalg.norm(self.xy - xy, axis=1)))
        self.current_waypoint_idx = i
        station = (self.s[i] + np.dot(xy - self.xy[i], self.tangent[i])) % self.s[-1]
        # Aim farther down the centerline at higher speed; interpolate the 15 m map gap.
        ahead = (station + 4.0 + 0.36 * speed) % self.s[-1]
        j = np.searchsorted(self.s, ahead, side="right") - 1
        dx, dy = self.xy[j] + (ahead - self.s[j]) * self.tangent[j] - xy
        lateral = dy * np.cos(yaw) - dx * np.sin(yaw)
        # Low-speed HP steering fit gives ~3 m per unit curvature-to-steer gain.
        steer_gain = 3.0 + 0.09 * max(0.0, speed - 10.0)
        pursuit_curvature = 2.0 * lateral / max(dx * dx + dy * dy, 1.0)
        steer = -steer_gain * pursuit_curvature

        # Preview the braking response and hold the local limit through each apex.
        preview_time = np.interp(speed, (30., 65.), (0.17, 0.23))
        if station >= 5180.:
            preview_time = 0.25
        preview = (station + preview_time * speed) % self.s[-1]
        planned = np.sqrt(min(np.interp(station, self.s, self.speed_sq),
                              np.interp(preview, self.s, self.speed_sq)))
        # On a wide line, lift or brake lightly to keep grip for steering back.
        corner_limit = np.interp(station, self.s, self.corner_limits)
        recovery = np.sqrt(corner_limit / max(abs(pursuit_curvature), 1e-9))
        error = planned - speed
        bias = 0.46 + 0.12 * min(speed / self.straight_mps, 1.0) ** 2
        pedal = min(bias + (0.90 if error >= 0.0 else 0.82) * error,
                    max(-0.27, bias + 0.72 * (recovery - speed)))
        control = {
            "throttle": float(np.clip(pedal, 0.0, 1.0)),
            "steer": float(np.clip(steer, -1.0, 1.0)),
            "brake": float(np.clip(-pedal, 0.0, 1.0)),
            "hand_brake": 0.0,
            "reverse": 0,
            "target_gear": 0,
        }
        await self.vehicle.apply_action(control)
        return control
