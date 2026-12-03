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
        STRAIGHT_KMH = 310.0
        self.corner_mps2 = 23.0
        BRAKING_MPS2 = 14.0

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
        speed_sq = np.minimum((STRAIGHT_KMH / 3.6) ** 2, self.corner_mps2 / np.maximum(curvature, 1e-9))
        # Carry every corner's braking distance backwards around the full circuit.
        braking = np.where((arc[:-1] >= 5210.) & (arc[:-1] <= 5505.), 15.5, BRAKING_MPS2)
        tightest = int(np.argmin(speed_sq))
        for offset in range(1, len(self.xy)):
            i = (tightest - offset) % len(self.xy)
            next_i = (i + 1) % len(self.xy)
            if speed_sq[i] > speed_sq[next_i]:
                # Solve (decel/braking_limit)^2 + (speed_sq*curvature/corner_limit)^2 <= 1.
                delta = 2.0 * braking[i] * self.ds[i]
                next_sq = speed_sq[next_i]
                bend = curvature[i] / self.corner_mps2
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

        # Preview brake response by 0.25 s; hold the local limit through each apex.
        preview = (station + 0.25 * speed) % self.s[-1]
        planned = np.sqrt(min(np.interp(station, self.s, self.speed_sq),
                              np.interp(preview, self.s, self.speed_sq)))
        # On a wide line, lift or brake lightly to keep grip for steering back.
        recovery = np.sqrt(self.corner_mps2 / max(abs(pursuit_curvature), 1e-9))
        pedal = min(0.49 + 0.5 * (planned - speed),
                    max(-0.25, 0.49 + 0.5 * (recovery - speed)))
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
