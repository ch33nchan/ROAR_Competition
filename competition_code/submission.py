"""
Competition instructions:
Please do not change anything else but fill out the to-do sections.
"""

from typing import List
import roar_py_interface
import numpy as np

def normalize_rad(rad : float):
    return (rad + np.pi) % (2 * np.pi) - np.pi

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
        self.straight_mps = 310.0 / 3.6
        locations = np.array([wp.location for wp in self.maneuverable_waypoints])
        center = locations[:, :2]
        widths = np.array([wp.lane_width for wp in self.maneuverable_waypoints])
        yaw = np.array([wp.roll_pitch_yaw[2] for wp in self.maneuverable_waypoints])
        normal = np.column_stack((-np.sin(yaw), np.cos(yaw)))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.roll(center, -1, axis=0) - center, axis=1))]
        station = arc[:-1]

        join_weight = np.ones(len(center))
        offset_nest = self._nesterov_offset(center, widths, normal, arc, join_weight)
        offset_inc = self._incumbent_offset(center, widths, normal, arc)
        ascari_weight = self._corner_weight(station, 2610., 2660., 3120., 3170.)
        offset = (1. - ascari_weight) * offset_nest + ascari_weight * offset_inc
        self.xy = center + offset[:, None] * normal
        edges = np.roll(self.xy, -1, axis=0) - self.xy
        self.ds = np.linalg.norm(edges, axis=1)
        self.s = np.r_[0.0, self.ds.cumsum()]
        self.tangent = edges / self.ds[:, None]
        # Measure turn radius over 10 m each side, including across the start line.
        self._closed_xy = np.vstack((self.xy, self.xy[0]))
        curvature = np.abs(self._signed_curvature(10.))

        # Lateral acceleration limits in m/s², indexed by centerline station.
        corner_limit = np.interp(
            station,
            (0., 90., 1130., 1360., 1850., 2640., 2830., 2960., 3040., 3680.,
             4140., 5180., 5250., arc[-1]),
            (26.8, 26.5, 26.5, 29.8, 29.8, 27.5, 27.5, 30.5, 30.5, 28.8,
             28.8, 27.6, 26.8, 26.8),
        )
        ascari_limit = np.interp(station, (2660., 2840., 2940., 3120.),
                                 (26.8, 26.8, 30.5, 30.5))
        corner_limit = (1. - ascari_weight) * corner_limit + ascari_weight * ascari_limit
        for start, full_start, full_end, end, target in (
            (920., 1010., 1120., 1210., 26.5),
            (1320., 1390., 1485., 1540., 28.0),
            (1680., 1750., 1840., 1900., 32.5),
            (3720., 3900., 4035., 4120., 27.0),
        ):
            weight = self._corner_weight(station, start, full_start, full_end, end)
            corner_limit = (1. - weight) * corner_limit + weight * target

        retti_station = np.where(station < 90., station + arc[-1], station)
        retti_weight = self._corner_weight(retti_station, 5180., 5200., arc[-1] + 30., arc[-1] + 90.)
        corner_limit += retti_weight * (26.8 - corner_limit)
        self.corner_limits = np.r_[corner_limit, corner_limit[0]]
        speed_sq = np.minimum(self.straight_mps ** 2, corner_limit / np.maximum(curvature, 1e-9))
        ascari_entry = self._corner_weight(station, 2755.0, 2780.0, 2806.0, 2840.0)
        entry_limit = self.straight_mps + ascari_entry * (134. / 3.6 - self.straight_mps)
        speed_sq = np.minimum(speed_sq, entry_limit ** 2)
        # Blend the source braking parameters across Ascari as well.
        braking = np.interp(
            station, (0., 760., 920., 1060., 2470., 2680., 2800., 3700.,
                      3890., 4010., 5180., 5220., arc[-1]),
            (14.5, 14.5, 14.5, 14.5, 14.5, 15.4, 15.4, 14.4, 14.2, 14.2, 14.4, 15.5, 15.5),
        )
        ascari_braking = np.interp(station, (2470., 2680., 2800., 3700.),
                                   (14.5, 14.8, 14.8, 14.5))
        braking = (1. - ascari_weight) * braking + ascari_weight * ascari_braking
        drag_coeff = np.where((station >= 5180.) | ((station >= 760.) & (station <= 1120.)), 0.0, 0.00025 - 0.00003 * ascari_weight)
        tightest = int(np.argmin(speed_sq))
        for steps_back in range(1, len(self.xy)):
            i = (tightest - steps_back) % len(self.xy)
            next_i = (i + 1) % len(self.xy)
            if speed_sq[i] > speed_sq[next_i]:
                # Solve (decel/braking_limit)^2 + (speed_sq*curvature/corner_limit)^2 <= 1.
                next_sq = speed_sq[next_i]
                delta = 2.0 * (braking[i] + drag_coeff[i] * next_sq) * self.ds[i]
                bend = curvature[i] / corner_limit[i]
                scale = 1.0 + (delta * bend) ** 2
                allowed = (next_sq + delta * np.sqrt(max(0.0, scale - (next_sq * bend) ** 2))) / scale
                speed_sq[i] = min(speed_sq[i], allowed)
        self.speed_sq = np.r_[speed_sq, speed_sq[0]]
        # Increase tracking response through the bends with observed mid-corner drift.
        lesmo_1_weight = self._corner_weight(station, 1340., 1390., 1485., 1540.)
        lesmo_2_weight = self._corner_weight(station, 1700., 1760., 1840., 1900.)
        lesmo_weight = np.maximum(lesmo_1_weight, lesmo_2_weight)
        parabolica_weight = self._corner_weight(station, 3830., 3910., 4035., 4120.)
        lookahead_reduction = (
            .10 * lesmo_1_weight + .15 * lesmo_2_weight + .17 * parabolica_weight
        )
        lookahead_reduction += .06 * self._corner_weight(station, 3790., 3850., 3910., 3980.)
        self._lookahead_reduction = np.r_[lookahead_reduction, lookahead_reduction[0]]
        steer_authority = .23 + .11 * lesmo_weight + .08 * parabolica_weight
        self._steer_authority = np.r_[steer_authority, steer_authority[0]]
        self._lesmo_weight = np.r_[lesmo_weight, lesmo_weight[0]]
        wrapped_stations = np.where(station < 65., station + arc[-1], station)
        steer_preview = .16 + .32 * lesmo_weight
        steer_preview += .12 * parabolica_weight
        for at, start, full_start, full_end, end, preview in (
            (station, 985., 1020., 1090., 1135., 0.32),
            (station, 2720., 2760., 3060., 3130., 0.34),
            (station, 3830., 3890., 4325., 4400., 0.32),
            (wrapped_stations, 5445., 5490., arc[-1] + 2., arc[-1] + 60., 0.36),
        ):
            steer_preview += (preview - .16) * self._corner_weight(at, start, full_start, full_end, end)
        self._steer_preview = np.r_[steer_preview, steer_preview[0]]
        recovery_relief = (
            0.25 * self._corner_weight(station, 1024., 1027., 1031., 1036.0)
            + 2.00 * self._corner_weight(station, 1061.0, 1064.0, 1066.0, 1072.0)
            + 2.40 * self._corner_weight(station, 5545.0, 5552., 5561., 5572.)
        )
        self._recovery_relief = np.r_[recovery_relief, recovery_relief[0]]
        self._nearby = np.arange(-3, 8)
        self._all_segments = np.arange(len(self.xy))
        self._join_weight = np.r_[join_weight, join_weight[0]]
        self._last_pose = None
        self._steering_curvature = 0.65 * self._signed_curvature(7.) + 0.35 * self._signed_curvature(14.)
        self._steering_curvature = np.r_[self._steering_curvature, self._steering_curvature[0]]
        xy = self.location_sensor.get_last_gym_observation()[:2]
        self.current_waypoint_idx = int(np.argmin(np.linalg.norm(self.xy - xy, axis=1)))

    @staticmethod
    def _nesterov_offset(center, widths, normal, arc, join_weight):
        station = arc[:-1]
        outer_cap = 2.20
        outer_limit = np.minimum(outer_cap, np.maximum(widths / 2. - 2.4, 0.))
        limits = np.repeat(outer_limit[:, None], 2, axis=1)
        # A larger envelope applies only on the inside of each apex.
        for start, full_start, full_end, end, side, cap in (
            (100., 130., 592., 720., 0, 5.00),
            (1380., 1419., 1502., 1530., 0, 5.55),
            (1740., 1777., 1812., 1840., 0, 5.55),
            (3900., 3928., 4208., 4222., 0, 5.35),
            (4140.0, 4225.0, 4350.0, 4475.0, 0, 5.35),
            (5495., 5510., 5524., 5538., 0, 3.40),
            (5537., 5553., 5569., 5600., 1, 3.40),
        ):
            weight = RoarCompetitionSolution._corner_weight(station, start, full_start, full_end, end)
            apex_limit = np.minimum(cap, np.maximum(widths / 2. - (6. - cap), 0.))
            limits[:, side] = np.maximum(limits[:, side], outer_limit + (apex_limit - outer_limit) * weight)
        # Limit both sides under braking, including the observed wall approach.
        for start, full_start, full_end, end, cap in (
            (790., 819., 1016., 1025., 1.60),
            (5150., 5179., 5495., 5505., 2.00),
        ):
            weight = RoarCompetitionSolution._corner_weight(station, start, full_start, full_end, end)
            limits -= (outer_cap - cap) * weight[:, None]
        limits = np.maximum(limits, 0.) * join_weight[:, None]
        lower, upper = -limits[:, 0], limits[:, 1]
        # Shorten the long arcs and let the bend optimizer set each chicane line.
        apex_weight = np.zeros(len(station))
        for start, full_start, full_end, end, gain in (
            (100., 130., 592., 720., 0.00055),
            (3870., 3930., 4070., 4215., 0.00008),
            (4244., 4261., 4327., 4380., .00008),
        ):
            apex_weight += gain * RoarCompetitionSolution._corner_weight(
                station, start, full_start, full_end, end,
            )

        # Minimize bends on a uniform distance grid so the map's irregular spacing
        # cannot overweight individual edges. The fourth-power term targets peak bends.
        spacing = arc[-1] / len(center)
        grid = np.arange(len(center)) * spacing

        def resample(values):
            return np.column_stack([np.interp(grid, arc, np.r_[v, v[0]]) for v in values.T])

        grid_center = resample(center)
        grid_normal = resample(normal)
        grid_lower = np.interp(grid, arc, np.r_[lower, lower[0]])
        grid_upper = np.interp(grid, arc, np.r_[upper, upper[0]])
        grid_apex = np.interp(grid, arc, np.r_[apex_weight, apex_weight[0]])
        edge_weight = .5 * (grid_apex + np.roll(grid_apex, -1))
        retti_grid = np.where(grid < 100., grid + arc[-1], grid)
        exit_weight = 1. + .20 * (
            RoarCompetitionSolution._corner_weight(grid, 1812., 1840., 1870., 1915.)
            + RoarCompetitionSolution._corner_weight(grid, 4020., 4100., 4340., 4450.)
            + RoarCompetitionSolution._corner_weight(
                retti_grid, 5568., 5588., arc[-1] + 20., arc[-1] + 65.,
            )
        )
        filters = [(span, weight, (span * spacing) ** -2)
                   for span, weight in ((3, .22), (5, .68), (10, .10))]

        def bend(points, span):
            return np.roll(points, span, axis=0) - 2. * points + np.roll(points, -span, axis=0)

        offset = np.zeros(len(center))
        accelerated = offset.copy()
        for iteration in range(850):
            line = grid_center + accelerated[:, None] * grid_normal
            gradient = np.zeros_like(line)
            for span, weight, scale in filters:
                curvature = scale * bend(line, span)
                peak_weight = 1. + 2.5 * np.sum(curvature ** 2, axis=1) / .04 ** 2
                gradient += weight * scale * bend((exit_weight * peak_weight)[:, None] * curvature, span)
            # Shorten the line where the apex cut has room, alongside smoothing.
            edges = np.roll(line, -1, axis=0) - line
            tangent = edges / np.maximum(np.linalg.norm(edges, axis=1)[:, None], 1e-9)
            weighted_tangent = edge_weight[:, None] * tangent
            gradient += np.roll(weighted_tangent, 1, axis=0) - weighted_tangent
            correction = np.sum(gradient * grid_normal, axis=1) + 1.e-6 * accelerated
            updated = np.clip(accelerated - 54. * correction, grid_lower, grid_upper)
            accelerated = updated + iteration / (iteration + 3.) * (updated - offset)
            offset = updated
        offset = np.interp(station, np.r_[grid, arc[-1]], np.r_[offset, offset[0]])
        for apex, span, shift in ((2757., 41., -.64), (2800., 24., .32), (2829., 27., -.32),
                                 (2944., 57., -1.36), (3003., 54., .72)):
            distance = np.abs(station - apex)
            inside = distance < span
            offset[inside] += shift * np.cos(.5 * np.pi * distance[inside] / span) ** 3
        # Blend smooth apex corrections within the same lateral limits.
        for apex, span, shift in (
            (1039., 14., +0.110),
            (1049., 24., -0.280),
            (1065., 31., -0.010),
            (1107., 18., +0.135),
            (1408., 85., -0.505),
            (1460., 90., -1.185),
            (1490., 95., +0.805),
            (1515., 80., +0.495),
            (1790., 14., -1.170),
            (1829., 53., +1.320),
            (1855., 71., -0.170),
            (3900., 96., +1.540),
            (3935., 100., +0.265),
            (3965., 115., -0.550),
            (4000., 115., -0.350),
            (4035., 120., +0.475),
            (4070., 120., +2.500),
            (4100., 95., +0.045),
            (4110., 110., +0.465),
            (4150., 95., +0.550),
            (4170., 125., +0.225),
            (4190., 100., -1.475),
            (4230., 105., -0.800),
            (4240., 115., +0.475),
            (4270., 110., -2.110),
            (4295., 95., -1.650),
            (4340., 95., -1.110),
            (5586., 14., -0.310),
            (1424., 65., -0.100),
            (1468., 85., -0.375),
            (1508., 70., -0.075),
            (1560., 54., -0.115),
            (1437., 90., -0.700),
            (1782., 13., -0.780),
            (1788., 18., +1.199),
            (1794., 24., -0.306),
            (1801., 31., -0.150),
            (1810., 40., -0.091),
            (1821., 51., +0.839),
            (1831., 60., -1.053),
            (1843., 72., +0.378),
            (1858., 87., +0.252),
            (1782., 66., -0.690),
            (4060., 72., -0.245),
            (4150., 105., -0.220),
            (4235., 105., -0.450),
            (4300., 105., +0.450),
            (4260., 82., +0.450),
            (4235.0, 220.0, -2.3700),
            (4297.0, 52.0, +0.960),
            (5518., 23., -0.003),
            (5533., 38., +0.008),
            (5547., 47., -0.005),
            (5574., 46., +0.020),
            (5588., 32., -1.375),
            (5598., 22., +0.501),
        ):
            distance = np.abs(station - apex)
            distance = np.minimum(distance, arc[-1] - distance)
            phase = np.minimum(distance / span, 1.)
            offset += shift * np.cos(.5 * np.pi * phase) ** 4
        return np.clip(offset, lower, upper)

    @staticmethod
    def _incumbent_offset(center, widths, normal, arc):
        limit = np.minimum(2.4, widths / 2 - 1.2)
        xy = center.copy()
        exit_weight = 1. + .20 * RoarCompetitionSolution._corner_weight(
            arc[:-1], 2968., 2998., 3055., 3120.,
        )
        for span in (8, 4, 2, 1):
            before = (arc[:-1] - np.roll(arc[:-1], span)) % arc[-1]
            after = np.roll(before, -span)
            left = (after / (before + after))[:, None]
            right = 1.0 - left
            # Reduce changes in direction at several distances, including across the 15 m gap.
            for _ in range(40):
                bend = xy - left * np.roll(xy, span, axis=0) - right * np.roll(xy, -span, axis=0)
                bend *= exit_weight[:, None]
                gradient = bend - np.roll(left * bend, -span, axis=0) - np.roll(right * bend, span, axis=0)
                shift = xy - center - 0.22 * gradient
                offset = np.clip(np.sum(shift * normal, axis=1), -limit, limit)
                xy = center + offset[:, None] * normal
        # Carry exit speed through the two chicanes at 2.7 to 3.1 km.
        for apex, span, shift in ((2757., 41., -.64), (2800., 24., .32), (2829., 27., -.32),
                                     (2944., 57., -1.36), (3003., 54., .72)):
            phase = np.minimum(np.abs(arc[:-1] - apex) / span, 1.)
            offset += shift * np.cos(.5 * np.pi * phase)**3
        station = arc[:-1]
        lower = np.full_like(station, 3.10)
        upper = np.full_like(station, 3.10)
        for apex, span, shift in ((2800., 22., .35), (2934., 38., -.35), (2993., 25., .45)):
            phase = np.minimum(np.abs(station - apex) / span, 1.)
            shape = np.cos(.5 * np.pi * phase) ** 3
            offset += shift * shape
            bound = upper if shift > 0 else lower
            np.maximum(bound, 3.10 + .35 * shape, out=bound)
        entry = RoarCompetitionSolution._corner_weight(station, 2650., 2680., 2780., 2784.)
        lower -= 1.05 * entry
        upper -= 1.05 * entry
        offset = np.clip(offset, -lower, upper)

        # Apply the Wave 10 corrections only to Ascari's second and third apexes.
        for apex, span, shift in (
            (2867., 32., -.28), (2882., 32., -.50), (2897., 32., -1.01),
            (2912., 32., -.94), (2927., 32., -.51), (2942., 32., -.07),
            (2957., 32., -.53), (2972., 32., -.20), (2987., 32., .15),
            (3002., 32., .30), (3017., 32., -.15), (3032., 32., -.50),
            (3047., 32., -.72), (3062., 32., -.72), (3077., 32., -.52),
            (2927., 52., -0.275),
            (2957., 67., +0.330),
            (2997., 48., +0.180),
            (3038., 69., +0.220),
            (2928., 59., -0.800),
            (2995., 48., +0.800),
        ):
            phase = np.minimum(np.abs(station - apex) / span, 1.)
            offset += shift * np.cos(.5 * np.pi * phase) ** 4
        late_ascari = RoarCompetitionSolution._corner_weight(station, 2842., 2852., 3087., 3110.)
        for bound, start, full_start, full_end, end in (
            (lower, 2890., 2920., 2949., 2970.),
            (upper, 2968., 2989., 3005., 3022.),
        ):
            apex_weight = RoarCompetitionSolution._corner_weight(station, start, full_start, full_end, end)
            cap = 2.20 + (4.70 - 2.20) * apex_weight
            bound += late_ascari * (cap - bound)

        available = widths / 2. - 1.2
        return np.clip(offset, -np.minimum(lower, available), np.minimum(upper, available))

    @staticmethod
    def _corner_weight(station, start, full_start, full_end, end):
        phase = np.clip(np.minimum((station - start) / (full_start - start),
                                   (end - station) / (end - full_end)), 0., 1.)
        return .5 * (1. - np.cos(np.pi * phase))

    def _line_at(self, station):
        at = np.asarray(station) % self.s[-1]
        return np.stack([np.interp(at, self.s, column) for column in self._closed_xy.T], axis=-1)

    def _signed_curvature(self, radius):
        incoming = self.xy - self._line_at(self.s[:-1] - radius)
        outgoing = self._line_at(self.s[:-1] + radius) - self.xy
        lengths = (np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
                   * np.linalg.norm(incoming + outgoing, axis=1))
        cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
        return 2. * cross / np.maximum(lengths, 1.e-9)

    def _closest_segment(self, xy, ids):
        relative = xy - self.xy[ids]
        tangent = self.tangent[ids]
        along = np.clip(np.sum(relative * tangent, axis=1), 0., self.ds[ids])
        residual = relative - along[:, None] * tangent
        error_sq = np.sum(residual**2, axis=1)
        j = int(np.argmin(error_sq))
        return ids[j], along[j], error_sq[j]

    async def step(self):
        """
        This function is called every world step.
        Note: You should not call receive_observation() on any sensor here, instead use get_last_observation() to get the last received observation.
        You can do whatever you want here, including apply_action() to the vehicle.
        """
        # TODO: Implement your solution here.
        xy = self.location_sensor.get_last_gym_observation()[:2]
        yaw = self.rpy_sensor.get_last_gym_observation()[2]
        velocity = self.velocity_sensor.get_last_gym_observation()
        speed = np.linalg.norm(velocity)

        # Project onto a segment to keep the station continuous across long edges.
        ids = (self.current_waypoint_idx + self._nearby) % len(self.xy)
        i, distance, error_sq = self._closest_segment(xy, ids)
        if error_sq > 36.:
            i, distance, _ = self._closest_segment(xy, self._all_segments)
        self.current_waypoint_idx = i
        station = (self.s[i] + distance) % self.s[-1]

        reference = self.xy[i] + distance * self.tangent[i]
        chord = self._line_at(station + 5.) - self._line_at(station - 5.)
        heading = np.arctan2(chord[1], chord[0])
        lookahead = 4. + .37 * speed - .065 * max(0., speed - 45.)
        lookahead *= 1. - np.interp(station, self.s, self._lookahead_reduction)
        target = self._line_at(station + lookahead)
        dx, dy = target - xy
        lateral = dy * np.cos(yaw) - dx * np.sin(yaw)
        pursuit_curvature = 2. * lateral / max(dx * dx + dy * dy, 1.)
        rx, ry = target - reference
        line_lateral = ry * np.cos(heading) - rx * np.sin(heading)
        line_pursuit = 2. * line_lateral / max(rx * rx + ry * ry, 1.)
        curvature_here = np.interp(station, self.s, self._steering_curvature)
        lesmo_weight = np.interp(station, self.s, self._lesmo_weight)
        steer_preview = np.interp(station, self.s, self._steer_preview)
        feedforward = np.interp((station + steer_preview * speed) % self.s[-1],
                                self.s, self._steering_curvature)

        # Filter yaw-rate feedback and discard history on a pose jump or restart.
        rate_error = 0.
        if self._last_pose is not None and speed > 2.:
            last_xy, last_yaw, last_rate_error = self._last_pose
            move = np.linalg.norm(xy - last_xy)
            if .01 < move < .1 * speed + 1.:
                delta_yaw = normalize_rad(yaw - last_yaw)
                local_error = np.clip(delta_yaw / (.05 * speed) - curvature_here, -.12, .12)
                rate_error = .68 * last_rate_error + .32 * local_error
        self._last_pose = (xy.copy(), yaw, rate_error)
        join_weight = np.interp(station, self.s, self._join_weight)
        steer_authority = np.interp(station, self.s, self._steer_authority)
        correction = steer_authority * (feedforward - line_pursuit)
        correction -= .10 * (1. - lesmo_weight) * rate_error
        tracking_curvature = pursuit_curvature + join_weight * correction
        steer_gain = 3.0 + .083 * max(0., speed - 10.)
        steer = -steer_gain * tracking_curvature

        # Preview brake response by 0.25 s; hold the local limit through each apex.
        preview = (station + 0.25 * speed) % self.s[-1]
        planned = np.sqrt(min(np.interp(station, self.s, self.speed_sq),
                              np.interp(preview, self.s, self.speed_sq)))
        # Predict lateral drift relative to the projected segment and lift even on straights.
        tx, ty = self.tangent[i]
        nx, ny = -ty, tx
        error_now = (xy[0] - reference[0]) * nx + (xy[1] - reference[1]) * ny
        lateral_speed = velocity[0] * nx + velocity[1] * ny
        error_ahead = error_now + .20 * lateral_speed
        error = max(abs(error_now), abs(error_ahead))
        damping = np.clip((error - .90) / 1.0, 0., 1.)
        damping *= np.clip((speed - 8.) / 12., 0., 1.)
        corner_limit = np.interp(station, self.s, self.corner_limits)
        recovery_grip = corner_limit * (1. - .18 * damping)
        recovery = np.sqrt(recovery_grip / max(abs(tracking_curvature), 1e-9))
        # Limit relief to the observed chicane windows and retain the planned speed ceiling.
        recovery_relief = np.interp(station, self.s, self._recovery_relief)
        recovery_relief *= np.clip((3.4 - error) / .9, 0., 1.)
        recovery += min(recovery_relief, max(0., planned - recovery))
        speed_error = planned - speed
        bias = 0.48 + 0.12 * min(speed / self.straight_mps, 1.) ** 2
        recovery_error = recovery - speed
        relief_gain = 0.24 * np.clip(recovery_relief / 2., 0., 1.)
        recovery_pedal = bias + .78 * recovery_error + relief_gain * max(recovery_error, 0.)
        pedal = min(bias + (1.02 if speed_error >= 0. else .94) * speed_error,
                    max(-.33, recovery_pedal))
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
