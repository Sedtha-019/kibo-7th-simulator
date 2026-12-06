#!/usr/bin/python3
# -*- coding:utf-8 -*-
import json
import math
import rospy
import actionlib
from platform_msgs.msg import UserLogic
from platform_msgs.srv import StopProcessingUserNode, StopProcessingUserNodeResponse
from geometry_msgs.msg import PoseStamped
from krpc_ib2_msgs.srv import MissionStart, MissionFinished, CheckPoints
from krpc_ib2_msgs.msg import CheckpointPassedAction, CheckpointPassedGoal
from ib2_msgs.msg import CtlCommandAction, CtlCommandGoal, CtlCommandResult, CtlStatusType
from ib2_msgs.msg import Navigation

# Optional IF examples. Uncomment only what your program uses.
# from std_msgs.msg import Time
# from platform_msgs.msg import UserNodeStatus
# from sensor_msgs.msg import Image

# ---------------------------------------------------------------------------
# Strategy settings (regular course: position, camera centering and roll are
# all scored; the checkpoint level is the lowest of the three)
# ---------------------------------------------------------------------------
# Regular judging scores the attitude, so the robot must turn to the
# checkpoint attitude. (True only for the beginner course.)
KEEP_CURRENT_ORIENTATION = False

# Fast stop: report the checkpoint as soon as position, centering and roll are
# all safely inside Lv3 and the robot is nearly still, instead of waiting for
# the controller's final "arrived".
FAST_ACCEPT = True
ACCEPT_RATIO = 0.5             # accept within this fraction of the Lv3 radius
ACCEPT_ANGLE_RATIO = 0.5       # accept within this fraction of the Lv3 angles
DEFAULT_LV3_RADIUS = 0.10      # [m] used when score_bands are missing
DEFAULT_LV3_ANGLE = 10.0       # [deg] used when attitude bands are missing
# The judge only takes a snapshot of the pose at the report, so the robot does not have to
# be fully still; it only must not move far within the ~0.1 s it takes the report to arrive.
ACCEPT_MAX_SPEED = 0.05        # [m/s] 0.5 cm per 0.1 s
ACCEPT_MAX_RATE = 0.35         # [rad/s] ~2 deg per 0.1 s (the error is shrinking while it turns in)
ACCEPT_STABLE_SAMPLES = 2      # consecutive 0.1 s samples that must pass
ARRIVED_RATIO = 0.8            # after "arrived", accept at once within this fraction of the Lv3 limits
SETTLE_WAIT_SEC = 6.0          # otherwise wait this long for the pose to become safe
MOVE_STALL_SEC = 20.0          # give up on a move that made no progress for this long
MOVE_TIMEOUT_SEC = 280.0       # hard cap for a single move
MOVE_RETRIES = 1               # re-send a failed move this many times

# Time guard: the web score dropped to 0 when the mission ran past 5:00.
# Skip checkpoints that would not fit and always finish at the goal in time.
TIME_LIMIT_SEC = 300.0
TIME_SAFETY_MARGIN_SEC = 20.0
# Leg time model. Measured on the real simulator: /ctl/command FIRST flies to the position
# (attitude unchanged), THEN turns in place. So a leg takes fly time + turn time:
#   fly  = FLY_BASE  + FLY_SEC_PER_M  * distance
#   turn = TURN_BASE + TURN_SEC_PER_DEG * rotation
# Both lines are re-fitted from the real phases of every leg during the run.
FLY_BASE_SEC = 8.0             # initial guess (real run: 1.5 m took ~23 s)
FLY_SEC_PER_M = 10.0
TURN_BASE_SEC = 2.0            # initial guess (real run: 130 deg took ~10 s)
TURN_SEC_PER_DEG = 0.06
EST_SAFETY_FACTOR = 1.15       # pad every time estimate by 15 %


class UserTemplate:

    def __init__(self):
        rospy.init_node('krpc_user')

        # Action client
        self.__command = actionlib.SimpleActionClient('/ctl/command', CtlCommandAction)
        self.__checkpoint_client = actionlib.SimpleActionClient('/event/checkpoint_passed', CheckpointPassedAction)

        # Service client
        self.__mission_start = rospy.ServiceProxy('/event/mission_start', MissionStart)
        self.__mission_finished = rospy.ServiceProxy('/event/mission_finished', MissionFinished)
        self.__checkpoints = rospy.ServiceProxy('/mission/get_checkpoints', CheckPoints)

        # Subscriber
        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)  # DO NOT REMOVE THIS LINE

        # /sensor_fusion/navigation provides the current Int-Ball2 pose, velocity and acceleration.
        self.__nav = None
        self.__subscriber_nav = rospy.Subscriber('/sensor_fusion/navigation', Navigation, self.__callback_nav)
        # Optional subscriber example.
        # /camera_main/image_raw provides the main camera image.
        # self.__subscriber_camera = rospy.Subscriber('/camera_main/image_raw', Image, self.__callback_camera_image)

        # Service server
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing) # DO NOT REMOVE THIS LINE

        self.__started = False
        self.__action_active = False
        self.__goal_checkpoint_id = None
        self.__use_sim_time = bool(rospy.get_param('/use_sim_time', False))
        self.__fly_model = [FLY_BASE_SEC, FLY_SEC_PER_M]
        self.__turn_model = [TURN_BASE_SEC, 0.0 if KEEP_CURRENT_ORIENTATION else TURN_SEC_PER_DEG]
        self.__fly_samples = []
        self.__turn_samples = []
        self.__position_reached_at = None
        self.__correction_useless = False
        rospy.set_param('/ib2_user/ready', True) # DO NOT REMOVE THIS LINE

    def __notify_mission_start(self):
        rospy.wait_for_service('/event/mission_start')
        res = self.__mission_start()
        rospy.loginfo('mission_start result: success=%s message=%s', res.success, res.message)
        return res.success

    def __notify_mission_finished(self):
        rospy.wait_for_service('/event/mission_finished')
        res = self.__mission_finished()
        rospy.loginfo('mission_finished result: success=%s message=%s', res.success, res.message)
        return res.success

    def __notify_checkpoint_passed(self, checkpoint_id):
        rospy.loginfo('notify checkpoint_id=%d passed', checkpoint_id)
        if not self.__checkpoint_client.wait_for_server(rospy.Duration(10.0)):
            rospy.logwarn('checkpoint_passed server not available')
            return False
        goal = CheckpointPassedGoal()
        goal.checkpoint_id = checkpoint_id
        self.__checkpoint_client.send_goal(goal)
        while not rospy.is_shutdown():
            if self.__checkpoint_client.wait_for_result(rospy.Duration(0.2)):
                result = self.__checkpoint_client.get_result()
                rospy.loginfo('checkpoint_passed result: %s', result)
                return result.success
        if rospy.is_shutdown():
            self.__checkpoint_client.cancel_goal()
            rospy.logwarn('checkpoint_passed action cancelled by node shutdown')
        return False

    def __get_checkpoint_id(self, checkpoint):
        for key in ('checkpoint_id', 'checkpointid', 'id'):
            if key in checkpoint:
                return int(checkpoint[key])
        return None

    def __resolve_checkpoint_targets(self):
        default_target = {
            'checkpoint_id': 1,
            'position': [0.0, 0.0, 0.0],
            'quaternion': [0.0, 0.0, 0.0, 1.0],
        }
        rospy.wait_for_service('/mission/get_checkpoints')
        res = self.__checkpoints()
        rospy.loginfo('get_checkpoints result: success=%s message=%s', res.success, res.message)
        if not res.success:
            return [default_target]

        try:
            payload = json.loads(res.message)
            goal_id = payload.get('goalpoint_id')
            self.__goal_checkpoint_id = int(goal_id) if goal_id is not None else None
            checkpoints = payload.get('checkpoints', payload.get('Checkpoints', []))
            checkpoints = [cp for cp in checkpoints if isinstance(cp, dict) and self.__get_checkpoint_id(cp) is not None]
            if not checkpoints:
                rospy.logwarn('No checkpoints found in payload')
                return [default_target]

            targets = []
            for checkpoint in sorted(checkpoints, key=self.__get_checkpoint_id):
                position = checkpoint.get('position', default_target['position'])
                if not (isinstance(position, list) and len(position) >= 3):
                    rospy.logwarn('Invalid position for checkpoint_id=%s, skipped', self.__get_checkpoint_id(checkpoint))
                    continue

                quaternion = default_target['quaternion']
                centering_lv3 = None
                roll_lv3 = None
                attitude = checkpoint.get('attitude')
                if isinstance(attitude, dict):
                    attitude_quaternion = attitude.get('quaternion')
                    if isinstance(attitude_quaternion, list) and len(attitude_quaternion) >= 4:
                        quaternion = attitude_quaternion
                        centering_lv3 = self.__lv3_angle(attitude.get('centering_bands'))
                        roll_lv3 = self.__lv3_angle(attitude.get('roll_bands'))

                marker_position = None
                marker_pose = checkpoint.get('marker_pose')
                if isinstance(marker_pose, dict):
                    mp = marker_pose.get('position')
                    if isinstance(mp, list) and len(mp) >= 3:
                        marker_position = [float(mp[0]), float(mp[1]), float(mp[2])]

                radii = []
                for band in checkpoint.get('score_bands') or []:
                    try:
                        radii.append(float(band.get('radius')))
                    except Exception:
                        pass
                lv3_radius = min(radii) if radii else DEFAULT_LV3_RADIUS
                max_radius = max(radii) if radii else DEFAULT_LV3_RADIUS

                targets.append({
                    'checkpoint_id': self.__get_checkpoint_id(checkpoint),
                    'position': [float(position[0]), float(position[1]), float(position[2])],
                    'quaternion': [float(quaternion[0]), float(quaternion[1]), float(quaternion[2]), float(quaternion[3])],
                    'lv3_radius': lv3_radius,
                    'accept_radius': lv3_radius * ACCEPT_RATIO,
                    'max_radius': max_radius,
                    'marker_position': marker_position,
                    # Lv3 angle limits; None means the judge does not check that condition.
                    'centering_lv3': centering_lv3 if marker_position is not None else None,
                    'roll_lv3': roll_lv3 if marker_position is not None else None,
                })
            if targets:
                return targets
        except Exception as e:
            rospy.logwarn('Failed to parse checkpoints payload: %s', e)

        return [default_target]

    @staticmethod
    def __lv3_angle(bands):
        """Smallest angle threshold in a band list (the Lv3 limit), or None if there are no bands."""
        angles = []
        for band in bands or []:
            if not isinstance(band, dict):
                continue
            value = band.get('angle', band.get('margin', band.get('threshold')))
            try:
                angles.append(float(value))
            except Exception:
                pass
        return min(angles) if angles else None

    # ---- attitude math: the same formulas the judge uses -------------------------------
    @staticmethod
    def __normalize_q(q):
        n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        if n <= 0.0:
            return [0.0, 0.0, 0.0, 1.0]
        return [q[0] / n, q[1] / n, q[2] / n, q[3] / n]

    @staticmethod
    def __normalize_v(v):
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n <= 1e-9:
            return [0.0, 0.0, 0.0]
        return [v[0] / n, v[1] / n, v[2] / n]

    def __rotate(self, v, q):
        """Rotate vector v by quaternion q (v' = q v q*)."""
        qx, qy, qz, qw = self.__normalize_q(q)
        vx, vy, vz = v
        t0 = qw * vx + qy * vz - qz * vy
        t1 = qw * vy - qx * vz + qz * vx
        t2 = qw * vz + qx * vy - qy * vx
        t3 = -qx * vx - qy * vy - qz * vz
        return [t0 * qw - t3 * qx - t1 * qz + t2 * qy,
                t1 * qw - t3 * qy + t0 * qz - t2 * qx,
                t2 * qw - t3 * qz - t0 * qy + t1 * qx]

    @staticmethod
    def __angle_between_deg(a, b):
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
        return math.degrees(math.acos(dot))

    def __twist_deg(self, q, axis):
        qx, qy, qz, qw = self.__normalize_q(q)
        if qw < 0.0:
            qx, qy, qz, qw = -qx, -qy, -qz, -qw
        return math.degrees(2.0 * math.atan2(qx * axis[0] + qy * axis[1] + qz * axis[2], qw))

    @staticmethod
    def __q_multiply(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return [aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz]

    def __compensated_command(self, target_q, commanded_q, actual_q):
        """Command that cancels a repeatable controller error.

        If commanding c ends at a = c * e (e = error in the body frame), then
        e = c^-1 * a and commanding t * e^-1 lands on the target t.
        """
        c = self.__normalize_q(commanded_q)
        a = self.__normalize_q(actual_q)
        t = self.__normalize_q(target_q)
        c_inv = [-c[0], -c[1], -c[2], c[3]]
        error = self.__q_multiply(c_inv, a)
        error_inv = [-error[0], -error[1], -error[2], error[3]]
        return self.__normalize_q(self.__q_multiply(t, error_inv))

    def __rotation_deg(self, qa, qb):
        """Angle of the rotation between two orientations, in degrees."""
        a, b = self.__normalize_q(qa), self.__normalize_q(qb)
        dot = abs(max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])))
        return math.degrees(2.0 * math.acos(dot))

    def __pose_errors(self, target, position, orientation):
        """(distance [m], centering [deg] or None, roll [deg] or None) as the judge computes them."""
        distance = self.__distance(position, target['position'])
        marker = target.get('marker_position')
        if marker is None or orientation is None:
            return distance, None, None
        view_axis = self.__normalize_v([marker[i] - position[i] for i in range(3)])
        camera_forward = self.__normalize_v(self.__rotate([1.0, 0.0, 0.0], orientation))
        centering = self.__angle_between_deg(camera_forward, view_axis)
        roll_actual = self.__twist_deg(orientation, view_axis)
        roll_target = self.__twist_deg(target['quaternion'], view_axis)
        roll = abs((roll_actual - roll_target + 180.0) % 360.0 - 180.0)
        return distance, centering, roll

    def __pose_within(self, target, errors, radius_ratio, angle_ratio):
        """True if every judged condition is inside its Lv3 limit scaled by the given ratios."""
        distance, centering, roll = errors
        if distance > target.get('lv3_radius', DEFAULT_LV3_RADIUS) * radius_ratio:
            return False
        if KEEP_CURRENT_ORIENTATION:
            return True
        centering_lv3 = target.get('centering_lv3')
        roll_lv3 = target.get('roll_lv3')
        if centering_lv3 is not None and (centering is None or centering > centering_lv3 * angle_ratio):
            return False
        if roll_lv3 is not None and (roll is None or roll > roll_lv3 * angle_ratio):
            return False
        return True

    def __current_errors(self, target):
        position = self.__get_current_position()
        if position is None:
            return None
        return self.__pose_errors(target, position, self.__get_current_orientation())

    def __get_current_turn_rate(self):
        nav = self.__nav
        if nav is None:
            return None
        w = nav.twist.angular
        return math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)

    def __callback_nav(self, data):
        self.__nav = data

    def __wait_for_nav(self, timeout_sec=5.0):
        deadline = rospy.get_rostime().to_sec() + timeout_sec
        while self.__nav is None and not rospy.is_shutdown():
            if rospy.get_rostime().to_sec() > deadline:
                break
            rospy.sleep(0.05)
        return self.__nav

    def __get_current_position(self):
        """Latest robot position; None if navigation is not available."""
        nav = self.__nav or self.__wait_for_nav()
        if nav is None:
            rospy.logwarn('Could not read current position')
            return None
        p = nav.pose.pose.position
        return [float(p.x), float(p.y), float(p.z)]

    def __get_current_orientation(self):
        nav = self.__nav
        if nav is None:
            return None
        q = nav.pose.pose.orientation
        return [float(q.x), float(q.y), float(q.z), float(q.w)]

    def __get_current_speed(self):
        nav = self.__nav
        if nav is None:
            return None
        v = nav.twist.linear
        return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

    def __now(self):
        """Simulation clock in seconds (the judge measures mission time in sim time)."""
        if self.__use_sim_time:
            return rospy.get_time()
        nav = self.__nav
        if nav is not None and nav.pose.header.stamp.to_sec() > 0:
            return nav.pose.header.stamp.to_sec()
        return rospy.get_time()

    def __leg_rotation_deg(self, qa, qb):
        if KEEP_CURRENT_ORIENTATION or qa is None or qb is None:
            return 0.0
        return self.__rotation_deg(qa, qb)

    def __fly_sec(self, distance):
        return self.__fly_model[0] + self.__fly_model[1] * distance

    def __turn_sec(self, rotation):
        if rotation <= 0.0:
            return 0.0
        return self.__turn_model[0] + self.__turn_model[1] * rotation

    def __estimate_leg_sec(self, a, b, qa=None, qb=None):
        """Estimated seconds for one leg: fly, then turn in place (padded)."""
        seconds = self.__fly_sec(self.__distance(a, b)) + self.__turn_sec(self.__leg_rotation_deg(qa, qb))
        return seconds * EST_SAFETY_FACTOR

    @staticmethod
    def __fit_line(samples, model, min_spread, slope_range, base_range):
        """Least-squares line y = base + slope * x; keeps the old model if the x values are too close."""
        if len(samples) < 2:
            if samples:  # one sample: keep the slope, move the base so the line passes through it
                x, y = samples[0]
                model[0] = min(base_range[1], max(base_range[0], y - model[1] * x))
            return model
        xs = [x for x, _ in samples]
        if max(xs) - min(xs) < min_spread:
            mean_x = sum(xs) / len(xs)
            mean_y = sum(y for _, y in samples) / len(samples)
            model[0] = min(base_range[1], max(base_range[0], mean_y - model[1] * mean_x))
            return model
        n = float(len(samples))
        mean_x = sum(xs) / n
        mean_y = sum(y for _, y in samples) / n
        var = sum((x - mean_x) ** 2 for x in xs)
        cov = sum((x - mean_x) * (y - mean_y) for x, y in samples)
        slope = min(slope_range[1], max(slope_range[0], cov / var))
        base = min(base_range[1], max(base_range[0], mean_y - slope * mean_x))
        return [base, slope]

    def __learn_leg_time(self, distance, rotation, fly_seconds, turn_seconds):
        """Re-fit the fly and turn lines from the measured phases of a real leg."""
        if fly_seconds is not None:
            self.__fly_samples.append((distance, fly_seconds))
            self.__fly_model = self.__fit_line(self.__fly_samples, self.__fly_model, 0.3, (3.0, 40.0), (0.0, 40.0))
        if turn_seconds is not None and rotation > 5.0 and not KEEP_CURRENT_ORIENTATION:
            self.__turn_samples.append((rotation, turn_seconds))
            self.__turn_model = self.__fit_line(self.__turn_samples, self.__turn_model, 20.0, (0.01, 0.5), (0.0, 20.0))

    @staticmethod
    def __distance(a, b):
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def __plan_route(self, targets, start_pos, goal_id, start_q=None):
        """Fastest order visiting every checkpoint once, ending at the goal.

        Exact Held-Karp dynamic programming (travelling salesman, path version).
        Cost uses the current fly and in-place turn time models. The goal, when
        present, is kept last. For larger courses use a greedy route followed
        by improving 2-opt reversals instead of checkpoint-ID order.
        """
        goal = [t for t in targets if t['checkpoint_id'] == goal_id]
        others = [t for t in targets if t['checkpoint_id'] != goal_id]
        if start_pos is None:
            start_pos = others[0]['position'] if others else [0.0, 0.0, 0.0]
        n = len(others)
        if not targets:
            return []
        if n <= 1:
            return others + goal

        dist = self.__distance
        pos = [t['position'] for t in others]
        quat = [t['quaternion'] for t in others]
        end = goal[0]['position'] if goal else None
        end_q = goal[0]['quaternion'] if goal else None

        def leg(pa, qa, pb, qb):
            return self.__fly_sec(dist(pa, pb)) + self.__turn_sec(self.__leg_rotation_deg(qa, qb))

        cost_matrix = [[leg(pos[j], quat[j], pos[k], quat[k]) for k in range(n)] for j in range(n)]
        start_cost = [leg(start_pos, start_q, pos[j], quat[j]) for j in range(n)]
        end_cost = [leg(pos[j], quat[j], end, end_q) if end is not None else 0.0 for j in range(n)]

        if n > 15:
            # Greedy nearest-next route, then repeatedly apply best-improvement
            # 2-opt reversals. This keeps every checkpoint and the fixed goal.
            remaining = set(range(n))
            order_indices = []
            p, q = start_pos, start_q
            while remaining:
                j = min(remaining, key=lambda k: leg(p, q, pos[k], quat[k]))
                order_indices.append(j)
                remaining.remove(j)
                p, q = pos[j], quat[j]

            def route_cost(indices):
                route_cost_value = start_cost[indices[0]]
                for a, b in zip(indices, indices[1:]):
                    route_cost_value += cost_matrix[a][b]
                if end is not None:
                    route_cost_value += end_cost[indices[-1]]
                return route_cost_value

            improved = True
            while improved:
                improved = False
                best_cost = route_cost(order_indices)
                best_order = order_indices
                for i in range(n - 1):
                    for k in range(i + 1, n):
                        candidate = order_indices[:i] + list(reversed(order_indices[i:k + 1])) + order_indices[k + 1:]
                        candidate_cost = route_cost(candidate)
                        if candidate_cost + 1e-9 < best_cost:
                            best_cost, best_order, improved = candidate_cost, candidate, True
                order_indices = best_order
            order = [others[j] for j in order_indices]
            planned_total = route_cost(order_indices)
            id_indices = list(range(n))
            id_total = route_cost(id_indices)
            rospy.loginfo('route planned (heuristic): %s | estimated %.1f s (ID order %.1f s)',
                          ' -> '.join(str(t['checkpoint_id']) for t in order + goal),
                          planned_total, id_total)
            return order + goal

        INF = float('inf')
        full = (1 << n) - 1
        dp = [[INF] * n for _ in range(1 << n)]
        parent = [[-1] * n for _ in range(1 << n)]
        for j in range(n):
            dp[1 << j][j] = start_cost[j]

        for mask in range(1, 1 << n):
            row = dp[mask]
            for j in range(n):
                cost = row[j]
                if cost == INF or not (mask >> j) & 1:
                    continue
                costs_j = cost_matrix[j]
                for k in range(n):
                    if (mask >> k) & 1:
                        continue
                    nmask = mask | (1 << k)
                    value = cost + costs_j[k]
                    if value < dp[nmask][k]:
                        dp[nmask][k] = value
                        parent[nmask][k] = j

        def total(j):
            return dp[full][j] + end_cost[j]

        last = min(range(n), key=total)
        order = []
        mask, j = full, last
        while j != -1:
            order.append(others[j])
            prev = parent[mask][j]
            mask ^= 1 << j
            j = prev
        order.reverse()

        def route_stats(route):
            p, q = start_pos, start_q
            meters, degrees = 0.0, 0.0
            for t in route:
                meters += dist(p, t['position'])
                degrees += self.__leg_rotation_deg(q, t['quaternion'])
                p, q = t['position'], t['quaternion']
            return meters, degrees

        planned_m, planned_deg = route_stats(order + goal)
        id_m, id_deg = route_stats(others + goal)
        id_indices = list(range(n))
        id_total = start_cost[id_indices[0]] + sum(cost_matrix[i][i + 1] for i in range(n - 1)) + end_cost[id_indices[-1]]
        rospy.loginfo('route planned: %s | %.2f m, %.0f deg of turning, ~%.1f s '
                      '(ID order: %.2f m, %.0f deg, ~%.1f s)',
                      ' -> '.join(str(t['checkpoint_id']) for t in order + goal),
                      planned_m, planned_deg, total(last),
                      id_m, id_deg, id_total)
        return order + goal

    def __move_to_checkpoint(self, checkpoint_target):
        """Move toward a checkpoint.

        Returns:
          'close'   fast accept: every judged condition safely inside Lv3 and nearly still
          'arrived' controller success and the pose is safely inside Lv3
          'rough'   controller success but the pose is still outside the safe limits
          'failed'  the move did not complete
        """
        position = checkpoint_target['position']
        quaternion = checkpoint_target.get('command_quaternion') or checkpoint_target['quaternion']
        if KEEP_CURRENT_ORIENTATION:
            current_q = self.__get_current_orientation()
            if current_q is not None:
                quaternion = current_q
        accept_radius = checkpoint_target.get('accept_radius', DEFAULT_LV3_RADIUS * ACCEPT_RATIO)
        rospy.loginfo(
            'moving to checkpoint_id=%d: x=%.3f y=%.3f z=%.3f qx=%.4f qy=%.4f qz=%.4f qw=%.4f',
            checkpoint_target['checkpoint_id'],
            position[0], position[1], position[2],
            quaternion[0], quaternion[1], quaternion[2], quaternion[3]
        )

        target = PoseStamped()
        target.pose.position.x = position[0]
        target.pose.position.y = position[1]
        target.pose.position.z = position[2]
        target.pose.orientation.x = quaternion[0]
        target.pose.orientation.y = quaternion[1]
        target.pose.orientation.z = quaternion[2]
        target.pose.orientation.w = quaternion[3]

        command_type = CtlStatusType(type=CtlStatusType.MOVE_TO_ABSOLUTE_TARGET)
        goal = CtlCommandGoal(target=target, type=command_type)
        self.__action_active = True
        started = self.__now()
        stable = 0
        best_distance = float('inf')
        last_progress = started
        try:
            self.__command.send_goal(goal)
            while not rospy.is_shutdown():
                if self.__command.wait_for_result(rospy.Duration(0.1)):
                    result = self.__command.get_result()
                    rospy.loginfo('move command result: %s', result)
                    if result is not None and result.type == CtlCommandResult.TERMINATE_SUCCESS:
                        return self.__wait_until_safe(checkpoint_target)
                    return 'failed'

                current = self.__get_current_position()
                now = self.__now()
                if current is not None:
                    distance = self.__distance(current, position)
                    if self.__position_reached_at is None and distance <= accept_radius:
                        self.__position_reached_at = now  # end of the fly phase, start of the turn
                    if distance < best_distance - 0.01:
                        best_distance = distance
                        last_progress = now
                    elif distance < accept_radius:
                        last_progress = now  # settling at the target counts as progress

                if FAST_ACCEPT:
                    if self.__is_safe_and_still(checkpoint_target):
                        stable += 1
                    else:
                        stable = 0
                    if stable >= ACCEPT_STABLE_SAMPLES:
                        self.__log_pose('fast accept', checkpoint_target)
                        return 'close'

                if now - last_progress > MOVE_STALL_SEC or now - started > MOVE_TIMEOUT_SEC:
                    rospy.logwarn('move to checkpoint_id=%d stopped making progress or timed out',
                                  checkpoint_target['checkpoint_id'])
                    self.__cancel_move()
                    return 'failed'
            self.__cancel_move()
            rospy.logwarn('move command cancelled by node shutdown')
            return 'failed'
        finally:
            self.__action_active = False

    def __is_safe_and_still(self, target, ratio=None):
        errors = self.__current_errors(target)
        radius_ratio = ACCEPT_RATIO if ratio is None else ratio
        angle_ratio = ACCEPT_ANGLE_RATIO if ratio is None else ratio
        if errors is None or not self.__pose_within(target, errors, radius_ratio, angle_ratio):
            return False
        speed = self.__get_current_speed()
        if speed is None or speed > ACCEPT_MAX_SPEED:
            return False
        if not KEEP_CURRENT_ORIENTATION:
            rate = self.__get_current_turn_rate()
            if rate is None or rate > ACCEPT_MAX_RATE:
                return False
        return True

    @staticmethod
    def __error_score(target, errors):
        """How far outside Lv3 a pose is (largest error relative to its Lv3 limit)."""
        if errors is None:
            return float('inf')
        distance, centering, roll = errors
        ratios = [distance / target.get('lv3_radius', DEFAULT_LV3_RADIUS)]
        if centering is not None and target.get('centering_lv3'):
            ratios.append(centering / target['centering_lv3'])
        if roll is not None and target.get('roll_lv3'):
            ratios.append(roll / target['roll_lv3'])
        return max(ratios)

    def __log_pose(self, label, target):
        errors = self.__current_errors(target)
        if errors is None:
            rospy.loginfo('%s checkpoint_id=%d: pose unavailable', label, target['checkpoint_id'])
            return
        distance, centering, roll = errors
        rospy.loginfo('%s checkpoint_id=%d: distance=%.3f m centering=%s roll=%s speed=%.3f m/s',
                      label, target['checkpoint_id'], distance,
                      '%.1f deg' % centering if centering is not None else '-',
                      '%.1f deg' % roll if roll is not None else '-',
                      self.__get_current_speed() or 0.0)

    def __wait_until_safe(self, target):
        """After the controller reports success, wait briefly for the pose to settle inside the safe limits."""
        deadline = self.__now() + SETTLE_WAIT_SEC
        stable = 0
        while not rospy.is_shutdown():
            if self.__is_safe_and_still(target, ARRIVED_RATIO):
                stable += 1
                if stable >= ACCEPT_STABLE_SAMPLES:
                    self.__log_pose('arrived', target)
                    return 'arrived'
            else:
                stable = 0
            if self.__now() > deadline:
                break
            rospy.sleep(0.1)
        self.__log_pose('arrived but not safe', target)
        return 'rough'

    def __cancel_move(self):
        """Cancel the active move and give the controller a moment to settle the goal."""
        try:
            self.__command.cancel_goal()
            self.__command.wait_for_result(rospy.Duration(1.0))
        except Exception as e:
            rospy.logwarn('cancel move failed: %s', e)

    def __visit_checkpoint(self, checkpoint_target):
        """Move to a checkpoint and report it. Returns True if the judge accepted it."""
        checkpoint_id = checkpoint_target['checkpoint_id']
        position = checkpoint_target['position']
        max_radius = checkpoint_target.get('max_radius', DEFAULT_LV3_RADIUS)

        status = 'failed'
        target = dict(checkpoint_target)
        previous_score = None
        for attempt in range(MOVE_RETRIES + 1):
            status = self.__move_to_checkpoint(target)
            if status == 'rough':
                # Arrived but outside our safe margin. Inside the real Lv3 limits is still fine;
                # otherwise re-send once with an orientation that cancels the measured error, and
                # on the last attempt report anyway (a lower level still scores more than skipping).
                errors = self.__current_errors(checkpoint_target)
                if errors is not None and self.__pose_within(checkpoint_target, errors, 1.0, 1.0):
                    break
                score = self.__error_score(checkpoint_target, errors)
                if previous_score is not None and score >= previous_score * 0.8:
                    self.__correction_useless = True
                    rospy.logwarn('correction did not help; no more corrections this run')
                previous_score = score
                actual_q = self.__get_current_orientation()
                if attempt < MOVE_RETRIES and not self.__correction_useless and actual_q is not None:
                    commanded_q = target.get('command_quaternion') or checkpoint_target['quaternion']
                    target['command_quaternion'] = self.__compensated_command(
                        checkpoint_target['quaternion'], commanded_q, actual_q)
                    rospy.logwarn('checkpoint_id=%d outside Lv3 after arriving, re-sending corrected move',
                                  checkpoint_id)
                    continue
                rospy.logwarn('checkpoint_id=%d outside Lv3, reporting anyway', checkpoint_id)
                break
            if status != 'failed' or rospy.is_shutdown():
                break
            current = self.__get_current_position()
            if current is not None and self.__distance(current, position) <= max_radius:
                rospy.logwarn('move failed but checkpoint_id=%d is within scoring range, reporting', checkpoint_id)
                status = 'close'
                break
            rospy.logwarn('move to checkpoint_id=%d failed (attempt %d)', checkpoint_id, attempt + 1)

        if status == 'failed':
            rospy.logwarn('skipping checkpoint_id=%d: could not reach it', checkpoint_id)
            return False

        # Each checkpoint can only be reported once, so report while the controller still holds the pose.
        self.__log_pose('report', checkpoint_target)
        accepted = self.__notify_checkpoint_passed(checkpoint_id)
        if status == 'close':
            self.__cancel_move()
        if not accepted:
            rospy.logwarn('checkpoint_id=%d not accepted', checkpoint_id)
        return accepted

    def __run_user_flow(self, msg):
        try:
            if not self.__notify_mission_start():
                return
            mission_start = self.__now()

            # USER EDIT AREA: define route planning and game-specific flow here.
            # ***********************************************
            targets = self.__resolve_checkpoint_targets()
            start_pos = self.__get_current_position()
            start_q = self.__get_current_orientation()
            try:
                targets = self.__plan_route(targets, start_pos, self.__goal_checkpoint_id, start_q)
            except Exception as e:
                rospy.logwarn('Route planning failed, using ID order: %s', e)

            goal = targets[-1] if targets and targets[-1]['checkpoint_id'] == self.__goal_checkpoint_id else None
            budget = TIME_LIMIT_SEC - TIME_SAFETY_MARGIN_SEC
            current_pos = start_pos or (targets[0]['position'] if targets else [0.0, 0.0, 0.0])
            current_q = start_q
            passed = 0

            for checkpoint_target in targets:
                if rospy.is_shutdown():
                    break
                checkpoint_id = checkpoint_target['checkpoint_id']
                elapsed = self.__now() - mission_start

                # Time guard: only take a checkpoint if we can still reach the goal in time afterwards.
                if goal is not None and checkpoint_target is not goal:
                    needed = self.__estimate_leg_sec(current_pos, checkpoint_target['position'],
                                                     current_q, checkpoint_target['quaternion']) \
                        + self.__estimate_leg_sec(checkpoint_target['position'], goal['position'],
                                                  checkpoint_target['quaternion'], goal['quaternion'])
                    if elapsed + needed > budget:
                        rospy.logwarn('time guard: skip checkpoint_id=%d (elapsed %.1f s + needed %.1f s > %.1f s)',
                                      checkpoint_id, elapsed, needed, budget)
                        continue

                leg_start = self.__now()
                leg_distance = self.__distance(current_pos, checkpoint_target['position'])
                leg_rotation = self.__leg_rotation_deg(current_q, checkpoint_target['quaternion'])
                self.__position_reached_at = None
                if self.__visit_checkpoint(checkpoint_target):
                    passed += 1

                # Learn the real fly and turn phases to sharpen the planner and the time guard.
                leg_end = self.__now()
                reached = self.__position_reached_at
                fly_sec = (reached - leg_start) if reached is not None else None
                turn_sec = (leg_end - reached) if reached is not None else None
                self.__learn_leg_time(leg_distance, leg_rotation, fly_sec, turn_sec)
                current_pos = self.__get_current_position() or checkpoint_target['position']
                current_q = self.__get_current_orientation() or checkpoint_target['quaternion']
                rospy.loginfo('leg to checkpoint_id=%d: %.1f s (fly %s for %.2f m, turn %s for %.0f deg) '
                              'model: fly %.1f s + %.1f s/m, turn %.1f s + %.3f s/deg, elapsed %.1f s',
                              checkpoint_id, leg_end - leg_start,
                              '%.1f s' % fly_sec if fly_sec is not None else '-', leg_distance,
                              '%.1f s' % turn_sec if turn_sec is not None else '-', leg_rotation,
                              self.__fly_model[0], self.__fly_model[1],
                              self.__turn_model[0], self.__turn_model[1], leg_end - mission_start)

            rospy.loginfo('checkpoints accepted: %d/%d, mission elapsed %.1f s',
                          passed, len(targets), self.__now() - mission_start)
            # ***********************************************

            if not rospy.is_shutdown():
                self.__notify_mission_finished()
        except Exception as exc:
            rospy.logerr('user flow failed: %s', exc)
            # Still finish the mission so the passed checkpoints and goal count.
            try:
                if not rospy.is_shutdown():
                    self.__notify_mission_finished()
            except Exception as finish_exc:
                rospy.logerr('mission_finished after failure also failed: %s', finish_exc)

    def __callback_start(self, msg):
        if self.__started:
            rospy.logwarn('start callback is already processed')
            return
        self.__started = True

        rospy.loginfo('start %s', msg)
        self.__run_user_flow(msg)

    # Optional subscriber callback example.
    # def __callback_camera_image(self, data):
    #     rospy.loginfo('camera image: width=%d height=%d encoding=%s',
    #                   data.width, data.height, data.encoding)

    def __stop_processing(self, request):
        try:
            if self.__action_active:
                self.__command.cancel_goal()
            rospy.loginfo('finish processing')
            return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.SUCCESS)
        except Exception as exc:
            rospy.logerr('stop processing failed: %s', exc)
            return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.ERROR)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    UserTemplate().run()
