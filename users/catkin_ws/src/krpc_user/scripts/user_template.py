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
# Strategy settings (beginner course: only the checkpoint POSITION is scored)
# ---------------------------------------------------------------------------
# Keep the robot's current orientation instead of turning to the checkpoint
# attitude. Beginner judging ignores attitude, so turning only wastes time.
KEEP_CURRENT_ORIENTATION = True

# Fast stop: report the checkpoint as soon as the robot is close enough and
# nearly still, instead of waiting for the controller's final "arrived".
FAST_ACCEPT = True
ACCEPT_RATIO = 0.5             # accept within this fraction of the Lv3 radius
DEFAULT_LV3_RADIUS = 0.10      # [m] used when score_bands are missing
ACCEPT_MAX_SPEED = 0.02        # [m/s] "nearly still"
ACCEPT_STABLE_SAMPLES = 3      # consecutive 0.1 s samples that must pass
MOVE_STALL_SEC = 20.0          # give up on a move that made no progress for this long
MOVE_TIMEOUT_SEC = 280.0       # hard cap for a single move
MOVE_RETRIES = 1               # re-send a failed move this many times

# Time guard: the web score dropped to 0 when the mission ran past 5:00.
# Skip checkpoints that would not fit and always finish at the goal in time.
TIME_LIMIT_SEC = 300.0
TIME_SAFETY_MARGIN_SEC = 20.0
EST_LEG_OVERHEAD_SEC = 15.0    # initial guess per stop; learned during the run
EST_SEC_PER_METER = 10.0       # initial guess; learned during the run
EST_SAFETY_FACTOR = 1.1        # pad every time estimate by 10 %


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
        self.__leg_overhead = EST_LEG_OVERHEAD_SEC
        self.__sec_per_meter = EST_SEC_PER_METER
        self.__time_scale = 1.0
        self.__leg_history = []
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
                attitude = checkpoint.get('attitude')
                if isinstance(attitude, dict):
                    attitude_quaternion = attitude.get('quaternion')
                    if isinstance(attitude_quaternion, list) and len(attitude_quaternion) >= 4:
                        quaternion = attitude_quaternion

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
                    'accept_radius': lv3_radius * ACCEPT_RATIO,
                    'max_radius': max_radius,
                })
            if targets:
                return targets
        except Exception as e:
            rospy.logwarn('Failed to parse checkpoints payload: %s', e)

        return [default_target]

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

    def __estimate_leg_sec(self, a, b):
        base = self.__leg_overhead + self.__sec_per_meter * self.__distance(a, b)
        return base * self.__time_scale * EST_SAFETY_FACTOR

    def __learn_leg_time(self, distance, seconds):
        """Update the leg-time model (time = overhead + sec_per_meter * distance) from a real leg."""
        self.__leg_history.append((distance, seconds))
        ds = [d for d, _ in self.__leg_history]
        if len(self.__leg_history) >= 2 and max(ds) - min(ds) > 0.3:
            # Least-squares line through all legs so far.
            n = float(len(self.__leg_history))
            mean_d = sum(ds) / n
            mean_t = sum(t for _, t in self.__leg_history) / n
            var = sum((d - mean_d) ** 2 for d in ds)
            cov = sum((d - mean_d) * (t - mean_t) for d, t in self.__leg_history)
            slope = min(60.0, max(3.0, cov / var))
            self.__sec_per_meter = slope
            self.__leg_overhead = min(60.0, max(3.0, mean_t - slope * mean_d))
            self.__time_scale = 1.0
        else:
            # Not enough spread yet: scale the default model; react fast when slower than expected.
            observed = seconds / max(1.0, EST_LEG_OVERHEAD_SEC + EST_SEC_PER_METER * distance)
            blended = 0.5 * self.__time_scale + 0.5 * observed
            self.__time_scale = max(0.5, max(observed, blended) if observed > self.__time_scale else blended)

    @staticmethod
    def __distance(a, b):
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def __plan_route(self, targets, start_pos, goal_id):
        """Shortest order visiting every checkpoint once, ending at the goal.

        Exact Held-Karp dynamic programming (travelling salesman, path version).
        At most 11 non-goal checkpoints -> 2^11 * 11^2 steps, well under a second.
        Falls back to the given order if anything is missing.
        """
        goal = [t for t in targets if t['checkpoint_id'] == goal_id]
        others = [t for t in targets if t['checkpoint_id'] != goal_id]
        if start_pos is None:
            start_pos = others[0]['position'] if others else [0.0, 0.0, 0.0]
        n = len(others)
        if n <= 1:
            return others + goal
        if n > 15:
            rospy.logwarn('Too many checkpoints (%d) for exact planning; using ID order', n)
            return others + goal

        dist = self.__distance
        pos = [t['position'] for t in others]
        end = goal[0]['position'] if goal else None

        INF = float('inf')
        full = (1 << n) - 1
        dp = [[INF] * n for _ in range(1 << n)]
        parent = [[-1] * n for _ in range(1 << n)]
        for j in range(n):
            dp[1 << j][j] = dist(start_pos, pos[j])

        for mask in range(1, 1 << n):
            row = dp[mask]
            for j in range(n):
                cost = row[j]
                if cost == INF or not (mask >> j) & 1:
                    continue
                for k in range(n):
                    if (mask >> k) & 1:
                        continue
                    nmask = mask | (1 << k)
                    value = cost + dist(pos[j], pos[k])
                    if value < dp[nmask][k]:
                        dp[nmask][k] = value
                        parent[nmask][k] = j

        def total(j):
            return dp[full][j] + (dist(pos[j], end) if end is not None else 0.0)

        last = min(range(n), key=total)
        order = []
        mask, j = full, last
        while j != -1:
            order.append(others[j])
            prev = parent[mask][j]
            mask ^= 1 << j
            j = prev
        order.reverse()

        id_order_len = dist(start_pos, pos[0]) + sum(dist(pos[i], pos[i + 1]) for i in range(n - 1))
        if end is not None:
            id_order_len += dist(pos[-1], end)
        rospy.loginfo('route planned: %s | %.2f m (ID order would be %.2f m)',
                      ' -> '.join(str(t['checkpoint_id']) for t in order + goal),
                      total(last), id_order_len)
        return order + goal

    def __move_to_checkpoint(self, checkpoint_target):
        """Move toward a checkpoint.

        Returns 'arrived' (controller success), 'close' (fast accept: within the
        accept radius and nearly still) or 'failed'.
        """
        position = checkpoint_target['position']
        quaternion = checkpoint_target['quaternion']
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
                        return 'arrived'
                    return 'failed'

                current = self.__get_current_position()
                now = self.__now()
                if current is not None:
                    distance = self.__distance(current, position)
                    if distance < best_distance - 0.01:
                        best_distance = distance
                        last_progress = now
                    elif distance < accept_radius:
                        last_progress = now  # settling at the target counts as progress

                if FAST_ACCEPT:
                    speed = self.__get_current_speed()
                    if current is not None and speed is not None \
                            and self.__distance(current, position) <= accept_radius \
                            and speed <= ACCEPT_MAX_SPEED:
                        stable += 1
                    else:
                        stable = 0
                    if stable >= ACCEPT_STABLE_SAMPLES:
                        rospy.loginfo('fast accept checkpoint_id=%d: distance=%.3f m speed=%.3f m/s',
                                      checkpoint_target['checkpoint_id'],
                                      self.__distance(current, position), speed)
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
        for attempt in range(MOVE_RETRIES + 1):
            status = self.__move_to_checkpoint(checkpoint_target)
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
            try:
                targets = self.__plan_route(targets, start_pos, self.__goal_checkpoint_id)
            except Exception as e:
                rospy.logwarn('Route planning failed, using ID order: %s', e)

            goal = targets[-1] if targets and targets[-1]['checkpoint_id'] == self.__goal_checkpoint_id else None
            budget = TIME_LIMIT_SEC - TIME_SAFETY_MARGIN_SEC
            current_pos = start_pos or (targets[0]['position'] if targets else [0.0, 0.0, 0.0])
            passed = 0

            for checkpoint_target in targets:
                if rospy.is_shutdown():
                    break
                checkpoint_id = checkpoint_target['checkpoint_id']
                elapsed = self.__now() - mission_start

                # Time guard: only take a checkpoint if we can still reach the goal in time afterwards.
                if goal is not None and checkpoint_target is not goal:
                    needed = self.__estimate_leg_sec(current_pos, checkpoint_target['position']) \
                        + self.__estimate_leg_sec(checkpoint_target['position'], goal['position'])
                    if elapsed + needed > budget:
                        rospy.logwarn('time guard: skip checkpoint_id=%d (elapsed %.1f s + needed %.1f s > %.1f s)',
                                      checkpoint_id, elapsed, needed, budget)
                        continue

                leg_start = self.__now()
                leg_distance = self.__distance(current_pos, checkpoint_target['position'])
                if self.__visit_checkpoint(checkpoint_target):
                    passed += 1

                # Learn the real leg times to sharpen the time guard.
                leg_sec = self.__now() - leg_start
                self.__learn_leg_time(leg_distance, leg_sec)
                current_pos = self.__get_current_position() or checkpoint_target['position']
                rospy.loginfo('leg to checkpoint_id=%d: %.1f s for %.2f m '
                              '(model %.1f s + %.1f s/m x%.2f, elapsed %.1f s)',
                              checkpoint_id, leg_sec, leg_distance, self.__leg_overhead,
                              self.__sec_per_meter, self.__time_scale, self.__now() - mission_start)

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
