#!/usr/bin/python3
# -*- coding:utf-8 -*-
import collections
import json
import math
import rospy
import actionlib
from platform_msgs.msg import UserLogic
from platform_msgs.srv import StopProcessingUserNode, StopProcessingUserNodeResponse
from geometry_msgs.msg import PoseStamped, WrenchStamped
from krpc_ib2_msgs.srv import MissionStart, MissionFinished, CheckPoints
from krpc_ib2_msgs.msg import CheckpointPassedAction, CheckpointPassedGoal
from ib2_msgs.msg import CtlCommandAction, CtlCommandGoal, CtlCommandResult, CtlStatusType
from ib2_msgs.msg import Navigation, CtlStatus

LV3_RADIUS = 0.10
LV3_ANGLE = 10.0
SAFE_RATIO = 0.5
MAX_SPEED = 0.05
MAX_TURN_RATE = 0.35
STABLE_SAMPLES = 10
SETTLE_SEC = 6.0
STALL_SEC = 20.0

NAV_STALE_SEC = 1.0
NAV_RECOVER_SEC = 12.0
MOVE_ATTEMPTS = 3

TIME_LIMIT_SEC = 300.0
CHECKPOINT_POINTS = 10.0
GOAL_POINTS = 30.0
GOAL_NEEDS_ALL_CHECKPOINTS = True
SAFETY_MARGIN_SEC = 10.0

WRENCH_ENABLED = True
WRENCH_MIN_DIST = 0.35
WRENCH_RATE_HZ = 50.0
MASS = 3.216
INERTIA = 0.014
FORCE_MAX = 0.09
TORQUE_MAX = 0.0025
BRAKE_ACCEL = 0.018
SPEED_MAX = 0.30
SPEED_GAIN = 1.5
ATT_KP = 0.6
ATT_KD = 1.2
TURN_RATE_MAX = 0.35
HANDOVER_DIST = 0.12
HANDOVER_SPEED = 0.04
HANDOVER_TURN_DEG = 15.0
WRENCH_TIMEOUT_FACTOR = 2.5
WRENCH_OVERSHOOT = 0.25
VEL_WINDOW_SEC = 0.2
HYBRID_FINISH_SEC = 5.0
FLY_BASE, FLY_PER_M = 9.0, 8.0
TURN_BASE, TURN_PER_DEG = 5.0, 0.05
INITIAL_TIME_SCALE = 1.00
MEASURED_PADDING = 1.05
TIME_SCALE_RANGE = (0.6, 1.6)


def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 1e-9 else [0.0, 0.0, 0.0]


def qnorm(q):
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q] if n > 0 else [0.0, 0.0, 0.0, 1.0]


def rotate(v, q):
    qx, qy, qz, qw = qnorm(q)
    t = [2.0 * (qy * v[2] - qz * v[1]),
         2.0 * (qz * v[0] - qx * v[2]),
         2.0 * (qx * v[1] - qy * v[0])]
    return [v[0] + qw * t[0] + qy * t[2] - qz * t[1],
            v[1] + qw * t[1] + qz * t[0] - qx * t[2],
            v[2] + qw * t[2] + qx * t[1] - qy * t[0]]


def twist_deg(q, axis):
    qx, qy, qz, qw = qnorm(q)
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return math.degrees(2.0 * math.atan2(qx * axis[0] + qy * axis[1] + qz * axis[2], qw))


def rotation_deg(qa, qb):
    a, b = qnorm(qa), qnorm(qb)
    dot = abs(max(-1.0, min(1.0, sum(a[i] * b[i] for i in range(4)))))
    return math.degrees(2.0 * math.acos(dot))


def profile_seconds(distance, accel, top):
    if distance <= 0.0:
        return 0.0
    if distance <= top * top / accel:
        return 2.0 * math.sqrt(distance / accel)
    return distance / top + top / accel


def uses_wrench(pa, pb):
    return WRENCH_ENABLED and dist(pa, pb) >= WRENCH_MIN_DIST


def leg_seconds(pa, qa, pb, qb):
    if uses_wrench(pa, pb):
        fly = profile_seconds(dist(pa, pb), BRAKE_ACCEL, SPEED_MAX)
        turn = profile_seconds(math.radians(rotation_deg(qa, qb)),
                               TORQUE_MAX / INERTIA * 0.5, TURN_RATE_MAX)
        return max(fly, turn) + HYBRID_FINISH_SEC
    return FLY_BASE + FLY_PER_M * dist(pa, pb) + TURN_BASE + TURN_PER_DEG * rotation_deg(qa, qb)


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def qconj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def rotvec(q):
    qx, qy, qz, qw = qnorm(q)
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    s = math.sqrt(qx * qx + qy * qy + qz * qz)
    if s < 1e-9:
        return [0.0, 0.0, 0.0]
    angle = 2.0 * math.atan2(s, qw)
    return [qx / s * angle, qy / s * angle, qz / s * angle]


def wrench_command(position, orientation, velocity, spin, goal_p, goal_q):
    to_goal = [goal_p[i] - position[i] for i in range(3)]
    distance = math.sqrt(sum(x * x for x in to_goal))
    wanted = min(SPEED_MAX, math.sqrt(2.0 * BRAKE_ACCEL * max(0.0, distance - 0.5 * HANDOVER_DIST)))
    direction = unit(to_goal)
    force_world = clip_norm([MASS * SPEED_GAIN * (direction[i] * wanted - velocity[i]) for i in range(3)],
                            FORCE_MAX)
    force_body = rotate(force_world, qconj(orientation))
    error = rotvec(qmul(qconj(orientation), goal_q))
    spin_wanted = clip_norm([ATT_KP / ATT_KD * x for x in error], TURN_RATE_MAX)
    torque = clip_norm([INERTIA * ATT_KD * (spin_wanted[i] - spin[i]) for i in range(3)], TORQUE_MAX)
    return force_body, torque


def clip_norm(v, limit):
    n = math.sqrt(sum(x * x for x in v))
    return [x * limit / n for x in v] if n > limit else list(v)


def expected_score(count, all_done, finish_time):
    if finish_time > TIME_LIMIT_SEC:
        return 0.0
    points = CHECKPOINT_POINTS * (count + 1)
    if all_done or not GOAL_NEEDS_ALL_CHECKPOINTS:
        points += GOAL_POINTS
    return points * (1.0 + (TIME_LIMIT_SEC - finish_time) / TIME_LIMIT_SEC)


def plan_route(cps, goal, start_pos, start_q, budget, scale, elapsed=0.0, skipped=0):
    tail = [goal] if goal is not None else []
    start = {'position': start_pos, 'quaternion': start_q}
    total_cps = len(cps)

    def cost(a, b):
        return scale * leg_seconds(a['position'], a['quaternion'], b['position'], b['quaternion'])

    def value_of(count, seconds):
        return expected_score(count, skipped == 0 and count == total_cps, elapsed + seconds)

    def finish(order, total):
        rospy.loginfo('route planned: %s | ~%.0f s of %.0f s left, expected score %.1f (time scale %.2f)',
                      ' -> '.join(str(t['id']) for t in order + tail) or '-', total, budget,
                      value_of(len(order), total), scale)
        return order + tail, total

    goal_only = cost(start, goal) if goal is not None else 0.0
    n = len(cps)
    if n == 0:
        return finish([], goal_only)

    leg = [[cost(cps[j], cps[k]) for k in range(n)] for j in range(n)]
    first = [cost(start, cps[j]) for j in range(n)]
    last = [cost(cps[j], goal) if goal is not None else 0.0 for j in range(n)]

    inf = float('inf')
    best = [[inf] * n for _ in range(1 << n)]
    came = [[-1] * n for _ in range(1 << n)]
    for j in range(n):
        best[1 << j][j] = first[j]
    choice, choice_key = None, (value_of(0, goal_only), -goal_only)
    for mask in range(1, 1 << n):
        count = bin(mask).count('1')
        row = best[mask]
        for j in range(n):
            value = row[j]
            if value == inf or value + last[j] > budget:
                continue
            key = (value_of(count, value + last[j]), -(value + last[j]))
            if key > choice_key:
                choice, choice_key = (mask, j), key
            for k in range(n):
                if mask >> k & 1:
                    continue
                nxt = value + leg[j][k]
                if nxt < best[mask | 1 << k][k]:
                    best[mask | 1 << k][k] = nxt
                    came[mask | 1 << k][k] = j

    if choice is None:
        return finish([], goal_only)
    (mask, j), order = choice, []
    while j != -1:
        order.append(cps[j])
        mask, j = mask ^ (1 << j), came[mask][j]
    order.reverse()
    return finish(order, -choice_key[1])


class UserTemplate:
    def __init__(self):
        rospy.init_node('krpc_user')

        self.__command = actionlib.SimpleActionClient('/ctl/command', CtlCommandAction)
        self.__checkpoint_client = actionlib.SimpleActionClient('/event/checkpoint_passed', CheckpointPassedAction)

        self.__mission_start = rospy.ServiceProxy('/event/mission_start', MissionStart)
        self.__mission_finished = rospy.ServiceProxy('/event/mission_finished', MissionFinished)
        self.__checkpoints = rospy.ServiceProxy('/mission/get_checkpoints', CheckPoints)

        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)
        self.__nav = None
        self.__nav_time = 0.0
        self.__history = collections.deque(maxlen=200)
        self.__subscriber_nav = rospy.Subscriber('/sensor_fusion/navigation', Navigation, self.__callback_nav)

        self.__wrench_pub = rospy.Publisher('/ctl/wrench', WrenchStamped, queue_size=1)
        self.__wrench_failures = 0
        self.__ctl_state = -1
        self.__subscriber_ctl = rospy.Subscriber('/ctl/status', CtlStatus, self.__callback_ctl)

        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing)

        self.__started = False
        self.__action_active = False
        self.__nav_lost = False
        self.__nav_failed = False
        self.__use_sim_time = bool(rospy.get_param('/use_sim_time', False))
        rospy.set_param('/ib2_user/ready', True)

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
        self.__checkpoint_client.cancel_goal()
        return False

    @staticmethod
    def __smallest(bands, key, default):
        values = []
        for band in bands or []:
            try:
                values.append(float(band[key]))
            except Exception:
                pass
        return min(values) if values else default

    def __read_checkpoints(self):
        rospy.wait_for_service('/mission/get_checkpoints')
        res = self.__checkpoints()
        rospy.loginfo('get_checkpoints result: success=%s message=%s', res.success, res.message)
        payload = json.loads(res.message)
        goal_id = payload.get('goalpoint_id')
        targets = []
        for cp in payload.get('checkpoints', []):
            attitude = cp.get('attitude') or {}
            marker = (cp.get('marker_pose') or {}).get('position')
            targets.append({
                'id': int(cp['checkpoint_id']),
                'position': [float(x) for x in cp['position'][:3]],
                'quaternion': [float(x) for x in attitude.get('quaternion', [0.0, 0.0, 0.0, 1.0])[:4]],
                'marker': [float(x) for x in marker[:3]] if marker else None,
                'radius': self.__smallest(cp.get('score_bands'), 'radius', LV3_RADIUS),
                'centering': self.__smallest(attitude.get('centering_bands'), 'angle', LV3_ANGLE),
                'roll': self.__smallest(attitude.get('roll_bands'), 'angle', LV3_ANGLE),
            })
        return targets, (int(goal_id) if goal_id is not None else None)

    def __callback_nav(self, data):
        self.__nav = data
        self.__nav_time = rospy.get_time()
        p, q = data.pose.pose.position, data.pose.pose.orientation
        self.__history.append((self.__nav_time, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))

    def __rates(self):
        history = list(self.__history)
        if len(history) < 2:
            return None
        t1, p1, q1 = history[-1]
        old = None
        for item in reversed(history):
            if t1 - item[0] >= VEL_WINDOW_SEC:
                old = item
                break
        if old is None:
            return None
        t0, p0, q0 = old
        dt = t1 - t0
        velocity = [(p1[i] - p0[i]) / dt for i in range(3)]
        turn = rotvec(qmul(qconj(qnorm(q0)), qnorm(q1)))
        return velocity, [x / dt for x in turn]

    def __nav_alive(self):
        return self.__nav is not None and rospy.get_time() - self.__nav_time < NAV_STALE_SEC

    def __wait_for_nav(self, seconds):
        deadline = self.__now() + seconds
        while not rospy.is_shutdown() and self.__now() < deadline:
            if self.__nav_alive():
                return True
            rospy.sleep(0.2)
        return self.__nav_alive()

    def __pose(self):
        nav = self.__nav
        if nav is None or not self.__nav_alive():
            return None
        p, q, v, w = nav.pose.pose.position, nav.pose.pose.orientation, nav.twist.linear, nav.twist.angular
        return ([p.x, p.y, p.z], [q.x, q.y, q.z, q.w],
                math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2), math.sqrt(w.x ** 2 + w.y ** 2 + w.z ** 2))

    def __now(self):
        return rospy.get_time()

    def __errors(self, target):
        pose = self.__pose()
        if pose is None:
            return None
        position, orientation = pose[0], pose[1]
        distance = dist(position, target['position'])
        if target['marker'] is None:
            return distance, 0.0, 0.0
        view = unit([target['marker'][i] - position[i] for i in range(3)])
        centering = math.degrees(math.acos(max(-1.0, min(1.0, sum(
            a * b for a, b in zip(unit(rotate([1.0, 0.0, 0.0], orientation)), view))))))
        roll = twist_deg(orientation, view) - twist_deg(target['quaternion'], view)
        return distance, centering, abs((roll + 180.0) % 360.0 - 180.0)

    def __within(self, target, ratio):
        errors = self.__errors(target)
        return (errors is not None and errors[0] <= target['radius'] * ratio
                and errors[1] <= target['centering'] * ratio and errors[2] <= target['roll'] * ratio)

    def __safe_and_still(self, target, ratio):
        pose = self.__pose()
        return (pose is not None and pose[2] <= MAX_SPEED and pose[3] <= MAX_TURN_RATE
                and self.__within(target, ratio))

    def __log_pose(self, label, target):
        errors = self.__errors(target)
        if errors is not None:
            rospy.loginfo('%s checkpoint_id=%d: distance=%.3f m centering=%.1f deg roll=%.1f deg',
                          label, target['id'], errors[0], errors[1], errors[2])

    def __publish_wrench(self, force, torque):
        msg = WrenchStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'body'
        msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z = force
        msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z = torque
        self.__wrench_pub.publish(msg)

    def __stop_wrench(self):
        for _ in range(3):
            self.__publish_wrench((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            rospy.sleep(0.02)

    def __callback_ctl(self, data):
        self.__ctl_state = data.type.type

    def __pause_controller(self):
        pose = PoseStamped()
        pose.header.frame_id = 'iss_body'
        pose.pose.orientation.w = 1.0
        goal = CtlCommandGoal(target=pose, type=CtlStatusType(type=CtlStatusType.STAND_BY))
        deadline, sent, sends = self.__now() + 4.0, -1.0, 0
        while not rospy.is_shutdown() and self.__now() < deadline:
            if self.__ctl_state == CtlStatusType.STAND_BY and sends > 0:
                return True
            if self.__now() - sent > 0.3 and sends < 6:
                self.__command.send_goal(goal)
                sent, sends = self.__now(), sends + 1
            rospy.sleep(0.05)
        rospy.logwarn('controller did not pause (state %d after %d requests)', self.__ctl_state, sends)
        return False

    def __fly_fast(self, target):
        goal_p, goal_q = target['position'], qnorm(target['quaternion'])
        pose = self.__pose()
        if pose is None or not self.__pause_controller():
            rospy.logwarn('fast flight to checkpoint_id=%d not started (controller not paused)', target['id'])
            return False
        start = self.__now()
        planned = leg_seconds(pose[0], pose[1], goal_p, goal_q) - HYBRID_FINISH_SEC
        deadline = start + planned * WRENCH_TIMEOUT_FACTOR + 5.0
        best, reason = float('inf'), 'shutdown'
        rate = rospy.Rate(WRENCH_RATE_HZ)
        rospy.loginfo('fast flight to checkpoint_id=%d: %.2f m, %.0f deg, planned %.1f s',
                      target['id'], dist(pose[0], goal_p), rotation_deg(pose[1], goal_q), planned)
        try:
            while not rospy.is_shutdown():
                pose, rates = self.__pose(), self.__rates()
                if pose is None:
                    reason = 'navigation stopped'
                    self.__nav_failed = True
                    return False
                if rates is None:
                    self.__publish_wrench((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
                    rate.sleep()
                    continue
                position, orientation = pose[0], qnorm(pose[1])
                velocity, spin = rates
                distance = dist(position, goal_p)
                speed = math.sqrt(sum(x * x for x in velocity))
                best = min(best, distance)
                if (distance < HANDOVER_DIST and speed < HANDOVER_SPEED
                        and rotation_deg(orientation, goal_q) < HANDOVER_TURN_DEG):
                    reason = 'arrived'
                    return True
                if distance > best + WRENCH_OVERSHOOT:
                    reason = 'moving away (%.2f m, best %.2f m)' % (distance, best)
                    return False
                if self.__now() > deadline:
                    reason = 'too slow (%.2f m left)' % distance
                    return False

                self.__publish_wrench(*wrench_command(position, orientation, velocity, spin, goal_p, goal_q))
                rate.sleep()
            return False
        finally:
            self.__stop_wrench()
            pose = self.__pose()
            left = dist(pose[0], goal_p) if pose else float('nan')
            turn_left = rotation_deg(pose[1], goal_q) if pose else float('nan')
            rospy.loginfo('fast flight to checkpoint_id=%d ended: %s after %.1f s, %.3f m and %.0f deg left',
                          target['id'], reason, self.__now() - start, left, turn_left)

    def __cancel_move(self):
        self.__command.cancel_goal()
        self.__command.wait_for_result(rospy.Duration(1.0))

    def __move_to(self, target):
        self.__nav_failed = False
        position, q = target['position'], target['quaternion']
        rospy.loginfo('moving to checkpoint_id=%d: x=%.3f y=%.3f z=%.3f', target['id'], *position)
        pose = PoseStamped()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = position
        (pose.pose.orientation.x, pose.pose.orientation.y,
         pose.pose.orientation.z, pose.pose.orientation.w) = q
        goal = CtlCommandGoal(target=pose, type=CtlStatusType(type=CtlStatusType.MOVE_TO_ABSOLUTE_TARGET))

        self.__action_active = True
        best, last_progress, stable = float('inf'), self.__now(), 0
        try:
            self.__command.send_goal(goal)
            while not rospy.is_shutdown():
                if self.__command.wait_for_result(rospy.Duration(0.1)):
                    result = self.__command.get_result()
                    rospy.loginfo('move command result: %s', result)
                    if result is not None and result.type == CtlCommandResult.TERMINATE_SUCCESS:
                        return self.__settle(target)
                    if result is not None and result.type == CtlCommandResult.TERMINATE_INVALID_NAV:
                        self.__nav_failed = True
                    return self.__within(target, 1.0)

                if not self.__nav_alive():
                    rospy.logwarn('navigation stopped while moving to checkpoint_id=%d', target['id'])
                    self.__cancel_move()
                    self.__nav_failed = True
                    return False

                stable = stable + 1 if self.__safe_and_still(target, SAFE_RATIO) else 0
                if stable >= STABLE_SAMPLES:
                    self.__log_pose('fast accept', target)
                    return True

                errors = self.__errors(target)
                if errors is not None and errors[0] < best - 0.01:
                    best, last_progress = errors[0], self.__now()
                if self.__now() - last_progress > STALL_SEC:
                    rospy.logwarn('move to checkpoint_id=%d stalled', target['id'])
                    self.__cancel_move()
                    return self.__within(target, 1.0)
            self.__cancel_move()
            return False
        finally:
            self.__action_active = False

    def __settle(self, target):
        deadline, stable = self.__now() + SETTLE_SEC, 0
        while not rospy.is_shutdown() and self.__now() < deadline:
            stable = stable + 1 if self.__safe_and_still(target, 0.8) else 0
            if stable >= STABLE_SAMPLES:
                break
            rospy.sleep(0.1)
        self.__log_pose('arrived', target)
        return True

    def __visit(self, target):
        global WRENCH_ENABLED
        pose = self.__pose()
        if pose is not None and uses_wrench(pose[0], target['position']):
            self.__nav_failed = False
            if not self.__fly_fast(target):
                self.__wrench_failures += 1
                if self.__wrench_failures >= 2 and not self.__nav_failed:
                    rospy.logwarn('fast flight failed twice: plain /ctl/command for the rest of the run')
                    WRENCH_ENABLED = False
        for attempt in range(1, MOVE_ATTEMPTS + 1):
            if self.__move_to(target):
                break
            if not self.__nav_failed:
                rospy.logwarn('skipping checkpoint_id=%d: could not reach it', target['id'])
                return False
            rospy.logwarn('navigation failed on the way to checkpoint_id=%d (attempt %d): waiting %.0f s',
                          target['id'], attempt, NAV_RECOVER_SEC)
            if not self.__wait_for_nav(NAV_RECOVER_SEC):
                rospy.logerr('navigation did not come back: no further move is possible')
                self.__nav_lost = True
                return False
            rospy.loginfo('navigation is back, retrying checkpoint_id=%d', target['id'])
            rospy.sleep(1.0)
        else:
            return False
        self.__log_pose('report', target)
        accepted = self.__notify_checkpoint_passed(target['id'])
        return accepted

    def __run_user_flow(self, msg):
        try:
            if not self.__notify_mission_start():
                return
            started = self.__now()

            targets, goal_id = self.__read_checkpoints()
            goal = next((t for t in targets if t['id'] == goal_id), None)
            remaining = [t for t in targets if t is not goal]
            pose = self.__pose()
            if pose:
                here, here_q = pose[0], pose[1]
            else:
                here, here_q = targets[0]['position'], targets[0]['quaternion']

            scale, ratios = INITIAL_TIME_SCALE, []
            passed, goal_done, goal_reached, skipped = 0, goal is None, False, 0
            while not rospy.is_shutdown() and not self.__nav_lost:
                budget = TIME_LIMIT_SEC - SAFETY_MARGIN_SEC - (self.__now() - started)
                route, _ = plan_route(remaining, goal, here, here_q, budget, scale,
                                      elapsed=self.__now() - started, skipped=skipped)
                if not route:
                    break
                target = route[0]
                if target is goal:
                    remaining = []
                else:
                    remaining = [t for t in remaining if t is not target]

                predicted = leg_seconds(here, here_q, target['position'], target['quaternion'])
                leg_start = self.__now()
                accepted = self.__visit(target)
                passed += accepted
                if not accepted and target is not goal:
                    skipped += 1
                if target is goal:
                    goal_done, goal_reached = True, accepted
                actual = self.__now() - leg_start
                pose = self.__pose()
                if pose:
                    here, here_q = pose[0], pose[1]
                else:
                    here, here_q = target['position'], target['quaternion']
                if accepted and predicted > 0:
                    ratios.append(actual / predicted)
                    scale = max(TIME_SCALE_RANGE[0], min(TIME_SCALE_RANGE[1],
                                                         sum(ratios) / len(ratios) * MEASURED_PADDING))
                rospy.loginfo('leg to checkpoint_id=%d: %.1f s (predicted %.1f s), mission elapsed %.1f s',
                              target['id'], actual, predicted, self.__now() - started)
                if goal_done:
                    break

            rospy.loginfo('checkpoints accepted: %d/%d, goal %s, mission elapsed %.1f s',
                          passed, len(targets), 'reached' if goal_reached else 'NOT reached',
                          self.__now() - started)
            if not rospy.is_shutdown():
                self.__notify_mission_finished()
        except Exception as exc:
            rospy.logerr('user flow failed: %s', exc)
            try:
                self.__stop_wrench()
            except Exception:
                pass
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

    def __stop_processing(self, request):
        try:
            self.__stop_wrench()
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
