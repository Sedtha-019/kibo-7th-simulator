#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""Regular course (SIM_MODE=regular): position, camera centering and roll are all judged.

Flow: read the checkpoints -> plan, with Held-Karp, the most checkpoints that still fit
in the time left (goal last, fastest order) -> fly to each checkpoint and report it as
soon as the pose is safely inside Lv3 -> re-plan after every leg with the measured leg
times -> finish at the goal before the 5:00 limit.

On "very hard" (11 checkpoints + goal) not everything fits in 5:00 with /ctl/command,
so choosing which checkpoints to keep matters more than the visiting order.
"""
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

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
LV3_RADIUS = 0.10          # [m]   used when the checkpoint has no score bands
LV3_ANGLE = 10.0           # [deg] used when the checkpoint has no attitude bands
SAFE_RATIO = 0.5           # report once every error is below this fraction of its Lv3 limit
MAX_SPEED = 0.05           # [m/s]   "nearly still" while reporting
MAX_TURN_RATE = 0.35       # [rad/s]
STABLE_SAMPLES = 2         # consecutive 0.1 s samples that must be safe
SETTLE_SEC = 6.0           # after the controller says "arrived", wait this long for a safe pose
STALL_SEC = 20.0           # give up on a move that made no progress for this long

# Navigation health: /ctl/command fails with TERMINATE_INVALID_NAV when navigation stops.
NAV_STALE_SEC = 1.0        # navigation older than this counts as lost
NAV_RECOVER_SEC = 12.0     # after a navigation failure, wait this long for it to come back
MOVE_ATTEMPTS = 3          # tries per checkpoint when navigation recovers in between

# Time guard: the web score is 0 when the mission runs past 5:00.
TIME_LIMIT_SEC = 300.0
SAFETY_MARGIN_SEC = 10.0
# The controller flies to the position first, then turns in place:
#   leg time = FLY_BASE + FLY_PER_M * meters + TURN_BASE + TURN_PER_DEG * degrees
FLY_BASE, FLY_PER_M = 9.0, 8.0
TURN_BASE, TURN_PER_DEG = 5.0, 0.05
# Every estimate is multiplied by this. It starts padded and is re-fitted from the
# measured legs during the run (real / predicted), plus a small padding.
INITIAL_TIME_SCALE = 1.10
MEASURED_PADDING = 1.05
TIME_SCALE_RANGE = (0.8, 1.6)


# ---------------------------------------------------------------------------
# Math (same formulas as the judge)
# ---------------------------------------------------------------------------
def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 1e-9 else [0.0, 0.0, 0.0]


def qnorm(q):
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q] if n > 0 else [0.0, 0.0, 0.0, 1.0]


def rotate(v, q):
    """Rotate vector v by quaternion q = (x, y, z, w)."""
    qx, qy, qz, qw = qnorm(q)
    t = [2.0 * (qy * v[2] - qz * v[1]),
         2.0 * (qz * v[0] - qx * v[2]),
         2.0 * (qx * v[1] - qy * v[0])]
    return [v[0] + qw * t[0] + qy * t[2] - qz * t[1],
            v[1] + qw * t[1] + qz * t[0] - qx * t[2],
            v[2] + qw * t[2] + qx * t[1] - qy * t[0]]


def twist_deg(q, axis):
    """Rotation of q around axis, in degrees."""
    qx, qy, qz, qw = qnorm(q)
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return math.degrees(2.0 * math.atan2(qx * axis[0] + qy * axis[1] + qz * axis[2], qw))


def rotation_deg(qa, qb):
    """Angle between two orientations, in degrees."""
    a, b = qnorm(qa), qnorm(qb)
    dot = abs(max(-1.0, min(1.0, sum(a[i] * b[i] for i in range(4)))))
    return math.degrees(2.0 * math.acos(dot))


def leg_seconds(pa, qa, pb, qb):
    """Estimated time of one leg: fly, then turn in place."""
    return FLY_BASE + FLY_PER_M * dist(pa, pb) + TURN_BASE + TURN_PER_DEG * rotation_deg(qa, qb)


def plan_route(cps, goal, start_pos, start_q, budget, scale):
    """Held-Karp over subsets: the most checkpoints that fit in `budget` seconds,
    visited in the fastest order and followed by the goal (if any).
    Ties in the number of checkpoints go to the shortest time.
    Returns (route, estimated seconds); the route ends with the goal."""
    tail = [goal] if goal is not None else []
    start = {'position': start_pos, 'quaternion': start_q}

    def cost(a, b):
        return scale * leg_seconds(a['position'], a['quaternion'], b['position'], b['quaternion'])

    def finish(order, total):
        rospy.loginfo('route planned: %s | ~%.0f s of %.0f s left (time scale %.2f)',
                      ' -> '.join(str(t['id']) for t in order + tail) or '-', total, budget, scale)
        return order + tail, total

    goal_only = cost(start, goal) if goal is not None else 0.0
    n = len(cps)
    if n == 0:
        return finish([], goal_only)

    leg = [[cost(cps[j], cps[k]) for k in range(n)] for j in range(n)]
    first = [cost(start, cps[j]) for j in range(n)]
    last = [cost(cps[j], goal) if goal is not None else 0.0 for j in range(n)]

    inf = float('inf')
    best = [[inf] * n for _ in range(1 << n)]      # best[mask][j]: visited mask, now at j
    came = [[-1] * n for _ in range(1 << n)]
    for j in range(n):
        best[1 << j][j] = first[j]
    choice, choice_key = None, (0, -goal_only)     # (count, -total) of the best plan so far
    for mask in range(1, 1 << n):
        count = bin(mask).count('1')
        row = best[mask]
        for j in range(n):
            value = row[j]
            if value == inf or value + last[j] > budget:
                continue       # already over budget: extending it only costs more
            key = (count, -(value + last[j]))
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
        return finish([], goal_only)    # nothing fits: go straight to the goal
    (mask, j), order = choice, []
    while j != -1:
        order.append(cps[j])
        mask, j = mask ^ (1 << j), came[mask][j]
    order.reverse()
    return finish(order, -choice_key[1])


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
        self.__nav = None
        self.__nav_time = 0.0
        self.__subscriber_nav = rospy.Subscriber('/sensor_fusion/navigation', Navigation, self.__callback_nav)

        # Service server
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing) # DO NOT REMOVE THIS LINE

        self.__started = False
        self.__action_active = False
        self.__nav_lost = False
        self.__nav_failed = False
        self.__use_sim_time = bool(rospy.get_param('/use_sim_time', False))
        rospy.set_param('/ib2_user/ready', True) # DO NOT REMOVE THIS LINE

    # ---- services ---------------------------------------------------------------------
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

    # ---- checkpoints ------------------------------------------------------------------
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
        """Returns (targets, goal_id). Each target is a dict with id, position, quaternion and Lv3 limits."""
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

    # ---- robot state ------------------------------------------------------------------
    def __callback_nav(self, data):
        self.__nav = data
        self.__nav_time = rospy.get_time()

    def __nav_alive(self):
        return self.__nav is not None and rospy.get_time() - self.__nav_time < NAV_STALE_SEC

    def __wait_for_nav(self, seconds):
        """Wait up to `seconds` for navigation to publish again. Returns True if it did."""
        deadline = self.__now() + seconds
        while not rospy.is_shutdown() and self.__now() < deadline:
            if self.__nav_alive():
                return True
            rospy.sleep(0.2)
        return self.__nav_alive()

    def __pose(self):
        """(position, orientation, speed, turn rate) or None while navigation is unavailable."""
        nav = self.__nav
        if nav is None or not self.__nav_alive():
            return None
        p, q, v, w = nav.pose.pose.position, nav.pose.pose.orientation, nav.twist.linear, nav.twist.angular
        return ([p.x, p.y, p.z], [q.x, q.y, q.z, q.w],
                math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2), math.sqrt(w.x ** 2 + w.y ** 2 + w.z ** 2))

    def __now(self):
        """Simulation seconds (the judge measures mission time on the simulation clock)."""
        return rospy.get_time()

    def __errors(self, target):
        """(distance, centering, roll) exactly as the judge measures them, or None."""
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

    # ---- moving -----------------------------------------------------------------------
    def __cancel_move(self):
        self.__command.cancel_goal()
        self.__command.wait_for_result(rospy.Duration(1.0))

    def __move_to(self, target):
        """Fly to the checkpoint. Returns True when the pose is ready to report.
        Sets self.__nav_failed when the move ended because navigation stopped."""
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
                    # The controller needs ~10 s to notice; stop now and let __visit decide.
                    rospy.logwarn('navigation stopped while moving to checkpoint_id=%d', target['id'])
                    self.__cancel_move()
                    self.__nav_failed = True
                    return False

                # Fast stop: report as soon as the pose is safely inside Lv3 and nearly still.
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
        """The controller arrived: wait briefly for a safe pose, then report whatever we have."""
        deadline, stable = self.__now() + SETTLE_SEC, 0
        while not rospy.is_shutdown() and self.__now() < deadline:
            stable = stable + 1 if self.__safe_and_still(target, 0.8) else 0
            if stable >= STABLE_SAMPLES:
                break
            rospy.sleep(0.1)
        self.__log_pose('arrived', target)
        return True     # a lower level still scores more than skipping

    def __visit(self, target):
        """Move to a checkpoint and report it. Returns True if the judge accepted it."""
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
            rospy.sleep(1.0)     # let the controller see fresh navigation before the new goal
        else:
            return False
        self.__log_pose('report', target)
        accepted = self.__notify_checkpoint_passed(target['id'])
        self.__cancel_move()
        return accepted

    # ---- mission ----------------------------------------------------------------------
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
            passed, goal_done, goal_reached = 0, goal is None, False
            while not rospy.is_shutdown() and not self.__nav_lost:
                budget = TIME_LIMIT_SEC - SAFETY_MARGIN_SEC - (self.__now() - started)
                route, _ = plan_route(remaining, goal, here, here_q, budget, scale)
                if not route:
                    break
                target = route[0]       # re-planned after every leg
                if target is goal:
                    remaining = []      # nothing else fits (or nothing is left)
                else:
                    remaining = [t for t in remaining if t is not target]

                predicted = leg_seconds(here, here_q, target['position'], target['quaternion'])
                leg_start = self.__now()
                accepted = self.__visit(target)
                passed += accepted
                if target is goal:
                    goal_done, goal_reached = True, accepted
                actual = self.__now() - leg_start
                pose = self.__pose()
                if pose:
                    here, here_q = pose[0], pose[1]
                else:
                    here, here_q = target['position'], target['quaternion']
                if accepted and predicted > 0:
                    # Learn how fast the legs really are in this run.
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
            try:    # still finish so the passed checkpoints count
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
