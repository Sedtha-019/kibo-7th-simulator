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
from ib2_msgs.msg import CtlCommandAction, CtlCommandGoal, CtlCommandResult, CtlStatusType, Navigation

# Beginner course: only the position is judged, so the robot never turns.
ACCEPT_RADIUS = 0.06      # [m] report when this close to a checkpoint (Lv3 is 0.10 m)
HOLD_SEC = 1.0            # stay that close for this long first (rulebook: 1 second)
STALL_SEC = 20.0          # give up a move that stops getting closer for this long
GIVE_UP_SEC = 60.0        # keep trying a checkpoint this long (the goal bonus needs every checkpoint)
RETRY_WAIT_SEC = 0.5      # the controller sometimes refuses a move: wait, then ask again

# Time guard: over 5:00 the score is 0.
TIME_LIMIT_SEC = 300.0
SAFETY_MARGIN_SEC = 10.0
LEG_BASE_SEC = 14.0       # estimated leg time = LEG_BASE_SEC + LEG_SEC_PER_M * distance
LEG_SEC_PER_M = 7.0


def distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def leg_seconds(a, b):
    return LEG_BASE_SEC + LEG_SEC_PER_M * distance(a, b)


def shortest_route(start, checkpoints, goal):
    # Held-Karp: shortest path from start through every checkpoint, ending at the goal.
    n = len(checkpoints)
    if n == 0:
        return [goal]
    points = [cp['position'] for cp in checkpoints]
    gap = [[distance(p, q) for q in points] for p in points]
    full = (1 << n) - 1
    inf = float('inf')
    # length[visited][i] = shortest path that visits the set "visited" and ends at checkpoint i
    length = [[inf] * n for _ in range(full + 1)]
    came_from = [[-1] * n for _ in range(full + 1)]
    for i in range(n):
        length[1 << i][i] = distance(start, points[i])

    for visited in range(1, full + 1):
        for i in range(n):
            if length[visited][i] == inf:
                continue
            for j in range(n):
                if visited & (1 << j):
                    continue
                new_length = length[visited][i] + gap[i][j]
                if new_length < length[visited | (1 << j)][j]:
                    length[visited | (1 << j)][j] = new_length
                    came_from[visited | (1 << j)][j] = i

    last = min(range(n), key=lambda i: length[full][i] + distance(points[i], goal['position']))
    order = []
    visited = full
    while last != -1:
        order.append(checkpoints[last])
        previous = came_from[visited][last]
        visited ^= 1 << last
        last = previous
    order.reverse()
    return order + [goal]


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
        self.__subscriber_nav = rospy.Subscriber('/sensor_fusion/navigation', Navigation, self.__callback_nav)

        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing)

        self.__started = False
        rospy.set_param('/ib2_user/ready', True)

    def __callback_nav(self, data):
        self.__nav = data

    def __position(self):
        if self.__nav is None:
            return None
        p = self.__nav.pose.pose.position
        return [p.x, p.y, p.z]

    def __plan_route(self):
        rospy.wait_for_service('/mission/get_checkpoints')
        payload = json.loads(self.__checkpoints().message)
        goal_id = payload['goalpoint_id']
        checkpoints = [cp for cp in payload['checkpoints'] if cp['checkpoint_id'] != goal_id]
        goal = [cp for cp in payload['checkpoints'] if cp['checkpoint_id'] == goal_id][0]

        while self.__position() is None and not rospy.is_shutdown():
            rospy.sleep(0.1)
        route = shortest_route(self.__position(), checkpoints, goal)
        rospy.loginfo('route: %s', ' -> '.join(str(cp['checkpoint_id']) for cp in route))
        return route

    def __wait_for_controller(self, timeout_sec=30.0):
        # The controller refuses moves until its navigation is ready.
        # Send STAND_BY (the state it starts in) until it says yes, before the mission clock starts.
        self.__command.wait_for_server(rospy.Duration(timeout_sec))
        stand_by = CtlStatusType(type=CtlStatusType.STAND_BY)
        deadline = rospy.get_time() + timeout_sec
        while not rospy.is_shutdown() and rospy.get_time() < deadline:
            target = PoseStamped()
            target.pose = self.__nav.pose.pose
            self.__command.send_goal(CtlCommandGoal(target=target, type=stand_by))
            self.__command.wait_for_result(rospy.Duration(2.0))
            result = self.__command.get_result()
            if result is not None and result.type == CtlCommandResult.TERMINATE_SUCCESS:
                return
            rospy.sleep(0.5)
        rospy.logwarn('controller not ready, starting anyway')

    def __fly_to(self, position):
        target = PoseStamped()
        target.pose.position.x, target.pose.position.y, target.pose.position.z = position
        target.pose.orientation = self.__nav.pose.pose.orientation
        move = CtlStatusType(type=CtlStatusType.MOVE_TO_ABSOLUTE_TARGET)
        self.__command.send_goal(CtlCommandGoal(target=target, type=move))

        closest = float('inf')
        last_progress = rospy.get_time()
        close_since = None
        while not rospy.is_shutdown():
            now = rospy.get_time()
            d = distance(self.__position(), position)
            if d <= ACCEPT_RADIUS:
                if close_since is None:
                    close_since = now
                if now - close_since >= HOLD_SEC:
                    return True
            else:
                close_since = None

            if d < closest - 0.01:
                closest = d
                last_progress = now
            if now - last_progress > STALL_SEC:
                break

            if self.__command.wait_for_result(rospy.Duration(0.1)):
                if d > ACCEPT_RADIUS:
                    result = self.__command.get_result()
                    rospy.logwarn('controller stopped %.2f m away, result %s',
                                  d, None if result is None else result.type)
                    return False
                rospy.sleep(0.1)

        self.__command.cancel_goal()
        return False

    def __report(self, checkpoint_id):
        self.__checkpoint_client.wait_for_server(rospy.Duration(10.0))
        self.__checkpoint_client.send_goal_and_wait(CheckpointPassedGoal(checkpoint_id=checkpoint_id),
                                                    rospy.Duration(10.0))
        result = self.__checkpoint_client.get_result()
        return result is not None and result.success

    def __visit(self, checkpoint, deadline):
        give_up = min(rospy.get_time() + GIVE_UP_SEC, deadline)
        while not rospy.is_shutdown() and rospy.get_time() < give_up:
            if self.__fly_to(checkpoint['position']):
                return self.__report(checkpoint['checkpoint_id'])
            rospy.logwarn('checkpoint %d: move failed, trying again', checkpoint['checkpoint_id'])
            rospy.sleep(RETRY_WAIT_SEC)
        return False

    def __run_mission(self):
        route = self.__plan_route()
        goal = route[-1]
        self.__wait_for_controller()

        rospy.wait_for_service('/event/mission_start')
        self.__mission_start()
        start_time = rospy.get_time()

        here = self.__position()
        for checkpoint in route:
            if rospy.is_shutdown():
                return
            # Latest time this checkpoint may take so that the goal is still reached in time.
            deadline = start_time + TIME_LIMIT_SEC - SAFETY_MARGIN_SEC
            if checkpoint is not goal:
                deadline -= leg_seconds(checkpoint['position'], goal['position'])
                if rospy.get_time() + leg_seconds(here, checkpoint['position']) > deadline:
                    rospy.logwarn('checkpoint %d skipped: not enough time', checkpoint['checkpoint_id'])
                    continue

            passed = self.__visit(checkpoint, deadline)
            here = self.__position()
            rospy.loginfo('checkpoint %d: passed=%s at %.1f s',
                          checkpoint['checkpoint_id'], passed, rospy.get_time() - start_time)

    def __callback_start(self, msg):
        if self.__started:
            return
        self.__started = True
        try:
            self.__run_mission()
        except Exception as exc:
            rospy.logerr('mission failed: %s', exc)
        if not rospy.is_shutdown():
            rospy.wait_for_service('/event/mission_finished')
            self.__mission_finished()

    def __stop_processing(self, request):
        self.__command.cancel_goal()
        return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.SUCCESS)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    UserTemplate().run()
