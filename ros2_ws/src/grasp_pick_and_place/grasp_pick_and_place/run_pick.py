import os
import signal
import subprocess
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from tf2_ros import TransformException
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

import numpy as np

from grasp_pick_and_place.config import (
    CAMERA, HARDWARE_MODE, MANUAL_SCENE, SAFETY, SCENE, SCENE_SOURCE, TARGET, ARM_JOINTS)
from grasp_pick_and_place.geometry import is_similar
from grasp_pick_and_place.pick_executor import PickExecutor
from grasp_pick_and_place.transform_utils import lookup_matrix, pose_to_matrix

PKG = 'grasp_pick_and_place'
CAPTURE_SRV = '/capture_scene'
POSE_TOPIC = '/grasp_pose'
READY_TIMEOUT = 120.0
POSE_TIMEOUT = 20.0  # per capture attempt
CAPTURE_ATTEMPTS = 3
CAPTURE_WAIT = 30.0          # s, retry a failed capture (perception warm-up) before giving up
CAPTURE_RETRY_PERIOD = 1.0   # s
MAX_ATTEMPTS = 3  # first try + 2 re-captures
ABSENT_WAIT = 10.0           # s, "no such object" this long after the first miss = target absent

class CloseFailed(RuntimeError):
    """Gripper closed without holding the object."""

class HoldFailed(RuntimeError):
    """Target not carried with the hand (slipped or dropped)."""

class TargetMoved(RuntimeError):
    """Target no longer at its capture position."""

class ObstacleMoved(TargetMoved):
    """A known obstacle left its capture position."""

def background_nodes():
    """Nodes started with the sequence: the scene source."""
    if SCENE_SOURCE == 'manual':
        return {'manual_scene': {**MANUAL_SCENE, 'support_top': SCENE['support_top']}}
    target = {k: v for k, v in TARGET.items() if v != ''}
    return {'scene_snapshot': {**CAMERA, 'objects_topic': '/scene_objects',
                               'obstacles_topic': '/scene_obstacle_clusters',
                               'planes_topic': '/support_planes', **target},
            'grasp_proposer': {'optical_frame': CAMERA['optical_frame']}}


# ---------- process helpers ----------

def start(executable, params):
    command = ['ros2', 'run', PKG, executable]
    if params:
        command += ['--ros-args']
        for name, value in params.items():
            command += ['-p', f'{name}:={value}']
    return subprocess.Popen(command, start_new_session=True)


def stop(proc):
    if proc.poll() is not None:
        return
    group = os.getpgid(proc.pid)
    os.killpg(group, signal.SIGINT)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(group, signal.SIGKILL)


def spin_until(node, condition, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        rclpy.spin_once(node, timeout_sec=0.1)
    return condition()


# ---------- sequence steps ----------
def trigger_capture(robot, client):
    """Calls the capture service until it succeeds, CAPTURE_WAIT elapses, or the target
    stays undetected for ABSENT_WAIT."""
    deadline = time.monotonic() + CAPTURE_WAIT
    absent_since = None
    while True:
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(robot, future)
        result = future.result()
        robot.get_logger().info(f'capture: {result.message}')
        robot.capture_message = result.message
        if result.success:
            return True
        now = time.monotonic()
        if result.message.startswith(('No object of class', 'No objects received')):
            absent_since = absent_since or now
            if now - absent_since >= ABSENT_WAIT:
                return False
        else:
            absent_since = None
        if now >= deadline:
            return False
        spin_until(robot, lambda: False, CAPTURE_RETRY_PERIOD)

def capture_scene(robot):
    """Triggers the scene source until a grasp pose is published."""
    client = robot.create_client(Trigger, CAPTURE_SRV)
    if not spin_until(robot, client.service_is_ready, READY_TIMEOUT):
        raise RuntimeError(f'{CAPTURE_SRV} not available')
    if not spin_until(robot, lambda: robot.count_publishers(POSE_TOPIC) > 0, READY_TIMEOUT):
        raise RuntimeError(f'{POSE_TOPIC} has no publisher')

    received = []
    robot.create_subscription(PoseStamped, POSE_TOPIC, received.append, 10)
    target = os.environ.get('TARGET_CLASS', '').strip()
    if target:  # unset = request sent by hand / another node
        request_pub = robot.create_publisher(
            String, '/target_request',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        request_pub.publish(String(data=target))
    spin_until(robot, lambda: False, 2.0)  # let the subscription connect

    for attempt in range(1, CAPTURE_ATTEMPTS + 1):
        robot.get_logger().info(f'Capturing scene (attempt {attempt}/{CAPTURE_ATTEMPTS})')
        if trigger_capture(robot, client) and spin_until(
                robot, lambda: bool(received), POSE_TIMEOUT):
            break
    else:
        absent = getattr(robot, 'capture_message', '').startswith(
            ('No object of class', 'No objects received'))
        raise RuntimeError(f'Target {target!r} not detected' if absent and target
                           else 'No grasp pose received')

    pose = received[0]
    robot.get_logger().info(
        f'Best grasp in {pose.header.frame_id}: '
        f'position=({pose.pose.position.x:.3f}, {pose.pose.position.y:.3f}, '
        f'{pose.pose.position.z:.3f}) '
        f'orientation=({pose.pose.orientation.x:.3f}, {pose.pose.orientation.y:.3f}, '
        f'{pose.pose.orientation.z:.3f}, {pose.pose.orientation.w:.3f})')


def prepare(robot):
    """Waits for inputs, opens the gripper, measures the hand, models object and table."""
    robot.get_logger().info('Waiting for candidates, cloud, /joint_states and TF...')
    while rclpy.ok() and not robot.ready():
        rclpy.spin_once(robot, timeout_sec=0.1)

    robot.frame_id = robot.candidates.header.frame_id
    link_from_tcp = lookup_matrix(
        robot.tf_buffer, robot.get_parameter('ik_link').value,
        robot.get_parameter('tcp_frame').value)
    robot.tcp_to_link = np.linalg.inv(link_from_tcp)

    # Open first: the hand geometry must be measured with the fingers open
    if not robot.ensure_open():
        raise RuntimeError('Could not open the gripper')
    robot.spin_for(0.5)

    robot.hand_geometry()
    robot.gripper_links = robot.discover_gripper_links()
    robot.remove_object()
    robot.remove_obstacles()
    robot.remove_support()
    robot.add_object()
    robot.add_obstacles()
    robot.add_support()
    robot.add_floor()


def place_all(robot):
    """Places the open hand for every proposal without moving, ranked by closing-centre offset.
    Returns (placed, proposal_count)."""
    proposals = [pose_to_matrix(p) for p in robot.candidates.poses]
    proposals.append(robot.top_down_grasp())

    placed, tried = [], []
    log = robot.get_logger()
    for rank, proposal in enumerate(proposals, 1):
        check_scene(robot)
        label = 'fallback' if rank == len(proposals) else str(rank)
        poses = robot.hand_poses(proposal)
        if not poses:
            log.info(f'[{label}] no hand pose')
        for grasp in poses:
            az = grasp[2, 0]  # approach z; -1 = straight down
            if any(is_similar(grasp, other) for other in tried):
                log.info(f'[{label}] duplicate az={az:.2f}')
                continue
            tried.append(grasp)
            result = robot.place_hand(grasp)
            if result is None:
                log.info(f'[{label}] rejected az={az:.2f}')
                continue
            log.info(f'[{label}] placed offset={result[3]:.2f} az={az:.2f}')
            placed.append((result[3], rank, *result[:3]))
            
    top = robot.object_centre[2] + robot.object_size[2] / 2.0
    need = robot.get_parameter('min_pair_clearance').value

    def shallow(item):  # pair origin not far enough above the object top
        pair = item[2][:3, 3] + item[2][:3, :3] @ robot.hand_pair
        return top - pair[2] > -need

    placed.sort(key=lambda item: (shallow(item), round(item[0], 2), -item[3]))
    log.info(f'{len(placed)} of {len(tried)} hand poses fit around the object')
    return placed, len(proposals)


def confirm_stage(label):
    """Operator gate before one stage of the pick (real hardware)."""
    if SAFETY['confirm_each_stage'] and input(
            f'{label}: y to run, anything else aborts ').strip().lower() != 'y':
        raise RuntimeError(f'{label} declined')

def check_hold(robot, initial_z, label):
    """True: a target-class instance has risen enough, seen anywhere. None: nothing seen risen
    or near its capture position (unverified). Raises HoldFailed if seen near it but not risen.
    Needs TARGET_CLASS (else None)."""
    target = os.environ.get('TARGET_CLASS', '').strip()
    if not target:
        return None
    need = robot.get_parameter('hold_rise_fraction').value * robot.get_parameter('lift_height').value
    ref = robot.scene_points[:, :2].mean(axis=0)
    radius = 0.5 * float(np.linalg.norm(robot.object_size[:2]))
    since, last, best = time.monotonic(), 0.0, None
    msgs, same_class, nearest, oversize, top = 0, 0, None, 0, None
    while time.monotonic() - since < robot.get_parameter('hold_window').value:
        rclpy.spin_once(robot, timeout_sec=0.1)
        live = robot.live_objects
        if live is None or live[0] < since or live[0] == last:
            continue
        last = live[0]
        msgs += 1
        for o in live[1].objects:
            if o.class_name != target:
                continue
            pts = np.frombuffer(o.cloud.data, np.float32).reshape(-1, 3)
            dist = float(np.linalg.norm(pts[:, :2].mean(axis=0) - ref))
            same_class += 1
            nearest = dist if nearest is None else min(nearest, dist)
            if (np.ptp(pts, axis=0).max() > 2.0 * float(np.max(robot.object_size))
                    or np.ptp(pts[:, 2]) > 1.5 * float(robot.object_size[2])):
                oversize += 1  # mask spilled onto background/arm, not an object cloud
                continue
            top = float(pts[:, 2].mean()) if top is None else max(top, float(pts[:, 2].mean()))
            risen = float(pts[:, 2].mean()) - initial_z >= need
            if (risen or dist <= radius) and (
                    best is None or (risen, pts[:, 2].mean()) > (best[0], best[1][:, 2].mean())):
                best = (risen, pts)
    if best is None:
        near_txt = 'none' if nearest is None else f'{nearest:.3f}'
        robot.get_logger().warn(
            f'Hold after {label}: target not seen risen or near its capture position, unverified  '       
            f'(msgs {msgs}, {target!r} objects {same_class}, nearest {near_txt} m, gate {radius:.3f} m)'
            f', oversize {oversize}, top mean z {top}, need > {initial_z + need:.3f})'
        )
        return None
    pts = best[1]
    rise = float(pts[:, 2].mean()) - initial_z
    robot.get_logger().info(
        f'Hold after {label}: rise {rise:.3f} m (need {need:.3f}), cloud n={len(pts)} '
        f'z {pts[:, 2].min():.3f}..{pts[:, 2].max():.3f}')
    if rise < need:
        raise HoldFailed(f'Target not held after {label} (rise {rise:.3f} m)')
    return True

def check_target(robot):
    """Raises TargetMoved when, for `target_move_msgs` consecutive new messages, a TARGET_CLASS
    instance is seen away from the capture position and from every known obstacle while none is
    at the capture position. Seeing nothing (arm occlusion) never counts. No-op without
    TARGET_CLASS or fresh data."""
    target = os.environ.get('TARGET_CLASS', '').strip()
    live = robot.live_objects
    if not target or live is None or live[0] == robot.target_msg or time.monotonic() - live[0] > 2.0:
        return
    robot.target_msg = live[0]
    ref = robot.scene_points[:, :2].mean(axis=0)
    tol = robot.get_parameter('target_move_tol').value
    limit = 2.0 * float(np.max(robot.object_size))
    known = [o[:, :2].mean(axis=0) for o in robot.obstacles or []]
    at_ref = elsewhere = False
    for o in live[1].objects:
        if o.class_name != target:
            continue
        pts = np.frombuffer(o.cloud.data, np.float32).reshape(-1, 3)
        if np.ptp(pts, axis=0).max() > limit:
            continue  # mask spilled onto background/arm
        c = pts[:, :2].mean(axis=0)
        if np.linalg.norm(c - ref) <= tol:
            at_ref = True
        elif all(np.linalg.norm(c - k) > tol for k in known):
            elsewhere = True
    robot.target_missed = robot.target_missed + 1 if elsewhere and not at_ref else 0
    if robot.target_missed >= robot.get_parameter('target_move_msgs').value:
        raise TargetMoved(f'Target left its capture position ({robot.target_missed} messages)')

def check_obstacles(robot):
    """Raises ObstacleMoved when, for `target_move_msgs` consecutive new messages, a known
    obstacle has no cluster at its capture position and a cluster sits where neither an
    obstacle nor the target was. Either condition alone (arm occlusion, arm leak) never counts."""
    live = robot.live_clusters
    if not robot.obstacles or live is None or live[0] == robot.cluster_msg \
            or time.monotonic() - live[0] > 2.0:
        return
    robot.cluster_msg = live[0]
    tol = robot.get_parameter('target_move_tol').value
    known = [o[:, :2].mean(axis=0) for o in robot.obstacles]
    ref = robot.scene_points[:, :2].mean(axis=0)
    seen = [np.frombuffer(o.cloud.data, np.float32).reshape(-1, 3)[:, :2].mean(axis=0)
            for o in live[1].objects]
    missing = any(all(np.linalg.norm(c - k) > tol for c in seen) for k in known)
    extra = any(all(np.linalg.norm(c - p) > tol for p in known + [ref]) for c in seen)
    robot.obstacle_missed = robot.obstacle_missed + 1 if missing and extra else 0
    if robot.obstacle_missed >= robot.get_parameter('target_move_msgs').value:
        raise ObstacleMoved(f'Obstacle moved ({robot.obstacle_missed} messages)')


def check_scene(robot):
    check_target(robot)
    check_obstacles(robot)

def watch_target(robot, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(robot, timeout_sec=0.1)
        check_scene(robot)

def execute_pick(robot, plan):
    robot.stage = None
    watch = lambda: check_scene(robot)
    watch_target(robot, 1.5)
    initial_z = float(robot.scene_points[:, 2].mean())
    goals = plan['goals']

    robot.set_contact_allowed(False)
    confirm_stage('Pre-grasp')
    robot.get_logger().info('Pre-grasp')
    robot.stage = 'pre'
    if not robot.execute_trajectory(plan['pre_trajectory'], watch):
        raise RuntimeError('Pre-grasp failed')
    robot.get_logger().info('Pre-grasp done')
    robot.target_missed = 0
    robot.obstacle_missed = 0
    watch_target(robot, 2.0)  # hard check at the pre-grasp pose; raises TargetMoved
    confirm_stage('Approach')
    robot.get_logger().info('Approach')
    robot.spin_for(0.3)
    robot.stage = 'approach'
    robot.line_move(goals['grasp'], 'Approach', watch)

    robot.set_contact_allowed(True)
    confirm_stage('Close gripper')
    robot.get_logger().info('Close gripper')
    if not robot.close_gripper():
        raise CloseFailed('Close gripper failed')

    confirm_stage('Lift')
    robot.get_logger().info('Lift')
    robot.line_move(goals['lift'], 'Lift')
    lifted = check_hold(robot, initial_z, 'Lift')

    confirm_stage('Up')
    robot.get_logger().info('Up')
    robot.spin_for(0.3)
    up = robot.plan_joint_path(
        list(robot.joint_positions), robot.get_parameter('up_joints').value)
    if up is None or not robot.execute_trajectory(up):
        raise RuntimeError('Up move failed')
    after_up = check_hold(robot, initial_z, 'Up')
    return lifted, after_up


def approve(robot, grasp):
    """Safety gate before any arm motion. Returns True only if execution is allowed."""
    robot.get_logger().info(
        f'Planned pick at {np.round(grasp[:3, 3], 3).tolist()} in {robot.frame_id}')
    if SAFETY['dry_run']:
        robot.get_logger().info('Dry run: plan found, not executing')
        return False
    if SAFETY['confirm_execution'] and input('Execute? [y/N] ').strip().lower() != 'y':
        robot.get_logger().info('Execution declined')
        return False
    return True

def recover(robot, plan, err):
    """Open the hand and move clear so the scene can be re-captured."""
    log = robot.get_logger()
    log.warn(f'{err}: opening, clearing, re-capturing')

    confirm_stage('Recovery')
    if not robot.ensure_open():  # contact with the object is still allowed from the close
        raise RuntimeError('Recovery: could not open the gripper')

    if isinstance(err, CloseFailed) or (isinstance(err, TargetMoved) and robot.stage == 'approach'):
        try:
            robot.line_move(plan['goals']['pre'], 'Retreat')
        except RuntimeError as e:
            log.warn(f'{e}; clearing via the up pose')
    if isinstance(err, TargetMoved) and robot.stage is None:
        return  # arm never left the up pose
    robot.spin_for(0.3)
    up = robot.plan_joint_path(
        list(robot.joint_positions), robot.get_parameter('up_joints').value)
    if up is None or not robot.execute_trajectory(up):
        raise RuntimeError('Recovery to the up pose failed')


def reset_inputs(robot):
    """Drop the previous capture so ready() waits for the new one."""
    robot.candidates = robot.scene_points = robot.obstacles = robot.support_planes = None
    robot.rejections.clear()
    robot.target_missed = 0
    robot.obstacle_missed = 0

def pick(robot, placed, proposal_count):
    """Best placement first; executes the first one whose whole pick is feasible."""
    scan = int(os.environ.get('DRY_SCAN', '0'))  # TEMP: also plan the next N placements in dry runs
    for offset, rank, grasp, width, retreat in placed:
        label = 'top-down fallback' if rank == proposal_count else f'{rank}/{proposal_count}'
        robot.get_logger().info(
            f'Proposal {label}: closing centre {offset:.2f} of the half-diagonal from the '
            f'centroid, {width:.3f} m free across, backed off {retreat:.3f} m')
        centre = grasp[:3, 3] + grasp[:3, :3] @ robot.hand_centre
        robot.get_logger().info(f'TEMP closing centre {np.round(centre, 3).tolist()} grasp_centre {np.round(robot.grasp_centre, 3).tolist()}')
        tip = grasp[:3, 3] + grasp[:3, :3] @ robot.hand_pair
        top = robot.object_centre[2] + robot.object_size[2] / 2.0
        robot.get_logger().info(f'TEMP pair below top {top - tip[2]:.3f}')
        tips = [grasp[:3, 3] + grasp[:3, :3] @ t for t in robot.hand_tips]
        robot.get_logger().info(
            'TEMP tips below top (f1,f2,mid) ' + str([round(float(top - t[2]), 3) for t in tips]))
        robot.get_logger().info(f'TEMP straddled width {robot.extent_along(grasp[:3, :3] @ robot.hand_axis):.3f}')
        plan = robot.plan_pick(grasp)
        if plan is None:
            continue
        if not approve(robot, grasp):
            if SAFETY['dry_run'] and scan > 0:   # TEMP DRY_SCAN
                scan -= 1
                continue
            return 'stopped'
        try:
            lifted, after_up = execute_pick(robot, plan)
        except (CloseFailed, HoldFailed, TargetMoved) as err:
            recover(robot, plan, err)
            return 'retry'
        status = ('Lift and Up' if lifted and after_up else 'Lift only' if lifted
                  else 'Up only' if after_up else 'none')
        robot.get_logger().info(f'Pick complete (hold verified: {status})')
        return 'complete'

    summary = ', '.join(f'{n}x {reason}' for reason, n in robot.rejections.most_common())
    raise RuntimeError(f'No hand pose gave a feasible pick ({summary})')

def capture_checked(robot, first):
    """Capture, re-capturing (up to 3x) while the cloud is much smaller or larger than the first
    capture's (arm occluding or merged into the target). Returns (points, max extent) of the first."""
    for i in range(3):
        if i or first is not None:
            reset_inputs(robot)
        capture_scene(robot)
        spin_until(robot, lambda: robot.scene_points is not None, 5.0)
        pts = robot.scene_points
        if pts is None:
            continue
        ext = float(np.ptp(pts, axis=0).max())
        if first is None:
            return len(pts), ext
        if len(pts) >= 0.8 * first[0] and ext <= 1.5 * first[1]:
            return first
        robot.get_logger().warn(
            f'Recapture unreliable: {len(pts)} pts, extent {ext:.3f} vs first {first[0]} / {first[1]:.3f}')
        robot.spin_for(2.0)
    raise RuntimeError('Recapture unreliable: cloud does not match the first capture')

# ---------- entry point ----------

def main():
    rclpy.init()
    background = []
    robot = None
    try:
        nodes = background_nodes()
        rclpy.logging.get_logger('run_pick').info(
            f'{HARDWARE_MODE} / {SCENE_SOURCE}: starting ' + ' and '.join(nodes))
        background = [start(name, params) for name, params in nodes.items()]

        robot = PickExecutor()
        first = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            robot.get_logger().info(f'Pick attempt {attempt}/{MAX_ATTEMPTS}')
            if attempt > 1:
                reset_inputs(robot)
            first = capture_checked(robot, first)
            prepare(robot)
            try:
                placed, proposal_count = place_all(robot)
                outcome = pick(robot, placed, proposal_count)
            except TargetMoved as err:
                robot.get_logger().warn(f'{err}: re-capturing')
                outcome = 'retry'
            if outcome != 'retry':
                break
        else:
            raise RuntimeError(f'Target not held after {MAX_ATTEMPTS} attempts')
    except (RuntimeError, TransformException) as err:
        rclpy.logging.get_logger('run_pick').error(str(err))
    except KeyboardInterrupt:
        pass
    finally:
        for proc in background:
            stop(proc)
        if robot is not None:
            robot.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()