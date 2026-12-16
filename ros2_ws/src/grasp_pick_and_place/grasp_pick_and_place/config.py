"""Per-setup values: robot, gripper, scene, shape heuristics, search. Edit only this file."""
import os
from perception.config import ACTIVE_CAMERA, CAMERAS

HARDWARE_MODE = os.environ.get('HARDWARE_MODE', 'sim')    # 'sim' | 'real'
SCENE_SOURCE = os.environ.get('SCENE_SOURCE', 'camera')   # 'camera' | 'manual' (fixed object, no camera)
if HARDWARE_MODE not in ('sim', 'real'):
    raise ValueError(f"HARDWARE_MODE must be 'sim' or 'real', got {HARDWARE_MODE!r}")
if SCENE_SOURCE not in ('camera', 'manual'):
    raise ValueError(f"SCENE_SOURCE must be 'camera' or 'manual', got {SCENE_SOURCE!r}")

ARM_JOINTS = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]
GRIPPER_JOINTS = [
    'gripper_finger_1_joint_1', 'gripper_finger_2_joint_1', 'gripper_finger_middle_joint_1',
]
OBJECT_ID = 'target_object'
SUPPORT_ID = 'support_table'
FLOOR_ID = 'floor'
OBSTACLE_PREFIX = 'obstacle_'
MOVEIT_SUCCESS = 1

ROBOT = {
    'group_name': 'ur_manipulator',
    'ik_link': 'tool0',
    'tcp_frame': 'gripper_tool0',
    'up_joints': [0.0, -1.57, 0.0, -1.57, 0.0, 0.0],
    'velocity_scaling': 0.4,
    'planning_time': 3.0,
    'ik_seeds': 8,
    'ik_timeout': 0.1,
}

MOTION = {
    'approach_margin': 0.05,
    'lift_height': 0.15,
    'min_path_fraction': 0.99,
    'cartesian_step': 0.01,
    'cartesian_joint_speed': 0.3,
    'joint_line_step': 0.05,    # rad, max per checked state
    'joint_line_speed': 1.0,    # rad/s
    'max_joint_step': 0.3,
    'hold_rise_fraction': 0.5,  # of lift_height: target must be seen at least this much higher
    'hold_window': 2.0,         # s of /scene_objects sampled per check
    'target_move_tol': 0.05,    # m, target centroid may drift this far from its capture position
    'target_move_msgs': 3,      # consecutive messages without it before it counts as moved
}

GRIPPER = {
    'gripper_link_prefix': 'gripper_',
    'gripper_links': '',        # comma-separated override
    'gripper_open': [0.05, 0.05, 0.05],
    'gripper_duration': 1.5,
    'close_step': 0.03,
    'close_period': 0.1,
    'close_limit': [1.2, 1.2, 1.2],
    'closure_step': 0.05,       # finger rad per checked closure
    'contact_lag': 0.08,
    'squeeze_margin': 0.01,
    'squeeze_margin_sphere': 0.03,
    'contact_tolerance': 0.005,  # m, closed-hand contact depth ignored as model noise
    'close_timeout': 15.0,
    'motion_eps': 0.01,
    'stall_count': 4,
    'hand_pair_frames': ['gripper_finger_1_link_3', 'gripper_finger_2_link_3'],
    'hand_opposing_frame': 'gripper_finger_middle_link_3',
    'hand_palm_frame': 'gripper_palm',
    'hand_centre_depth': 0.0 if HARDWARE_MODE == 'sim' else 0.10,
    'hand_open_width': float('inf') if HARDWARE_MODE == 'sim' else 0.17,  # m, measured open width of the real hand
    'hand_tip_extent': 0.038,   # m, link_3 mesh extent beyond its origin (STL bounds)
    'hand_tip_yaw': 0.52,       # rad, mesh yaw in the link frame (xacro collision origin)
}

PROPOSER = {
    # steepest-first limit on GraspNet approach z; tilted real approaches slipped at close
    'max_approach_z': -0.5 if HARDWARE_MODE == 'sim' else -0.7,
}

# Table block per hardware. Real values (base_link frame, metres) must be measured.
SCENES = {
    'sim': {
        'support_centre': [0.0, 0.75],  # xy of the table block
        'support_size': [0.8, 0.6],     # xy extent of the table top
        'support_top': 0.30,            # z of the table top
        'object_margin': 0.004,
        'floor_top' : float('nan'),
    },
    'real': {
        'support_centre': [0.030, 0.985],
        'support_size': [0.67, 0.46],
        'support_top': 0.07,
        'object_margin': 0.004,
        'floor_top' : -0.05,
    },
}
SCENE = SCENES[HARDWARE_MODE]

# Fixed object for SCENE_SOURCE='manual' (no camera): box standing on the table, base_link frame.
MANUAL_SCENE = {
    'object_centre_xy': None,
    'object_size': [0.08, 0.08, 0.08],
    'object_yaw': 0.0,
}

_missing = [k for k, v in SCENE.items() if v is None]
if SCENE_SOURCE == 'manual':
    _missing += [k for k, v in MANUAL_SCENE.items() if v is None]
if _missing:
    raise ValueError(f'Set these in config.py before running: {_missing}')

# Workspace crop, derived from SCENE: the table footprint, from just above the table top
# (excludes the table surface) up to the tallest object to keep.
CROP_CLEARANCE = 0.01
CROP_HEIGHT = 0.5

_cx, _cy = SCENE['support_centre']
_sx, _sy = SCENE['support_size']
CROP = {
    'crop_min': [_cx - _sx / 2, _cy - _sy / 2, SCENE['support_top'] + CROP_CLEARANCE],
    'crop_max': [_cx + _sx / 2, _cy + _sy / 2, SCENE['support_top'] + CROP_HEIGHT],
}

SHAPE = {
    'prismatic_fill': 0.9,
    'dome_slice': 0.15,             # top fraction of the cloud's height
    'dome_ratio': 0.8,
    'support_tol': 0.02,            # m, plane may sit this far above the cloud's lowest point
}

SEARCH = {
    'search_step': 0.01,
    'search_reach': 0.04,
    'retreat_step': 0.02,
    'min_free_width': 0.005,
    'min_tip_depth': 0.0,   # m, pair fingertip origin must be at least this far below the object top
    'min_pair_clearance': 0.015,  # m, preferred: pair origin at least this far above the object top (provisional, n=4)
}

GRIPPER_REAL = {
    'gripper_ip': '192.168.1.105',
    'gripper_port': 502,
    'gripper_speed': 50,
    'gripper_force': 6,           # 0-255; set from the force sweep
    'gripper_min_contacts': 3,    # fingers in closing contact that count as held
    'gripper_settle_timeout': 5.0,
    'gripper_open_tolerance': 10,
    'gripper_closed_tolerance':20,
}
PARAMS = {**ROBOT, **MOTION, **GRIPPER, **SCENE, **SHAPE, **SEARCH, **GRIPPER_REAL}

# Camera profiles live in `perception`; table-bound params (CROP, support_z) stay here.

CAMERA = {
    **{k: CAMERAS[ACTIVE_CAMERA][k] for k in (
        'depth_topic', 'camera_info_topic', 'optical_frame', 'depth_min', 'depth_max')},
    'support_z': SCENE['support_top'],  # sim: table top (crop excludes it); real: measured 0.07
    **CROP,
}
if os.environ.get('USE_OBJECTS', '0') == '1':  # per-object clouds from `perception` instead of plane fit
    CAMERA['objects_topic'] = '/scene_objects'
    if os.environ.get('TARGET_CLASS'):
        CAMERA['target_class'] = os.environ['TARGET_CLASS']

TARGET = {'target_class': '', 
          'target_point': [0.03, 0.985, 0.11], 
          'obstacle_radius': 0.0 if HARDWARE_MODE == 'sim' else 0.25, 
          'target_radius': 0.0,
          'planes_max_age': 1.0 if HARDWARE_MODE == 'sim' else 5.0,
          'obstacles_max_age': 1.0 if HARDWARE_MODE == 'sim' else 5.0,
}

SAFETY = {
    'dry_run': os.environ.get('DRY_RUN', '0') == '1',  # plan only, no arm motion (gripper still opens)
    'confirm_execution': True,                         # operator types y before any arm motion
    'confirm_each_stage': HARDWARE_MODE == 'real' or os.environ.get('STAGES', '0') == '1',
}