import xml.etree.ElementTree as ET

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    AllowedCollisionEntry, AllowedCollisionMatrix, CollisionObject, PlanningScene,
    PlanningSceneComponents)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rcl_interfaces.srv import GetParameters
from scipy.spatial.transform import Rotation
from shape_msgs.msg import SolidPrimitive

from grasp_pick_and_place.config import FLOOR_ID, OBJECT_ID, OBSTACLE_PREFIX, SUPPORT_ID
from grasp_pick_and_place.geometry import (
    body_footprint, fit_box, is_dome, is_round, support_below, top_slice)

class SceneMixin:
    """Object and table models in MoveIt's planning scene, gripper-object collision matrix."""

    def apply_scene(self, scene):
        request = ApplyPlanningScene.Request()
        request.scene = scene
        response = self.call_service(self.apply_scene_client, request)
        if response is None or not response.success:
            raise RuntimeError('Planning scene update was rejected')

    def support_for(self, points):
        """z of the surface under a cloud: highest detected plane below it, else the SCENE value."""
        z = (support_below(self.support_planes, points, self.get_parameter('support_tol').value)
             if self.support_planes else None)
        return self.get_parameter('support_top').value if z is None else float(z)

    def discover_gripper_links(self):
        override = [n.strip() for n in self.get_parameter('gripper_links').value.split(',')
                    if n.strip()]
        if override:
            return override
        if not self.description_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(
                'Cannot read robot_description from /move_group; set the gripper_links parameter')
        request = GetParameters.Request()
        request.names = ['robot_description']
        response = self.call_service(self.description_client, request)
        urdf = response.values[0].string_value
        prefix = self.get_parameter('gripper_link_prefix').value
        links = [link.get('name') for link in ET.fromstring(urdf).iter('link')]
        found = [name for name in links if name.startswith(prefix)]
        if not found:
            raise RuntimeError(f'No links start with "{prefix}"; set the gripper_links parameter')
        return found

    def remove_object(self):
        """Clears a target_object left over from an earlier run."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        current = self.call_service(self.get_scene_client, request).scene
        if any(o.id == OBJECT_ID for o in current.world.collision_objects):
            remove = CollisionObject()
            remove.id = OBJECT_ID
            remove.operation = CollisionObject.REMOVE
            scene = PlanningScene()
            scene.is_diff = True
            scene.world.collision_objects = [remove]
            self.apply_scene(scene)

    def remove_obstacles(self):
        """Clears obstacles left over from an earlier run."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        current = self.call_service(self.get_scene_client, request).scene
        stale = [o.id for o in current.world.collision_objects if o.id.startswith(OBSTACLE_PREFIX)]
        if not stale:
            return
        scene = PlanningScene()
        scene.is_diff = True
        for name in stale:
            remove = CollisionObject()
            remove.id = name
            remove.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(remove)
        self.apply_scene(scene)

    def remove_support(self):
        """Clears a support_table left over from an earlier run."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        current = self.call_service(self.get_scene_client, request).scene
        if any(o.id == SUPPORT_ID for o in current.world.collision_objects):
            remove = CollisionObject()
            remove.id = SUPPORT_ID
            remove.operation = CollisionObject.REMOVE
            scene = PlanningScene()
            scene.is_diff = True
            scene.world.collision_objects = [remove]
            self.apply_scene(scene)

    def covered_by_support(self, centre, top, own_support, margin=0.02):
        """True if a higher support block already occupies this volume (e.g. a platform's side
        face seen as a thin cluster): its top is under that plane and its xy is inside the extent."""
        if not self.support_planes or len(self.support_extents) != len(self.support_planes):
            return False
        for z, (x0, x1, y0, y1) in zip(self.support_planes, self.support_extents):
            if (z > own_support + 0.02 and top <= z + 0.01
                    and x0 - margin <= centre[0] <= x1 + margin
                    and y0 - margin <= centre[1] <= y1 + margin):
                return True
        return False

    def add_obstacles(self):
        """Fits a box or cylinder to every obstacle cloud, extruded down to its support surface."""
        margin = self.get_parameter('object_margin').value
        scene = PlanningScene()
        scene.is_diff = True
        self.obstacle_ids = []
        for points in self.obstacles or []:
            points = points.astype(float)
            if points.shape[0] < 20:
                continue
            support = self.support_for(points)
            centre, size, yaw, _ = fit_box(points, margin, support)
            round_, _, _ = is_round(points, yaw)
            if self.covered_by_support(centre, centre[2] + size[2] / 2.0, support):
                continue
            primitive = SolidPrimitive()
            if round_:
                primitive.type = SolidPrimitive.CYLINDER
                primitive.dimensions = [float(size[2]), float(size[:2].mean() / 2.0)]
            else:
                primitive.type = SolidPrimitive.BOX
                primitive.dimensions = [float(v) for v in size]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, centre)
            qx, qy, qz, qw = Rotation.from_euler('z', yaw).as_quat()
            pose.orientation.x, pose.orientation.y = float(qx), float(qy)
            pose.orientation.z, pose.orientation.w = float(qz), float(qw)
            obj = CollisionObject()
            obj.header.frame_id = self.scene_frame
            obj.id = f'{OBSTACLE_PREFIX}{len(self.obstacle_ids)}'
            obj.primitives = [primitive]
            obj.primitive_poses = [pose]
            obj.operation = CollisionObject.ADD
            scene.world.collision_objects.append(obj)
            self.obstacle_ids.append(obj.id)
            self.get_logger().info(
                f'{obj.id} {"cylinder" if round_ else "box"} size {np.round(size, 3).tolist()} '
                f'centre {np.round(centre, 3).tolist()} support {support:.3f}')
        if self.obstacle_ids:
            self.apply_scene(scene)
        self.get_logger().info(f'Obstacles: {len(self.obstacle_ids)}')

    def add_object(self):
        """Fits a box, cylinder or sphere to the scene cloud and adds it to MoveIt's scene."""
        points = self.scene_points.astype(float)
        if points.shape[0] < 20:
            raise RuntimeError('Too few cloud points to model the object')
        margin = self.get_parameter('object_margin').value
        fraction = self.get_parameter('dome_slice').value
        self.object_support = self.support_for(points)
        centre, size, yaw, fill = fit_box(points, margin, self.object_support)
        self.round_object, rect_res, ellipse_res = is_round(points, yaw)
        self.sphere = self.round_object and is_dome(
            points, fraction, self.get_parameter('dome_ratio').value)
        if self.sphere:
            # The underside is hidden from the camera: the pole gives the centre (xy from the top
            # slice, z from the top of the cloud minus the radius) and the widest xy extent the
            # diameter.
            radius = float(size[:2].max() / 2.0)  # includes the margin
            cap = top_slice(points, fraction)[:, :2]
            centre = np.array([*(cap.min(axis=0) + cap.max(axis=0)) / 2.0,
                               points[:, 2].max() - radius + margin])
            size = np.full(3, 2.0 * radius)

        self.object_centre, self.object_size = centre, size
        self.grasp_centre, self.grasp_size = centre.copy(), size.copy()
        body = None if self.sphere else body_footprint(points, yaw, fraction, self.round_object)
        if body is not None:
            self.grasp_centre[:2] = body[0]
            self.grasp_size[:2] = body[1] + 2.0 * margin
        
        ex = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        ey = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        self.box_axes = (ex, -ex, ey, -ey)

        obj = CollisionObject()
        obj.header.frame_id = self.scene_frame
        obj.id = OBJECT_ID
        primitive = SolidPrimitive()
        if self.sphere:
            primitive.type = SolidPrimitive.SPHERE
            primitive.dimensions = [float(size[0] / 2.0)]  # radius
        elif self.round_object:
            primitive.type = SolidPrimitive.CYLINDER
            primitive.dimensions = [float(size[2]), float(size[:2].mean() / 2.0)]  # height, radius
        else:
            primitive.type = SolidPrimitive.BOX
            primitive.dimensions = [float(v) for v in size]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, centre)
        qx, qy, qz, qw = Rotation.from_euler('z', yaw).as_quat()
        pose.orientation.x, pose.orientation.y = float(qx), float(qy)
        pose.orientation.z, pose.orientation.w = float(qz), float(qw)
        obj.primitives = [primitive]
        obj.primitive_poses = [pose]
        obj.operation = CollisionObject.ADD
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = [obj]
        self.apply_scene(scene)
        shape = 'sphere' if self.sphere else 'cylinder' if self.round_object else 'box'
        self.get_logger().info(
            f'support {self.object_support:.3f} '
            f'Object {shape} size {np.round(size, 3).tolist()} '
            f'centre {np.round(centre, 3).tolist()} yaw {np.rad2deg(yaw):.0f} deg, '
            f'footprint fill {fill:.2f} rect {rect_res:.3f} ellipse {ellipse_res:.3f}')
        self.get_logger().info(
            f'grasp body size {np.round(self.grasp_size, 3).tolist()} '
            f'centre {np.round(self.grasp_centre, 3).tolist()}')

    def add_support(self):
        """Adds the table as a block on the floor up to the object's support height."""
        top = self.object_support
        if self.support_planes and top <= min(self.support_planes):
            return  # object rests on the lowest plane (floor): no table block
        size_x, size_y = self.get_parameter('support_size').value
        centre_x, centre_y = self.get_parameter('support_centre').value
        if self.support_planes and len(self.support_extents) == len(self.support_planes):
            k = int(np.argmin(np.abs(np.array(self.support_planes) - top)))
            x0, x1, y0, y1 = self.support_extents[k]
            size_x, size_y = x1 - x0, y1 - y0
            centre_x, centre_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        self.get_logger().info(
            f'support block size [{size_x:.3f}, {size_y:.3f}, {top:.3f}] centre [{centre_x:.3f}, {centre_y:.3f}]')
        obj = CollisionObject()
        obj.header.frame_id = self.scene_frame
        obj.id = SUPPORT_ID
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [float(size_x), float(size_y), float(top)]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (
            float(centre_x), float(centre_y), float(top / 2.0))
        pose.orientation.w = 1.0
        obj.primitives = [primitive]
        obj.primitive_poses = [pose]
        obj.operation = CollisionObject.ADD
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = [obj]
        self.apply_scene(scene)

    def add_floor(self):
        """Adds the floor as a slab whose top is at floor_top, so plans can't go below it."""
        top = self.get_parameter('floor_top').value
        if np.isnan(top):
            return
        obj = CollisionObject()
        obj.header.frame_id = self.scene_frame
        obj.id = FLOOR_ID
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [3.0, 3.0, 0.1]
        pose = Pose()
        pose.position.z = float(top - 0.05)
        pose.orientation.w = 1.0
        obj.primitives = [primitive]
        obj.primitive_poses = [pose]
        obj.operation = CollisionObject.ADD
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = [obj]
        self.apply_scene(scene)

    def set_contact_allowed(self, allowed):
        """Allow or forbid gripper-object contact in MoveIt's collision matrix."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        acm = self.call_service(
            self.get_scene_client, request).scene.allowed_collision_matrix

        names = list(acm.entry_names)
        rows = [list(entry.enabled) for entry in acm.entry_values]
        if OBJECT_ID not in names:
            for row in rows:
                row.append(False)
            names.append(OBJECT_ID)
            rows.append([False] * len(names))
        k = names.index(OBJECT_ID)
        for i, name in enumerate(names):
            if name in self.gripper_links:
                rows[k][i] = allowed
                rows[i][k] = allowed

        scene = PlanningScene()
        scene.is_diff = True
        scene.allowed_collision_matrix = AllowedCollisionMatrix(
            entry_names=names,
            entry_values=[AllowedCollisionEntry(enabled=row) for row in rows],
            default_entry_names=list(acm.default_entry_names),
            default_entry_values=list(acm.default_entry_values))
        self.apply_scene(scene)

    def extent_along(self, direction):
        """Length of the object's box projected on a unit direction."""
        ex, _, ey, _ = self.box_axes
        return float(abs(direction @ ex) * self.object_size[0]
                     + abs(direction @ ey) * self.object_size[1]
                     + abs(direction[2]) * self.object_size[2])