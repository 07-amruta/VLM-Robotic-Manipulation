# VLM-Based Robotic Manipulation

A robotics project focused on **Vision-Language Model (VLM) based task planning for autonomous robotic manipulation** using ROS 2, MoveIt 2, RGB-D perception, and robotic manipulation.

The project begins with a **UR10 + Robotiq gripper** and will progressively extend to **dual-arm manipulation on a humanoid upper-body platform**.

## Pipeline

```text
Natural Language Command
          ↓
         VLM
          ↓
    Task Planning
          ↓
   Action Generation
          ↓
 ┌────────┴────────┐
 ↓                 ↓
Perception      Robot State
 └────────┬────────┘
          ↓
       MoveIt 2
          ↓
   Motion Planning
          ↓
   Robot Execution
          ↓
 Feedback / Verification
```

## Technologies

* **Robot:** Universal Robots UR10 + Robotiq Gripper
* **Perception:** Intel RealSense RGB-D
* **Middleware:** ROS 2
* **Motion Planning:** MoveIt 2
* **Simulation:** Gazebo / RViz
* **VLM:** Local or API-based
* **Edge Platform:** NVIDIA Jetson AGX Orin 64GB
* **Final Platform:** Dual-arm humanoid upper body

## Development Roadmap

```text
UR10 Simulation
      ↓
ROS 2 Control
      ↓
MoveIt 2
      ↓
Pick & Place
      ↓
RGB-D Perception
      ↓
Grasp Planning
      ↓
VLM Task Planning
      ↓
Jetson Deployment
      ↓
Dual-Arm Manipulation
```

## Example

The system should eventually understand commands such as:

> "Place all the red objects in the basket."

and execute:

```text
Find Objects
     ↓
Select Object
     ↓
Pick
     ↓
Place
     ↓
Verify
     ↓
Repeat
```

## Repository Structure

```text
vlm-robotic-manipulation/
├── src/
├── config/
├── launch/
├── scripts/
├── docs/
├── experiments/
├── README.md
├── LICENSE
└── .gitignore
```

## Current Status

**Stage: Initial Development**

Currently focusing on:

* UR10 simulation
* ROS 2
* MoveIt 2
* Robot control
* Basic manipulation

Perception, VLM, Jetson deployment, and dual-arm manipulation will be integrated progressively.

## ROS2 commands

**Simulation of UR10**

* X11 Permission for GPU

```bash
xhost +local:docker
```

* All Packages - Robot Bringup Build

```bash
colcon build --packages-up-to robot_bringup --symlink-install
```

* Packages Build Command

```bash
colcon build --packages-select robotiq_3f_gripper_description ur10_control ur10_gripper_moveit_config --symlink-install
```

* Camera Calibration Command T2

```bash
   ros2 run grasp_pick_and_place scene_snapshot --ros-args \
     -p target_frame:=camera_depth_optical_frame -p optical_frame:=camera_depth_optical_frame \
     -p 'crop_min:=[-1.5,-1.5,0.4]' -p 'crop_max:=[1.5,1.5,2.0]' -p depth_min:=0.4 -p depth_max:=2.0
```
* Perception launch for segmenter

```bash
source /workspaces/VLM-Robotic-Manipulation/ros_env.sh
ros2 launch perception perception.launch.py segmenter:=target obstacles:=true > /tmp/perc.log 2>&1 &
```

```bash
tail -f /tmp/perc.log | grep --line-buffered -E "self-filter: 21|support planes|target request|score|no detection"
```

* For Robot Bringup Launch

```bash
ros2 launch robot_bringup bringup.launch.py object:=cube
```
* For Real UR10 arm Moveit Launch in container

```bash
ros2 launch ur10_gripper_moveit_config moveit_real.launch.py
```

* Enviourment for Hardware

```bash
unset CYCLONEDDS_URI; 
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; 
export ROS_LOCALHOST_ONLY=1
```

```bash
unset ROS_LOCALHOST_ONLY; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo" multicast="false"/></Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>120</MaxAutoParticipantIndex><Peers><Peer address="localhost"/></Peers></Discovery></Domain></CycloneDDS>'
```

* Source in every terminal

```bash
source /opt/ros/humble/setup.bash; source /workspaces/VLM-Robotic-Manipulation/ros2_ws/install/setup.bash; source /tmp/h.sh
source /workspaces/VLM-Robotic-Manipulation/tmp/edge_scenes.sh
```

* For target object issue

```bash
tr '\0' '\n' < /proc/22109/environ | grep -E "CYCLONEDDS_URI|RMW_IMPLEMENTATION|ROS_LOCALHOST_ONLY|IGN_IP"
```

```bash
echo "$CYCLONEDDS_URI | $RMW_IMPLEMENTATION | $IGN_IP"
```

```bash
req "red object"; sleep 10; grep -a -E "score|no detection" /tmp/perc.log | tail -3
timeout 10 ros2 topic hz /scene_objects --window 5
```

* Spawn objects

```bash
D=$WS/src/robot_bringup/worlds; ls $D/obs_box.sdf $D/obs_cyl.sdf
spawn $D/obs_box.sdf; spawn $D/obs_cyl.sdf; scene_table
ign topic -e -n 1 -t $POSE_T | grep -E 'name: "(test_mug|obs_box|obs_cyl)"'
```

* For Real UR10 arm Driver Launch in host

```bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur10 robot_ip:=192.168.1.102 launch_rviz:=true
```

* Real Hardware Dry Run

```bash
DRY_RUN=1 HARDWARE_MODE=real ros2 run grasp_pick_and_place run_pick
```

sim - 
```bash
pkill -INT -f scene_snapshot; pkill -INT -f grasp_proposer
scene_table; run S1_dry DRY_RUN=1
```

* Real Hardware Run

```bash
HARDWARE_MODE=real ros2 run grasp_pick_and_place run_pick
```

sim - 
```bash
pick S1_1 scene_table
```

* To rest position of cylinder in Gazebo

```bash
ign service -s /world/pick_and_place/set_pose --reqtype ignition.msgs.Pose --reptype ignition.msgs.Boolean --timeout 2000 --req 'name: "test_sphere", position: {x: 0.001, y: 0.658, z: 0.355}, orientation: {x: 0, y: 0, z: 0, w: 1}'
```


* For starting UR10 Control Stack

```bash
ros2 launch ur_robot_driver ur10.launch.py robot_ip:=127.0.0.1 use_fake_hardware:=true
```

* For starting UR10 MOVEIt2 Config

```bash
ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur10 use_sim_time:=true
```

* For Gazebo Ignition Sim

```bash
ros2 launch ur10_control gazebo_simulation.launch.py
```

* For Gripper Moveit2 Sim

```bash
ros2 launch ur10_gripper_moveit_config move_group.launch.py
```

* For Hardware UR10 Arm Control

```bash
ros2 launch ur_robot_driver ur_control.launch.py   ur_type:=ur10   robot_ip:=192.168.1.102   kinematics_params_file:="${HOME}/my_robot_calibration.yaml"
```

* For Robot Arm Caliberation

```bash
ros2 launch ur_calibration calibration_correction.launch.py robot_ip:=192.168.1.102 target_filename:="${HOME}/my_robot_calibration.yaml"
```

* For Sourcing the Workspace

```bash
source install/setup.bash
```

* For Triggering Scene Snapshot

```bash
ros2 service call /capture_scene std_srvs/srv/Trigger
```

Gripper Test Scripts include - 
- Grasp_pick_and_place/grasp_pick_and_place/gripper_Real_test.py
- Grasp_pick_and_place/grasp_pick_and_place/robotiq_3f_gripper.py


## License

This project is licensed under the **MIT License**.
