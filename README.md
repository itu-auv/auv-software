# auv-software
ITU AUV Team main software stack, on ROS 2 Jazzy and Gazebo Harmonic.

## Development

You need Linux with [Docker](https://docs.docker.com/engine/install/ubuntu/) (with the compose
plugin, and your user in the `docker` group). The container has ROS 2 Jazzy, Gazebo Harmonic and
all dependencies; the code stays on your computer.

```bash
mkdir -p ~/auv_ws/src && cd ~/auv_ws/src
git clone https://github.com/itu-auv/auv-software.git
echo "alias dockauv=$PWD/auv-software/docker/dev/dockauv" >> ~/.bashrc && source ~/.bashrc
dockauv        # terminal in the container; the first run builds the image
```

In the container, where the workspace is `/auv_ws`:

```bash
vcs import src/auv-software < src/auv-software/third_party.repos      # once
touch src/third_party/xsens_mti_ros2_driver/src/ntrip/COLCON_IGNORE   # once
colcon build --symlink-install
source install/setup.zsh
```

| Command | |
|---|---|
| `dockauv` | another terminal in the same container |
| `dockauv <command>` | run one command in the container |
| `dockauv --build` | rebuild the image, after a Dockerfile or `package.xml` change |
| `dockauv --stop` | stop the container |

The workspace survives a rebuild; anything else changed inside the container does not, so add
packages to a `package.xml` or to `docker/dev/Dockerfile`. Computers with an NVIDIA card need the
[container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

## Simulation

Run each command in its own terminal:

```bash
ros2 launch auv_sim_bringup start_gazebo.launch.py     # start:=torpedo|bin|... to begin at a task
ros2 launch auv_sim_vision tracker_robosub.launch      # detections from the simulator
ros2 launch auv_smach start.launch use_sim_time:=true test_mode:=true "test_states:=['init','gate']"
```

Anything else started against the simulator also needs `use_sim_time:=true`.

The Singapore AUV Challenge arena (2027 rulebook) is a second world:

```bash
ros2 launch auv_sim_bringup start_gazebo.launch.py world:=sauvc     # start:=gate|flares|drums|surfacing|qualification_1..3
ros2 launch auv_sim_vision tracker_sauvc.launch
```

`layout_seed:=<number>` moves the gate, flares, drums and pinger to a random layout that the rules allow;
the same number gives the same layout. `layout_seed:=random` picks a number and prints it. "Start Detection" in
the Taluy GUI follows the world that is running.

## Tests

```bash
colcon test --packages-select auv_controllers --return-code-on-test-failure
colcon test-result --test-result-base build/auv_controllers --verbose
```

Without `--packages-select`, the linters of the upstream `vectornav` package also run, and fail.
To check the rest, run the `init` and `gate` mission above in the simulator: it should end with
`State machine exited with outcome: succeeded`.

## Connecting to the vehicle

Every terminal of the development container has the `auv` command. Elsewhere, source
`docker/dev/auv_ros2.sh` at the end of your `.bashrc` or `.zshrc`.

| Command | This terminal |
|---|---|
| (new terminal) | simulation: domain 0, only this computer |
| `auv` | the vehicle, over the tether: domain 42 |
| `auv off` | back to simulation |
| `auv status` | shows the mode |

Give your ethernet a static address in `192.168.1.0/24`, different from the vehicle's
`192.168.1.101` and from your router's. Plug the tether in before starting the vehicle's
software: DDS picks its network interfaces when a node starts. Programs that are already
open, such as RViz, keep the mode they were started in.

On the vehicle, start the software with `ros2 launch auv_bringup start.launch`. Its DDS settings
are in `docker/vehicle`; after changing them, run `docker/vehicle/install.sh` on the vehicle.

## CI Status
| workflow     | status                                                                                                                                                                                                          |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| main ci      | [![Build Status](https://github.com/itu-auv/auv-software/actions/workflows/main_ci.yml/badge.svg)](https://github.com/itu-auv/auv-software/actions/workflows/main_ci.yml/badge.svg)                             |
| scheduled ci | [![Build Status](https://github.com/itu-auv/auv-software/actions/workflows/build_and_push_scheduled.yml/badge.svg)](https://github.com/itu-auv/auv-software/actions/workflows/build_and_push_scheduled.yml/badge.svg) |
