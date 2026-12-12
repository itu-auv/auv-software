# auv-software
ITU AUV Team main software stack, on ROS 2 Jazzy and Gazebo Harmonic.

- [ROS2_PORT.md](ROS2_PORT.md): state of the ROS 2 port, how to build and run it, and
  how to port a ROS 1 branch.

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
ros2 launch auv_sim_bringup start_gazebo.launch.py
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

Terminals open in simulation mode. `auv` connects the terminal to the vehicle over the tether,
`auv off` goes back.

## CI Status
| workflow     | status                                                                                                                                                                                                          |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| main ci      | [![Build Status](https://github.com/itu-auv/auv-software/actions/workflows/main_ci.yml/badge.svg)](https://github.com/itu-auv/auv-software/actions/workflows/main_ci.yml/badge.svg)                             |
| scheduled ci | [![Build Status](https://github.com/itu-auv/auv-software/actions/workflows/build_and_push_scheduled.yml/badge.svg)](https://github.com/itu-auv/auv-software/actions/workflows/build_and_push_scheduled.yml/badge.svg) |
