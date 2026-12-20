# Development image: ROS 2 Jazzy, Gazebo Harmonic and every dependency of the workspace.
# The code is not in it; docker-compose.yaml mounts the workspace at /auv_ws.
FROM osrf/ros:jazzy-desktop-full

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates clang-format cmake curl gdb gh git less \
    nano procps sudo vim wget zsh \
    python3-colcon-common-extensions python3-pip python3-rosdep python3-vcstool \
    python3-argcomplete python3-venv \
    mesa-utils mesa-vulkan-drivers libegl-mesa0 libgl1-mesa-dri libglx-mesa0 \
    ros-jazzy-joint-state-publisher-gui ros-jazzy-rmw-cyclonedds-cpp \
    ros-jazzy-ros-gz ros-jazzy-rqt-image-view ros-jazzy-rqt-reconfigure \
    ros-jazzy-teleop-twist-keyboard \
    ros-jazzy-plotjuggler-ros && \
    rm -rf /var/lib/apt/lists/*

# Standalone commands for rqt plugins and PlotJuggler, so they are on PATH and
# zsh completes them directly (ros2 run <pkg> <exe> also works).
RUN for dir in /opt/ros/jazzy/lib/rqt_*; do \
      name=${dir##*/}; \
      if [ -x "$dir/$name" ]; then ln -sfn "$dir/$name" "/usr/local/bin/$name"; fi; \
    done && \
    ln -sfn /opt/ros/jazzy/lib/plotjuggler/plotjuggler /usr/local/bin/plotjuggler

# Dependencies come from the package.xml files, the only part of the repository in the
# build context (Dockerfile.dockerignore). Rebuild the image when they change.
COPY . /tmp/ws/src/auv-software
RUN cd /tmp/ws && \
    vcs import src/auv-software < src/auv-software/third_party.repos && \
    touch src/third_party/xsens_mti_ros2_driver/src/ntrip/COLCON_IGNORE && \
    apt-get update && rosdep update && \
    rosdep install --from-paths src --ignore-src --rosdistro jazzy -y && \
    rm -rf /tmp/ws /var/lib/apt/lists/* /root/.ros

# Python packages that apt does not have, next to the system ones. For CUDA, build with
# TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN python3 -m venv --system-site-packages /opt/auv-venv && \
    /opt/auv-venv/bin/pip install --no-cache-dir torch torchvision --index-url "$TORCH_INDEX_URL" && \
    /opt/auv-venv/bin/pip install --no-cache-dir 'numpy<2' ultralytics
ENV VIRTUAL_ENV=/opt/auv-venv PATH="/opt/auv-venv/bin:${PATH}"

# A user with the host user's ids, so files made in the workspace belong to them.
ARG USER_UID=1000
ARG USER_GID=1000
RUN if id ubuntu >/dev/null 2>&1; then userdel -r ubuntu 2>/dev/null; fi; \
    getent group "$USER_GID" >/dev/null || groupadd --gid "$USER_GID" dev; \
    useradd --uid "$USER_UID" --gid "$USER_GID" --create-home --shell /bin/zsh dev && \
    chown -R "$USER_UID:$USER_GID" /opt/auv-venv && \
    echo 'dev ALL=(ALL:ALL) NOPASSWD: ALL' > /etc/sudoers.d/dev && \
    chmod 0440 /etc/sudoers.d/dev

USER dev
ENV HOME=/home/dev SHELL=/bin/zsh
RUN git clone --depth=1 https://github.com/ohmyzsh/ohmyzsh.git ~/.oh-my-zsh && \
    git clone --depth=1 https://github.com/zsh-users/zsh-autosuggestions.git \
      ~/.oh-my-zsh/custom/plugins/zsh-autosuggestions && \
    git clone --depth=1 https://github.com/zsh-users/zsh-syntax-highlighting.git \
      ~/.oh-my-zsh/custom/plugins/zsh-syntax-highlighting && \
    echo 'umask 022' | tee ~/.zshrc >> ~/.bashrc && \
    printf '%s\n' \
      'export ZSH="$HOME/.oh-my-zsh"' \
      'ZSH_THEME="robbyrussell"' \
      'zstyle ":omz:update" mode disabled' \
      'plugins=(git zsh-autosuggestions zsh-syntax-highlighting)' \
      'source "$ZSH/oh-my-zsh.sh"' >> ~/.zshrc && \
    for shell in bash zsh; do printf '%s\n' \
      "source /opt/ros/jazzy/setup.$shell" \
      "[ -f /auv_ws/install/setup.$shell ] && source /auv_ws/install/setup.$shell" \
      'source /opt/auv-dev/auv_ros2.sh' >> ~/."$shell"rc; done && \
    printf '%s\n' \
      '# ROS 2 CLI completion: subcommands, nodes, topics, services, params, launch, ...' \
      'source /opt/ros/jazzy/share/ros2cli/environment/ros2-argcomplete.zsh' >> ~/.zshrc && \
    printf '%s\n' \
      '# ROS 2 CLI completion' \
      'source /opt/ros/jazzy/share/ros2cli/environment/ros2-argcomplete.bash' >> ~/.bashrc

WORKDIR /auv_ws
CMD ["sleep", "infinity"]
