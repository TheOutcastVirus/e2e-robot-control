#!/usr/bin/env bash
# Build the team's auto-aim nodes from external/tr-autonomy, and the program
# that runs them in step with the simulator, into build/classical. Needs ROS 2
# Jazzy; installs nothing on the system.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
team=$here/../external/tr-autonomy/src
out=$here/../build/classical
mkdir -p "$out/src" "$out/deps"
source /opt/ros/jazzy/setup.bash

# The one message package they need that may not be installed: unpacked here.
if ! ros2 pkg prefix vision_msgs >/dev/null 2>&1; then
    if [ ! -d "$out/deps/root" ]; then
        (cd "$out/deps" && apt-get download ros-jazzy-vision-msgs && dpkg-deb -x ros-jazzy-vision-msgs_*.deb root)
    fi
    ros=$(cd "$out/deps/root/opt/ros/jazzy" && pwd)
    export CMAKE_PREFIX_PATH=$ros:$CMAKE_PREFIX_PATH AMENT_PREFIX_PATH=$ros:$AMENT_PREFIX_PATH
    export LD_LIBRARY_PATH=$ros/lib:$LD_LIBRARY_PATH PYTHONPATH=$ros/lib/python3.12/site-packages:$PYTHONPATH
fi

link() { ln -sfn "$(cd "$1" && pwd)" "$out/src/$2"; }
for package in shm debug profiling tr_messages; do link "$team/tr-utils/src/$package" "$package"; done
for package in classical-cv estimations-node ballistics-node state-machine; do link "$team/tr-$package" "$package"; done
link "$here/lockstep" lockstep

cd "$out"
colcon build --base-paths src --packages-up-to lockstep classical_cv estimations_node ballistics_node state_machine \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF "$@"
# What src/e2e_control/classical.py needs to start it.
source install/setup.bash
echo "$LD_LIBRARY_PATH" >library_path
echo "$AMENT_PREFIX_PATH" >prefix_path
