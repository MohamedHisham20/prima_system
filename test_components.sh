#!/bin/bash
source /opt/ros/humble/setup.bash
ros2 run rclcpp_components component_container &
CONT_PID=$!
sleep 2
ros2 component load /ComponentManager composition composition::Talker > /dev/null
ros2 component list
kill $CONT_PID
