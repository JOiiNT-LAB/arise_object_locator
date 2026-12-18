# Copyright 2026 Intellimech
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Start the arise_object_locator node. The segmentation server runs in its own container."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGUMENTS = {
    'server_url': ('http://127.0.0.1:8765', 'Segmentation server'),
    'base_frame': ('fr3_link0', 'Frame with z up, normally the robot base'),
    'use_sim_time': ('false', 'true in simulation'),
}


def generate_launch_description():
    """Declare the arguments and start the node."""
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=value, description=text)
          for name, (value, text) in ARGUMENTS.items()),
        Node(package='arise_object_locator', executable='arise_object_locator', output='screen',
             parameters=[{name: LaunchConfiguration(name) for name in ARGUMENTS}]),
    ])
