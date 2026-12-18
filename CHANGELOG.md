# Changelog

## Unreleased

First version.

- `/locate_object`: an object from a text description to its pose, declared as the ROS4HRI skill `locate_object`.
- `/object_locator/debug_image`: what the model saw at the last request, masks and answer on top.
- Checked in Gazebo with SAM 3 (`check_locator`): 20 cube positions out of 20, error at most 1.0 mm.
- Segmentation with SAM 3 in its own container, behind a small HTTP interface that another model can serve.
