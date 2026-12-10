# Robot Arm
This folder contains the code to program the ESP32 microcontroller in the robot arm.

## Coordinate System
`+X-axis` directly forward from curved part of arm base. \
`+Y-axis` towards right of arm when looking from the rear side with power switch. \
`+Z-axis` directly up

## Serial Commands
baud rate: 115200 \
line endings: \n \
`set <x> <y> <z>` - set gripper/end-effector coordinates (millimeters) \
`neutral` - reset arm to neutral, folded up pose

## Arm Model
The 3D model and Bill of Materials was sourced from [makerworld](https://makerworld.com/en/models/1134925-robotic-arm-with-servo-arduino). In place of an Arduino UNO, an ESP32 microcontroller was installed instead.

## Directory Layout
arm/\
├── CAD/             # 3D models for camera mount\
├── include/         # c++ header files\
├── lib/\
│   └── Kinematics/  # fork of Kinematics library (git submodule)\
└── src/             # c++ source files