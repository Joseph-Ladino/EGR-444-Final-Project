import numpy as np

CAMERA_PITCH_ANGLE_DEG=-30 # counter-clockwise about Y axis, 0 degrees pointing straight forward, -90 straight upward
CAMERA_WORLD_POS=np.array([-6, -80, 44]) # mm
ULTRASONIC_WORLD_POS=np.array([63, 0, 0]) # mm

# OV5647 specifications
RES_X = 2592
RES_Y = 1944
FOV_X = np.radians(54)
FOV_Y = np.radians(41)

# FX should equal FY
FX = RES_X / (2 * np.tan(FOV_X / 2)) # alpha_x * focal_length
FY = RES_Y / (2 * np.tan(FOV_Y / 2)) # alpha_y * focal_length

CX = RES_X / 2.0
CY = RES_Y / 2.0

def build_cam_to_world_rotation(pitch_deg: float) -> np.ndarray:
    """Maps camera optical frame (+x right, +y down, +z fwd) -> base (+X fwd, +Y right, +Z up)."""
    R_align = np.array([
        [0.0,  0.0, 1.0],  # base X =  cam z (forward)
        [1.0,  0.0, 0.0],  # base Y =  cam x (right)
        [0.0, -1.0, 0.0],  # base Z = -cam y (up)
    ])

    theta = np.radians(pitch_deg)
    c, s = np.cos(theta), np.sin(theta)
    R_y = np.array([
        [ c,   0.0, s  ],
        [ 0.0, 1.0, 0.0],
        [-s,   0.0, c  ],
    ])

    return R_y @ R_align


R_CAM_TO_WORLD = build_cam_to_world_rotation(CAMERA_PITCH_ANGLE_DEG)

def pixel_to_world(u: float, v: float, us_distance_mm: float) -> np.ndarray:
    """
    Converts label center pixel (u, v) + ultrasonic distance (mm)
    into [X, Y, Z] coordinates in the robot base frame (mm).
    """
    
    # ray vector pixel in world units (still in camera frame)
    ray_cam = np.array([(u - CX) / FX, (v - CY) / FY, 1.0])

    # transform ray from camera frame to world frame
    ray_world = R_CAM_TO_WORLD @ ray_cam

    # intersect ray with the vertical bin-wall plane at X = wall_x
    # because camera is tilted, distance from camera to pixel depends on 
    # world height of label
    wall_x = ULTRASONIC_WORLD_POS[0] + us_distance_mm
    t = (wall_x - CAMERA_WORLD_POS[0]) / ray_world[0]

    return CAMERA_WORLD_POS + t * ray_world
