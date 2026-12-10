#include "joint.h"
#include <Arduino.h>

#include "DH.h"
#include "Kinematics.h"
#include "RoboticsUtils.h"

// segment lengths in mm
auto constexpr LENGTH_L1 = 110.0;
auto constexpr LENGTH_L2 = 29.0;
auto constexpr LENGTH_L3 = 195.49;
auto constexpr LENGTH_L4 = 47.54;
// #define LENGTH_L3_L4 sqrt(LENGTH_L3 * LENGTH_L3 + LENGTH_L4 * LENGTH_L4)
auto const LENGTH_L3_L4 = sqrt(LENGTH_L3 * LENGTH_L3 + LENGTH_L4 * LENGTH_L4); // 200ish
auto const PHI_L3_L4 = atan2(LENGTH_L4, LENGTH_L3);
auto constexpr LENGTH_L5 = 140.0;
auto constexpr LENGTH_L6 = 120.0;

Joint gripper{.servo_pin = 13, .min_us = 500, .max_us = 2500};
Joint wrist_rotate{.servo_pin = 12, .min_us = 500, .max_us = 2500};
Joint wrist_flex{.servo_pin = 14, .min_us = 500, .max_us = 2500};
Joint elbow{.servo_pin = 27};
Joint shoulder_l{.servo_pin = 26};
Joint shoulder_r{.servo_pin = 25};
Joint base{.servo_pin = 33};

Joint *joints[] = {&gripper, &wrist_rotate, &wrist_flex, &elbow, &shoulder_l, &shoulder_r, &base};
constexpr auto num_joints = sizeof(joints) / sizeof(Joint *);

DH arm(5, RobotType::GENERIC);

// DH convention with alpha_0 = +PI/2, alpha_3 = -PI/2:
//   +theta_0 (base)       = CCW viewed from above
//   +theta_1/2/3 (pitch)  = pitches UPWARD
//   +theta_4 (wrist roll) = CW looking from forearm toward gripper tip

void set_base(double rad) {
    // Flip to (90 - degrees(rad)) if higher servo angles rotate CW from above
    base.servo.write(degrees(rad) + 90);
}

void set_shoulder(double rad) {
    // At theta_1 = 0 (O1->O2 horizontal), long bar l3 must tilt UP by +PHI_L3_L4
    auto servo_deg = degrees(rad + PHI_L3_L4);
    shoulder_l.servo.write(180 - servo_deg);
    shoulder_r.servo.write(servo_deg);
}

void set_elbow(double rad) {
    // Higher servo angle pitches forearm DOWN (-DH direction)
    // At theta_2 = 0 (collinear with O1->O2), servo = +PHI_L3_L4 (~13.67 deg)
    elbow.servo.write(degrees(PHI_L3_L4 - rad));
}

void set_wrist_flex(double rad) {
    // Higher servo angle pitches gripper DOWN (-DH direction)
    // theta_3 = 0 (up) -> 0 deg | theta_3 = -PI/2 (straight) -> 90 deg | theta_3 = -PI (down) ->
    // 180 deg
    wrist_flex.servo.write(degrees(-rad));
}

void set_wrist_rotate(double rad) {
    // Flip to (90 - degrees(rad)) if roll direction is inverted
    wrist_rotate.servo.write(degrees(rad) + 90);
}

void set_arm_joints(Eigen::VectorXf &rads) {
    set_base(rads(0));
    set_shoulder(rads(1));
    set_elbow(rads(2));
    set_wrist_flex(rads(3));
    set_wrist_rotate(rads(4));
}

void set_arm_neutral() {
    Eigen::VectorXf initial{{0.0f, PI - PHI_L3_L4 - 0.01, PHI_L3_L4 - PI + 0.01, -PI / 2.0f, 0.0f}};
    arm.setJointPositions(initial);
    set_arm_joints(initial);
}

// pitch_rad:  0 = horizontal outward, +PI/2 = straight up, -PI/2 = straight down
// roll_rad:   wrist rotation around gripper axis
Eigen::Matrix4f
    make_target_transform(float x, float y, float z, float pitch_rad = 0.0f, float roll_rad = 0.0f) {
    float yaw = atan2f(y, x); // Required for 5-DOF reachability (keep x >= 0 for +/-90° base)
    float ry =
        (PI / 2.0f) - pitch_rad; // DH frame 5 has z5 pointing up at ry = 0, forward at ry = +PI/2

    Eigen::Matrix3f R = (Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()) *
                         Eigen::AngleAxisf(ry, Eigen::Vector3f::UnitY()) *
                         Eigen::AngleAxisf(roll_rad, Eigen::Vector3f::UnitZ()))
                            .toRotationMatrix();

    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = Eigen::Vector3f(x, y, z);
    return T;
}

bool move_to(
    float x,
    float y,
    float z,
    float pitch_rad = 0.0f,
    float roll_rad = 0.0f,
    int steps = 40,
    int step_delay_ms = 20
) {
    Eigen::VectorXf start_q = arm.getJointPositions();
    Eigen::VectorXf end_q(5);

    if (!inverse_kinematics(
            arm, make_target_transform(x, y, z, pitch_rad, roll_rad), end_q, 0.5f, 1000
        )) {
        arm.setJointPositions(end_q);
        return false;
    }

    for (int i = 1; i <= steps; ++i) {
        float t = static_cast<float>(i) / steps;
        Eigen::VectorXf q = start_q + t * (end_q - start_q);
        set_arm_joints(q);
        delay(step_delay_ms);
    }

    return true;
}

void setup() {
    ESP32PWM::allocateTimer(0);
    ESP32PWM::allocateTimer(1);
    ESP32PWM::allocateTimer(2);
    ESP32PWM::allocateTimer(3);

    Serial.begin(115'200);

    // setup servos
    for (int i = 0; i < num_joints; i++) {
        auto &joint = *joints[i];
        auto &servo = joint.servo;
        servo.setPeriodHertz(50);

        if (joint.min_us > 0 && joint.max_us > 0)
            servo.attach(joint.servo_pin, joint.min_us, joint.max_us);
        else servo.attach(joint.servo_pin);
    }

    // setup solver joints (initialized to straight-forward horizontal home pose)
    arm.setJointParameters(0, 0.0, LENGTH_L1, LENGTH_L2, PI / 2);
    arm.setJointParameters(1, 0.0, 0.0, LENGTH_L3_L4, 0.0);
    arm.setJointParameters(2, 0.0, 0.0, LENGTH_L5, 0.0);
    arm.setJointParameters(3, -PI / 2, 0.0, 0.0, -PI / 2); // -PI/2 = gripper straight forward
    arm.setJointParameters(4, 0.0, LENGTH_L6, 0.0, 0.0);

    // Exact DH joint limits corresponding to [0, 180] deg on each servo
    arm.setJointLimits(0, -PI / 2, PI / 2);
    arm.setJointLimits(1, -PHI_L3_L4, PI - PHI_L3_L4); // [-13.67°, 166.33°]
    arm.setJointLimits(2, PHI_L3_L4 - PI, PHI_L3_L4);  // [-166.33°, 13.67°]
    arm.setJointLimits(3, -PI + 0.001, 0.0);           // Avoid exact -PI wrap edge
    arm.setJointLimits(4, -PI / 2, PI / 2);

    set_arm_neutral();
}

void set_arm_neutral() {
    for (int i = 0; i < num_joints; i++) {
        auto &joint = *joints[i];
        auto &servo = joint.servo;

        servo.write(joint.neutral_deg);
    }
}
void set_arm_detached() {
    for (int i = 0; i < num_joints; i++) {
        auto &joint = *joints[i];
        auto &servo = joint.servo;

        servo.detach();
    }
}

void set_arm_released() {
    for (int i = 0; i < num_joints; i++) {
        auto &joint = *joints[i];
        auto &servo = joint.servo;

        servo.release();
    }
}

void set_arm_attached() {
    for (int i = 0; i < num_joints; i++) {
        auto &joint = *joints[i];
        auto &servo = joint.servo;

        servo.attach(joint.servo_pin);
    }
}

void arm_lunge() {
    gripper.servo.write(gripper.max_deg);
    wrist_flex.servo.write(wrist_flex.neutral_deg);
    wrist_rotate.servo.write(wrist_flex.neutral_deg);
    elbow.servo.write(elbow.min_deg);
    shoulder_l.servo.write(shoulder_l.max_deg);
    shoulder_r.servo.write(180 - shoulder_r.max_deg);
}

void loop() {
    if (Serial.available() > 0) {
        auto cmd = Serial.readStringUntil('\n');
        if(cmd.startsWith("neutral")) set_arm_neutral();
        if(cmd.startsWith("set ")) {
            auto subcmd = cmd.substring(4);
            auto end_x_idx = subcmd.indexOf(' ');
            auto end_y_idx = subcmd.indexOf(' ', end_x_idx + 1);

            auto x = subcmd.substring(0, end_x_idx).toFloat();
            auto y = subcmd.substring(end_x_idx, end_y_idx).toFloat();
            auto z = subcmd.substring(end_y_idx).toFloat();

            Serial.printf("setting arm to %.1f %.1f %.1f \n", x, y, z);

            bool success = move_to(x, y, z);
            
            Serial.println("DONE!!!");

            if(!success) {
                Serial.println("Unable to solve IK");
                return;
            }

            auto ee_pose = arm.getEndEffectorPose(); // x, y, z, roll, pitch, yaw
            RoboticsUtils::print_vector(ee_pose);
        }
    }
}
