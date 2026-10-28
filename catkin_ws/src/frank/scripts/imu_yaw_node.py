#!/usr/bin/env python3
"""
imu_yaw_unwrap_node.py

Subscribes to a Microstrain 3DM-GX5 AHRS IMU (sensor_msgs/Imu) quaternion
orientation, converts it to roll/pitch/yaw Euler angles, unwraps the yaw
(Z) angle so it doesn't jump between -pi and +pi, and publishes the
continuous yaw angle on /YawAngle.

Assumes the Microstrain driver (microstrain_inertial_driver) is publishing
on /imu/data. Adjust IMU_TOPIC below if your setup differs (e.g. a
namespace prefix like /gx5/imu/data).
"""

import rospy
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64
from tf.transformations import euler_from_quaternion

# ---- Configuration ----
IMU_TOPIC = "/imu/data"      # Input topic (sensor_msgs/Imu)
YAW_TOPIC = "/YawAngle"      # Output topic (std_msgs/Float64)
PUBLISH_DEGREES = False      # True -> publish degrees, False -> radians


class YawUnwrapper:
    """Maintains continuous (unwrapped) yaw across the +/-pi discontinuity."""

    def __init__(self):
        self._prev_raw_yaw = None
        self._unwrapped_yaw = 0.0

    def update(self, raw_yaw):
        if self._prev_raw_yaw is None:
            # First sample: initialize with no accumulated offset.
            self._unwrapped_yaw = raw_yaw
        else:
            delta = raw_yaw - self._prev_raw_yaw
            # Wrap delta into (-pi, pi] to find the shortest angular step,
            # which correctly handles the -pi/+pi crossing in either direction.
            while delta > 3.141592653589793:
                delta -= 2.0 * 3.141592653589793
            while delta < -3.141592653589793:
                delta += 2.0 * 3.141592653589793
            self._unwrapped_yaw += delta

        self._prev_raw_yaw = raw_yaw
        return self._unwrapped_yaw


class ImuYawNode:
    def __init__(self):
        self._unwrapper = YawUnwrapper()
        self._pub = rospy.Publisher(YAW_TOPIC, Float64, queue_size=10)
        self._sub = rospy.Subscriber(IMU_TOPIC, Imu, self._imu_callback, queue_size=10)
        rospy.loginfo("imu_yaw_unwrap_node: subscribed to %s, publishing to %s",
                       IMU_TOPIC, YAW_TOPIC)

    def _imu_callback(self, msg):
        q = msg.orientation
        quat = [q.x, q.y, q.z, q.w]

        # euler_from_quaternion returns (roll, pitch, yaw) in radians,
        # using the default 'sxyz' axis convention.
        roll, pitch, yaw = euler_from_quaternion(quat)

        unwrapped_yaw = self._unwrapper.update(yaw)

        if PUBLISH_DEGREES:
            unwrapped_yaw = unwrapped_yaw * 180.0 / 3.141592653589793

        self._pub.publish(Float64(data=unwrapped_yaw))


def main():
    rospy.init_node("imu_yaw_unwrap_node", anonymous=False)
    ImuYawNode()
    rospy.spin()


if __name__ == "__main__":
    main()
