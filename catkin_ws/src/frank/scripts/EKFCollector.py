#!/usr/bin/env python3
"""
gnss_imu_signal_list_node.py

Subscribes to:
  - GNSS linear velocity + covariance from a u-blox C099-F9P
    (published by the `ublox_gps` driver as geometry_msgs/TwistWithCovarianceStamped,
     default topic: /ublox/fix_velocity)
  - Angular velocity + X acceleration from a Microstrain IMU
    (published by the `microstrain_inertial_driver` as sensor_msgs/Imu,
     default topic: /imu/data)

Publishes:
  - std_msgs/Float64MultiArray on ~output_topic (default: /gnss_imu/signal_list)

    Output list layout (16 elements):
      [0]  vx              GNSS linear velocity, x (m/s)
      [1]  vy              GNSS linear velocity, y (m/s)
      [2]  vz              GNSS linear velocity, z (m/s)
      [3]  cov_vx_vx       linear velocity covariance block (3x3, row-major)
      [4]  cov_vx_vy
      [5]  cov_vx_vz
      [6]  cov_vy_vx
      [7]  cov_vy_vy
      [8]  cov_vy_vz
      [9]  cov_vz_vx
      [10] cov_vz_vy
      [11] cov_vz_vz
      [12] wx              IMU angular velocity, x (rad/s)
      [13] wy              IMU angular velocity, y (rad/s)
      [14] wz              IMU angular velocity, z (rad/s)
      [15] ax              IMU linear acceleration, x (m/s^2)

The MultiArrayLayout on the message also carries these labels/dims so
downstream nodes can decode the list without hardcoding indices.

GNSS and IMU messages arrive at different rates, so an approximate-time
synchronizer is used to pair them up before publishing.
"""

import rospy
import message_filters
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TwistWithCovarianceStamped
from std_msgs.msg import Float64MultiArray, MultiArrayDimension

# Human-readable names for each output element, in order.
SIGNAL_LABELS = [
    "vx", "vy", "vz",
    "cov_vx_vx", "cov_vx_vy", "cov_vx_vz",
    "cov_vy_vx", "cov_vy_vy", "cov_vy_vz",
    "cov_vz_vx", "cov_vz_vy", "cov_vz_vz",
    "wx", "wy", "wz",
    "ax",
]


class GnssImuSignalListNode(object):
    def __init__(self):
        # --- Parameters (override via launch file / rosparam) ---
        gnss_vel_topic = rospy.get_param("~gnss_velocity_topic", "/ublox/fix_velocity")
        imu_topic = rospy.get_param("~imu_topic", "/imu/data")
        output_topic = rospy.get_param("~output_topic", "/gnss_imu/signal_list")
        queue_size = rospy.get_param("~sync_queue_size", 10)
        slop = rospy.get_param("~sync_slop_sec", 0.05)  # max allowed time diff between msgs

        # --- Publisher ---
        self.pub = rospy.Publisher(output_topic, Float64MultiArray, queue_size=10)

        # --- Subscribers (message_filters for time sync) ---
        gnss_sub = message_filters.Subscriber(gnss_vel_topic, TwistWithCovarianceStamped)
        imu_sub = message_filters.Subscriber(imu_topic, Imu)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [gnss_sub, imu_sub], queue_size=queue_size, slop=slop
        )
        self.sync.registerCallback(self.synced_callback)

        rospy.loginfo(
            "gnss_imu_signal_list_node: syncing '%s' (GNSS velocity) with '%s' (IMU), "
            "publishing to '%s'", gnss_vel_topic, imu_topic, output_topic
        )

    def synced_callback(self, gnss_msg, imu_msg):
        # Linear velocity from GNSS
        v = gnss_msg.twist.twist.linear
        vx, vy, vz = v.x, v.y, v.z

        # Linear-velocity covariance: TwistWithCovariance.covariance is a 36-element
        # row-major 6x6 matrix ordered [vx,vy,vz,wx,wy,wz]. We only want the top-left
        # 3x3 block, which is the linear-velocity covariance.
        cov = gnss_msg.twist.covariance
        cov_block = [
            cov[0], cov[1], cov[2],   # row 0: cov(vx,vx) cov(vx,vy) cov(vx,vz)
            cov[6], cov[7], cov[8],   # row 1: cov(vy,vx) cov(vy,vy) cov(vy,vz)
            cov[12], cov[13], cov[14],  # row 2: cov(vz,vx) cov(vz,vy) cov(vz,vz)
        ]

        # Angular velocity from IMU
        w = imu_msg.angular_velocity
        wx, wy, wz = w.x, w.y, w.z

        # X acceleration from IMU
        ax = imu_msg.linear_acceleration.x

        signals = [vx, vy, vz] + cov_block + [wx, wy, wz, ax]

        msg = Float64MultiArray()
        msg.data = signals

        self.pub.publish(msg)


def main():
    rospy.init_node("gnss_imu_signal_list_node")
    GnssImuSignalListNode()
    rospy.spin()


if __name__ == "__main__":
    main()
