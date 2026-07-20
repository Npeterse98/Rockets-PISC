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
  - The "newSteer*.0031415" steering-encoder signal from Frank_gas_CRC_auto.ino,
    forwarded over serial and republished as std_msgs/String by frankarduinodata.py
    (default topic: /RecieverInput/Encoders)

    That Arduino line is a single space-separated string:
      millis  rc_steer  rc_throttle  omega1  omega2  (newSteer*.0031415)  \
      newLeft  newRight  deltaT  deltaT  countthr
    i.e. the steer value we want is field index 5 (0-indexed).

Publishes:
  - std_msgs/Float64MultiArray on ~output_topic (default: /gnss_imu/signal_list)

    Output list layout (17 elements):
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
      [16] steer           newSteer*.0031415 from the Arduino encoder

GNSS and IMU messages arrive at different rates but both carry a Header,
so an approximate-time synchronizer pairs them up. The Arduino string has
no Header/timestamp, so it's handled with a plain subscriber that just
caches the most recently parsed steer value; that cached value is folded
into each synced GNSS+IMU publish.
"""

import math

import rospy
import message_filters
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TwistWithCovarianceStamped
from std_msgs.msg import Float64MultiArray, String
from EKFfcn import EKFfcn

# Human-readable names for each output element, in order.
SIGNAL_LABELS = [
    "vx", "vy", "vz",
    "cov_vx_vx", "cov_vx_vy", "cov_vx_vz",
    "cov_vy_vx", "cov_vy_vy", "cov_vy_vz",
    "cov_vz_vx", "cov_vz_vy", "cov_vz_vz",
    "wx", "wy", "wz",
    "ax",
    "steer",
]

# Index of the "newSteer*.0031415" field within the space-separated
# Arduino line (see Frank_gas_CRC_auto.ino's Serial.print sequence).
STEER_FIELD_INDEX = 5


class GnssImuSignalListNode(object):
    def __init__(self):
        # --- Parameters (override via launch file / rosparam) ---
        gnss_vel_topic = rospy.get_param("~gnss_velocity_topic", "/ublox/fix_velocity")
        imu_topic = rospy.get_param("~imu_topic", "/imu/data")
        arduino_topic = rospy.get_param("~arduino_topic", "/RecieverInput/Encoders")
        output_topic = rospy.get_param("~output_topic", "/gnss_imu/signal_list")
        ekf_output_topic = rospy.get_param("~ekf_output_topic", "/ekf_output")
        queue_size = rospy.get_param("~sync_queue_size", 10)
        slop = rospy.get_param("~sync_slop_sec", 0.05)  # max allowed time diff between msgs

        # Latest parsed steer value from the Arduino (no header, so it isn't
        # part of the time-synced GNSS/IMU pair; just cache the newest one).
        self.latest_steer = float("nan")
        self._warned_no_steer = False
        
        self.EKF = EKFfcn()

        # --- Publisher ---
        self.pub = rospy.Publisher(output_topic, Float64MultiArray, queue_size=10)
        self.ekf_pub = rospy.Publisher(ekf_output_topic, Float64MultiArray, queue_size=10)

        # --- Arduino subscriber (plain, asynchronous) ---
        rospy.Subscriber(arduino_topic, String, self.arduino_callback)

        # --- Subscribers (message_filters for time sync) ---
        gnss_sub = message_filters.Subscriber(gnss_vel_topic, TwistWithCovarianceStamped)
        imu_sub = message_filters.Subscriber(imu_topic, Imu)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [gnss_sub, imu_sub], queue_size=queue_size, slop=slop
        )
        self.sync.registerCallback(self.synced_callback)

        rospy.loginfo(
            "gnss_imu_signal_list_node: syncing '%s' (GNSS velocity) with '%s' (IMU), "
            "caching steer from '%s', publishing to '%s'",
            gnss_vel_topic, imu_topic, arduino_topic, output_topic
        )

    def arduino_callback(self, msg):
        fields = msg.data.split()
        if len(fields) <= STEER_FIELD_INDEX:
            rospy.logwarn_throttle(
                5.0,
                "gnss_imu_signal_list_node: Arduino line has only %d fields, "
                "expected at least %d: '%s'",
                len(fields), STEER_FIELD_INDEX + 1, msg.data
            )
            return
        try:
            self.latest_steer = float(fields[STEER_FIELD_INDEX])
        except ValueError:
            rospy.logwarn_throttle(
                5.0,
                "gnss_imu_signal_list_node: could not parse steer field '%s' as float",
                fields[STEER_FIELD_INDEX]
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

        if math.isnan(self.latest_steer) and not self._warned_no_steer:
            rospy.logwarn(
                "gnss_imu_signal_list_node: no Arduino steer data received yet; "
                "publishing NaN for that field until it arrives."
            )
            self._warned_no_steer = True

        signals = [vx, vy, vz] + cov_block + [wx, wy, wz, ax, self.latest_steer]

        msg = Float64MultiArray()
        msg.data = signals
        
        output = self.EKF.ekf_step(vx,vy,w.z,ax,cov[0],cov[7],self.latest_steer)
        ekf_msg = Float64MultiArray()
        ekf_msg.data = output[1].tolist()

        self.pub.publish(msg)
        self.ekf_pub.publish(ekf_msg)


def main():
    rospy.init_node("gnss_imu_signal_list_node")
    GnssImuSignalListNode()
    rospy.spin()


if __name__ == "__main__":
    main()
