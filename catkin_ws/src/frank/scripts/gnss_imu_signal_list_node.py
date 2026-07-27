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
  - The steer-angle signal from Frank_gas_CRC_auto.ino, forwarded over serial
    and republished as std_msgs/String by frankarduinodata.py
    (default topic: /RecieverInput/Encoders)

    As of the current .ino, the Arduino line is a single space-separated string:
      millis  steer_angle  rc_throttle  omega1  omega2  \
      newLeft  newRight  deltaT  deltaT  countthr
    i.e. the steer value we want is field index 1 (0-indexed).

    NOTE: this is a derived steer angle in radians (computed on-device via a
    four-bar-linkage inverse-kinematics expression), not a raw encoder count.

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
      [16] steer_angle     computed steer angle (rad) from the Arduino linkage solve

--- On synchronization ---
This node does NOT use header.stamp-based synchronization (e.g.
message_filters.ApproximateTimeSynchronizer). On this system the ublox_gps
driver and the Microstrain IMU driver stamp their messages from different
clock domains that sit on the order of 100+ seconds apart, so header.stamp
values are not comparable between the two topics and can never be reliably
paired by timestamp.

Instead, each source is subscribed to independently and just caches its
most recent message. A fixed-rate rospy.Timer wakes up periodically and
publishes whatever the latest cached values are from all three sources.
This trades exact timestamp alignment for robustness: the published list
always reflects the freshest available data from each sensor, regardless
of clock-domain differences between drivers.
"""

import math

import rospy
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
    "steer_angle",
]

# Index of the computed steer-angle field within the space-separated
# Arduino line (see Frank_gas_CRC_auto.ino's Serial.print sequence).
STEER_FIELD_INDEX = 1


class GnssImuSignalListNode(object):
    def __init__(self):
        # --- Parameters (override via launch file / rosparam) ---
        gnss_vel_topic = rospy.get_param("~gnss_velocity_topic", "/ublox/fix_velocity")
        imu_topic = rospy.get_param("~imu_topic", "/imu/data")
        arduino_topic = rospy.get_param("~arduino_topic", "/RecieverInput/Encoders")
        output_topic = rospy.get_param("~output_topic", "/gnss_imu/signal_list")
        ekf_output_topic = rospy.get_param("~ekf_output_topic", "/ekf_output")
        publish_rate_hz = rospy.get_param("~publish_rate_hz", 50.0)
        stale_data_timeout_sec = rospy.get_param("~stale_data_timeout_sec", 1.0)

        # Cached latest raw messages / values, and when each was received
        # (using rospy.Time.now() -- i.e. this node's own arrival time, not
        # the possibly-mismatched header.stamp from the source driver).
        self.latest_gnss = None
        self.latest_gnss_recv_time = None
        self.latest_imu = None
        self.latest_imu_recv_time = None
        self.latest_steer = float("nan")
        self.latest_steer_recv_time = None

        self._warned_no_gnss = False
        self._warned_no_imu = False
        self._warned_no_steer = False

        self.EKF = EKFfcn()

        self.stale_data_timeout = rospy.Duration(stale_data_timeout_sec)

        # --- Publisher ---
        self.pub = rospy.Publisher(output_topic, Float64MultiArray, queue_size=10)
        self.ekf_pub = rospy.Publisher(ekf_output_topic, Float64MultiArray, queue_size=10)

        # --- Subscribers (plain, asynchronous -- each just caches latest) ---
        rospy.Subscriber(gnss_vel_topic, TwistWithCovarianceStamped, self.gnss_callback)
        rospy.Subscriber(imu_topic, Imu, self.imu_callback)
        rospy.Subscriber(arduino_topic, String, self.arduino_callback)

        # --- Fixed-rate publish timer ---
        self.timer = rospy.Timer(
            rospy.Duration(1.0 / publish_rate_hz), self.timer_callback
        )

        rospy.loginfo(
            "gnss_imu_signal_list_node: caching '%s' (GNSS velocity), '%s' (IMU), "
            "'%s' (Arduino steer), publishing latest values to '%s' at %.1f Hz",
            gnss_vel_topic, imu_topic, arduino_topic, output_topic, publish_rate_hz
        )

    def gnss_callback(self, msg):
        self.latest_gnss = msg
        self.latest_gnss_recv_time = rospy.Time.now()

    def imu_callback(self, msg):
        self.latest_imu = msg
        self.latest_imu_recv_time = rospy.Time.now()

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
            self.latest_steer_recv_time = rospy.Time.now()
        except ValueError:
            rospy.logwarn_throttle(
                5.0,
                "gnss_imu_signal_list_node: could not parse steer field '%s' as float",
                fields[STEER_FIELD_INDEX]
            )

    def _is_stale(self, recv_time):
        return (
            recv_time is None
            or (rospy.Time.now() - recv_time) > self.stale_data_timeout
        )

    def timer_callback(self, event):
        if self.latest_gnss is None:
            if not self._warned_no_gnss:
                rospy.logwarn(
                    "gnss_imu_signal_list_node: no GNSS velocity data received yet; "
                    "waiting before first publish."
                )
                self._warned_no_gnss = True
            return

        if self.latest_imu is None:
            if not self._warned_no_imu:
                rospy.logwarn(
                    "gnss_imu_signal_list_node: no IMU data received yet; "
                    "waiting before first publish."
                )
                self._warned_no_imu = True
            return

        if self._is_stale(self.latest_gnss_recv_time):
            rospy.logwarn_throttle(
                5.0, "gnss_imu_signal_list_node: GNSS velocity data is stale (> %.1fs old)",
                self.stale_data_timeout.to_sec()
            )
        if self._is_stale(self.latest_imu_recv_time):
            rospy.logwarn_throttle(
                5.0, "gnss_imu_signal_list_node: IMU data is stale (> %.1fs old)",
                self.stale_data_timeout.to_sec()
            )

        # Linear velocity from GNSS
        v = self.latest_gnss.twist.twist.linear
        vx, vy, vz = v.x, v.y, v.z

        # Linear-velocity covariance: top-left 3x3 block of the 36-element
        # row-major 6x6 matrix ordered [vx,vy,vz,wx,wy,wz].
        cov = self.latest_gnss.twist.covariance
        cov_block = [
            cov[0], cov[1], cov[2],
            cov[6], cov[7], cov[8],
            cov[12], cov[13], cov[14],
        ]

        # Angular velocity + X acceleration from IMU
        w = self.latest_imu.angular_velocity
        wx, wy, wz = w.x, w.y, w.z
        ax = self.latest_imu.linear_acceleration.x

        if math.isnan(self.latest_steer) and not self._warned_no_steer:
            rospy.logwarn(
                "gnss_imu_signal_list_node: no Arduino steer data received yet; "
                "publishing NaN for that field until it arrives."
            )
            self._warned_no_steer = True

        signals = [vx, vy, vz] + cov_block + [wx, wy, wz, ax, self.latest_steer]

        msg = Float64MultiArray()
        msg.data = signals

        output = self.EKF.ekf_step(vx, vy, w.z, ax, cov[0], cov[7], self.latest_steer)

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