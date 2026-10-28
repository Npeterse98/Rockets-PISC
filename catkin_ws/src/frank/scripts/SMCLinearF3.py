#!/usr/bin/env python3
"""
SMCLinear.py

Sliding-mode steering controller (SMC) node.

--- Background ---
The original version of this node received the vehicle state
(psipos, psidot, ydot, xdot) plus a heading reference (psiref, psidotref)
over a raw UDP socket, ran the sliding-mode control law below, and sent the
resulting control output (uD) back out over a second UDP socket to an
external controller (10.206.89.47:51000).

This version instead runs as a normal ROS node and gets its vehicle state
from the EKF, rather than UDP:

  Subscribes to:
    - std_msgs/Float64MultiArray on ~ekf_state_topic (default: /ekf_output)
      This is the EKF state-estimate vector published by
      gnss_imu_signal_list_node.py, which is exactly `Xpri_out` as returned
      by EKFfcn.EKFfcn.ekf_step() (see EKFfcn.py). Field order:
          [0] Vy      lateral velocity        (m/s)   -> psidot's "ydot"
          [1] Vx      longitudinal velocity   (m/s)   -> psidot's "xdot"
          [2] r       yaw rate                (rad/s) -> "psidot"
          [3] Psi     heading angle           (rad)   -> "psipos"
          [4] Ax      longitudinal accel      (m/s^2)
          [5] Rbias   yaw-rate sensor bias    (rad/s)
          [6] Abias   accel sensor bias       (m/s^2)

  Publishes:
    - std_msgs/Float64 on ~output_topic (default: /steerangle)
      the sliding-mode control output uD.
    - uD is also written out a USB-serial link to an Arduino Due at
      460800 baud, as a raw little-endian 8-byte double (struct '<d'),
      matching the binary format the original UDP version used
      (struct.pack('<d', uD)). Port is ~serial_port (default
      /dev/ttyACM0 -- the Due's Native USB port typically enumerates
      here on a Raspberry Pi running Ubuntu 20.04; the Programming
      Port usually shows up as /dev/ttyACM1 instead, so check
      `ls /dev/ttyACM*` if it doesn't connect).

--- Reference heading (psiref / psidotref) ---
The original UDP payload carried the desired heading + heading rate
alongside the measured state, presumably supplied by a separate
path-tracking / waypoint-following node. That reference source isn't part
of gnss_imu_signal_list_node.py's output, so here it defaults to static ROS
params:
    ~psi_ref       (default 0.0 rad)
    ~psidot_ref    (default 0.0 rad/s)
If a path-tracking node is available and publishes a live
[psi_ref, psidot_ref] pair as a Float64MultiArray, set ~psi_ref_topic to
that topic and this node will subscribe and use the latest value instead of
the static params.

--- Auto psi_ref on forward motion ---
If ~auto_capture_psi_ref is true (default), psi_ref above is overridden by
an edge-triggered rule tied to Vx:
    - The first EKF sample where Vx rises above ~xdot_forward_threshold
      (default 1.0 m/s) has its Psi captured and held as psi_ref for as
      long as Vx stays above that threshold.
    - As soon as Vx falls back to/below the threshold, psi_ref resets to
      0.0 rad and the capture re-arms, so the next time Vx rises above the
      threshold, a fresh Psi is captured.
"""

import math
import struct

import numpy as np
import rospy
import serial
from std_msgs.msg import Float64, Float64MultiArray

# EKF state-vector field indices, matching the ordering EKFfcn.ekf_step()
# returns as Xpri_out (see EKFfcn.py), which gnss_imu_signal_list_node.py
# publishes verbatim on /ekf_output.
EKF_VY = 0
EKF_VX = 1
EKF_R = 2
EKF_PSI = 3
EKF_AX = 4
EKF_RBIAS = 5
EKF_ABIAS = 6
EKF_STATE_LEN = 7

# --- SMC / vehicle params (unchanged from the original UDP version) ---
a = 0.3
b = 0.24
Mv = 15.7
Iv = 1
Iw = .00125
Ct = 1300
Tw = .4191


class SMCLinearNode(object):
    def __init__(self):
        ekf_state_topic = rospy.get_param("~ekf_state_topic", "/ekf_output")
        output_topic = rospy.get_param("~output_topic", "/steerangle")
        psi_ref_topic = rospy.get_param("~psi_ref_topic", "")

        # Static fallback reference; overridden live if ~psi_ref_topic is set,
        # and overridden again (taking priority) by the auto-capture rule
        # below if ~auto_capture_psi_ref is enabled. Used as-is only until
        # the first EKF message arrives (or always, if auto-capture is off).
        self.psiref = rospy.get_param("~psi_ref", 0.0)
        self.psidotref = rospy.get_param("~psidot_ref", 0.0)

        # --- Auto psi_ref on forward motion ---
        self.auto_capture_psi_ref = rospy.get_param("~auto_capture_psi_ref", True)
        self.xdot_forward_threshold = rospy.get_param("~xdot_forward_threshold", 1.0)
        self._above_threshold = False  # edge-detect state

        self.pub = rospy.Publisher(output_topic, Float64, queue_size=10)

        # --- Serial link to the Arduino Due (USB, 460800 baud) ---
        self.serial_port = rospy.get_param("~serial_port", "/dev/ttyACM0")
        self.serial_baud = rospy.get_param("~serial_baud", 460800)
        self.ser = None
        self._open_serial()
        rospy.on_shutdown(self._close_serial)

        rospy.Subscriber(ekf_state_topic, Float64MultiArray, self.ekf_callback)

        if psi_ref_topic:
            rospy.Subscriber(psi_ref_topic, Float64MultiArray, self.psi_ref_callback)

        rospy.loginfo(
            "SMCLinear: subscribed to '%s' (EKF state)%s, publishing SMC "
            "output uD to '%s'",
            ekf_state_topic,
            " and '%s' (psi ref)" % psi_ref_topic if psi_ref_topic else "",
            output_topic,
        )

    def psi_ref_callback(self, msg):
        # Expect data = [psi_ref, psidot_ref]
        if len(msg.data) >= 2:
            self.psiref = msg.data[0]
            self.psidotref = msg.data[1]
        else:
            rospy.logwarn_throttle(
                5.0,
                "SMCLinear: psi_ref_topic message has %d elements, expected 2; ignoring",
                len(msg.data)
            )

    def ekf_callback(self, msg):
        if len(msg.data) < EKF_STATE_LEN:
            rospy.logwarn_throttle(
                5.0,
                "SMCLinear: '%s' published %d elements, expected %d "
                "(EKF state vector); skipping this update",
                msg._connection_header.get("topic", "<unknown>") if hasattr(msg, "_connection_header") else "ekf state topic",
                len(msg.data), EKF_STATE_LEN
            )
            return

        ydot = msg.data[EKF_VY]
        xdot = msg.data[EKF_VX]
        psidot = msg.data[EKF_R]
        psipos = msg.data[EKF_PSI]

        if self.auto_capture_psi_ref:
            self._update_psi_ref(xdot, psipos)

        # Guard against a stationary / near-zero forward speed, mirroring
        # the original UDP version's startflag==0 fallback (avoids a
        # divide-by-zero in the SMC law below, which divides by xdot).
        if xdot == 0:
            xdot = .0001
            ydot = .0001
            psidot = .0001
            psipos = .0001

        uD = self.compute_smc(psipos, psidot, ydot, xdot)

        self.pub.publish(Float64(uD))
        self._send_serial(uD)

    def _open_serial(self):
        try:
            self.ser = serial.Serial(self.serial_port, self.serial_baud, timeout=0)
            rospy.loginfo(
                "SMCLinear: opened serial port '%s' @ %d baud for Arduino Due",
                self.serial_port, self.serial_baud
            )
        except serial.SerialException as e:
            self.ser = None
            rospy.logwarn(
                "SMCLinear: could not open serial port '%s' @ %d baud (%s); "
                "will keep retrying on each publish",
                self.serial_port, self.serial_baud, e
            )

    def _close_serial(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except serial.SerialException:
                pass

    def _send_serial(self, uD):
        # Lazily (re)open the port if it isn't up yet -- handles the Due
        # not being plugged in at node startup, or a USB drop/reconnect.
        if self.ser is None or not self.ser.is_open:
            self._open_serial()
            if self.ser is None:
                return
        try:
            self.ser.write(struct.pack('<d', uD))
        except serial.SerialException as e:
            rospy.logwarn_throttle(
                5.0, "SMCLinear: serial write to '%s' failed (%s); "
                "will attempt to reopen on next publish",
                self.serial_port, e
            )
            self._close_serial()
            self.ser = None

    def _update_psi_ref(self, xdot, psipos):
        """Rising edge: capture psi_ref = Psi the first time Vx rises above
        ~xdot_forward_threshold. Falling edge: as soon as Vx drops back to
        or below the threshold, reset psi_ref to 0.0 rad and re-arm so the
        next rising edge captures a fresh Psi."""
        if xdot > self.xdot_forward_threshold:
            if not self._above_threshold:
                self.psiref = psipos
                self._above_threshold = True
                rospy.loginfo(
                    "SMCLinear: Vx=%.3f m/s rose above forward threshold "
                    "(%.3f m/s); latched psi_ref = %.4f rad",
                    xdot, self.xdot_forward_threshold, psipos
                )
        else:
            if self._above_threshold:
                rospy.loginfo(
                    "SMCLinear: Vx=%.3f m/s fell to/below forward threshold "
                    "(%.3f m/s); resetting psi_ref to 0.0 rad",
                    xdot, self.xdot_forward_threshold
                )
            self.psiref = 0.0
            self._above_threshold = False

    def compute_smc(self, psipos, psidot, ydot, xdot):
        """Sliding-mode control law -- identical math to the original
        UDP-based SMCLinear.py, just refactored into a method."""
        X = np.array([[psipos+psidot*0.2],
                      [psidot]])
        Xref = np.array([[self.psiref],
                         [self.psidotref]])

        yx = -Ct * (((b ** 2) + (a ** 2)) / (xdot * Iv)) * psidot \
            + Ct * (((b - a) * ydot) / (xdot * Iv))
        fxi = yx
        fxii = fxi
        fx = np.array([[psidot],
                       [fxii]])

        gxD = np.array([[0],
                        [(Ct * a) / Iv]])
        C = np.array([[60],
                      [1]])
        SDii = np.dot(C.T, (Xref - X))
        SDi = SDii[0]
        SD = SDi[0]

        hsxD = 65 * math.tanh(SD / .005)

        uDii = (1 / (np.dot(C.T, gxD))) * (-np.dot(C.T, fx) + hsxD)
        uDi = uDii[0]
        uD = uDi[0]

        if uD > 0.5:
            if xdot > 1:
                uD = 1146
            else:
                uD = 1477
        elif uD < -0.5:
            if xdot > 1:
                uD = 1853
            else:
                uD = 1477
        else:
            if xdot > 1:
                uD = -752*(uD)+1477
            else:
                uD = 1477

        return uD


def main():
    rospy.init_node("SMCLinear")
    SMCLinearNode()
    rospy.spin()


if __name__ == "__main__":
    main()
