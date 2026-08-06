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
"""

import math

import numpy as np
import rospy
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
Ct = 600
Tw = .4191


class SMCLinearNode(object):
    def __init__(self):
        ekf_state_topic = rospy.get_param("~ekf_state_topic", "/ekf_output")
        output_topic = rospy.get_param("~output_topic", "/steerangle")
        psi_ref_topic = rospy.get_param("~psi_ref_topic", "")

        # Static fallback reference; overridden live if ~psi_ref_topic is set.
        self.psiref = rospy.get_param("~psi_ref", 0.0)
        self.psidotref = rospy.get_param("~psidot_ref", 0.0)

        self.pub = rospy.Publisher(output_topic, Float64, queue_size=10)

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
        xdot = -msg.data[EKF_VX]
        psidot = msg.data[EKF_R]
        psipos = msg.data[EKF_PSI]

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

    def compute_smc(self, psipos, psidot, ydot, xdot):
        """Sliding-mode control law -- identical math to the original
        UDP-based SMCLinear.py, just refactored into a method."""
        X = np.array([[psipos],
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
        C = np.array([[10],
                      [1]])
        SDii = np.dot(C.T, (Xref - X))
        SDi = SDii[0]
        SD = SDi[0]

        hsxD = 35 * math.tanh(SD / .005)

        uDii = (1 / (np.dot(C.T, gxD))) * (-np.dot(C.T, fx) + hsxD)
        uDi = uDii[0]
        uD = uDi[0]

        if uD > 3:
            uD = 3
        elif uD < -3:
            uD = -3
        else:
            uD = uD

        return uD


def main():
    rospy.init_node("SMCLinear")
    SMCLinearNode()
    rospy.spin()


if __name__ == "__main__":
    main()
