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
          [3] Psi     heading angle           (rad)   -> unused (see below)
          [4] Ax      longitudinal accel      (m/s^2)
          [5] Rbias   yaw-rate sensor bias    (rad/s)
          [6] Abias   accel sensor bias       (m/s^2)

    - std_msgs/Float64 on ~yaw_topic (default: /YawAngle)
      This supplies "psipos" (heading angle, radians) directly, in place of
      the EKF's Psi field above. /YawAngle is expected to be published by
      imu_yaw_unwrap_node.py, which converts the AHRS IMU's quaternion
      orientation to Euler angles and unwraps yaw so it doesn't jump at the
      +/-pi boundary. Until at least one message has arrived on this topic,
      the node has no valid psipos and will skip SMC updates (see
      ekf_callback below).

  Publishes:
    - std_msgs/Float64 on ~output_topic (default: /steerangle)
      the sliding-mode steering control output uD.
    - std_msgs/Float64 on uD
      the same sliding-mode steering output uD, published a second time on
      this fixed topic name (independent of ~output_topic) for
      monitoring/tuning purposes.
    - std_msgs/Float64 on uTV
      the sliding-mode torque-vectoring bias uTV (see "--- Torque
      vectoring ---" below), published for monitoring/tuning purposes.
    - std_msgs/Float64 on steering_s
      the shared sliding-surface value S from the SMC law (see
      compute_smc) that drives both uD and uTV, published for
      monitoring/tuning purposes.
    - uD and uTV are both written out a USB-serial link to an Arduino Due
      at 460800 baud, back-to-back, as two raw little-endian 8-byte
      doubles (struct '<dd', uD, uTV). This extends the binary format the
      original UDP version used for uD alone (struct.pack('<d', uD)) by
      appending uTV as a second double, so the Arduino side now reads a
      16-byte sample per update instead of 8. Port is ~serial_port
      (default /dev/ttyACM0 -- the Due's Native USB port typically
      enumerates here on a Raspberry Pi running Ubuntu 20.04; the
      Programming Port usually shows up as /dev/ttyACM1 instead, so check
      `ls /dev/ttyACM*` if it doesn't connect).

--- Torque vectoring ---
The vehicle now drives its rear wheels independently, so a second
sliding-mode channel, uTV, is added alongside the existing steering
channel uD to help re-stabilize the vehicle after a sideswipe. Both
channels are driven off the *same* sliding surface S = C'*(Xref - X)
(i.e. the same heading/heading-rate tracking error), but each is
"unmixed" through its own control-input gain vector:
    - steering enters the yaw dynamics through gxDel = [0; Ct*a/Iv]
    - differential rear-wheel torque enters through gxTV = [0; Tw/Iw]
and each gets its own reaching-law gain/boundary-layer width so the two
actuators can be tuned independently (~gain_del / ~gain_tv, ~boundary_width).
This mirrors the MATLAB/Simulink amendment (TVCode.png) that added the
uTV branch to the original uD-only SMC law. uD is still converted to a
steering-servo microsecond command by the existing piecewise mapping at
the bottom of compute_smc; uTV is converted to a throttle *bias*, in
microseconds, via a tunable linear gain (~tv_bias_gain) and clamp
(~tv_bias_max) -- see compute_smc for both conversions. That throttle
bias is applied on the Arduino side as +uTV to one rear wheel and -uTV to
the other (see Frank_gas_Rockets.ino), producing a yaw moment from wheel
speed/torque differential. ~tv_bias_gain and ~tv_bias_max are a starting
point only and will need field tuning against the real vehicle -- there's
no vehicle data here to derive a principled value from.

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
EKF_PSI = 3  # no longer used for psipos -- kept for index reference only;
             # psipos now comes from /YawAngle (see ~yaw_topic below)
EKF_AX = 4
EKF_RBIAS = 5
EKF_ABIAS = 6
EKF_STATE_LEN = 7

# --- SMC / vehicle params (unchanged from the original UDP version) ---
a = 0.3
b = 0.24
Mv = 15.7
Iv = 1
Iw = .00125  # rear wheel inertia -- now used by the uTV (torque-vectoring) channel
Ct = 1425
Tw = .4191   # wheel-track-related torque->yaw coupling -- now used by the uTV channel


class SMCLinearNode(object):
    def __init__(self):
        ekf_state_topic = rospy.get_param("~ekf_state_topic", "/ekf_output")
        yaw_topic = rospy.get_param("~yaw_topic", "/YawAngle")
        output_topic = rospy.get_param("~output_topic", "/steerangle")
        psi_ref_topic = rospy.get_param("~psi_ref_topic", "")

        # Latest heading angle (psipos) from /YawAngle (std_msgs/Float64,
        # radians, unwrapped). None until the first message arrives.
        self.yaw_pos = None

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

        # --- Sliding-mode gains (both channels share the surface S; see
        # "--- Torque vectoring ---" above). Exposed as params so the two
        # channels can be tuned independently without a code change.
        self.C = np.array([[rospy.get_param("~C_psi", 10.0)],
                            [rospy.get_param("~C_psidot", 1.0)]])
        self.boundary_width = rospy.get_param("~boundary_width", 10.0)
        self.gain_del = rospy.get_param("~gain_del", 140.0)   # steering reaching-law gain
        self.gain_tv = rospy.get_param("~gain_tv", 11000.0)    # torque-vectoring reaching-law gain

        # --- uTV (raw, roughly normalized SMC output) -> throttle bias
        # (microseconds) conversion. Starting-point values only; needs
        # field tuning against the real vehicle (see module docstring).
        self.tv_bias_gain = rospy.get_param("~tv_bias_gain", 2.5)
        self.tv_bias_max = rospy.get_param("~tv_bias_max", 25.0)

        self.pub = rospy.Publisher(output_topic, Float64, queue_size=10)

        # Publishes the sliding-surface value S (see compute_smc), shared
        # by both the uD and uTV channels, for monitoring/tuning purposes.
        self.s_pub = rospy.Publisher("steering_s", Float64, queue_size=10)

        # Publishes the SMC control output uD (same value sent to
        # ~output_topic and out the serial link) on a fixed topic name,
        # independent of ~output_topic, for monitoring/tuning purposes.
        self.uD_pub = rospy.Publisher("uD", Float64, queue_size=10)

        # Publishes the SMC torque-vectoring bias uTV (same value sent out
        # the serial link, as a throttle-microsecond bias) for
        # monitoring/tuning purposes.
        self.uTV_pub = rospy.Publisher("uTV", Float64, queue_size=10)

        # --- Serial link to the Arduino Due (USB, 460800 baud) ---
        self.serial_port = rospy.get_param("~serial_port", "/dev/ttyACM0")
        self.serial_baud = rospy.get_param("~serial_baud", 460800)
        self.ser = None
        self._open_serial()
        rospy.on_shutdown(self._close_serial)

        rospy.Subscriber(ekf_state_topic, Float64MultiArray, self.ekf_callback)
        rospy.Subscriber(yaw_topic, Float64, self.yaw_callback)

        if psi_ref_topic:
            rospy.Subscriber(psi_ref_topic, Float64MultiArray, self.psi_ref_callback)

        rospy.loginfo(
            "SMCLinear: subscribed to '%s' (EKF state, for ydot/xdot/psidot) "
            "and '%s' (psipos)%s, publishing SMC output uD to '%s'",
            ekf_state_topic,
            yaw_topic,
            " and '%s' (psi ref)" % psi_ref_topic if psi_ref_topic else "",
            output_topic,
        )

    def yaw_callback(self, msg):
        self.yaw_pos = msg.data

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

        # psipos now comes from /YawAngle instead of the EKF state vector.
        # Skip this update until the first message has arrived there --
        # there's no sane fallback value for an absolute heading.
        if self.yaw_pos is None:
            rospy.logwarn_throttle(
                5.0,
                "SMCLinear: no message received yet on yaw topic; "
                "skipping SMC update until psipos is available"
            )
            return
        psipos = self.yaw_pos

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

        uD, uTV = self.compute_smc(psipos, psidot, ydot, xdot)

        self.pub.publish(Float64(uD))
        self.uD_pub.publish(Float64(uD))
        self.uTV_pub.publish(Float64(uTV))
        self._send_serial(uD, uTV)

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

    def _send_serial(self, uD, uTV):
        # Lazily (re)open the port if it isn't up yet -- handles the Due
        # not being plugged in at node startup, or a USB drop/reconnect.
        if self.ser is None or not self.ser.is_open:
            self._open_serial()
            if self.ser is None:
                return
        try:
            # Two little-endian doubles back-to-back: uD then uTV (16
            # bytes total). Frank_gas_Rockets.ino's readUDFromPi() expects
            # exactly this layout.
            self.ser.write(struct.pack('<dd', uD, uTV))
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
        """Sliding-mode control law for both the steering channel (uD) and
        the torque-vectoring channel (uTV), per the amended MATLAB logic
        (TVCode.png): both channels track the same sliding surface
        S = C'*(Xref - X), "unmixed" through their own control-input gain
        vectors (gxDel for steering, gxTV for torque vectoring), each with
        its own reaching-law gain (see ~gain_del / ~gain_tv). uD's math is
        otherwise identical to the original UDP-based SMCLinear.py.

        Returns (uD, uTV):
            uD  -- steering command already mapped to a servo microsecond
                   value by the piecewise conversion at the end of this
                   method (unchanged from the original version).
            uTV -- torque-vectoring bias, in microseconds, to be applied
                   as +uTV / -uTV to the two rear-wheel throttle channels
                   on the Arduino (see ~tv_bias_gain / ~tv_bias_max).
        """
        X = np.array([[psipos],
                      [psidot]])
        Xref = np.array([[self.psiref],
                         [self.psidotref]])
        # Feedforward derivative of the reference trajectory. psiref's
        # rate of change is exactly psidotref (the commanded heading
        # rate); there's no tracked reference for psidot's own rate of
        # change (an angular-acceleration reference), so that term is 0.
        Xdref = np.array([[self.psidotref],
                          [0.0]])

        yx = -Ct * (((b ** 2) + (a ** 2)) / (xdot * Iv)) * psidot \
            + Ct * (((b - a) * ydot) / (xdot * Iv))
        fxi = yx
        fxii = fxi
        fx = np.array([[psidot],
                       [fxii]])

        C = self.C

        # Shared sliding surface -- both channels track the same
        # heading/heading-rate error.
        Sii = np.dot(C.T, (Xref - X))
        Si = Sii[0]
        S = Si[0]
        self.s_pub.publish(Float64(S))

        CT_fx = np.dot(C.T, fx)
        CT_Xdref = np.dot(C.T, Xdref)

        # --- Steering channel (uD) ---
        gxDel = np.array([[0],
                          [(Ct * a) / Iv]])
        hsxDel = self.gain_del * math.tanh(S / self.boundary_width)
        uDii = (1 / (np.dot(C.T, gxDel))) * (CT_Xdref - CT_fx + hsxDel)
        uD = uDii[0][0]

        if uD > 0.5:
            if xdot > 1:
                uD = 1853
            else:
                uD = 1493
        elif uD < -0.5:
            if xdot > 1:
                uD = 1146
            else:
                uD = 1493
        else:
            if xdot > 1:
                uD = 752.13*(uD)+1493
            else:
                uD = 1477

        # --- Torque-vectoring channel (uTV) ---
        gxTV = np.array([[0],
                         [Tw / Iw]])
        hsxTV = self.gain_tv * math.tanh(S / self.boundary_width)
        uTVii = (1 / (np.dot(C.T, gxTV))) * (CT_Xdref - CT_fx + hsxTV)
        uTV_raw = uTVii[0][0]

        # Convert the raw SMC torque-vectoring output into a throttle bias
        # (microseconds) and clamp it to a safe range. Tune ~tv_bias_gain
        # / ~tv_bias_max against the real vehicle.
        uTV = uTV_raw * self.tv_bias_gain
        uTV = max(-self.tv_bias_max, min(self.tv_bias_max, uTV))

        if xdot > 1:
            uTV = uTV
        else:
            uTV = 0

        return uD, uTV


def main():
    rospy.init_node("SMCLinear")
    SMCLinearNode()
    rospy.spin()


if __name__ == "__main__":
    main()
