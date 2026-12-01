#!/usr/bin/env python3
"""
Facilitates serial communication between arduino and raspberry pi. Collects string containing driver commands and encoder signals
and publishes to /RecieverInput/Encoders
"""
import serial
import rospy

from std_msgs.msg import String

def talker():
	pub = rospy.Publisher('RecieverInput/Encoders', String, queue_size=10)
	rospy.init_node('talker', anonymous=True)
	rate = rospy.Rate(100)
	while not rospy.is_shutdown():
		if ser.in_waiting > 0:
			try:
				line = ser.readline().decode('utf-8').rstrip()
				pub.publish(line)
				## rospy.loginfo(line)
			except: 
				rate.sleep()
if __name__ == '__main__':
    ser = serial.Serial('/dev/ttyACM0', 460800, timeout=1)
    ser.reset_input_buffer()
    try:
        talker()
    except rospy.ROSInterruptException:
        pass



