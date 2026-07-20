#!/usr/bin/env python3
import rospy
import socket
import struct

UDP_IP = "0.0.0.0"
UDP_PORT = 51021

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

from std_msgs.msg import String

def talker():
	pub = rospy.Publisher('Psipos', String, queue_size = 10)
	rospy.init_node('talker', anonymous=True)
	rate = rospy.Rate(100)
	while not rospy.is_shutdown():
		while True:
			pydata, addr =  sock.recvfrom(1024)
			pydatai = struct.unpack('d',pydata)
			pydataI = pydatai[0]
			#rospy.loginfo(data)
			rosdata = str(pydataI)
			pub.publish(rosdata)
			rate.sleep()

if __name__ == '__main__':
	try:
		talker()
	except rospy.ROSInterruptException:
		pass

