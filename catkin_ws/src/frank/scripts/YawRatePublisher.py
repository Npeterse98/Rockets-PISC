#!/usr/bin/env python3

import rospy
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64

class YawRateExtractor:
	def __init__(self):
	
		rospy.init_node('yaw_rate_extractor', anonymous=True)

		imu_topic = rospy.get_param('~imu_topic', '/imu/data')
		yaw_rate_topic = rospy.get_param('~yaw_rate_topic', '/yaw_rate')

		self.yaw_rate_pub = rospy.init_node_pub = rospy.Publisher(
			yaw_rate_topic,
			Float64,
			queue_size=10
		)


		self.imu_sub = rospy.Subscriber(
			imu_topic,
			Imu,
			self.imu_callback,
			queue_size=10
		)

		rospy.loginfo(f"Yaw Rate Extractor node started.")
		rospy.loginfo(f"Subscribed to {imu_topic}")
		rospy.loginfo(f"Publishing to: {yaw_rate_topic}")
	
	def imu_callback(self, msg):
		yaw_rate_init = msg.angular_velocity.z
		yaw_rate = yaw_rate_init + 12
		yaw_rate_msg = Float64()
		yaw_rate_msg.data = yaw_rate

		self.yaw_rate_pub.publish(yaw_rate_msg)

if __name__ == '__main__':
	try:
		extractor = YawRateExtractor()
		rospy.spin()
	except rospy.ROSInterruptException:
		rospy.loginfo("Yaw Rate Extractor node shut down.")

