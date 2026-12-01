#!/usr/bin/env python3
"""
Script used for co-simulation with Matlab/Simulink
"""
import socket
import rospy
import struct

UDP_IP = "0.0.0.0"
UDP_PORT = 51049

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

while True:
	data, addr = sock.recvfrom(1024)
	datai = struct.unpack('<ddddddd',data)
	#size = struct.calcsize(data)
	psiref = datai[0]
	psidotref = datai[1]
	psipos = datai[2]
	psidot = datai[3]
	ydot = datai[4]
	xdot = datai[5]
	startflag = datai[6]
	#print("received message: %s" % datai)
	print(psiref,psidotref,psipos,psidot,ydot,xdot,startflag)

