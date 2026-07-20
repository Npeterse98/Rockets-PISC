#!/usr/bin/env python3
import socket
import rospy
import struct
import numpy as np
import math

UDP_IP = "0.0.0.0"
UDP_PORT = 51061

#SMC Params
a = 0.3
b = 0.24
Mv = 15.7
Iv = 1
Iw = .00125
Ct = 600
Tw = .4191

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

while True:
	data, addr = sock.recvfrom(1024)
	datai = struct.unpack('<ddddddd',data)
	psiref = datai[0]
	psidotref = datai[1]
	psipos = datai[2]
	psidot = datai[3]
	ydot = datai[4]
	xdot = datai[5]
	startflag = datai[6]

	X = np.array([[psipos],
		      [psidot]])
	Xref = np.array([[psiref],
			 [psidotref]])
	Xdref = np.array([[0],
			  [0]])

	if startflag == 0 or xdot == 0:
		xdot = .0001
		ydot = .0001
		psidot = .0001
		psipos = .0001
	else:
		xdot = xdot
		ydot = ydot
		psidot = psidot
		psipos = psipos

	xhat =  np.array([[math.cos(psipos)],
			  [math.sin(psipos)],
			  [0]])
	yhat =  np.array([[-1*(math.sin(psipos))],
			     [math.cos(psipos)],
			     [0]])
	zhat =  np.array([[0],
			  [0],
			  [0]])
	
	zdot = 0

	V1 = np.array([[xdot],
		       [ydot],
		       [zdot]])
	
	xd = np.dot(xhat.T,V1)
	yd = np.dot(yhat.T,V1)
	zd = np.dot(zhat.T,V1)

	yx =-Ct*(((b**2)+(a**2))/(xd*Iv))*psidot+Ct*(((b-a)*yd)/(xd*Iv))
	fxi = yx[0]
	fxii = fxi[0]
	fx = np.array([[psidot],
		       [fxii]])
	
	gxD = np.array([[0],
			[(Ct*a)/Iv]])
	C = np.array([[10],
		      [1]])
	SDii = np.dot(C.T,(Xref-X))
	SDi = SDii[0]
	SD = SDi[0]

	hsxD = 35*math.tanh(SD/.005)

	uDii = (1/(np.dot(C.T,gxD)))*(-np.dot(C.T,fx)+hsxD)
	uDi = uDii[0]
	uD = uDi[0]
	print(uD)
	uDsend = struct.pack('<d',uD)
	sock.sendto(uDsend, ("10.206.89.47",51000))
sock.close()
print("socket closed")
