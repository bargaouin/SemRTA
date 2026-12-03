"""Position-only numerical IK for the supplied Unity prefab, not an ABB plant model.

Axes and local offsets are taken from the supplied asset/UDPCOMM joint display.
Angles are visual joint rotations, not calibrated ABB joint commands.
"""
import math
import numpy as np

OFFSETS = [[0,0,.187],[0,-.085,.078],[0,0,.444],[-.096,.085,.110],[-.374,.075,0],[-.0680002,-.075,.08000007]]
AXES = [2,1,1,0,1,0]
ROOT_ROTATION = np.array([[0,1,0],[0,0,1],[1,0,0]],dtype=float)
BASE = np.array([-.42,0,.35])
TOOL = np.array([-.055,0,0])


def rotation(axis,a):
    c,s=math.cos(a),math.sin(a)
    if axis==0:return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    if axis==1:return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def fk(q, return_jacobian=False):
    p=BASE.copy();r=ROOT_ROTATION.copy();origins=[];axes=[]
    for offset,axis,a in zip(OFFSETS,AXES,q):
        p=p+r@np.array(offset)
        origins.append(p.copy());axes.append(r[:,axis].copy())
        r=r@rotation(axis,a)
    p=p+r@TOOL
    if return_jacobian:
        jac=np.column_stack([np.cross(axis,p-origin) for origin,axis in zip(origins,axes)])
        return p,jac
    return p


class Arm:
    def __init__(self):
        self.q=np.radians([0,-45,100,0,-60,0]);self.error=0.0

    def solve(self,target,iterations=60):
        target=np.asarray(target,dtype=float);q=self.q.copy()
        for _ in range(iterations):
            p,jac=fk(q,True);error=target-p
            if np.linalg.norm(error)<2e-7:break
            step=jac.T@np.linalg.solve(jac@jac.T+np.eye(3)*1e-5,error)
            m=max(abs(step).max()/0.16,1.0);q+=step/m
        self.error=float(np.linalg.norm(fk(q)-target))
        if self.error<0.001:self.q=q
        return np.degrees(self.q).tolist(),self.error,fk(self.q).tolist()
