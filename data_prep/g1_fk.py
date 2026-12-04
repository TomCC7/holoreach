"""Named-joint FK for the pinned official G1 URDF; no dynamics or IK."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

class FK:
    def __init__(self,path):
        tree=ET.parse(path);self.joints=[]
        for j in tree.findall('joint'):
            origin=j.find('origin');axis=j.find('axis')
            xyz=np.fromstring(origin.get('xyz','0 0 0')if origin is not None else '0 0 0',sep=' ')
            rpy=np.fromstring(origin.get('rpy','0 0 0')if origin is not None else '0 0 0',sep=' ')
            self.joints.append(dict(name=j.get('name'),parent=j.find('parent').get('link'),child=j.find('child').get('link'),type=j.get('type'),p=xyz,R=Rotation.from_euler('xyz',rpy).as_matrix(),axis=np.fromstring(axis.get('xyz')if axis is not None else '0 0 1',sep=' ')))
    def poses(self,q,root):
        N=len(root);out={'pelvis':(root[:,:3],Rotation.from_quat(root[:,3:7]).as_matrix())}
        for j in self.joints:
            p,R=out[j['parent']];P=p+np.einsum('nij,j->ni',R,j['p']);Q=R@j['R']
            if j['type']!='fixed':Q=Q@Rotation.from_rotvec(q[j['name']][:,None]*j['axis']).as_matrix()
            out[j['child']]=(P,Q)
        return out

def joint_values(z,metadata_order=True):
    lower=z['observation.state.lower_body'];q={}
    names=['left_hip_pitch','left_hip_roll','left_hip_yaw','left_knee','left_ankle_pitch','left_ankle_roll','right_hip_pitch','right_hip_roll','right_hip_yaw','right_knee','right_ankle_pitch','right_ankle_roll','waist_yaw','waist_roll','waist_pitch']
    for i,n in enumerate(names):q[n+'_joint']=lower[:,i]
    arm=['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow']+(['wrist_yaw','wrist_roll','wrist_pitch']if metadata_order else ['wrist_roll','wrist_pitch','wrist_yaw'])
    for side in ('left','right'):
        a=z['observation.state.'+side+'_arm']
        for i,n in enumerate(arm):q[side+'_'+n+'_joint']=a[:,i]
    return q
