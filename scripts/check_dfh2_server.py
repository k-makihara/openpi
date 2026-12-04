"""Read-only synthetic protocol check; no ROS imports or motion commands."""
import argparse
import time
import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect

PROMPT='In the deploy room, stabilize the Box-in-Box and pick the ECU, and assemble the ECU to the Box-in-Box'

def observation():
    times=np.arange(10,dtype=float)/30+1
    stamp=times[-1]+1/30
    def poses(t, side):
        t=np.asarray(t).reshape(-1)
        return np.c_[.02*t, np.full_like(t, .3 if side=='right' else 0),np.zeros_like(t),
                     np.zeros_like(t),np.zeros_like(t),np.sin(.05*t),np.cos(.05*t)]
    return dict(episode_id='check',observation_timestamp=stamp,controller_frequency_hz=30.,
        proprio_observations={'episode_id':'check','timestamps':times,
            'left_root_pose':poses(times,'left'),'right_root_pose':poses(times,'right'),
            'current_root_poses':{s:poses(stamp,s)[0] for s in ('left','right')},
            'gripper':np.tile([.2,.6],(len(times),1))},
        **{'observation/joint_states':np.array([.2,.6]),
           'observation/image/hand_left':np.zeros((224,224,3),np.uint8),
           'observation/image/hand_right':np.zeros((224,224,3),np.uint8),'prompt':PROMPT})

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8013);a=p.parse_args()
    packer=msgpack_numpy.Packer()
    with connect(f'ws://127.0.0.1:{a.port}',compression=None,max_size=None,ping_interval=None) as ws:
        def receive():
            result=ws.recv(timeout=900)
            if isinstance(result,str):raise RuntimeError(result)
            return msgpack_numpy.unpackb(result)
        print('metadata:',receive(),flush=True)
        ws.send(packer.pack({'__openpi_request__':'reset'}));assert receive()['reset']
        for i in range(3):
            start=time.monotonic();ws.send(packer.pack(observation()));a=receive()['actions']
            assert a.shape==(31,16) and np.isfinite(a).all()
            for k in (3,10):np.testing.assert_allclose(np.linalg.norm(a[:,k:k+4],axis=1),1,atol=1e-5)
            assert np.all((a[:,14:]>=0)&(a[:,14:]<=.800001))
            print(f'PASS {i+1}: {time.monotonic()-start:.3f}s, {a.shape}',flush=True)
        ws.send(packer.pack({'__openpi_request__':'reset'}));assert receive()['reset']

if __name__=='__main__':main()
