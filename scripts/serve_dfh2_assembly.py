"""Serve original UMI pi05 to DFH2 without robot connections."""
import argparse
import logging
from pathlib import Path
from openpi.training import config
from openpi.policies import policy_config
from openpi.policies.dfh2_umi_policy import Dfh2UmiPolicy
from openpi.shared import normalize
from openpi.serving.websocket_policy_server import WebsocketPolicyServer

PROMPT = 'In the deploy room, stabilize the Box-in-Box and pick the ECU, and assemble the ECU to the Box-in-Box'
CONFIG = 'pi05_assemblyecu_room2207_20261124_hz30_h32_bs256_30k_224_gop12_29999'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--config',default=CONFIG)
    p.add_argument('--port',type=int,default=8013)
    p.add_argument('--prompt',default=PROMPT)
    a=p.parse_args();logging.basicConfig(level=logging.INFO)
    c=config.get_config(a.config)
    assert (c.model.action_horizon,c.data.history_steps,c.data.downsample_step,c.data.action_pose_target)==(32,4,2,'relative')
    path=Path(a.checkpoint)
    stats=normalize.load(path/'assets/dataset')
    policy=policy_config.create_trained_policy(c,path,norm_stats=stats,default_prompt=a.prompt)
    wrapper=Dfh2UmiPolicy(policy,prompt=a.prompt,identity={'train_config':a.config,'checkpoint':str(path)})
    WebsocketPolicyServer(wrapper,host='127.0.0.1',port=a.port,metadata=wrapper.metadata).serve_forever()

if __name__=='__main__':main()
