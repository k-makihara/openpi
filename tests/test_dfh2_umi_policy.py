import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from openpi.policies.dfh2_umi_policy import Dfh2UmiPolicy
from openpi.policies.umi_original_policy import UmiOriginalDualArmRelativeStateInputs
spec=importlib.util.spec_from_file_location('check',Path(__file__).parents[1]/'scripts/check_dfh2_server.py')
check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)

class Policy:
    def infer(self, obs):
        self.obs=obs
        transform=UmiOriginalDualArmRelativeStateInputs(history_steps=4,action_horizon_steps=32,action_pose_target='relative')
        self.state=transform(obs)['state']
        actions=np.zeros((32,20),np.float32)
        for k in [0,10]:
            actions[:,k+3:k+9]=[1,0,0,1,0,0]
        actions[:,0]=np.arange(32)*.001
        actions[:,9]=5.52;actions[:,19]=6.28
        return {'actions':actions}
    def reset(self):pass

def test_history_and_output_contract():
    policy=Policy();adapter=Dfh2UmiPolicy(policy);o=check.observation();a=adapter.infer(o)['actions']
    assert policy.state.shape==(98,)
    assert a.shape==(31,16)
    np.testing.assert_allclose(a[:,0],np.arange(1,32)*.001,atol=1e-7)
    np.testing.assert_allclose(a[:,14],0,atol=1e-6);np.testing.assert_allclose(a[:,15],.8,atol=1e-6)
    # Both arms translate together; inter-hand pose alone cannot encode this history.
    assert not np.allclose(policy.state[:3],0)
    for s in ['left','right']:
        seq=policy.obs[s+'_pose_seq']
        assert seq.shape==(36,7)
        np.testing.assert_allclose(seq[3],o['proprio_observations']['current_root_poses'][s],atol=1e-6)
        np.testing.assert_allclose(seq[4:],np.tile(seq[3],(32,1)))

@pytest.mark.parametrize('kind',['episode','time','missing','short','quat','rate'])
def test_invalid_history_is_rejected(kind):
    o=copy.deepcopy(check.observation());h=o['proprio_observations']
    if kind=='episode':h['episode_id']='other'
    if kind=='time':h['timestamps'][1]=h['timestamps'][0]
    if kind=='missing':h['current_root_poses']=None
    if kind=='short':o['observation_timestamp']+=1
    if kind=='quat':h['left_root_pose'][0,3:]=0
    if kind=='rate':o['controller_frequency_hz']=20
    with pytest.raises(ValueError):Dfh2UmiPolicy(Policy()).infer(o)
