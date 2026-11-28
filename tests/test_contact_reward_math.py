import importlib.util
from pathlib import Path
import unittest
import torch

path=Path(__file__).resolve().parents[1]/'source/ConTrack/ConTrack/tasks/manager_based/mimic_rby1a_sharpa/mdp/contact_reward_math.py'
spec=importlib.util.spec_from_file_location('contact_reward_math',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def inverse(q,v):
    uv=torch.linalg.cross(q[...,1:],v,dim=-1)
    return v-2*q[...,:1]*uv+2*torch.linalg.cross(q[...,1:],uv,dim=-1)


def original(points,pos,quat,flags,reference):
    total=torch.zeros(len(points));count=torch.zeros(len(points))
    for i in range(points.shape[2]):
        raw=points[:,:,i]
        mask=flags[:,:,i]&torch.isfinite(raw).all(-1)
        local=inverse(quat,torch.nan_to_num(raw,nan=0.)-pos)
        error=(local-reference[:,:,i]).square().sum(-1)*mask.float()
        c=mask.sum(-1).float()
        total+=torch.exp(-(1./(.03*.03))*error.sum(-1)/c.clamp(min=1))*(c>0)
        count+=(c>0).float()
    return total/count.clamp(min=1)*(count>0)


class RewardMathTests(unittest.TestCase):
    def test_matches_original_for_nan_contacts_multiple_objects_and_rotations(self):
        torch.manual_seed(9)
        for objects in (1,3):
            q=torch.randn(252,objects,4);q=q/q.norm(dim=-1,keepdim=True)
            pos=torch.randn(252,objects,3)*.01
            points=torch.randn(252,objects,10,3)*.02
            points[torch.rand(252,objects,10)>.6]=float('nan')
            flags=torch.rand(252,objects,10)>.4;flags[0]=False
            ref=torch.randn_like(points)*.02
            expected=original(points,pos,q,flags,ref)
            actual=module.contact_distance_per_hand(points,pos,q,flags,ref,inverse)
            torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
            self.assertEqual(float(actual[0]),0.)


if __name__=='__main__':unittest.main()
