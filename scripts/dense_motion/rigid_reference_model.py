"""Center motion evidence on the same observed pair at constant projected separation."""
import torch
from torch import nn
from dense_motion.binding_curves_fit import BindingModel


def rigid_reference(x):
    points=x[:,:,:2,:2]
    vector=points[:,:,1]-points[:,:,0]
    length=torch.linalg.vector_norm(vector,dim=-1,keepdim=True)
    valid=(x[:,:,0,2]>0)&(x[:,:,1,2]>0)&(length.squeeze(-1)>0)&(length[:,0,0,None]>0)
    # A symmetric shift leaves the observed midpoint, direction and all other
    # tracks unchanged. Exact equality of lengths gives an exactly zero shift.
    shift=.5*(length[:,:1]-length)*vector/length.clamp_min(1e-12)
    shift=torch.where(valid[:,:,None],shift,0.)
    result=x.clone()
    result[:,:,0,:2]=points[:,:,0]-shift
    result[:,:,1,:2]=points[:,:,1]+shift
    return result


class CenteredMotion(nn.Module):
    def __init__(self):
        super().__init__()
        self.reader=BindingModel('raw')
        self.intercept=nn.Parameter(torch.tensor(-1.))

    def forward(self,x):
        return self.reader(x)-self.reader(rigid_reference(x))+self.intercept
