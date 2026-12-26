"""Compact multiscale contextual specialist for isolated ISL signs."""
import numpy as np
import torch
from torch import nn

STEPS=16
# mouth opening/width, lip movements, eyes and eyebrow distances in face units
PAIRS=[(13,14),(61,291),(0,17),(33,159),(263,386),(159,145),(386,374),
       (105,159),(334,386),(70,33),(300,263),(1,13)]
DIM=126+14+len(PAIRS)+4


def features(s):
    if s.ndim!=2 or s.shape[1]!=1633 or len(s)<1:
        raise ValueError("Expected schema 2 landmarks")
    s=s[np.linspace(0,len(s)-1,STEPS).round().astype(int)]
    flags=s[:,-4:]
    pose=s[:,126:225].reshape(STEPS,33,3)[:,[0,11,12,13,14,15,16],:2].copy()
    hands=s[:,:126].reshape(STEPS,2,21,3).copy()
    hands[:,:,0,2]=0
    hands[:,:,0,:2]*=2
    face=s[:,225:-4].reshape(STEPS,468,3)
    def dist(i,j):
        return np.linalg.norm(face[:,i,:2]-face[:,j,:2],axis=1)
    width=dist(33,263)
    expr=np.stack([dist(a,b) for a,b in PAIRS],axis=1)/np.maximum(width[:,None],1e-4)
    expr[(flags[:,3]==0)|(width<1e-4)]=0
    pose[flags[:,2]==0]=0
    hands[flags[:,:2]==0]=0
    result=np.concatenate((hands.reshape(STEPS,-1),pose.reshape(STEPS,-1),expr*2,flags),axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite context features")
    return np.clip(result,-4,4).astype(np.float32)


def augment(x):
    n,t,_=x.shape
    idx=torch.linspace(0,1,t)[None,:].pow(.8+.45*torch.rand(n,1))
    idx=((idx+.12*(torch.rand(n,1)-.5)).clamp(0,1)*(t-1)).round().long()
    x=x[torch.arange(n)[:,None],idx].clone()
    x[:,:,:140]*=.9+.2*torch.rand(n,1,1)
    x[:,:,:140]+=torch.randn_like(x[:,:,:140])*.015
    x[torch.rand(n,t)<.045]=0
    drop=torch.rand(n)<.2
    x[drop,:,140:-4]=0
    x[drop,:,-1]=0
    return x


class ContextNet(nn.Module):
    """Two temporal resolutions with learned pooling, shared contextual encoder."""
    def __init__(self,classes):
        super().__init__()
        self.hands=nn.Linear(126*2,64)
        self.body=nn.Linear((DIM-126)*2,32)
        self.position=nn.Parameter(torch.randn(1,STEPS,96)*.02)
        self.conv=nn.Sequential(nn.Conv1d(96,96,3,padding=1),nn.BatchNorm1d(96),nn.GELU())
        self.encoder=nn.TransformerEncoderLayer(96,4,192,.15,activation="gelu",batch_first=True,norm_first=True)
        self.attention=nn.Linear(96,1)
        self.gate=nn.Linear(96,1)
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Dropout(.2),nn.Linear(96,classes))

    def forward(self,x):
        d=torch.diff(x,dim=1,prepend=x[:,:1])
        h=self.hands(torch.cat((x[:,:,:126],d[:,:,:126]),-1))
        b=self.body(torch.cat((x[:,:,126:],d[:,:,126:]),-1))
        z=torch.cat((h,b),-1)
        z=z+self.conv(z.transpose(1,2)).transpose(1,2)+self.position
        pooled=[]
        for stride in (1,2):
            part=z.reshape(len(z),STEPS//stride,stride,96).mean(2)
            active=x[:,:,-4:].reshape(len(x),STEPS//stride,-1).any(-1)
            active=active|(~active.any(1,keepdim=True))
            encoded=self.encoder(part,src_key_padding_mask=~active)
            score=self.attention(encoded).squeeze(-1).masked_fill(~active,-1e4)
            pooled.append((encoded*score.softmax(1).unsqueeze(-1)).sum(1))
        views=torch.stack(pooled,1)
        return self.head((views*self.gate(views).softmax(1)).sum(1))


def decide(primary, context, policy):
    """Return the selected sign or abstain. Both branches keep their own scores."""
    hand,prob=primary
    other,score=context
    if hand is None:
        return None
    if prob>=policy["bypass"] or other is None:
        return hand if prob>=.5 else None
    if hand==other and score>=.5:
        return hand
    if score>=policy["rescue"] and prob<.5:
        return other
    if other!=hand and score>=policy["conflict"]:
        return None
    if prob<policy["minimum"] and score<.5:
        return None
    return hand if prob>=.5 else None


def attach(engine,context):
    net=ContextNet(len(context["labels"]))
    net.load_state_dict(context["weights"])
    engine.context_net=net.eval()
    engine.context_labels=context["labels"]
    engine.policy=context["policy"]
    if not set(engine.context_labels)<=set(engine.label_map.values()):
        raise ValueError("Invalid contextual vocabulary")
