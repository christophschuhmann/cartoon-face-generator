"""Small multilingual acoustic encoder derived from the first Whisper tiny encoder blocks."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from frontend import ROOT
BASE=ROOT/'assets/whisper'
def mel_filters():
    return np.asarray(json.loads((BASE/'preprocessor_config.json').read_text())['mel_filters'],dtype='float32').reshape(80,201)
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.ln1=nn.LayerNorm(384);self.q=nn.Linear(384,384);self.k=nn.Linear(384,384,bias=False);self.v=nn.Linear(384,384)
        self.o=nn.Linear(384,384);self.ln2=nn.LayerNorm(384);self.fc=nn.Linear(384,1536);self.out=nn.Linear(1536,384)
    def forward(self,x):
        z=self.ln1(x)
        def heads(v):return v.reshape(x.shape[0],x.shape[1],6,64).transpose(1,2)
        q,k,v=heads(self.q(z)),heads(self.k(z)),heads(self.v(z))
        # Explicit primitive ops for portable ONNX. The sequence has only 99 positions.
        att=(q@k.transpose(-1,-2))*.125
        h=(att.softmax(-1)@v).transpose(1,2).reshape(x.shape)
        x=x+self.o(h)
        return x+self.out(F.gelu(self.fc(self.ln2(x))))
class Acoustic(nn.Module):
    def __init__(self):
        super().__init__();self.conv1=nn.Conv1d(80,384,3,padding=1);self.conv2=nn.Conv1d(384,384,3,padding=1,stride=2)
        self.blocks=nn.ModuleList([Block(),Block()])
        self.register_buffer('pos',torch.zeros(99,384))
        g=torch.Generator().manual_seed(94173);self.register_buffer('project',torch.randn(384,160,generator=g)/384**.5)
    def initialize(self):
        weights=load_file(str(BASE/'model.safetensors'))
        def setweights(module,prefix):module.load_state_dict({k.split(prefix+'.')[-1]:v for k,v in weights.items() if k.startswith(prefix+'.')})
        setweights(self.conv1,'model.encoder.conv1');setweights(self.conv2,'model.encoder.conv2');self.pos.copy_(weights['model.encoder.embed_positions.weight'][:99])
        for i,b in enumerate(self.blocks):
            for short,long in [('ln1','self_attn_layer_norm'),('q','self_attn.q_proj'),('k','self_attn.k_proj'),('v','self_attn.v_proj'),('o','self_attn.out_proj'),('ln2','final_layer_norm'),('fc','fc1'),('out','fc2')]:
                setweights(getattr(b,short),f'model.encoder.layers.{i}.{long}')
        return self
    def forward(self,db):
        mel=(torch.maximum(db,db.amax(dim=(1,2),keepdim=True)-8)+4)/4
        x=F.gelu(self.conv2(F.gelu(self.conv1(mel.transpose(1,2))))).transpose(1,2)+self.pos
        for b in self.blocks:x=b(x)
        x=F.layer_norm(x,(384,))@self.project
        # Six acoustic summaries preserve the order of the words.
        return x[:,:96].reshape(x.shape[0],6,16,160).mean(2)
class MLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Flatten(),nn.LayerNorm(960),nn.Linear(960,96),nn.GELU(),nn.Dropout(.18),nn.Linear(96,2))
    def forward(self,x):return self.net(x)

def spec(wave):
    # This normalized log-power spectrum can be computed without Torch on a phone or CPU.
    win=np.hanning(401)[:-1].astype('float32')
    frames=np.lib.stride_tricks.sliding_window_view(wave,400)[::160]
    fft=np.fft.rfft(frames*win,axis=-1);power=(fft.real**2+fft.imag**2).astype('float32')
    return np.log10(np.maximum(power@mel_filters().T,1e-10)).clip(-10,2.75).astype('float32')
