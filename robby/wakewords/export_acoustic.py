"""One portable raw-waveform ONNX graph for both supplementary acoustic scores."""
import json,shutil,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnx
from onnxruntime.quantization import quantize_dynamic,QuantType
from acoustic import Acoustic,MLP,mel_filters
from acoustic_fit import DIST
from frontend import ROOT,session
from release import OUTPUT,write,NAMES

class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        basis=np.fft.rfft(np.eye(400),axis=0)*np.hanning(401)[:-1][None,:]
        self.register_buffer('fft',torch.tensor(np.concatenate([basis.real,basis.imag])[:,None,:],dtype=torch.float32))
        self.register_buffer('bank',torch.tensor(mel_filters()))
        self.encoder=Acoustic().initialize().half().float()
        self.heads=nn.ModuleList()
        for w in NAMES:
            m=MLP();m.load_state_dict(torch.load(DIST/(w+'.pt'),map_location='cpu',weights_only=True));self.heads.append(m)
    def forward(self,wave):
        f=F.conv1d(wave[:,None],self.fft,stride=160)
        pow=f[:,:201].square()+f[:,201:].square()
        db=torch.log((self.bank@pow).clamp(min=1e-10))/2.302585093
        z=self.encoder(db.clamp(-10,2.75).transpose(1,2))
        return torch.stack([head(z)[:,k] for k,head in enumerate(self.heads)],dim=1).sigmoid()
def main():
    m=Joint().eval();p=DIST/'float.onnx';q=OUTPUT/'acoustic_de_int8.onnx'
    torch.onnx.export(m,torch.zeros(1,32000),str(p),input_names=['pcm'],output_names=['scores'],opset_version=17,
        dynamic_axes={'pcm':{0:'batch'},'scores':{0:'batch'}},dynamo=False)
    quantize_dynamic(p,q,op_types_to_quantize=['MatMul','Gemm'],weight_type=QuantType.QInt8,per_channel=True)
    s=session(q);g=torch.Generator().manual_seed(410)
    x=torch.randn(5,32000,generator=g)*.06
    ref=m(x).detach().numpy();o=s.run(None,{'pcm':x.numpy()})[0]
    assert o.shape==(5,2) and np.isfinite(o).all() and np.abs(o-ref).max()<.05
    config=json.loads((OUTPUT/'config.json').read_text())
    strict=config['profiles'].get('strict',config['profiles']['default'])
    sel=json.loads((OUTPUT/'profile-validation.json').read_text());profiles={'strict':strict,'tiny':{},'default':{}}
    for w,key in NAMES.items():
        for profile,choice in [('tiny','tiny'),('default','deployment')]:
            z=sel[w][choice]
            profiles[profile][key]={**strict[key],'hits':z['hits'],'threshold':z['threshold'],'acoustic_weight':z['weight']}
    config.update(profiles=profiles,acoustic_file=q.name,acoustic_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),
        acoustic_bytes=q.stat().st_size,acoustic_order=list(NAMES.values()),acoustic_parity_check_max_error=float(np.abs(o-ref).max()))
    write(OUTPUT/'config.json',config)
    print(q.stat().st_size,config['acoustic_parity_check_max_error'])
if __name__=='__main__':main()
