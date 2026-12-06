"""Frozen LiveKit audio encoder. Inputs are normalized mono float32 at 16 kHz."""
from pathlib import Path
import numpy as np
import os
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
RES = ROOT/'assets/livekit/src/livekit/wakeword/resources'
if not RES.exists():
    RES = ROOT/'models'
RATE = 16000
WINDOW = 32000
HOP = 2560

def session(model, device='cpu'):
    options=ort.SessionOptions()
    options.intra_op_num_threads=int(os.environ.get('WAKE_THREADS','2'))
    options.inter_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    providers=['CPUExecutionProvider']
    if device!='cpu':
        import torch
        providers.insert(0,('CUDAExecutionProvider',{'device_id':int(device),'gpu_mem_limit':850*1024**2,'arena_extend_strategy':'kSameAsRequested','cudnn_conv_algo_search':'HEURISTIC'}))
    model = str(model) if isinstance(model,Path) else model
    s=ort.InferenceSession(model,options,providers=providers)
    if device!='cpu' and 'CUDAExecutionProvider' not in s.get_providers():
        raise RuntimeError('CUDA frontend unavailable')
    return s

class Frontend:
    def __init__(self,device='cpu',offline_batch=False,scale=1.):
        self.scale=scale
        self.offline_batch=offline_batch
        mel_model=RES/'melspectrogram.onnx'
        if offline_batch:
            # Expose untruncated decibels for batched prep. The shipped graph
            # takes one global peak even across unrelated batch items.
            import onnx
            graph=onnx.load(str(mel_model))
            tail=graph.graph.node[-1]
            assert tail.op_type=='Clip'
            graph.graph.output[0].name=tail.input[0]
            mel_model=graph.SerializeToString()
        self.mel=session(mel_model,device)
        self.enc=session(RES/'embedding_model.onnx',device)

    def decibels(self,waves):
        waves=np.ascontiguousarray(waves,dtype='float32')
        return self.mel.run(None,{'input':waves*self.scale})[0][:,0]

    def encode(self,frames):
        frames=np.ascontiguousarray(frames.reshape(-1,76,32,1))
        return np.concatenate([self.enc.run(None,{'input_1':frames[i:i+128]})[0] for i in range(0,len(frames),128)]).reshape(-1,96)

    def __call__(self,waves):
        db=self.decibels(waves)
        if self.offline_batch:
            db=np.maximum(db,db.max(axis=(1,2),keepdims=True)-80)
        elif len(db)!=1:
            raise ValueError('Use offline_batch=True for independent training items')
        mel=db/10+2
        frames=np.lib.stride_tricks.sliding_window_view(mel,76,axis=1)[:,::8].transpose(0,1,3,2)
        return self.encode(frames).reshape(*frames.shape[:2],96)

    def sequence(self,waves):
        """Batched equivalent of cached causal two-second snapshots every 160 ms."""
        if not self.offline_batch:
            raise ValueError('Raw dB access is required for offline sequence extraction')
        waves=np.asarray(waves)
        waves=np.pad(waves,((0,0),(WINDOW-HOP,(-waves.shape[1])%HOP)))
        db=self.decibels(waves)
        chunks=np.lib.stride_tricks.sliding_window_view(db,197,axis=1)[:,::16].transpose(0,1,3,2)
        floors=chunks.max(axis=(-2,-1),keepdims=True)-80
        windows=np.lib.stride_tricks.sliding_window_view(chunks,76,axis=2)[:,:,::8].transpose(0,1,2,4,3)
        first=np.maximum(windows[:,0],floors[:,0,:,None,:])
        rest=np.maximum(windows[:,1:,-2:],floors[:,1:,:,None,:])
        packed=np.concatenate([first,rest.reshape(len(waves),-1,76,32)],axis=1)
        return self.encode(packed/10+2).reshape(len(waves),-1,96)

def windows(seq,hop=2):
    return np.lib.stride_tricks.sliding_window_view(seq,16,axis=0)[::hop].transpose(0,2,1).copy()
