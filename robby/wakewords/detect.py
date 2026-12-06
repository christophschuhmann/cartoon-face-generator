"""Offline and microphone inference for the two German commands (16 kHz, no ASR)."""
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np
from frontend import Frontend,ROOT,WINDOW,HOP,session

class Listener:
    def __init__(self,config=None,profile='default',compare_tiny=False):
        config=Path(config or ROOT/'models/config.json')
        c=json.loads(config.read_text())
        self.models={}
        self.engines={}
        self.buffers={}
        for word,m in c['profiles'][profile].items():
            key=(m['type'],m['pcm_scale'])
            if key not in self.engines:
                self.engines[key]=Frontend(scale=m['pcm_scale'])
            self.models[word]=(key,session(config.parent/m['file']),m['threshold'])
        self.comparison={}
        if compare_tiny:
            for w,m in c['profiles']['tiny'].items():
                if m['file']!=c['profiles'][profile][w]['file']:
                    self.comparison[w]=session(config.parent/m['file'])
        self.cooldown=c['cooldown_seconds']
        self.weights={w:m.get('acoustic_weight',0.) for w,m in c['profiles'][profile].items()}
        self.acoustic=session(config.parent/c['acoustic_file']) if any(self.weights.values()) else None
        self.order=c.get('acoustic_order',list(self.models))
        self.required={word:m['hits'] for word,m in c['profiles'][profile].items()}
        self.reset()

    def reset(self):
        self.buffers.clear()
        self.pending=np.empty(0,'float32');self.history=np.zeros(WINDOW,'float32')
        self.processed=0
        self.last={w:-float('inf') for w in self.models}
        self.consecutive={w:0 for w in self.models}

    def step(self,chunk):
        self.history[:-HOP]=self.history[HOP:];self.history[-HOP:]=chunk
        self.processed+=HOP;stamp=self.processed/16000
        inputs={}
        for key,engine in self.engines.items():
            db=engine.decibels(self.history[None,:])[0]
            if key[0]=='temporal':
                inputs[key]=db[None,:]
            else:
                slices=np.lib.stride_tricks.sliding_window_view(db,76,axis=0)[::8].transpose(0,2,1)
                present=self.buffers.get(key)
                if present is None:
                    emb=engine.encode(slices/10+2)
                else:
                    new=engine.encode(slices[-2:]/10+2)
                    emb=np.concatenate([present[2:],new])
                self.buffers[key]=emb
                inputs[key]=emb[None,:]
        raw={w:float(model.run(None,{model.get_inputs()[0].name:inputs[key]})[0].item())
             for w,(key,model,_) in self.models.items()}
        needs=any(weight and (1-weight)*raw[w]+weight>=self.models[w][2] for w,weight in self.weights.items())
        aux=self.acoustic.run(None,{'pcm':self.history[None,:]})[0][0] if needs else None
        scores={};events=[]
        for k,w in enumerate(self.order):
            weight=self.weights[w];score=raw[w] if not weight else ((1-weight)*raw[w]+weight*float(aux[k]) if needs else None)
            scores[w]=score
            self.consecutive[w]=self.consecutive[w]+1 if score is not None and score>=self.models[w][2] else 0
            if self.consecutive[w]>=self.required[w] and stamp-self.last[w]>=self.cooldown:
                self.last[w]=stamp;events.append(w)
        comparison={**raw}
        for w,m in self.comparison.items():
            comparison[w]=float(m.run(None,{m.get_inputs()[0].name:inputs[self.models[w][0]]})[0].item())
        return {'seconds':stamp,'scores':scores,'tiny_scores':comparison,'acoustic_evaluated':bool(needs),'events':events}

    def feed(self,samples):
        samples=np.asarray(samples,dtype='float32')
        if samples.ndim!=1:raise ValueError('Expected normalized 16 kHz mono samples')
        data=np.concatenate([self.pending,samples])
        end=len(data)//HOP*HOP
        self.pending=data[end:].copy()
        return [self.step(data[i:i+HOP]) for i in range(0,end,HOP)]

    def finish(self):
        # Allow a phrase at the file end to receive its two confirmations.
        return self.feed(np.zeros(12800,dtype='float32'))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    source=a.add_mutually_exclusive_group(required=True)
    source.add_argument('audio',nargs='?');source.add_argument('--mic',action='store_true')
    a.add_argument('--all-scores',action='store_true');a.add_argument('--profile',default='default')
    args=a.parse_args();listener=Listener(profile=args.profile)
    def show(rows):
        for r in rows:
            if args.all_scores or r['events']:print(json.dumps(r,ensure_ascii=False),flush=True)
    if args.mic:
        import sounddevice as sd
        print('Listening at 16 kHz. Press Ctrl-C to stop.',file=sys.stderr)
        with sd.InputStream(samplerate=16000,channels=1,dtype='float32',blocksize=HOP) as stream:
            try:
                while True:
                    data,overflow=stream.read(HOP)
                    if overflow:
                        listener.reset();print('Audio gap, history reset.',file=sys.stderr)
                    show(listener.feed(data[:,0]))
            except KeyboardInterrupt:return
    else:
        import soundfile as sf
        from scipy.signal import resample_poly
        data,sr=sf.read(args.audio,always_2d=True,dtype='float32');data=data.mean(axis=1)
        if sr!=16000:
            gcd=math.gcd(sr,16000);data=resample_poly(data,16000//gcd,sr//gcd)
        for i in range(0,len(data),16000):show(listener.feed(data[i:i+16000]))
        show(listener.finish())

if __name__=='__main__':main()
