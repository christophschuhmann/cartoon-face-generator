"""Causal two-person Haru self-play. One joint decode, separate positions, recurrent states and audio histories."""
import argparse,ctypes,hashlib,json,os,statistics,time
from pathlib import Path
from types import MethodType
import numpy as np
from scenes import BASE, SCENES
def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)
def refs():
    from haru.audio import load_audio,prepare_reference
    d=Path(os.environ.get('PODCAST_REFS',BASE.parent/'podcast-pipeline/references'))
    sums=['9d5a7823fea82182d6a3ec378e15ae03b0bd61f028c6f50fb6c5b82fb1f1b7dd','d2da04db22aeb44206e4f935e95919846e3e5bb4cb116503a7a260c9f48752cd']
    out=[]
    for i,sha in enumerate(sums,1):
        p=d/f'de_s{i}.mp3';assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        out.append(prepare_reference(load_audio(str(p))))
    return out
class History:
    def __init__(self,num,pair):
        self.num=num;self.pair=pair;self.pos=0
    def forward(self,x):
        n=x.shape[1];y=self.pair.decode(x[0],range(self.pos,self.pos+n),[self.num]*n)
        self.pos+=n
        return y[None]
class Pair:
    def __init__(self,m):
        self.m=m
        e=m.engine
        self.call=e._lib.haru_llama_forward_ids
        self.call.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        self.call.restype=ctypes.c_int
    def decode(self,x,positions,streams):
        import torch
        xh=np.ascontiguousarray(x.detach().float().cpu().numpy());n=len(xh);out=np.empty_like(xh)
        p=np.array(positions,dtype=np.int32);ids=np.array(streams,dtype=np.int32)
        assert p.shape==ids.shape==(n,)
        e=self.m.engine
        rc=self.call(e._handle,xh.ctypes.data,n,p.ctypes.data,ids.ctypes.data,out.ctypes.data)
        # llama.cpp can leave the host thread on CUDA1 after its last shard.
        # The audio codec's Triton kernels require the calling thread on CUDA0.
        torch.cuda.set_device(self.m.device)
        if rc:raise RuntimeError(e._lib.haru_llama_error().decode())
        return torch.from_numpy(out).to(device=x.device,dtype=x.dtype)
    def reset(self):
        import torch
        self.m.engine._reset(); torch.cuda.set_device(self.m.device); self.seqs=[History(i,self) for i in range(2)]
        choices=iter(self.seqs)
        self.m.new_cache=MethodType(lambda m:next(choices),self.m)
    def compare_hidden(self):
        # Same two disjoint histories and positions, once separately and once in a two-row batch.
        import torch
        seq=[[17,23,43,61],[108,27,105,24,44]]
        def start():
            self.reset()
            for h,ids in zip(self.seqs,seq):h.forward(self.m.lm.embed_tokens(torch.tensor([ids],device=self.m.device)))
        x=self.m.lm.embed_tokens(torch.tensor([91,200],device=self.m.device))
        start();alone=torch.cat([h.forward(x[i:i+1,None]).reshape(1,-1) for i,h in enumerate(self.seqs)])
        start();together=self.decode(x,[len(v) for v in seq],[0,1])
        cos=torch.nn.functional.cosine_similarity(alone.float(),together.float()).tolist()
        assert min(cos)>.98,cos
        peer_check=[]
        for lane in (0,1):
            # Replace only the partner's entire prefix, keeping its length constant.
            self.reset()
            for i,(h,ids) in enumerate(zip(self.seqs,seq)):
                prefix=ids if i==lane else [e+413 for e in ids]
                h.forward(self.m.lm.embed_tokens(torch.tensor([prefix],device=self.m.device)))
            changed=self.decode(x,[len(v) for v in seq],[0,1])
            peer_check.append(torch.nn.functional.cosine_similarity(together[lane].float(),changed[lane].float(),dim=0).item())
        assert min(peer_check)>.999,peer_check
        return dict(per_role_hidden_cosine=cos,own_lane_cosine_after_replacing_peer=peer_check,
                    next_token_agreement=(self.m.logits(alone).argmax(-1)==self.m.logits(together).argmax(-1)).tolist())
def run_scene(m,pair,s,a,raw,tag):
    from haru import DuplexSession,DuplexConfig
    from haru.prompt import render_card,card_templates
    import torch,soundfile as sf
    d=BASE/'run'/tag; d.mkdir(parents=True,exist_ok=True)
    from english_opening import cues_for,english_pickups
    pair.reset();sessions=[];frames=[]
    cues=(s.get('english_pickups') or s.get('pickup') or cues_for(s['id'])) if a.cues else ('','')
    cards=s.get('rendered_cards') or [render_card(c,card_templates()['templates']['en']) for c in s['cards']]
    t=time.perf_counter()
    for i in range(2):
        cfg=DuplexConfig(seed=s['seed']+i*1301,temperature=.72,top_k=25,reference_seconds=a.ref_seconds,speak_first=i==0,codec_backend='torch' if a.mode=='fused' else a.codec,eop_bias=a.bias)
        ses=DuplexSession(m,system_prompt=cards[i],reference=raw[i] if s['reference'] else None,config=cfg)
        if cfg.codec_backend=="triton":
            encode=ses._codec.encode
            ses._codec.encode=lambda audio,encode=encode:encode(audio.to(m.device))
        sessions.append(ses)
    with english_pickups(m,sessions,cues):
        return generate(m,pair,s,a,tag,d,sessions,cards,t,cues)
def generate(m,pair,s,a,tag,d,sessions,cards,t,cues):
    import torch,soundfile as sf
    frames=[ses.start() for ses in sessions]
    joint=None
    if a.mode=="fused":
        from fused import FusedAudio
        joint=FusedAudio(m,sessions,pair,frames,a.codec)
    prefill=time.perf_counter()-t
    tracks=[[f.audio.copy()] for f in frames];token_text=[[f.text] for f in frames];lat=[];quiet=0;started=time.perf_counter()
    lo=a.frames or round(s['min_s']*7.5);hi=a.frames or round(s['max_s']*7.5)
    for k in range(1,hi):
        step=time.perf_counter()
        if joint is not None:new=joint.step(frames)
        elif a.mode=='serial':new=[ses.step(frames[1-i].audio) for i,ses in enumerate(sessions)]
        else:
            inputs=[]
            for i,ses in enumerate(sessions):
                audio=torch.from_numpy(frames[1-i].audio).reshape(1,-1)
                latent=m.codec.sample(ses._codec.encode(audio),ses._generator).float()
                inputs.append(m.embed(ses._token[None],ses._latent[None],latent)[0])
            hidden=pair.decode(torch.cat(inputs),[h.pos for h in pair.seqs],[0,1])
            new=[]
            for i,ses in enumerate(sessions):
                pair.seqs[i].pos+=1
                new.append(ses._emit(hidden[i:i+1],step))
        lat.append(time.perf_counter()-step)
        for i,f in enumerate(new):
            tracks[i].append(f.audio.copy());token_text[i].append(f.text)
        frames=new
        vol=max(float(np.mean(f.audio**2)) for f in frames)
        quiet=quiet+1 if vol<1.e-5 else 0
        if k%75==0:
            print(tag,round(k/7.5,1),'s',round(np.median(lat[-75:])*1000,1),'ms/pair', ''.join(token_text[0])[-47:], ''.join(token_text[1])[-47:],flush=True)
        if k>=lo and quiet>=4 and not a.frames:break
    elapsed=time.perf_counter()-started; n=len(tracks[0]);w=np.stack([np.concatenate(ch) for ch in tracks],axis=1)
    assert w.shape==(n*3200,2) and np.isfinite(w).all()
    sf.write(d/'channels.flac',w,24000,subtype='PCM_24')
    data=dict(id=s['id'],reference=s['reference'],seed=s['seed'],prompt=cards,transmitted_frames=n-1,seconds=n/7.5,
              codec=a.codec,mode=a.mode,threads=a.threads,gpu_layers=a.layers,first_gpu_layers=a.first,load_s=a.load_s,
              prefill_s=prefill,generation_s=elapsed,frame_ms_median=float(np.median(lat)*1000),frame_ms_p95=float(np.percentile(lat,95)*1000),
              paired_warm_rtf=elapsed/((n-1)/7.5),parity=a.parity,text=[''.join(t) for t in token_text],text_frames=token_text,
              english_pickups=list(cues),reference_seconds=a.ref_seconds,bias=a.bias,quiet_end=quiet>=4,device_used_mib_at_finish=[(torch.cuda.mem_get_info(i)[1]-torch.cuda.mem_get_info(i)[0])/2**20 for i in range(torch.cuda.device_count())])
    write(d/'result.json',data);print(tag,'finished',n,'frames, RTF',round(data['paired_warm_rtf'],3),flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--layers',type=int,default=32);parser.add_argument('--first',type=int,default=14)
    parser.add_argument('--threads',type=int,default=18);parser.add_argument('--mode',choices=['serial','paired','fused'],default='paired')
    parser.add_argument('--codec',default='torch');parser.add_argument('--frames',type=int);parser.add_argument('--bias',type=float,default=.0)
    parser.add_argument('--benchmark',action='store_true');parser.add_argument('--scenes',default='all');parser.add_argument('--label',default='');parser.add_argument('--seed-offset',type=int,default=0)
    parser.add_argument('--heated',action='store_true',help='Use the mid-argument character cards')
    parser.add_argument('--manifest',type=Path,help='Replay the published prompts, seeds, frame counts and reference settings from recordings.json')
    parser.add_argument('--sweep',default='',help='Comma-separated seed offsets for a prompt-only casting sweep')
    parser.add_argument('--cues',action='store_true',help='Supply a short English lexical pickup to the two house scenes')
    parser.add_argument('--ref-seconds',type=float,default=180)
    a=parser.parse_args();os.environ['HARU_PAIR']='1';os.environ['HARU_FIRST_GPU_LAYERS']=str(a.first)
    os.environ.setdefault('HARU_LLAMA_HOME',str(BASE/'runtime'))
    import torch
    from haru_llama import load_model
    torch.set_num_threads(2)
    raw=refs();t=time.perf_counter()
    with torch.inference_mode():
        m=load_model(gguf=str(BASE/'weights'),quant='IQ2_S-IQ4_XS',dtype=torch.bfloat16,device='cuda:0',threads=a.threads,context=4096,gpu_expert_layers=a.layers)
        a.load_s=time.perf_counter()-t;pair=Pair(m);a.parity=pair.compare_hidden()
        print('MODEL READY',a.load_s,a.parity,flush=True)
        if a.benchmark:
            import copy
            for mode,codec in [('serial','torch'),('paired','torch'),('fused','torch'),('paired','triton'),('fused','triton'),('serial','triton')]:
                test=copy.copy(a);test.mode=mode;test.codec=codec;test.frames=a.frames or 54
                suffix=f'bench-{mode}-{codec}-{a.layers}-{a.first}-{a.threads}'
                if (BASE/'run'/suffix/'result.json').exists():continue
                try:run_scene(m,pair,SCENES[0],test,raw,suffix)
                except (RuntimeError,ImportError) as err:
                    if codec!='triton':raise
                    print('Triton benchmark unavailable',repr(err)[:300],flush=True)
            return
        if a.manifest:
            import copy
            for r in json.loads(a.manifest.read_text()):
                if a.scenes!='all' and r['id'] not in a.scenes.split(','):continue
                spec={**r,'rendered_cards':r['prompt']}
                test=copy.copy(a);test.frames=r['transmitted_frames']+1
                test.bias=r['bias'];test.ref_seconds=r.get('reference_seconds',180);test.cues=any(r.get('english_pickups',[]))
                test.mode=r['mode'];test.codec=r['codec']
                run_scene(m,pair,spec,test,raw,r['id']+'-replay'+a.label)
            return
        offsets=[int(n) for n in a.sweep.split(',')] if a.sweep else [a.seed_offset]
        for offset in offsets:
            for spec in SCENES:
                if a.scenes!='all' and spec['id'] not in a.scenes.split(','):continue
                from conflict_cards import alternate
                spec=alternate(spec) if a.heated else spec
                s={**spec,'seed':spec['seed']+offset}
                tag=s['id']+a.label+(f'-s{offset}' if a.sweep else '')
                if (BASE/'run'/tag/'result.json').exists():continue
                run_scene(m,pair,s,a,raw,tag)
if __name__=='__main__':main()
