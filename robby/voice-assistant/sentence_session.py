"""Wake-free, speaker-labelled turns after a configurable neural speech pause.

New voices can join without a wake phrase while no conversation is focused.
During a conversation, acoustic ownership guards turns and interruptions.
Voice profiles and explicit aliases live only in the current session.
"""
import asyncio,math,os,re,time
from difflib import SequenceMatcher
from collections import deque
import numpy as np
from speaker_turns import self_name,NOT_NAMES
from open_speakers import claimed_name

def name_claim(text):
    cleaned=re.sub(r'\bich\s+bin\s+(?:auch|doch|wirklich|wieder)\s+', 'Ich bin ',text,flags=re.I)
    cleaned=re.sub(r'\bI\s+am\s+(?:also|really|still)\s+', 'I am ',cleaned,flags=re.I)
    candidate=claimed_name(cleaned) or self_name(cleaned)
    return candidate if candidate and candidate.casefold() not in NOT_NAMES else None

def bare_address(text):
    # Streaming ASR may first emit the robot's name by itself, including a
    # common phonetic misrecognition, before the actual question follows.
    words=re.findall(r'[^\W_]+',text.casefold(),re.UNICODE)
    return len(words)==1 and words[0] in {'robby','robbie','robi','roby','rabi','rabbi','hoppy','hobby'}

def unit(v):
    v=np.asarray(v,np.float32).reshape(-1);return v/max(1e-8,float(np.linalg.norm(v)))

def voice_level(audio):
    """Upper speech-frame RMS; don't dilute the reference with quiet pauses."""
    wave=np.asarray(audio,np.float32).reshape(-1)
    if not len(wave):return 0.
    n=len(wave)//1280
    if not n:return float(np.sqrt(np.mean(wave.astype(np.float64)**2)))
    rms=np.sqrt(np.mean(wave[:n*1280].reshape(n,1280).astype(np.float64)**2,axis=1))
    return float(np.quantile(rms,.8))

class OpenVoiceMemory:
    def __init__(self,threshold=.32,max_users=32,max_variants=8,clock=time.monotonic):
        self.threshold=threshold;self.max_users=max_users;self.max_variants=max_variants
        self.users={};self.counter=0;self.turn=0;self.clock=clock;self.timeout_s=900
        self.last_speaker=None;self.last_name_question=-1e9
    def expire(self):
        for sid in list(self.users):
            if self.timeout_s>0 and self.clock()-self.users[sid].get('seen',self.clock())>self.timeout_s:del self.users[sid]
    def clear(self):self.users.clear();self.counter=0;self.turn=0;self.last_speaker=None;self.last_name_question=-1e9
    def assign(self,embedding,text,preferred=None,adapt=False,force_new=False):
        self.expire()
        self.turn+=1;name=name_claim(text);vector=unit(embedding) if embedding is not None else None
        name_resolution=None
        if name and re.search(r"\b(?:nein|no|verwechselt|doch)\b|it['’]?s me",text,re.I):
            matches=sorted(((SequenceMatcher(None,name.casefold(),u['name'].casefold()).ratio(),u['name'])
                for u in self.users.values() if u['named']),reverse=True)
            if matches and matches[0][0]>=.78 and (len(matches)==1 or matches[0][0]-matches[1][0]>=.12):
                if name!=matches[0][1]:name_resolution={'heard':name,'canonical':matches[0][1],'reason':'unique close name in an explicit correction'}
                name=matches[0][1]
        ranking=sorted(((max((float(vector@v) for v in u['vectors']),default=-1),sid)
            for sid,u in self.users.items()),reverse=True) if vector is not None else []
        score,sid=ranking[0] if ranking else (-1,None)
        rival=max((value for value,key in ranking if key!=sid),default=-1.)
        continuity=bool(not name and sid and score<self.threshold and sid==self.last_speaker and self.users[sid]['named']
            and self.clock()-self.users[sid]['seen']<60 and score>=max(.24,self.threshold-.08) and score>=rival+.08)
        # An explicit self-identification can attach another acoustic mode to
        # the same named person; a mere third-person name mention cannot.
        named=next((sid for sid,u in self.users.items() if name and u['named'] and u['name'].casefold()==name.casefold()),None)
        # A name supplied immediately after an unnamed guest was asked for it
        # may have different phonemes from their first sentence. Use a modest,
        # margin-checked match ONLY for this explicit labeling exchange.
        pending_label=None
        if name and not named and sid and not self.users[sid]['named']:
            u=self.users[sid];rival=max((value for value,key in ranking if key!=sid),default=-1.)
            if score>=.28 and score>=rival+.06 and self.clock()-u['seen']<45 and self.turn-u['asked_turn']<=3:
                pending_label=sid
        if named:
            if sid and sid!=named and score>=self.threshold and not self.users[sid]['named']:
                for v in self.users[sid]['vectors']:
                    if len(self.users[named]['vectors'])<self.max_variants:self.users[named]['vectors'].append(v.copy())
                del self.users[sid]
            sid=named
        elif force_new:sid=None
        elif pending_label:sid=pending_label
        elif preferred in self.users:sid=preferred
        elif score<self.threshold and not continuity:sid=None
        elif name and self.users[sid]['named'] and self.users[sid]['name'].casefold()!=name.casefold():sid=None
        if sid is None:
            if vector is None and name is None:
                return {'speaker_id':'unknown','display_name':'Speaker (uncertain)','named':False,
                        'enrolled':False,'similarity':None,'needs_name':False}
            if len(self.users)>=self.max_users:
                # Still answer when memory is full; don't force a false identity.
                return {'speaker_id':'unknown','display_name':name or 'Unknown speaker','named':bool(name),
                        'enrolled':False,'similarity':score,'needs_name':False}
            self.counter+=1;sid=f'speaker-{self.counter}'
            self.users[sid]={'name':name or f'Speaker {self.counter}','named':bool(name),
                             'vectors':[],'asked_turn':-100,'turns':0,'seen':self.clock()}
        user=self.users[sid]
        user['seen']=self.clock()
        if name:user['name']=name;user['named']=True
        if vector is not None:
            refs=user['vectors']
            similarity=max((float(vector@v) for v in refs),default=-1.)
            strong_variant=similarity>=.55 and score>=rival+.12
            if (not refs or name or named or (not continuity and (strong_variant or similarity>=(.42 if adapt else .70)))) and similarity<.96:
                if len(refs)<self.max_variants:refs.append(vector.copy())
                elif named or adapt:refs[1:]=[*refs[2:],vector.copy()]  # preserve original anchor
        user['turns']+=1
        needs=not user['named'] and self.turn-user['asked_turn']>=3 and self.clock()-user.get('asked_at',-1e9)>=90 and self.clock()-self.last_name_question>=45
        if needs:user['asked_turn']=self.turn;user['asked_at']=self.clock();self.last_name_question=self.clock()
        self.last_speaker=sid
        return {'speaker_id':sid,'display_name':user['name'],'named':user['named'],'enrolled':True,
                'needs_name':needs,'similarity':round(score,4),'voice_variants':len(user['vectors']),
                'identity_uncertain':continuity and score<self.threshold,'continuity_match':continuity,
                'self_introduction':bool(name),'name_resolution':name_resolution,'source':'wake-free nearest-prototype ECAPA'}
    def status(self):
        self.expire()
        return [{'id':sid,'name':u['name'],'named':u['named'],'reference_ready':bool(u['vectors']),
                 'voice_variants':len(u['vectors']),'social_profile':__import__('social_profiles').describe(u)} for sid,u in self.users.items()]

class SentenceSession:
    def __init__(self,conversation):
        self.c=conversation;self.memory=OpenVoiceMemory();self.records=deque(maxlen=1000)
        self.mic_records=deque()
        self.rejected_identity_span=None
        from wake_mode import WakeMode
        self.wake=WakeMode()
        self.preview='';self.preview_at=-100.;self.segment_floor=0.
        self.now=0.;self.begin=None;self.last_speech=-100.;self.reset_at=-100.;self.fresh_asr_at=-100.;self.probe_text='';self.probe_at=-100.
        self.queue=asyncio.Queue(maxsize=12);self.tasks=set();self.worker=None;self.probe=None
        self.last_probe=-100.;self.closed=False;self.epoch=0;self.last_context=None
        # Speculative final ASR: transcribe the same window shortly before the
        # speech-pause deadline; reused only if the window is unchanged.
        self.early_final=None;self.early_task=None
        self.early_final_ms=float(os.environ.get('ROBO_EARLY_FINAL_ASR_MS','120'))
        self.embedding_task=None;self.prefetched=None;self.last_embedding=-100.;self.sentence_begin=None;self.pause_checked=False
        self.pause_ms=300
        self.set_pause(float(os.environ.get('ROBO_SPEECH_PAUSE_MS','300')))
        self.vad=None;self.mic_driven=False;self.mic_now=0.;self.native_parts=[];self.native_preview=''
        self.last_activity_notice=-100.;self.last_probe_error=-100.
        from conversation_focus import ConversationFocus
        self.focus=ConversationFocus()
        self.focus.enabled=os.environ.get('ROBO_CONVERSATION_FOCUS','0')=='1'
        from addressed_speech import AddressedSpeechGate
        self.addressed=AddressedSpeechGate()
        self.barge_task=None;self.last_barge_check=-100.;self.bot_voice=None
        self.reply_seen=None;self.reply_started=0.
        self.activity_task=None;self.last_focus_check=-100.;self.focus_activity=None
        self.fast_records=deque(maxlen=100);self.fast_anchors={}
        self.admission_epoch=0;self.handover_until=0.;self.handover_floor=0.
        self.word_at=-100.;self.word_signature='';self.max_word_count=0;self.last_owned_at=-100.;self.background_streak=0
        self.foreground_last=-100.;self.foreground_peak=0.;self.foreground_now=False;self.foreground_first=None
        self.raw_loud_at=-100.;self.stop_candidate=None;self.overlap_epoch=None;self.open_stop_at=None;self.open_control_words=0;self.last_stop_verification=-100.
        predictor=getattr(getattr(self.c,'speaker_ext',None),'predictor',None)
        self.fast_center= predictor.fast.teacher_mean.detach().numpy().copy() if predictor is not None else None
        from asr_choice import ASRChoice
        self.asr=ASRChoice(self)
        from sentence_decisions import SentenceDecisionIdentity
        self.decision_identity=SentenceDecisionIdentity(self)
        self.captions_enabled=True
        from speaker_management import SpeakerPermissions
        self.permissions=SpeakerPermissions(self)
    def set_pause(self,value):
        if not math.isfinite(value) or not 200<=value<=2000:raise ValueError('Speech pause must be 200–2000 ms')
        self.pause_ms=round(value)
    def settings(self):
        return {'type':'asr_settings','effective_final_model':self.effective_final_model(),'second_recognizer_enabled':self.effective_final_model()==self.asr.selected,'background_speech_filter':self.addressed.enabled,'voice_captions_enabled':self.captions_enabled,**self.asr.settings(),'speech_pause_ms':self.pause_ms,'min_ms':200,'max_ms':2000,
                'conversation_focus':self.focus.state(self.memory.users,self.c.speaking),'wake_mode':self.wake.state(),
                'vad':'Silero ONNX CPU · neural speech activity','submission':'All pending sentences after a speech pause'}
    def start(self):self.worker=asyncio.create_task(self.deliver())
    async def close(self):
        self.closed=True
        tasks=[t for t in [self.worker,self.probe,self.embedding_task,self.barge_task,self.activity_task,*self.tasks] if t]
        for t in tasks:t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True);self.memory.users.clear();self.records.clear();self.fast_records.clear();self.fast_anchors.clear()
        self.mic_records.clear()
        await self.asr.close()
    def audio(self,start,end):
        result=[]
        records=self.mic_records if self.mic_covers(start,end) else self.records
        for a,b,w in records:
            lo=max(0,round((start-a)*16000));hi=min(len(w),round((end-a)*16000))
            if hi>lo:result.append(w[lo:hi])
        return np.concatenate(result) if result else np.zeros(0,np.float32)
    def mic_covers(self,start,end):
        return bool(self.mic_records and self.mic_records[0][0]<=start+1/16000 and self.mic_records[-1][1]>=end-1/16000)
    def final_clock(self):
        # Independent ASR can consume already received filtered PCM. Waiting
        # for TYGER's context/preview queue adds seconds without extra evidence.
        if self.effective_final_model()!='nemotron' and self.begin is not None and self.mic_covers(self.final_audio_start(self.begin),self.mic_now):return self.mic_now
        return self.now
    def identity_audio(self,start,end):
        """Isolation output must not serve as evidence of its target identity."""
        isolation=getattr(self.c,'input_isolation',None)
        if isolation and isolation.selected!='off':
            raw=isolation.raw_audio(start,end,require_clean=False)
            return raw if raw is not None else np.zeros(0,np.float32)
        return self.audio(start,end)
    def identity_continuation(self,text,asr,audio):
        """A tiny tail after rejected speech needs its preceding voice context.

        A 300-ms pause can divide a TV sentence into a long rejected part and
        a 1-s tail whose weak embedding coincidentally matches an enrolled voice.
        Use real adjacent raw PCM, never a fabricated/forced speaker vector.
        A fresh wake phrase, longer utterance or >1-s gap bypasses this context.
        """
        prior=self.rejected_identity_span
        if prior is None or self.wake.is_wake(text):return audio
        start=asr.get('input_start_s');end=asr.get('input_end_s')
        if start is None or end is None:return audio
        a,b,epoch=prior
        if epoch!=self.admission_epoch or not 0<=start-b<=1. or end-start>=2.:return audio
        raw=self.identity_audio(max(a,end-4.),end)
        if len(raw)>=2.5*16000:
            asr['speaker_context_seconds']=round(len(raw)/16000,3)
            return raw
        return audio
    async def microphone(self,audio,end,reference=None):
        """Classify the existing mic packets without waiting for a GPU hop.

        The network runs off the event loop on CPU; ASR still uses the original
        audio. Only strongly correlated, timestamp-aligned bot echo is muted
        for this pause clock. Stop recognition remains independent.
        """
        self.mic_driven=True
        self.mic_records.append((end-len(audio)/16000,end,np.asarray(audio,np.float32).copy()))
        while self.mic_records and self.mic_records[0][1]<end-30:self.mic_records.popleft()
        await self._speech_audio(audio,end,reference)
        self.prepare_embedding(end)
        self._maybe_probe()
    async def _speech_audio(self,audio,end,reference=None):
        from pause_vad import SpeechClock
        if self.vad is None:self.vad=SpeechClock()
        wave=np.asarray(audio,np.float32)
        if reference is not None and len(reference)==len(wave):
            ref=np.asarray(reference,np.float32);norm=float(np.linalg.norm(wave)*np.linalg.norm(ref))
            if norm>1e-6 and float(wave@ref)/norm>.7:wave=np.zeros_like(wave)
        before=self.last_speech
        detected=await asyncio.to_thread(self.vad.feed,wave,end)
        # Identity uncertainty must NEVER move the audio boundary backwards:
        # mixed TV speech and changing vowels used to truncate real sentences.
        self.last_speech=detected
        level=float(np.sqrt(np.mean(wave.astype(np.float64)**2))) if len(wave) else 0.
        previous_peak=self.foreground_peak
        if self.vad.active:self.foreground_peak=max(self.foreground_peak,level)
        reference=self.memory.users.get(self.focus.owner,{}).get('level',0.)
        baseline=reference or self.foreground_peak
        if baseline>1e-5 and level>=max(.0005,baseline*.25):self.raw_loud_at=end
        self.foreground_now=bool(self.vad.active and baseline>1e-5 and level>=baseline*.25)
        if self.foreground_now:
            if self.foreground_first is None or (not reference and previous_peak>0 and level>previous_peak*2.5 and end-self.foreground_first<2.):
                self.foreground_first=max(self.segment_floor,end-len(wave)/16000)
            self.foreground_last=end
        self.mic_now=end
        if self.last_speech>before+1e-6:
            if self.begin is None:self.begin=max(self.segment_floor,self.last_speech-.64)
            self.pause_checked=False
        if end-self.last_activity_notice>=.25:
            self.last_activity_notice=end
            await self.c.ws.send_json({'type':'speech_activity','speech':self.vad.active,
                'foreground_speech':end-max(self.foreground_last,self.raw_loud_at)<.5,
                'probability':round(self.vad.probability,3),'quiet_ms':round(max(0,end-self.last_speech)*1000),
                'speech_pause_ms':self.pause_ms,'pending':bool(self.preview),'source':'neural_vad'})
    def native_text(self):return ' '.join([*self.native_parts,self.native_preview]).strip()
    def quiet_ready(self):
        candidate=self.vad is not None and (self.vad.active or self.vad.probability>=.35)
        neural=not candidate and (self.mic_now-self.last_speech)*1000+1e-5>=self.pause_ms
        # A quieter syllable or a stalled ASR is NOT a speech pause. Never
        # override live VAD with RMS or unchanged word counts. In particular,
        # unknown TV speech cannot safely be distinguished from a quiet user
        # by its level alone. Speaker admission remains a separate decision.
        # Do not build the initial voice reference from an isolated wake word
        # while the person is about to say their name or first full sentence.
        wake_only=(self.wake.enabled and self.wake.is_wake(self.preview) and len(self.preview.split())<=2) or bare_address(self.preview)
        if (wake_only or (self.focus.owner is None and 0<len(self.preview.split())<4 and not (self.wake.enabled and self.wake.is_wake(self.preview)))):
            quiet_for=self.mic_now-max(self.last_speech,self.word_at)
            if quiet_for<1.2:return False
        return neural

    def final_audio_end(self,at):
        return min(at,self.last_speech+.12)

    def final_audio_start(self,start):
        # Keep quieter opening words; amplitude is not a word boundary.
        return start

    def note_words(self,text,at):
        signature=' '.join(re.findall(r'\w+',text.casefold()))
        count=len(signature.split());self.word_signature=signature
        # Native and full-window decoders may disagree on punctuation or an
        # article indefinitely. Only additional recognized words reset this
        # fallback pause clock; ordinary neural VAD remains the primary clock.
        if signature and count>self.max_word_count:
            self.max_word_count=count;self.word_at=max(at,self.mic_now)
            return True
        return False

    def complete_text(self,probe,allow_native=True):
        """Keep an independently decoded full prefix when a probe is a suffix."""
        if not allow_native:return probe
        native=self.native_text();a=re.findall(r'\w+',native.casefold());b=re.findall(r'\w+',probe.casefold())
        if len(a)>=4 and b and len(b)<len(a)*.6:
            overlap=sum(min(a.count(w),b.count(w)) for w in set(b))
            if overlap/len(b)>=.75:return native
        return probe or native

    def invite_speaker(self):
        """Explicit handover invalidates stale audio, pending ASR and turns."""
        isolation=getattr(self.c,'input_isolation',None)
        if isolation:isolation.task(isolation.allow_new_voice())
        self.admission_epoch+=1;self.focus.release();self.focus_activity=None
        self.permissions.pending=None;self.decision_identity.cached=None
        self.handover_until=time.monotonic()+30.;self.handover_floor=max(self.now,self.mic_now)
        for task in (self.probe,self.embedding_task,self.activity_task):
            if task and not task.done():task.cancel()
        while not self.queue.empty():self.queue.get_nowait()
        self.reset_segment();self.segment_floor=self.handover_floor
        self.last_speech=-100.;self.word_at=-100.;self.word_signature='';self.vad=None
        self.c.session.reset();self.c.current_speaker=None

    def clear_identity(self):
        self.invite_speaker();self.memory.clear();self.fast_anchors.clear();self.fast_records.clear();self.records.clear();self.mic_records.clear()
        isolation=getattr(self.c,'input_isolation',None)
        if isolation:isolation.task(isolation.relearn())
        self.wake.clear()
        self.focus.members.clear();self.focus.primary=None
        from speaker_management import SpeakerPermissions
        self.permissions=SpeakerPermissions(self)
    def agent_echo(self,text):
        tokens=re.findall(r'\w+',text.casefold())
        agent=set(re.findall(r'\w+',getattr(self.c,'open_agent_text','').casefold()))
        return self.c.speaking and len(tokens)>=4 and agent and sum(w in agent for w in tokens)/len(tokens)>.8
    def open_inkling(self):
        return (getattr(self.c,'inkling_live',False) and not getattr(getattr(self.c,'buddy',None),'enabled',False)
                and not self.focus.enabled and not self.wake.enabled and not self.addressed.enabled
                and getattr(getattr(self.c,'input_isolation',None),'selected','off')=='off')

    def meaningful_overlap(self,tokens,final):
        # ASR often produces connector fragments on residual playout (“and it”).
        # Accept a two-word final when it addresses the assistant or asks a
        # question. Longer speech still needs words distinct from the reply.
        if len(tokens)>=3:return True
        if not final or len(tokens)!=2:return False
        return tokens[0] in ('was','wie','wo','wer','wann','warum','wieso','welche','welcher',
            'bitte','sag','mach','zeig','schau','erzähl','what','why','when','where','who',
            'how','please','tell','show','do','say','try','go')

    async def open_overlap(self,text,at,rid,final,*,confirmed=False):
        """Yield on the current microphone turn, retaining its audio for pause-final ASR."""
        from stop_commands import is_instant_stop
        if not (self.open_inkling() and self.c.speaking and self.c.playback.rid==rid
                and self.last_speech>self.reply_started and at>=self.reply_started
                and self.mic_now-at<=1.5 and self.begin is not None):
            return False
        tokens=re.findall(r'\w+',text.casefold())
        if not tokens:return False
        stop=is_instant_stop(text)
        if not stop:
            # Partial speech must contain new lexical evidence. Echo fragments and
            # brief nonverbal/backchannel sounds should not claim the floor.
            agent=set(re.findall(r'\w+',getattr(self.c,'open_agent_text','').casefold()))
            new=sum(w not in agent for w in tokens)
            if new<2 or new/len(tokens)<.55 or not self.meaningful_overlap(tokens,final):return False
            if self.agent_echo(text):return False
            if self.last_speech-max(self.reply_started,self.begin)<.32:return False
            ref=self.memory.users.get(self.focus.owner,{}).get('level',0.)
            if self.foreground_peak<max(.004,.20*ref):return False
        self.overlap_epoch=self.epoch
        self.open_stop_at=at if stop else None
        self.open_control_words=len(tokens) if stop else 0
        source='instant_stop_phrase' if stop else 'open_speech_takeover'
        if confirmed:source='acoustic_stop_confirmation'
        await self.c._on_barge({'yield_prob':1.,'onset_s':max(0.,at-max(self.reply_started,self.begin)),
                                'source':source},round(at*self.c.ears.sr))
        if stop:await self.c.ws.send_json({'type':'stop_command','speaker_name':None,'source':source})
        return True

    async def open_recognition(self,text,at,rid,final,audio):
        if await self.open_overlap(text,at,rid,final):return True
        # The multilingual recognizer sometimes hears a clipped German Stop
        # as a single unrelated word. Recheck the sound, never map that word
        # to a command. Longer questions keep their normal recognition path.
        if (not self.open_inkling() or not self.c.speaking or self.c.playback.rid!=rid
            or self.last_speech<=self.reply_started or self.begin is None
            or self.foreground_peak<.004 or len(re.findall(r'\w+',text))>1
            or not 6400<=len(audio)<=40000 or at-self.last_stop_verification<.40):
            return False
        from command_verifier import recognized_stop
        self.last_stop_verification=at
        epoch=self.epoch
        try:confirmed=await asyncio.to_thread(recognized_stop,audio)
        except (ImportError,OSError,RuntimeError,ValueError):return False
        if not confirmed or self.closed or self.epoch!=epoch:return False
        return await self.open_overlap(confirmed,at,rid,final,confirmed=True)

    def reset_segment(self):
        self.segment_floor=max(self.segment_floor,self.now)
        self.preview='';self.native_preview='';self.native_parts=[]
        self.begin=None;self.sentence_begin=None;self.prefetched=None;self.pause_checked=False
        self.probe_text='';self.epoch+=1
        self.word_signature='';self.word_at=-100.;self.max_word_count=0
        self.foreground_last=-100.;self.foreground_peak=0.;self.foreground_now=False;self.foreground_first=None
        self.stop_candidate=None
    async def preview_text(self,text,at,final=False,fresh=True,source='native'):
        if at<self.segment_floor:return
        if getattr(self.c,'environment',None):self.c.environment.note_text(text,at)
        if not text.strip():return
        if at<self.handover_floor:return
        if fresh:self.fresh_asr_at=at
        # Playback can leak into the microphone after acoustic delays. Reject
        # a near-copy of the current assistant's words, but never veto a short
        # Stop merely because the assistant also happened to say that word.
        if self.agent_echo(text):return
        # Punctuation is preview-only. Even a native TYGER endpoint must wait
        # for the neural speech-pause clock; consecutive sentences form one turn.
        if source=='native':self.native_preview=text;self.preview=self.native_text()
        else:self.preview=text
        self.note_words(self.preview,at)
        self.preview_at=at
        decisions=getattr(self.c,'decisions',None)
        if decisions:
            hop=round(at*self.c.ears.sr)
            if self.c.speaking:decisions.offer_agent([text],hop)
            elif not self.wake.enabled or (self.wake.active() and (self.fast_match(at,self.wake.owner) or -1)>=.45):decisions.offer(self.preview,hop)
        from stop_commands import is_stop_command,is_instant_stop
        if (self.c.speaking and fresh and at>=self.reply_started
            and max(self.now,self.mic_now)-at<=2.5 and is_instant_stop(text)):
            # Explicit live controls take priority over a slow speaker-embedding
            # or decision-model request. Never learn an identity from them.
            # This can also stop on another person's matching ASR phrase.
            if self.open_inkling():
                await self.open_overlap(text,at,self.c.playback.rid,False)
                return
            pending=self.barge_task
            if pending and not pending.done():pending.cancel()
            await self.c._on_barge({'kind':'BARGE','yield_prob':1.,'onset_s':0.,
                'source':'instant_stop_phrase','stop_text':text},round(at*self.c.ears.sr))
            self.reset_segment();self.c.session.reset()
            await self.c.ws.send_json({'type':'stop_command','speaker_name':None,'source':'instant_stop_phrase'})
            return
        if self.c.speaking and is_stop_command(text):
            rid=getattr(getattr(self.c,'playback',None),'rid',None)
            old=self.stop_candidate
            if (old is None or old['rid']!=rid or old['epoch']!=self.epoch or
                (at-old['at']>1.6 and self.raw_loud_at>old['at']+.32)):
                self.stop_candidate={'at':at,'rid':rid,'epoch':self.epoch}
            self.propose_barge({'yield_prob':1.,'onset_s':0.,'source':'open_sentence_stop','stop_text':text},round(at*self.c.ears.sr))
            return

    def identity_state(self):
        speakers=self.memory.status()
        if not getattr(getattr(self.c,'environment',None),'impressions',True):
            for row in speakers:row['social_profile']=None
        return {'type':'identity','enabled':self.focus.enabled,'mode':'open-sentences','sentence_mode':True,
                'open_enrollment':True,'speakers':[{**u,'admitted':u['id'] in self.focus.members} for u in speakers],'users':[u['name'] for u in self.memory.users.values()],
                'threshold':self.memory.threshold,'conversation_focus':self.focus.state(self.memory.users,self.c.speaking),
                'handover_pending':time.monotonic()<self.handover_until,'storage':'Session RAM'}

    def turn_decision(self,embedding,fast=None,level=None):
        """Tolerant turn continuity; strong rivals still require handover."""
        decision=self.focus.check(embedding,self.memory.users,self.c.speaking)
        owner=decision.get('speaker_id') or self.focus.owner;anchors=self.fast_anchors.get(owner,[])
        reference_level=self.memory.users.get(owner,{}).get('level',0.)
        if (self.focus.enabled and reference_level>0 and level is not None and level<reference_level*.35
            and decision.get('similarity',-1.)<.65):
            return {**decision,'accepted':False,'quiet_background':True,'reason':'Much quieter competing voice; keeping the foreground conversation'}
        if fast is not None and anchors:
            center=self.fast_center if self.fast_center is not None else 0.
            score=max(float(unit(fast-center)@unit(v-center)) for v in anchors)
            decision['fast_similarity']=round(score,4)
            # A weak short student estimate is not an identity veto. Allow
            # modest ECAPA dips only with a recent established conversation,
            # supportive student evidence and no better known rival.
            own=decision.get('similarity',-1.);rival=decision.get('rival_similarity',-1.)
            if (not decision['accepted'] and owner and self.focus.clock()-self.focus.seen<60.
                and own>=max(.18,self.focus.threshold-.10) and own>=rival+.10 and score>=.30):
                decision.update(accepted=True,provisional=True,reason='Current speaker retained across a supported voice variation')
        return decision

    def propose_barge(self,event,hop_end):
        if hop_end/self.c.ears.sr<self.segment_floor:return
        """Single-flight acoustic confirmation, never block a microphone hop."""
        at=hop_end/self.c.ears.sr
        if not self.c.speaking or at-self.last_barge_check<.24:return
        if self.barge_task and not self.barge_task.done():return
        rid=getattr(getattr(self.c,'playback',None),'rid',None)
        if self.reply_seen!=rid:self.reply_seen=rid;self.reply_started=max(0.,at-.64)
        self.last_barge_check=at
        owner_at_proposal=self.focus.owner
        async def verify():
            decision=await self.assess_interrupt(event,at,rid)
            if self.closed or not self.c.speaking or getattr(getattr(self.c,'playback',None),'rid',None)!=rid or owner_at_proposal!=self.focus.owner:return
            await self.c.ws.send_json({'type':'speaker_focus','operation':'interrupt',**decision})
            if decision['accepted']:
                target=decision.get('speaker_id')
                if target in self.memory.users:
                    self.focus.accept(target)
                    self.c.current_speaker={'speaker_id':target,'display_name':self.memory.users[target]['name'],'enrolled':True}
                await self.c._on_barge({**event,'source':'focused_stop' if event.get('stop_text') else 'focused_tyger'},hop_end)
                if event.get('stop_text'):
                    self.reset_segment();self.c.session.reset()
                    await self.c.ws.send_json({'type':'stop_command','speaker_name':None if decision.get('uncertain_literal_control') else self.memory.users.get(self.focus.owner,{}).get('name'),
                        'identity_uncertain':bool(decision.get('uncertain_literal_control'))})
        self.barge_task=asyncio.create_task(verify())

    async def assess_interrupt(self,event,at,rid):
        candidate=self.stop_candidate
        lexical=bool(event.get('stop_text') and candidate and candidate['rid']==rid and candidate['epoch']==self.epoch
            and 0<=self.mic_now-candidate['at']<=2.0 and self.raw_loud_at>=self.reply_started)
        if lexical:
            # Keep the original candidate expiry, but include newly received
            # foreground phonemes. Freezing the query at the first partial
            # "Warte" used to keep rejecting the later complete "Warte bitte".
            query_at=max(candidate['at'],min(at,self.raw_loud_at+.12))
        else:query_at=min(at,self.last_speech+.16) if event.get('stop_text') and 0<=at-self.last_speech<=1.2 else at
        # A single imperative has much less voiced audio than a sentence.
        # A 1.28-s window can contain mostly competing speech around "Stopp".
        brief=lexical and len(re.findall(r'\w+',event.get('stop_text','')))==1
        decision=await self.verify_barge(query_at,rid,lexical=lexical,**({'brief':True} if brief else {}))
        decision['lexical_audio_evidence']=lexical
        if self.focus.enabled and not decision.get('quiet_background'):
            target=decision.get('speaker_id') or self.focus.owner
            fast=self.fast_match(at,target)
            evidence=self.fast_evidence(at,target)
            decision.update(fast_similarity=fast,fast_consistency=evidence['consistency'],fast_frames=evidence['frames'])
            # A short changed-vowel Stop can have weak ECAPA similarity.
            # Rescue only explicit commands with sustained, independent
            # native-hop evidence; never rescue a competing voice or echo.
            separate=decision.get('similarity',-1.)>=decision.get('rival_similarity',-1.)+.06 and (decision.get('bot_similarity',-1.)<.4 or decision.get('similarity',-1.)>=decision.get('bot_similarity',-1.)+.06)
            # A one-word imperative has too few phonemes for reliable identity.
            # Prefer a clear foreground control over continuing unwanted speech,
            # without assigning/training an identity from that uncertain cue.
            # Strong known rivals, echo, quiet TV and stale words still veto it.
            from stop_commands import is_stop_command
            reference_level=self.memory.users.get(self.focus.owner,{}).get('level',0.)
            cue_level=voice_level(self.audio(max(self.reply_started,query_at-1.28),query_at)) if lexical else 0.
            if (lexical and is_stop_command(event.get('stop_text',''))
                and reference_level>0 and cue_level>=reference_level*.45
                and decision.get('similarity',-1.)>=.12 and decision.get('rival_similarity',-1.)<.45
                and (decision.get('bot_similarity',-1.)<.4 or decision.get('similarity',-1.)>=decision.get('bot_similarity',-1.)+.06)):
                decision['foreground_literal_control']=True
                if not decision['accepted'] or (fast is not None and fast<.25) or evidence['consistency']<.60:
                    decision.update(accepted=True,uncertain_literal_control=True,reason='Fresh foreground Stop accepted; short speaker cue is uncertain')
            if (not decision['accepted'] and event.get('stop_text') and separate and evidence['frames']>=2
                and evidence['consistency']>=.65 and fast is not None and fast>=.25
                and decision.get('similarity',-1.)>=max(.25,self.focus.threshold-.07)):
                decision.update(accepted=True,reason='Explicit Stop with temporally consistent voice features')
            if (not decision['accepted'] and event.get('stop_text') and separate and fast is not None and fast>=.78
                and evidence['frames']>=3 and evidence['consistency']>=.8):
                from speaker_teacher import get_cached_teacher
                whole=self.identity_audio(max(self.reply_started,at-3.04),at)
                try:
                    vector=await asyncio.to_thread(get_cached_teacher().embed,whole)
                    longer=self.focus.check(vector,self.memory.users,True,self.bot_voice[1] if self.bot_voice and self.bot_voice[0]==rid else None)
                    if longer['accepted'] and longer.get('similarity',-1.)>=max(.45,self.focus.threshold):
                        decision.update(accepted=True,reason='Explicit Stop with strong fast features and longer voice context',long_similarity=longer['similarity'])
                except Exception:pass
        if decision['accepted'] and self.focus.enabled:
            # Free-form turn-taking proposals need stronger agreement
            # than a recognized explicit Stop. Mere background speech is
            # never enough to cancel the agent's answer.
            if fast is not None and fast<.25 and not decision.get('foreground_literal_control'):decision.update(accepted=False,reason='Recent speaker features disagree with the active partner')
            if evidence['frames']>=3 and evidence['consistency']<.60 and not decision.get('foreground_literal_control'):decision.update(accepted=False,reason='Unstable recent speaker identity; background cannot cancel the reply')
            if not event.get('stop_text') and (decision.get('similarity',-1.)<max(.55,self.focus.threshold) or (fast is not None and fast<.45)):
                decision.update(accepted=False,reason='Background conversation is not an addressed interruption')
        if self.wake.enabled and (decision.get('speaker_id')!=self.wake.owner or decision.get('similarity',-1.)<self.memory.threshold or decision.get('similarity',-1.)<decision.get('rival_similarity',-1.)+.06):
            decision.update(accepted=False,reason='Only the wake-window speaker can interrupt this reply')
        if decision.get('isolation_known') is False:
            decision.update(accepted=False,reason='Unknown original microphone voice cannot interrupt through a target-conditioned filter')
        return decision

    def fast_vector(self,start,end):
        rows=[v for at,v in self.fast_records if start<=at<=end]
        return unit(np.mean(rows,axis=0)) if rows else None

    def fast_match(self,at,sid):
        refs=self.fast_anchors.get(sid,[])
        q=self.fast_vector(max(self.reply_started,self.segment_floor,at-3.04),at)
        if q is None or not refs:return None
        center=self.fast_center if self.fast_center is not None else 0.
        return round(max(float(unit(q-center)@unit(v-center)) for v in refs),4)

    def fast_evidence(self,at,sid):
        refs=self.fast_anchors.get(sid,[])
        rows=[v for t,v in self.fast_records if max(self.reply_started,self.segment_floor,at-3.04)<=t<=at]
        if not refs or not rows:return {'frames':0,'consistency':0.}
        center=self.fast_center if self.fast_center is not None else 0.
        scores=[max(float(unit(v-center)@unit(r-center)) for r in refs) for v in rows]
        return {'frames':len(rows),'consistency':sum(v>=.25 for v in scores)/len(scores)}

    async def verify_barge(self,at,rid,lexical=False,brief=False):
        if self.last_speech<at-.48 and not lexical:return {'accepted':False,'reason':'No fresh speech'}
        # Only the current reply's recent microphone audio; no old enrollment
        # speech may authorize a new background speaker to cancel playback.
        audio=self.identity_audio(max(self.reply_started,self.segment_floor,at-1.60),at)
        if lexical:
            from speaker_teacher import enrollment_reference
            audio=enrollment_reference(self.identity_audio(max(self.reply_started,self.segment_floor,at-3.04),at),seconds=.64 if brief else 1.28)
        if len(audio)<10240:return {'accepted':False,'reason':'Collecting a short voice confirmation'}
        try:
            from speaker_teacher import get_cached_teacher,enrollment_reference
            teacher=get_cached_teacher()
            embedding=await asyncio.to_thread(teacher.embed,audio)
            bot=None
            playback=getattr(self.c,'playback',None)
            wave=getattr(playback,'audio',None)
            if wave is not None:wave=wave[:getattr(playback,'n16',len(wave))]
            if self.bot_voice and self.bot_voice[0]==rid:bot=self.bot_voice[1]
            elif wave is not None and len(wave)>=10240:
                bot=await asyncio.to_thread(teacher.embed,enrollment_reference(wave))
                self.bot_voice=(rid,bot)
            decision=self.focus.check(embedding,self.memory.users,True,bot)
            level=voice_level(audio)
            if self.wake.enabled:
                decision=self.wake.match(embedding,self.memory.users,self.memory.threshold,require_active=False)
                echo=float(embedding@bot) if bot is not None else -1.
                decision['bot_similarity']=round(echo,4)
                if echo>=.4 and decision.get('similarity',-1.)<echo+.06:decision.update(accepted=False,reason='Possible playback echo')
            elif not self.focus.enabled:
                # Open enrollment is not permission for silence or loudspeaker
                # echo to stop playback. Any real foreground speaker can say
                # Stop; free-form barge-in still needs a known voice match.
                scores=sorted((max((float(embedding@v) for v in u['vectors']),default=-1.),sid)
                    for sid,u in self.memory.users.items())
                score,sid=scores[-1] if scores else (-1.,None)
                echo=float(embedding@bot) if bot is not None else -1.
                decision={'accepted':bool(level>=.008 and (lexical or score>=.55) and (echo<.4 or score>=echo+.06)),
                    'speaker_id':sid if score>=self.memory.threshold else None,'similarity':score,'bot_similarity':echo,
                    'reason':'Fresh speaker control in open conversation mode'}
            reference_level=self.memory.users.get(decision.get('speaker_id') or self.focus.owner,{}).get('level',0.)
            if reference_level>0 and level<reference_level*.35 and decision.get('similarity',-1.)<.65:
                decision.update(accepted=False,quiet_background=True,reason='Quiet background voice cannot cancel the current reply')
            isolation=getattr(self.c,'input_isolation',None)
            if isolation and isolation.selected!='off':decision['isolation_known']=isolation.match_known(embedding) is not None
            return decision
        except Exception:return {'accepted':False,'reason':'Voice confirmation unavailable; manual Stop remains available'}

    def prepare_focus_activity(self,at):
        """Rolling voice check separates background speech from owner silence.

        Uses 1.28 s already heard at 640-ms cadence, independent of ASR. Longer
        3.04-s utterance embeddings remain the final identity anchors.
        """
        if not self.focus.active(self.memory.users,self.c.speaking):self.focus_activity=None;return
        detected=getattr(self.vad,'last_speech',self.last_speech) if self.vad is not None else self.last_speech
        if at-self.last_focus_check<.64 or at-detected>.4:return
        if self.activity_task and not self.activity_task.done():return
        audio=self.identity_audio(max(self.segment_floor,at-1.28),at)
        if len(audio)<10240:return
        self.last_focus_check=at;owner=self.focus.owner
        async def classify():
            try:
                from speaker_teacher import get_cached_teacher
                v=await asyncio.to_thread(get_cached_teacher().embed,audio)
                if owner!=self.focus.owner:return
                result=self.focus.check(v,self.memory.users,self.c.speaking)
                # Diagnostic activity only: a weak or wrong short embedding
                # must never crop ASR or discard the beginning of a sentence.
                if result.get('similarity',1.)>=self.focus.threshold-.10 and result.get('rival_similarity',-1.)<result.get('similarity',1.)+.10:
                    result['accepted']=True
                previous=self.focus_activity
                last_owned=at if result['accepted'] else previous['last_owned'] if previous else max(self.segment_floor,at-1.28)
                self.focus_activity={**result,'at':at,'last_owned':last_owned}
            except Exception:pass
        self.activity_task=asyncio.create_task(classify())
    async def native_endpoint(self,text,at):
        if at<self.segment_floor:return
        await self.preview_text(text,at)
        if self.native_preview:self.native_parts.append(self.native_preview)
        self.native_preview='';self.preview=self.native_text()
    def prepare_embedding(self,at):
        """Compute a real ECAPA anchor off the microphone/event-loop thread.

        Selects the most audible 3.04 seconds of the current utterance, never
        waits for future audio. A trailing TV-only window must not replace
        the actual request's voice. Only recent same-epoch results are reused.
        """
        source_start=self.sentence_begin if self.sentence_begin is not None else self.begin
        if source_start is None or at-source_start<1.28 or at-self.last_embedding<.64:return
        if self.embedding_task and not self.embedding_task.done():return
        if at-self.last_speech>.64:return
        # Match the final-utterance selector instead of always taking its tail.
        # Quiet background speech can continue for seconds after the owner;
        # using that tail produced a fresh but wrong-speaker cached embedding.
        audio=self.identity_audio(max(source_start,self.segment_floor,at-28.),at)
        if len(audio)<20480:return
        self.last_embedding=at
        self.prefetched=self.prefetch_identity(audio,at)
        self.embedding_task=self.prefetched['task']
    def prefetch_identity(self,audio,at):
        """Overlap exact ORIGINAL-PCM speaker work with final ASR, never VAD."""
        from speaker_teacher import enrollment_reference,reference_key
        reference=enrollment_reference(audio);key=reference_key(reference)
        previous=self.prefetched
        if previous and previous.get('epoch')==self.epoch and previous.get('raw_key')==key:
            return previous
        entry={'epoch':self.epoch,'at':at,'raw_key':key,'embedding':None,'compute_ms':None}
        async def prepare():
            started=time.perf_counter()
            try:
                from speaker_teacher import get_cached_teacher
                entry['embedding']=await asyncio.to_thread(get_cached_teacher().embed,reference)
                entry['compute_ms']=(time.perf_counter()-started)*1000
            except asyncio.CancelledError:raise
            except Exception:entry['failed']=True
        entry['task']=asyncio.create_task(prepare())
        self.tasks.add(entry['task']);entry['task'].add_done_callback(self.tasks.discard)
        return entry
    async def observe(self,event,hop_end):
        at=hop_end/self.c.ears.sr;wave=np.asarray(event['audio16'],np.float32)
        begin=at-len(wave)/16000;self.records.append((begin,at,wave.copy()));self.now=at
        predictor=getattr(getattr(self.c,'speaker_ext',None),'predictor',None)
        if predictor is not None:
            prediction=await asyncio.to_thread(predictor.predict,event)
            if prediction.get('kind')=='speech' and prediction.get('embedding') is not None:
                self.fast_records.append((at,prediction['embedding']))
        rid=getattr(getattr(self.c,'playback',None),'rid',None)
        if self.c.speaking and self.reply_seen!=rid:self.reply_seen=rid;self.reply_started=max(self.segment_floor,at-len(wave)/16000)
        if not self.mic_driven:await self._speech_audio(wave,at,event.get('playback_audio16'))
        if not self.mic_driven:self.prepare_embedding(at)
        self.prepare_focus_activity(at)
    def effective_final_model(self):
        from verification_settings import final_model
        return final_model(self)
    def early_key(self):
        # Valid while no new speech arrived: same segment, same speech end.
        return (self.epoch,self.begin,round(self.last_speech,3),round(self.foreground_last,3),self.effective_final_model())
    def _maybe_early_final(self,at):
        if (self.early_final_ms<=0 or self.begin is None or self.effective_final_model()=='nemotron' or self.c.speaking
            or (self.early_task and not self.early_task.done())):return
        if self.vad is None or self.vad.active or self.vad.probability>=.35:return
        if at+1e-5<self.last_speech+.08:return
        quiet=(self.mic_now-self.last_speech)*1000
        if not self.early_final_ms<=quiet<self.pause_ms:return
        key=self.early_key()
        if self.early_final and self.early_final['key']==key:return
        # Everything up to now, so the window covers whatever the final one keeps.
        model=self.effective_final_model();audio=self.audio(self.final_audio_start(self.begin),at)
        if len(audio)<3200:return
        raw=self.identity_audio(self.final_audio_start(self.begin),self.final_audio_end(at))
        if len(raw)>=10240:self.prefetched=self.prefetch_identity(raw,at)
        async def run():
            try:
                receipt=await self.asr.transcribe(model,audio)
                if not self.closed:self.early_final={'key':key,'receipt':receipt}
            except asyncio.CancelledError:raise
            except Exception:pass
        self.early_running=key
        self.early_task=asyncio.create_task(run());self.tasks.add(self.early_task);self.early_task.add_done_callback(self.tasks.discard)
    def _maybe_probe(self):
        due=self.quiet_ready();at=self.final_clock() if due else self.now
        # During playback, use the already received microphone clock and the
        # loaded fast ASR for short live-control probes. TYGER hops may lag the
        # microphone by several seconds under concurrent TTS load.
        fast_stop_probe=bool(self.c.speaking and not due and (self.effective_final_model()=='parakeet_ultra' or self.open_inkling() and self.effective_final_model()=='parakeet_redux')
            and self.begin is not None and self.mic_covers(max(self.begin,self.mic_now-3.),self.mic_now))
        if fast_stop_probe:at=self.mic_now
        # Mic VAD runs ahead of the GPU hop loop. Do not finalize an old ASR
        # buffer while the already-heard final syllables are still queued.
        if due and at+1e-5<self.last_speech+.08:return
        if not due:self._maybe_early_final(self.final_clock())
        # Native ASR supplies previews. Spare GPU capacity for live encoder
        # hops instead of repeatedly re-decoding a growing whole utterance.
        interval=.16 if due else .28 if fast_stop_probe else .48 if self.c.speaking else 1.28
        if (self.begin is not None and at-self.begin>=.32 and self.mic_now-self.last_probe>=interval
            and not self.pause_checked and (self.probe is None or self.probe.done())
            and (due or self.c.speaking or at-self.fresh_asr_at>.48)):
            self.last_probe=self.mic_now
            audio_end=self.final_audio_end(at) if due else at
            audio_start=self.final_audio_start(self.begin) if due else self.begin
            probe_start=max(audio_start,audio_end-(3 if fast_stop_probe else 28))
            if fast_stop_probe and not due and self.open_inkling():probe_start=max(probe_start,self.reply_started)
            audio=self.audio(probe_start,audio_end)
            epoch=self.epoch;speech_end=self.last_speech;words_at=self.word_at
            reply_id=self.c.playback.rid if self.c.speaking and self.open_inkling() else None
            if len(audio)<3200:return
            async def recognize():
                caption_task=None
                identity=None
                if due:
                    raw=self.identity_audio(audio_start,audio_end)
                    if len(raw)>=10240:identity=self.prefetch_identity(raw,audio_end)
                if due and self.captions_enabled:
                    from voice_captioning import describe
                    caption_task=asyncio.create_task(describe(self.audio(audio_start,audio_end),impression=bool(getattr(getattr(self.c,'environment',None),'impressions',True))))
                    self.tasks.add(caption_task);caption_task.add_done_callback(self.tasks.discard)
                try:
                    model=self.effective_final_model();receipt={'model':'nemotron','second_recognizer_enabled':model==self.asr.selected}
                    if due and model!='nemotron':
                        await self.c.ws.send_json({'type':'asr_finalizing','model':model,'label':'Transcribing the completed speech segment…'})
                        key=self.early_key()
                        if self.early_task and not self.early_task.done() and getattr(self,'early_running',None)==key:
                            await asyncio.shield(self.early_task)
                        early=self.early_final if self.early_final and self.early_final['key']==key else None
                        if early:receipt={**early['receipt'],'speculative':True}
                        else:receipt=await self.asr.transcribe(model,self.audio(audio_start,audio_end))
                        result=[receipt['text']]
                    elif fast_stop_probe:
                        receipt=await self.asr.transcribe(model,audio)
                        result=[receipt['text']]
                    else:
                        async with self.c.speaker_ext.asr_slot(5):
                            began=time.perf_counter()
                            result=await asyncio.to_thread(self.c.ears.service.engine.asr.transcribe,[np.pad(audio,(0,max(0,10240-len(audio))))])
                            receipt['transcribe_ms']=round((time.perf_counter()-began)*1000,2)
                    if not self.closed and epoch==self.epoch and result:
                        if reply_id is not None and self.c.speaking and self.c.playback.rid!=reply_id:return
                        if self.overlap_epoch==epoch and not self.c.speaking:
                            from stop_commands import is_stop_command
                            if is_stop_command(result[0]):
                                self.open_stop_at=at
                                self.open_control_words=len(re.findall(r'\w+',result[0]))
                        self.probe_text=result[0];self.probe_at=at
                        await self.c.ws.send_json({'type':'asr_preview','text':result[0],'status':'sentence_stream','source':'local_sentence_asr'})
                        complete=self.complete_text(result[0],allow_native=audio_start-self.begin<.3) if model=='nemotron' else result[0]
                        if reply_id is not None and await self.open_recognition(result[0],at,reply_id,due,audio):
                            # Finalize the full segment after its speech pause. The
                            # partial that took the floor may be only its first words.
                            if not due:return
                        neural_quiet=not (self.vad is not None and (self.vad.active or self.vad.probability>=.35))
                        if not neural_quiet:
                            if self.note_words(complete,at):
                                self.preview=complete
                                await self.preview_text(complete,at,source='probe')
                                # A full recognition pass found new words:
                                # continue collecting rather than cutting them.
                                return
                        decisions=getattr(self.c,'decisions',None)
                        if decisions:
                            hop=round(at*self.c.ears.sr)
                            if self.c.speaking:decisions.offer_agent([result[0]],hop)
                            elif not self.wake.enabled or (self.wake.active() and (self.fast_match(at,self.wake.owner) or -1)>=.45):decisions.offer(complete,hop)
                        from stop_commands import is_stop_command,is_instant_stop
                        if self.c.speaking and (is_stop_command(result[0]) or is_instant_stop(result[0])):
                            await self.preview_text(result[0],at,source='probe');return
                        # No dispatch based on the captured quiet value: the
                        # user may have resumed while the GPU probe was running.
                        still_quiet=self.quiet_ready()
                        unchanged=self.last_speech<=speech_end+1e-6
                        if due and still_quiet and unchanged:
                            text=complete
                            if epoch!=self.epoch or not self.quiet_ready():return
                            if reply_id is not None and self.c.speaking and self.c.playback.rid==reply_id:
                                # This overlapping segment was evaluated above and did
                                # not take the floor. Never queue its echo as a later turn.
                                self.c.session.reset();self.reset_segment()
                                return
                            if not text.strip() or self.agent_echo(text):
                                if self.mic_now-self.last_speech>=max(1.28,self.pause_ms/1000+.32):
                                    self.c.session.reset();self.reset_segment()
                                return
                            if await self.commit_pause(text,at,epoch,speech_end,receipt,caption=caption_task,identity=identity):caption_task=None
                except asyncio.CancelledError:raise
                except Exception:
                    # A transient probe failure must neither discard text nor
                    # turn background energy into activity. Retry on later audio.
                    if self.mic_now-self.last_probe_error>3:
                        self.last_probe_error=self.mic_now
                        await self.c.ws.send_json({'type':'warning','text':'Checking the last spoken words again before sending. If the selected ASR is unavailable, switch to Nemotron original.'})
                    self.last_probe=self.mic_now+.8
                finally:
                    if caption_task and not caption_task.done():caption_task.cancel()
            self.probe=asyncio.create_task(recognize())
    async def commit_pause(self,text,at,epoch,speech_end,asr=None,caption=None,identity=None):
        if (epoch!=self.epoch or self.last_speech>speech_end+1e-6
            or at+1e-5<speech_end+.08 or not self.quiet_ready()):return False
        text=' '.join(text.split())
        if not text or self.begin is None:return False
        if self.overlap_epoch==epoch:
            from stop_commands import is_control_only
            # A bare stop is consumed silently. Keep the same audio when, for
            # example, the user says “Stopp, wie spät ist es?” without a pause.
            # A second multilingual decode can change a clipped "Stop" into
            # another short phrase. Keep extra words or fresh speech after
            # the command, including questions that follow in the same breath.
            revised_stop=(self.open_stop_at is not None and len(re.findall(r'\w+',text))<=self.open_control_words
                          and speech_end<=self.open_stop_at+.35)
            control=is_control_only(text) or revised_stop
            if (not control and len(text.split())<=4 and self.open_stop_at is None
                and self.last_speech-self.begin<=2.5):
                # If a noisy partial claimed the floor, check the full short
                # utterance once before forwarding a possible control as chat.
                from command_verifier import recognized_stop
                audio=self.audio(self.begin,self.final_audio_end(at))
                try:control=bool(await asyncio.to_thread(recognized_stop,audio))
                except (ImportError,OSError,RuntimeError,ValueError):pass
                if epoch!=self.epoch or self.last_speech>speech_end+1e-6 or not self.quiet_ready():return False
            if control:
                self.segment_floor=max(self.segment_floor,at)
                self.c.session.reset();self.reset_segment()
                return True
        wake_only=(self.wake.enabled and self.wake.is_wake(text) and len(text.split())<=2) or bare_address(text)
        if (wake_only or (self.focus.owner is None and len(text.split())<4 and not (self.wake.enabled and self.wake.is_wake(text)))) and self.mic_now-max(self.last_speech,self.word_at)<1.2:
            if not self.preview:self.preview=text;self.note_words(text,at)
            return False
        decisions=getattr(self.c,'decisions',None)
        if decisions and decisions.consumed:
            from types import SimpleNamespace
            track=SimpleNamespace(sid=self.focus.owner,start=self.begin,voiced_start=self.begin,last_speech=self.last_speech)
            if decisions.suppresses(track,text):
                self.c.session.reset();self.reset_segment();return True
        start=self.final_audio_start(self.begin);audio=self.audio(start,self.final_audio_end(at))
        asr=dict(asr or {'model':self.asr.selected})
        asr['speech_pause_ms']=self.pause_ms;asr['observed_quiet_ms']=round((self.mic_now-self.last_speech)*1000)
        asr['endpoint_reason']='neural_speech_pause'
        asr['input_start_s']=start;asr['input_end_s']=self.final_audio_end(at)
        asr['audio_backlog_ms']=round(max(0,self.mic_now-at)*1000)
        # Timing only: never log private transcripts, audio or voiceprints.
        __import__('logging').getLogger('robo.endpoint').info(
            'submit epoch=%s reason=neural_speech_pause quiet_ms=%s required_ms=%s vad=%.3f backlog_ms=%s words=%s',
            epoch,asr['observed_quiet_ms'],self.pause_ms,getattr(self.vad,'probability',0.),asr['audio_backlog_ms'],len(text.split()))
        cached=self.prefetched if self.prefetched and self.prefetched['epoch']==epoch and 0<=self.mic_now-self.prefetched['at']<=1.2 and self.prefetched['at']<=speech_end+.16 else None
        if identity is not None:cached=identity
        fast=self.fast_vector(start,speech_end)
        try:self.queue.put_nowait((text,audio,at,time.perf_counter(),cached,asr or {'model':self.asr.selected},fast,self.admission_epoch,caption))
        except asyncio.QueueFull:
            await self.c.ws.send_json({'type':'warning','text':'Several turns are queued. Please let Robby catch up.'});return False
        await self.c.ws.send_json({'type':'asr_sentence','text':text,'audio_s':at,'queued':self.c.speaking,
            'asr':asr or {'model':self.asr.selected},
            'reason':'neural speech pause','speech_pause_ms':self.pause_ms,
            'observed_quiet_ms':round((self.mic_now-self.last_speech)*1000)})
        self.segment_floor=max(self.segment_floor,at)
        self.c.session.reset();self.reset_segment();return True
    async def advance(self):
        """ASR previews never submit; only a neural speech pause can flush."""
        self._maybe_probe()
    async def deliver(self):
        try:
            while True:
                item=await self.queue.get();text,audio,at,queued_at,cached=item[:5]
                admission=item[7] if len(item)>7 else self.admission_epoch
                if admission!=self.admission_epoch:continue
                asr=item[5] if len(item)>5 else {'model':'nemotron'}
                isolation=getattr(self.c,'input_isolation',None)
                if isolation and 'input_start_s' in asr and isolation.duplicate(asr['input_start_s'],asr['input_end_s'],asr.get('input_source','normal')):continue
                identity_audio=audio
                if isolation and isolation.selected!='off' and asr.get('input_source')!='raw_isolation_wake' and 'input_start_s' in asr:
                    # Target-conditioned separation can make leaked TV sound
                    # more like its reference. It must never certify its own
                    # output identity. Compare the ORIGINAL aligned utterance.
                    identity_audio=self.identity_audio(asr['input_start_s'],asr['input_end_s'])
                    identity_audio=self.identity_continuation(text,asr,identity_audio)
                    from speaker_teacher import enrollment_reference,reference_key
                    # Only exact original PCM may reuse a computed vector. Old
                    # filtered embeddings and changed/superseded windows fail.
                    if not cached or cached.get('raw_key')!=reference_key(enrollment_reference(identity_audio)):cached=None
                start=time.perf_counter();embedding=None
                if cached and cached.get('raw_key'):
                    from speaker_teacher import enrollment_reference,reference_key
                    if cached['raw_key']!=reference_key(enrollment_reference(identity_audio)):cached=None
                if cached and cached.get('raw_key') and not cached['task'].done():
                    await asyncio.shield(cached['task'])
                if cached and cached['task'].done() and not cached['task'].cancelled():embedding=cached.get('embedding')
                prefetched=embedding is not None
                if embedding is None and len(identity_audio)>=10240:
                    try:
                        from speaker_teacher import get_cached_teacher,enrollment_reference
                        embedding=await asyncio.to_thread(lambda:get_cached_teacher().embed(enrollment_reference(identity_audio)))
                    except Exception:pass
                embedding_wait_ms=(time.perf_counter()-start)*1000
                if admission!=self.admission_epoch:continue
                lookup_start=time.perf_counter()
                # Go Buddy was acoustically recognized and its suffix was
                # confirmed by server ASR, then stripped from this transcript.
                # Passive speaker admission would discard that explicit request.
                buddy_control=asr.get('buddy_control') is True
                if isolation and not buddy_control and not isolation.admit(text,embedding):
                    if 'input_start_s' in asr:
                        self.rejected_identity_span=(asr['input_start_s'],asr['input_end_s'],self.admission_epoch)
                    await self.c.ws.send_json({'type':'ignored','source':'input_isolation','reason':'Unknown or uncertain voice. Say Hey Robby to join; registered voices remain available.'})
                    continue
                self.rejected_identity_span=None
                from speaker_turns import wake_intent
                # Admission is based on when speech began, not when an ASR or
                # GPU queue eventually completed. Late processing cannot steal
                # a follow-up that began within the ten-second window.
                started=queued_at-len(audio)/16000 if queued_at>0 else None
                reply_owner=(self.c.current_speaker or {}).get('speaker_id') if self.c.speaking else None
                wake_decision=self.wake.evaluate(text,embedding,self.memory.users,self.memory.threshold,at=started,reply_active=bool(reply_owner and reply_owner==self.wake.owner))
                if buddy_control:wake_decision={'accepted':True,'wake':True,'reason':'Explicit Go Buddy request'}
                known=isolation.match_known(embedding) if isolation and isolation.selected!='off' else None
                if known and not buddy_control and not self.wake.is_wake(text):
                    wake_decision={'accepted':True,'wake':False,'speaker_id':known,'reason':'Registered isolation voice; wake phrase not required again in this session'}
                fast=item[6] if len(item)>6 else None
                if (self.wake.enabled and not wake_decision['accepted'] and embedding is not None and len(audio)>=40000
                    and (self.wake.active(started) or reply_owner==self.wake.owner and reply_owner is not None)):
                    # A loud sound before speech can dominate the original
                    # energy-selected ECAPA window. Recheck bounded tail
                    # windows; do not train prototypes from this rescue.
                    try:
                        from speaker_teacher import get_cached_teacher
                        teacher=get_cached_teacher()
                        for seconds in (3.04,2.4,1.6):
                            if len(identity_audio)<round(seconds*16000):continue
                            tail=identity_audio[-round(seconds*16000):]
                            candidate=await asyncio.to_thread(teacher.embed,tail)
                            retry=self.wake.match(candidate,self.memory.users,self.memory.threshold,at=started,
                                require_active=not bool(reply_owner and reply_owner==self.wake.owner))
                            if retry['accepted']:
                                embedding=candidate;wake_decision={**retry,'wake':False,'provisional':True,'reason':'Speaker matched on a cleaner tail window'};break
                    except Exception:pass
                if (self.wake.enabled and not wake_decision['accepted'] and fast is not None
                    and (self.wake.active(started) or reply_owner==self.wake.owner and reply_owner is not None)):
                    # Only rescue a modest ECAPA dip when the independent fast
                    # speaker predictor strongly agrees with the wake owner.
                    # Neither this cue nor a demographic guess is a voice ID.
                    own=wake_decision.get('similarity',-1.);rival=wake_decision.get('rival_similarity',-1.)
                    refs=self.fast_anchors.get(self.wake.owner,[]);center=self.fast_center if self.fast_center is not None else 0.
                    score=max((float(unit(fast-center)@unit(v-center)) for v in refs),default=-1.)
                    if own>=.25 and own>=rival+.10 and score>=.85:
                        wake_decision={**wake_decision,'accepted':True,'speaker_id':self.wake.owner,'wake':False,
                            'provisional':True,'fast_similarity':round(score,4),'reason':'Same speaker supported by an independent fast voice cue'}
                if admission!=self.admission_epoch:continue
                if not wake_decision['accepted']:
                    await self.c.ws.send_json({'type':'ignored','source':'wake_mode',**wake_decision})
                    continue
                owner=self.focus.active(self.memory.users,self.c.speaking)
                claim=name_claim(text)
                correction=claim and owner and self.memory.users[owner]['name'].casefold()==claim.casefold()
                handover=not self.c.speaking and bool(wake_intent(text))
                from speaker_teacher import enrollment_reference
                # Identity and its level gate must describe the same audible
                # context. Long TV pre-roll otherwise dilutes the 80th-percentile
                # level and rejects an otherwise correctly matched short request.
                level=voice_level(enrollment_reference(identity_audio))
                detector=getattr(getattr(self.c,'environment',None),'detector',None)
                addressed=self.addressed.evaluate(text,embedding,self.memory.users,level,getattr(detector,'floor',None))
                if not addressed['accepted'] and not ((self.wake.enabled or buddy_control) and wake_decision['accepted']):
                    await self.c.ws.send_json({'type':'speaker_focus','operation':'turn',**addressed})
                    await self.c.ws.send_json({'type':'ignored',**addressed})
                    if getattr(self.c,'environment',None):self.c.environment.notice_background(audio,addressed,level)
                    continue
                decision=self.turn_decision(embedding,fast,level)
                if self.wake.enabled or buddy_control:
                    decision={**wake_decision,'accepted':True,'speaker_id':None if wake_decision['wake'] else wake_decision.get('speaker_id',self.wake.owner)}
                guest=None
                if self.permissions.candidate(embedding,fast,level,text):
                    guest=self.permissions.enroll(embedding,text,fast,level)
                    if guest:decision={'accepted':True,'speaker_id':guest['speaker_id'],'reason':'Explicitly invited guest'}
                initial_intro=claim and owner and not self.memory.users[owner]['named'] and self.focus.clock()-self.focus.seen<20.
                old_level=self.memory.users.get(owner,{}).get('level',0.)
                foreground_reclaim=owner and not self.memory.users[owner]['named'] and old_level>0 and level>old_level*2.5 and len(text.split())>=4 and embedding is not None
                if decision.get('quiet_background') or (not decision['accepted'] and not ((correction or initial_intro or foreground_reclaim) and embedding is not None) and not handover):
                    await self.c.ws.send_json({'type':'speaker_focus','operation':'turn',**decision})
                    await self.c.ws.send_json({'type':'ignored','source':'conversation_focus','reason':decision['reason']})
                    self.permissions.observe_background()
                    if getattr(self.c,'environment',None):
                        self.c.environment.background_voice(audio,decision,level,old_level)
                    continue
                preferred=decision.get('speaker_id',owner) if decision['accepted'] and not handover else None
                reference=self.memory.users.get(preferred,{}).get('level',0.)
                safe_update=(not decision.get('provisional') and decision.get('similarity',1.)>=.5 and len(audio)>=20480 and (not reference or level>=reference*.45))
                visual=getattr(self.c,'visual',None)
                view=visual.gate(max(0,at-len(audio)/16000),at) if visual else {'allowed':True}
                if not view.get('allowed',True):
                    await self.c.ws.send_json({'type':'ignored','source':'visual_filter',**view});continue
                if visual and visual.camera=='on' and visual.settings['faceIdEnabled'] and not visual.settings['ignoreOffscreenSpeakers']:
                    optional_view=visual.select(max(0,at-len(audio)/16000),at)
                    if optional_view.get('allowed'):view={**optional_view,'allowed':True}
                # Fresh, unambiguous optional Face ID can corroborate a weak
                # voice match, but never overrides an explicit name or strong rival.
                track=view.get('track_id');binding=visual.bindings.get(track) if visual and track else None
                if binding and visual.settings['faceIdEnabled'] and visual.corroborates(binding['speaker_id'],max(0,at-len(audio)/16000),at) and not claim and embedding is not None:
                    target=binding['speaker_id'];refs=self.memory.users.get(target,{}).get('vectors',[])
                    own=max((float(embedding@v) for v in refs),default=-1.)
                    rival=max((float(embedding@v) for key,u in self.memory.users.items() if key!=target for v in u['vectors']),default=-1.)
                    if own>=.18 and rival<max(.45,own+.15):preferred=target
                context=guest or self.memory.assign(embedding,text,preferred=preferred,adapt=bool(preferred and safe_update and decision.get('fast_similarity',1.)>=.35),force_new=bool(foreground_reclaim))
                if self.wake.enabled:
                    self.wake.accept(context['speaker_id'],embedding,at=queued_at if queued_at>0 else None)
                    await self.c.ws.send_json(self.settings())
                if visual and track:
                    await self.c.ws.send_json({'type':'visual_active','track_id':track,'confidence':view.get('confidence',0)})
                    if context.get('named') and visual.settings['faceIdEnabled']:
                        person=visual.bind(track,context)
                        if person:await self.c.ws.send_json({'type':'visual_person',**person})
                if (initial_intro or foreground_reclaim) and owner and context['speaker_id']!=owner:
                    self.focus.members.discard(owner)
                    if self.focus.primary==owner:self.focus.primary=context['speaker_id']
                self.focus.accept(context['speaker_id'])
                isolation=getattr(self.c,'input_isolation',None)
                if isolation and 'input_start_s' in asr:
                    isolation.remember(context,asr['input_start_s'],asr['input_end_s'],text,asr.get('input_source','normal'))
                if context['speaker_id'] in self.memory.users:
                    user=self.memory.users[context['speaker_id']]
                    if not user.get('level') and len(audio)>=16000:user['level']=level
                self.handover_until=0.;self.last_owned_at=at
                if owner!=self.focus.owner:self.focus_activity=None
                if fast is not None and context['speaker_id']!='unknown' and (context['speaker_id'] not in self.fast_anchors or owner is None or correction or safe_update):
                    refs=self.fast_anchors.setdefault(context['speaker_id'],[])
                    if len(refs)<8:refs.append(fast.copy())
                context['conversation_focus']=self.focus.state(self.memory.users,self.c.speaking)
                context['speaker_management']=self.permissions.context()
                lookup_ms=(time.perf_counter()-lookup_start)*1000;self.last_context=context
                await self.c.ws.send_json({**self.identity_state(),
                    'prediction':{'name':context['display_name'],'similarity':context.get('similarity')},
                    'storage':'Session RAM'})
                from stop_commands import is_stop_command
                if self.c.speaking and is_stop_command(text):
                    self.propose_barge({'yield_prob':1.,'onset_s':0.,'source':'open_sentence_stop','stop_text':text},round(at*self.c.ears.sr));continue
                while (self.c.speaking or self.c.halting) and not self.closed:await asyncio.sleep(.02)
                if self.closed:return
                if admission!=self.admission_epoch:continue
                from voice_captioning import completed_hint
                delivery=completed_hint(item[8] if len(item)>8 else None,self.captions_enabled)
                impressions=bool(getattr(getattr(self.c,'environment',None),'impressions',True))
                if delivery.get('voice_impression_only') and not impressions:delivery={'status':'settings_changed'}
                if self.closed or admission!=self.admission_epoch:continue
                if delivery.get('status')=='available':context={**context,'voice_delivery':delivery}
                from social_profiles import observe,describe as profile_description
                user=self.memory.users.get(context['speaker_id'])
                if user is not None:
                    if not context.get('identity_uncertain'):observe(user,delivery,impressions)
                    context['social_profile']=profile_description(user,impressions)
                context['known_people']=[{'name':u['name'],'voice_variants':len(u['vectors'])} for u in self.memory.users.values() if u['named']][:8]
                await self.c.ws.send_json(self.identity_state())
                await self.c.ws.send_json({'type':'voice_caption',**delivery})
                self.c.current_speaker=context
                self.c.pending_input_timing={'kind':'voice','asr':asr,
                    'voice_caption_ms':delivery.get('request_ms'),'voice_caption_status':delivery['status'],
                    'speaker_assignment_ms':round(embedding_wait_ms+lookup_ms,3),
                    'speaker_prefetch_compute_ms':round(cached['compute_ms'],2) if prefetched else None,
                    'speaker_prefetch_used':prefetched,'sentence_queue_ms':round((time.perf_counter()-queued_at)*1000,2)}
                await self.c.ws.send_json({'type':'endpoint','transcript':text,'speaker_id':context['speaker_id'],
                    'asr':asr,
                    'speaker_name':context['display_name'],'by':'asr_complete_sentence','timing':{
                        'speaker_assignment_ms':round(embedding_wait_ms+lookup_ms,3),
                        'speaker_embedding_wait_ms':round(embedding_wait_ms,3),'speaker_lookup_ms':round(lookup_ms,3),
                        'speaker_prefetch_used':prefetched,'speaker_prefetch_compute_ms':round(cached['compute_ms'],2) if prefetched else None,
                        'sentence_queue_ms':round((time.perf_counter()-queued_at)*1000,2),'sentence_audio_s':at}})
                await self.c._send_turn(text)
        except asyncio.CancelledError:pass
