"""Contract tests for opt-in personality and fallible identity evidence."""
import base64,io,wave
from companion import instructions,observation,references,settings
from gemini_live import setup

def test_persona_switch_and_bond():
    assert not instructions(settings({}))
    assert 'young robot' in instructions(settings({'adopt':True}))
    assert 'declined' in instructions(settings({'adopt':True,'bond':'declined'}))
    assert 'registered speaker' not in instructions(settings({'adopt':True}))
    assert settings({'adopt':'true','profiles':'on'})['adopt'] is False

def test_registration_and_speaker():
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setparams((1,2,16000,0,'NONE',''));w.writeframes(bytes(160000))
    clip=base64.b64encode(f.getvalue()).decode()
    assert len(references([{'name':'Lou','wav':clip},{'name':'A\n<script>','wav':clip}]))==2
    assert references([{'name':'Lou','wav':clip[6:]}])==[]
    assert observation({'status':'uncertain','name':'Lou'})['name'] is None
    assert observation({'status':'known','name':'Lou'})['name']=='Lou'

def test_profile_tool_only_with_switch():
    def tools(cfg):
        return {r['name'] for r in setup(False,companion_settings=cfg)['setup']['tools'][0]['functionDeclarations']}
    assert 'offer_speaker_profile' not in tools({'adopt':True})
    assert 'offer_speaker_profile' in tools({'profiles':True})

def test_wiki_quota_leaves_voice_session_usable(tmp_path,monkeypatch):
    import asyncio
    from mobile_memory import MobileMemory
    events=[]
    async def send(value):events.append(value)
    async def experiment():
        monkeypatch.setenv('ROBO_MEMORY_MAX_WORKSPACES','0')
        mem=MobileMemory(send,'live','unused',tmp_path)
        await mem.open({'capability':'ba'*32,'enabled':True})
        await mem.complete('Ich bin Zoe.','Hallo Zoe!')
        assert events[-1]['state']=='error'
    asyncio.run(experiment())
