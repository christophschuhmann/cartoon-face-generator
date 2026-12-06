"""Real, opt-in archive/recall test with synthetic text in a temporary workspace."""
import asyncio,tempfile,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gemini_live import KEY_FILE
from mobile_memory import MobileMemory,compress,estimated_tokens

async def main():
    key=KEY_FILE.read_text().strip()
    with tempfile.TemporaryDirectory() as root:
        async def notify(message):pass
        m=MobileMemory(notify,'google',key,root)
        config={'enabled':True,'capability':'ec'*32}
        await m.open(config)
        await m.complete('Ich heiße Maren. Meine Schwester heißt Nora. Unser Nachbar heißt Tom. Nora und Tom haben mit mir ein Kanu repariert.','Danke, Maren.')
        await m.session.close()
        s=m.session.store
        _,entries=s.snapshot()
        assert any('Maren' in hit['title'] for hit in await m.lookup('Maren')), 'Missing wiki recall'
        fresh=MobileMemory(notify,'google',key,root)
        await fresh.open(config)
        for name in ('Maren','Nora','Tom'):
            assert any(r['title']==name for r in await fresh.lookup(name)), 'Missing named person: '+name
        assert 'Kanu' in str(await fresh.lookup('Kanu'))
        turns=[]
        for i in range(120):
            turns.extend([{'role':'user','content':f'Für unsere Wanderung an Tag {i+1} packe ich grünen Tee, Wasser und Äpfel ein.'},
                          {'role':'assistant','content':'Ich merke mir die Getränke und die Äpfel. Wir gehen wie geplant am frühen Morgen los.'}])
        s.append_exchange(turns,50000,0)
        before=estimated_tokens(s.snapshot()[0]['history'])
        await compress(s,0,5000,'google',key)
        state,_=s.snapshot()
        assert state['mobile_summary'] and len(state['history'])<len(turns)
        fresh=MobileMemory(notify,'google',key,root)
        assert state['mobile_summary'] in await fresh.open(config)
        print('Wiki entries:',len(entries),'history estimated tokens:',before,'→',estimated_tokens(state['history']))
        s.reset()
        assert not await fresh.lookup('Maren')
        assert not await MobileMemory(notify,'google',key,root).open(config)

if __name__=='__main__':asyncio.run(main())
