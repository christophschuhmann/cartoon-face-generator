"""Offline regression tests for mobile streaming and archival of conversation history."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from knowledge_memory import MemoryStore
from mobile_voice import ProviderError,sentences

async def pieces(*items):
    for item in items:yield item

class MobileTests(unittest.IsolatedAsyncioTestCase):
    async def test_sentence_threshold_and_short_tail(self):
        chunks=pieces('{"text":"Ja."}\n{"te','xt":"Das habe ich mir gut gemerkt."}\n','{"text":"Ganz sicher."}')
        batches=[b async for b in sentences(chunks)]
        self.assertEqual([[r['text'] for r in b] for b in batches],[['Ja.','Das habe ich mir gut gemerkt.'],['Ganz sicher.']])

    async def test_incomplete_json_is_audible_error_not_silent_success(self):
        with self.assertRaises(ProviderError):
            _=[b async for b in sentences(pieces('{"text":"unfertig'))]

    def test_compression_preserves_new_turns_and_reset_wins(self):
        with tempfile.TemporaryDirectory() as root:
            s=MemoryStore('af'*32,root)
            one=[{'role':'user','content':'I like tea.'},{'role':'assistant','content':'Which tea?'}]
            newer=[{'role':'user','content':'Green.'}]
            s.append_exchange(one,10000,0);s.append_exchange(newer,10000,0)
            self.assertTrue(s.compress_prefix(0,one,'Likes tea.'))
            self.assertEqual(s.snapshot()[0]['history'],newer)
            s.reset()
            self.assertFalse(s.compress_prefix(0,newer,'Stale.'))
            self.assertNotIn('mobile_summary',s.snapshot()[0])

    def test_mobile_character_and_live_tools(self):
        from gemini_live import setup
        from mobile_character import CHARACTER
        from mobile_voice import DIRECTION
        self.assertIn(CHARACTER, DIRECTION)
        for mode in (False, True):
            mobile=setup(mode,True,mobile=True)['setup']
            self.assertIn(CHARACTER, mobile['systemInstruction']['parts'][0]['text'])
            self.assertIn('recall_my_actions',str(mobile['tools']))
        self.assertNotIn('recall_my_actions',str(setup(False)))

    def test_renderer_observations_are_typed_and_expire(self):
        from mobile_character import recent_actions
        now=86400500
        event={'kind':'spin','reason':'monologue','at':now}
        values=[event,dict(event,at=1),dict(event,kind=['spin']),dict(event,reason='fabricated'),dict(event,at=True),dict(event,at=now+8000)]
        self.assertEqual(recent_actions(values,now),[event])

    def test_motion_recall_is_separate_from_enacting_a_command(self):
        from mobile_character import asks_about_movement
        for text in ('Warum hast du dich gedreht?', 'Was hast du eben gemacht?', 'Why did you spin?'):
            self.assertTrue(asks_about_movement(text))
        for text in ('Dreh dich bitte im Kreis.', 'Mach einen Salto!', 'Why is the sky blue?'):
            self.assertFalse(asks_about_movement(text))

    def test_recall_in_the_storytellers_own_language(self):
        from mobile_memory import MobileMemory
        m=MobileMemory(None,'google','')
        m.session.config.update(knowledge_budget=1400,hops=1)
        rows={'01':{'id':'01','kind':'person','title':'Nora','summary':'sibling of Maren',
                    'detail':'repaired a canoe','triggers':['Nora'],'links':[],
                    'facts':{'activity':{'evidence':'Nora hat unser Kanu repariert.'}}}}
        hits=m.recall(rows,'Wer hat das Kanu repariert?')
        self.assertEqual(hits[0]['title'],'Nora')
        self.assertIn('Kanu',hits[0]['summary'])
