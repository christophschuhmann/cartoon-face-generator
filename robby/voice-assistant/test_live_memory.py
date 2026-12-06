import secrets
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from knowledge_memory import MemoryStore
from live_memory import LiveMemory
from gemini_live import setup


class LiveMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        self.key = secrets.token_hex(32)
        self.cfg = dict(capability=self.key, enabled=True)
        self.mem = LiveMemory(AsyncMock(), self.root)
        await self.mem.open(self.cfg)

    async def test_off_does_not_read_or_enqueue(self):
        m = LiveMemory(AsyncMock(), self.root)
        await m.open(dict(self.cfg, enabled=False))
        await m.complete("private", "reply")
        self.assertEqual(await m.lookup("private"), [])
        with self.assertRaises(FileNotFoundError):
            MemoryStore(self.key, self.root, create=False)

    async def test_context_reset_preserves_wiki_and_fences_old_session(self):
        with patch.object(self.mem.session, "enqueue"):
            await self.mem.complete("Ich heiße Iris.", "Hallo.")
            store = self.mem.session.store
            store.update({"entries":[{"title":"Iris","kind":"person","triggers":["Iris"],"facts":[
                {"key":"name","value":"Iris","evidence":"Ich heiße Iris."}]}]}, "Ich heiße Iris.", 0)
            m = LiveMemory(AsyncMock(), self.root)
            self.assertIn("Iris",await m.open(self.cfg))
            self.assertTrue(await m.lookup("Iris"))
            store.clear_history()
            await self.mem.complete("late turn", "late completion")
            self.assertEqual(await self.mem.lookup("Iris"), [])
            fresh = LiveMemory(AsyncMock(), self.root)
            self.assertEqual(await fresh.open(self.cfg), "")
            self.assertTrue(await fresh.lookup("Iris"))
            store.reset()
            await self.mem.complete("stale", "stale")
            self.assertEqual(store.snapshot()[1], {})
            self.assertEqual(store.snapshot()[0]["history"], [])

    async def test_late_first_exchange_after_empty_workspace_reset(self):
        store = MemoryStore(self.key, self.root)
        store.clear_history()
        await self.mem.complete("stale first exchange", "answer")
        self.assertEqual(store.snapshot()[0]["history"], [])
        self.assertIsNone(self.mem.session.worker)

    async def test_gemini_setup_only_exposes_memory_when_enabled(self):
        self.assertNotIn("search_saved_memory", str(setup(False,False,"secret")))
        self.assertNotIn("secret", str(setup(False,False,"secret")))
        self.assertIn("previous exchange", str(setup(False,True,"previous exchange")))

if __name__ == "__main__":
    unittest.main()
