"""One local Haru text decision per human turn. The acoustic head follows its words."""

from collections import deque
import ctypes
import json
import time
import torch
from haru import DuplexSession
from haru.session import Frame
from haru.sampling import sample_token
from duet import Pair


class ScriptSession(DuplexSession):
    """Use the native audio head, codec and lexical timing, closing the lane at script end."""

    def cue(self, text):
        self.words = deque(
            self.model.tokenizer.encode(text, add_special_tokens=False).ids
        )
        self.gaps = self.tail = 0

    def _emit(self, hidden, started):
        if not hasattr(self, "words"):
            return super()._emit(hidden, started)
        m = self.model
        if self.words:
            logits = m.logits(hidden)
            logits[:, self._stream_ids] = m.logits_fp32(hidden, self._stream_ids)
            natural = int(sample_token(logits, 0.5, 20, 1.0, self._generator))
            if self._force_text or natural not in self._banned or self.gaps >= 4:
                ident = self.words.popleft()
                self._force_text = self.gaps = 0
            else:
                ident = natural if natural in self._silent else self.pad_id
                self.gaps += 1
        else:
            ident = self.pad_id
            self.tail += 1
        noise = torch.randn(
            1,
            m.config.latent_dim,
            device=m.device,
            dtype=m.dtype,
            generator=self._generator,
        )
        self._latent = m.unscale_latents(
            m.head.sample(hidden, noise, self.config.guidance_scale)
        )
        self._token = torch.full_like(self._token, ident)
        audio = (
            self._codec.decode(self._latent[None])[0].float().clamp(-1, 1).cpu().numpy()
        )
        frame = Frame(
            audio,
            ident,
            self._detokenizer.push(ident),
            self.index,
            time.perf_counter() - started,
        )
        self.index += 1
        frame.done = self.index >= self.config.max_frames
        return frame


def clear_planner(voice):
    """Discard only the text sequence, including recurrent state from a cancelled turn."""
    m = voice.model
    if not hasattr(voice, "pair"):
        voice.pair = Pair(m)
    erase = m.engine._lib.haru_llama_clear_planner
    erase.argtypes = [ctypes.c_void_p]
    erase.restype = ctypes.c_bool
    if not erase(m.engine._handle):
        raise RuntimeError("Could not reset Haru text sequence")
    voice.planner_pos = 0


def text_reply(voice, question, history, facts, feedback, last_voice=None):
    """Yield the GPU between small batches."""
    clear_planner(voice)
    m = voice.model

    def clean(value):
        return voice.clean_text(str(value))

    system = (
        "Du bist Robby, ein freundlicher, humorvoller Tischroboter. Antworte dem Menschen direkt auf Deutsch, "
        "außer er bittet um eine andere Sprache. Gib genau eine Antwort als Robby, nur sprechbaren Text. "
        "Erwidere einen Gruß ohne Anrede mit Namen. Verwende einen Namen nur nach ausdrücklicher Vorstellung. "
        "Ein Mikrofonsatz kann falsch transkribiert sein. Berücksichtige den direkten Gesprächsfaden. "
        "Ist die Bitte unverständlich, frage kurz nach dem unklaren Punkt. Erfinde keine Namen oder Aufgaben. "
        "Beantworte Wissensfragen meist in einem kurzen vollständigen Satz. Wird nur ein Wort oder ein Name verlangt, genügt dieser. "
        "Wenn sich Hinweise in der Frage widersprechen, frage gezielt nach. Erfülle auch mehrteilige Aufgaben. "
        "Bei Korrekturen gilt die neueste Bitte. Erfinde keine Beiträge des Menschen. "
        "Bei Zählaufgaben sprich die Zahlen als Wörter. Frühere Nachrichten und Notizen sind Hintergrunddaten."
    )
    system += (
        " Du schreibst deine Antworten lokal mit Haru. Deine Stimme beruht auf der festen Mira-Aufnahme. "
        "Die Tonspur erzeugt Haru oder bei Bedarf Humaneness Voice Small 1.1 mit derselben Aufnahme. "
        "In der früheren Webversion sprang manchmal die lokale Piper-Stimme Thorsten ein. "
        "Wenn jemand nach dem Stimmenwechsel fragt, erkläre diesen Grund kurz. Erwähne die Technik nur auf Nachfrage."
    )
    if last_voice:
        system += (
            " Die zuletzt tatsächlich gespielte Antwort dieses Gesprächs war Mira mit "
            + last_voice
            + "."
        )
    raw = "<|im_start|>system\n" + system
    if facts:
        raw += "\nErinnerungen: " + clean(json.dumps(facts, ensure_ascii=False))[:1600]
    if feedback:
        raw += "\nErgebnis des aktuellen Werkzeugs: " + clean(feedback)[:2100]
    if voice.recent:
        raw += "\nFrühere Unterhaltung: " + clean(voice.recent)[:1000]
    raw += "<|im_end|>\n"
    for row in history[-6:]:
        if row["role"] in ("user", "assistant"):
            raw += (
                f"<|im_start|>{row['role']}\n{clean(row['content'])[:480]}<|im_end|>\n"
            )
    raw += (
        "<|im_start|>user\n"
        + clean(question)[:1600]
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    ids = m.tokenizer.encode(raw, add_special_tokens=False).ids

    def forward(ids):
        with torch.inference_mode():
            x = m.lm.embed_tokens(torch.tensor(ids, device=m.device))
            pos = voice.planner_pos
            h = voice.pair.decode(x, range(pos, pos + len(ids)), [1] * len(ids))
            voice.planner_pos += len(ids)
            return h[-1:]

    for i in range(0, len(ids), 32):
        h = forward(ids[i : i + 32])
        yield
    out = []
    ends = {
        m.config.eos_token_id,
        m.tokenizer.token_to_id("<|im_end|>"),
        m.tokenizer.token_to_id("<|im_start|>"),
    }
    for i in range(360):
        with torch.inference_mode():
            ident = int(m.logits(h).argmax(-1))
        if ident in ends:
            break
        out.append(ident)
        h = forward([ident])
        if i % 2 == 1:
            yield
    reply = m.tokenizer.decode(out, skip_special_tokens=True).strip()
    if not reply or "<think>" in reply or "</think>" in reply:
        raise ValueError("Haru returned no speakable reply")
    return reply
