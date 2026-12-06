"""Optional short lexical pickup. Haru still decides timing, acoustics, and all later words."""
from collections import deque
from contextlib import contextmanager
OPENINGS={
    'green-light': ('Eli the bank said yes we got the loan', 'Wait they said yes because I have news too'),
    'the-deposit': ('Eli where did our ten thousand dollars go', 'They gave me until noon what was I supposed to do'),
}
def cues_for(scene):
    key={'green-light-unanchored':'green-light','deposit-unanchored':'the-deposit'}.get(scene,scene)
    return OPENINGS.get(key,('', ''))
@contextmanager
def english_pickups(model,sessions,phrases):
    import haru.session as native
    import fused
    original=native.sample_token
    queues={s._generator:deque(model.tokenizer.encode(line,add_special_tokens=False).ids)
            for s,line in zip(sessions,phrases) if line}
    silence={model.config.pad_token_id,model.config.eop_token_id,model.config.eos_token_id}
    def timed_token(logits,temperature,top_k,top_p,generator):
        tok=original(logits,temperature,top_k,top_p,generator)
        q=queues.get(generator)
        if q and tok.item() not in silence:tok.fill_(q.popleft())
        return tok
    native.sample_token=fused.sample_token=timed_token
    try:yield
    finally:native.sample_token=fused.sample_token=original
