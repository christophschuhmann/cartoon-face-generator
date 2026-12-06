"""Numerically compare the JS acoustic frontend with WeSpeaker's official Kaldi frontend."""
import subprocess
from pathlib import Path
import numpy as np
import torch
from torchaudio.compliance import kaldi

root = Path(__file__).resolve().parents[2]
rng = np.random.default_rng(42)
wav = rng.standard_normal(80000).astype('<f4') * .08
wav += .12*np.sin(2*np.pi*244*np.arange(len(wav))/16000)
script = """
 const fs = require('fs'), vm = require('vm');
 const fbank = vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8')+';speakerFbank');
 const bytes = fs.readFileSync(0);
 const audio = new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4);
 process.stdout.write(Buffer.from(fbank(audio).buffer));
"""
output = subprocess.check_output(['node','-e',script,str(root/'static/speaker-fbank.js')],input=wav.tobytes())
features = kaldi.fbank(torch.tensor(wav)[None,:]*32768,num_mel_bins=80,frame_length=25,frame_shift=10,
                       dither=0,sample_frequency=16000,window_type='hamming',use_energy=False)
expected = (features-features.mean(dim=0)).numpy()
actual = np.frombuffer(output,dtype=np.float32).reshape(expected.shape)
delta = abs(actual-expected)
print(f'{len(expected)} frames × 80 features, max absolute error {delta.max():.6f}, mean {delta.mean():.7f}')
np.testing.assert_allclose(actual,expected,rtol=0,atol=.002)
