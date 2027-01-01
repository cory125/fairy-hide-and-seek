"""Records every line in lines.json with Kokoro's British voice Emma, into one MP3 plus a cut list."""
import json, re
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
from faster_whisper import WhisperModel

SR = 24000
k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
ear = WhisperModel("base.en", device="cpu", compute_type="int8")
lines = json.load(open("voice/lines.json"))
reel, cuts, pos, report = [np.zeros(SR // 4, np.float32)], {}, SR // 4, []
for t in lines:
    a, sr = k.create(t, voice="bf_emma", speed=0.9, lang="en-gb")
    assert sr == SR
    a = np.asarray(a, np.float32).squeeze()
    loud = np.flatnonzero(np.abs(a) > 0.01)
    a = a[max(0, loud[0] - 1200): loud[-1] + 3600].copy()
    a *= min(0.9 / np.abs(a).max(), 0.09 / max(1e-6, np.sqrt((a ** 2).mean())))
    f = np.linspace(0, 1, 240, dtype=np.float32); a[:240] *= f; a[-240:] *= f[::-1]
    cuts[t] = [round(pos / SR, 3), round(len(a) / SR, 3)]
    gap = np.zeros(SR // 5, np.float32)
    reel += [a, gap]; pos += len(a) + len(gap)
    a16 = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a).astype(np.float32)
    heard = " ".join(s.text for s in ear.transcribe(np.pad(a16, 4000), language="en")[0]).strip()
    n = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower()).split()
    report.append(f"{'ok ' if n(t) == n(heard) else '?? '} {cuts[t][1]:5.2f}s  {t}  ->  {heard}")
sf.write("voice/emma.mp3", np.concatenate(reel), SR, format="MP3", subtype="MPEG_LAYER_III")
json.dump(cuts, open("voice/emma.json", "w"), separators=(",", ":"))
open("voice/check.txt", "w").write("\n".join(report) + "\n")
