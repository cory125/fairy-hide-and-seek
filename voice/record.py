"""Records every line in lines.json with Kokoro's British voice Emma, into one MP3 plus a cut list."""
import difflib, json, re
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
from faster_whisper import WhisperModel

SR = 24000


def tidy(a, hard=False):
    """Cut the faint extra 'uh' the voice sometimes adds after the last word; hissy endings (s, k) are kept."""
    h = 480
    e = np.array([np.sqrt((a[i:i + h] ** 2).mean()) for i in range(0, len(a) - h, h)])
    for m in range(len(e) - 3, max(2, len(e) - 24), -1):
        tail = e[m + 1:]
        if e[m] <= e[m - 1] and e[m] < 0.8 * tail.max() and 0.008 < tail.max() < 0.4 * e.max():
            seg = a[(m + 1) * h:]
            f = np.abs(np.fft.rfft(seg)) ** 2
            if not hard and (f * np.fft.rfftfreq(len(seg), 1 / SR)).sum() / f.sum() > 2200:
                return a
            n = int(0.07 * SR)
            a = a[:m * h + n].copy()
            a[-n:] *= np.linspace(1, 0, n, dtype=np.float32) ** 1.5
            return np.pad(a, (0, 1200))
    return a


k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
ear = WhisperModel("small.en", device="cpu", compute_type="int8")
lines = json.load(open("voice/lines.json"))
num = dict(zip("one two three four five six seven eight nine ten twelve".split(), "1 2 3 4 5 6 7 8 9 10 12".split()))


def words(x):
    return " ".join(num.get(w, w) for w in re.sub(r"[^a-z0-9 ]", "", x.lower().replace("ooh", "oh")).split())


def take(t, speed, trim):
    a, sr = k.create(t, voice="bf_emma", speed=speed, lang="en-gb")
    assert sr == SR
    a = np.asarray(a, np.float32).squeeze()
    loud = np.flatnonzero(np.abs(a) > 0.01)
    a = a[max(0, loud[0] - 1200): loud[-1] + 3600].copy()
    a *= min(0.9 / np.abs(a).max(), 0.09 / max(1e-6, np.sqrt((a ** 2).mean())))
    f = np.linspace(0, 1, 240, dtype=np.float32); a[:240] *= f; a[-240:] *= f[::-1]
    return tidy(a, trim == "hard") if trim else a


def listen(a):
    a16 = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a).astype(np.float32)
    return " ".join(s.text for s in ear.transcribe(np.pad(a16, (4000, 16000)), language="en", beam_size=5)[0]).strip()


reel, cuts, pos, report = [np.zeros(SR // 4, np.float32)], {}, SR // 4, []
for t in lines:
    best = None
    for speed in (0.9, 0.94, 0.87, 0.98):
        for trim in (True, False, "hard"):
            a = take(t, speed, trim); heard = listen(a)
            score = difflib.SequenceMatcher(None, words(t), words(heard)).ratio()
            if best is None or score > best[0]:
                best = (score, a, heard, speed)
            if score == 1:
                break
        if best[0] == 1:
            break
    score, a, heard, speed = best
    cuts[t] = [round(pos / SR, 3), round(len(a) / SR, 3)]
    gap = np.zeros(SR // 5, np.float32)
    reel += [a, gap]; pos += len(a) + len(gap)
    report.append(f"{'ok ' if score == 1 else '?? '} {cuts[t][1]:5.2f}s x{speed}  {t}  ->  {heard}")
sf.write("voice/emma.mp3", np.concatenate(reel), SR, format="MP3", subtype="MPEG_LAYER_III")
json.dump(cuts, open("voice/emma.json", "w"), separators=(",", ":"))
open("voice/check.txt", "w").write("\n".join(report) + "\n")
