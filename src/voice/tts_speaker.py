"""Non-blocking offline text-to-speech (pyttsx3) running in a worker thread.

Falls back to the OS built-in speech engine (SAPI on Windows, ``say`` on macOS,
``espeak`` on Linux) when pyttsx3 is missing, and to plain stdout printing when
no speech backend exists at all -- the GUI keeps working either way.
"""
import queue
import threading


def _os_speak(text):
    """Fallback when pyttsx3 is not installed: use the OS's built-in voice."""
    import shutil
    import subprocess
    import sys
    if sys.platform.startswith("win"):
        safe = text.replace("'", "")
        cmd = ("Add-Type -AssemblyName System.Speech; "
               f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')")
        subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       creationflags=0x08000000, timeout=30)
    elif sys.platform == "darwin":
        subprocess.run(["say", text], timeout=30)
    elif shutil.which("espeak"):
        subprocess.run(["espeak", text], timeout=30)


class Speaker:
    def __init__(self, rate: int = 175, enabled: bool = True):
        self.q = queue.Queue()
        self.enabled = enabled
        self.rate = rate
        self._last = {}
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        engine = None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
        except Exception as e:                       # no TTS backend -> print only
            print(f"[TTS disabled: {e}]")
        while True:
            text = self.q.get()
            print(f"[SPEAK] {text}")
            if not self.enabled:
                continue
            try:
                if engine:
                    engine.say(text)
                    engine.runAndWait()
                else:
                    _os_speak(text)
            except Exception:
                pass

    def say(self, text, urgent: bool = False, key=None, cooldown: float = 0):
        """urgent clears pending speech. key+cooldown prevents spamming alerts."""
        import time
        now = time.time()
        if key and now - self._last.get(key, 0) < cooldown:
            return
        if key:
            self._last[key] = now
        if urgent:
            with self.q.mutex:
                self.q.queue.clear()
        self.q.put(text)
