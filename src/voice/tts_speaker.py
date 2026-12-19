"""Non-blocking offline text-to-speech for the GUI.

Windows uses a fresh ``System.Speech.Synthesis.SpeechSynthesizer`` in a short-
lived PowerShell process per utterance. This avoids reusing a SAPI5 COM engine
across repeated ``pyttsx3.runAndWait()`` calls. Other platforms use pyttsx3 or
their native offline speech command. All synthesis runs on one queue worker,
never on the Tkinter thread.
"""
import base64
from collections import deque
from dataclasses import dataclass, field
import math
import queue
import shutil
import subprocess
import sys
import threading
import time

THERMAL_REQUEST_MAX_AGE_SECONDS = 30.0


@dataclass(frozen=True)
class _SpeechRequest:
    text: str
    kind: str = "command"
    created_at: float = field(default_factory=time.monotonic)


def _stop_process(process) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=1.0)
    except Exception:
        try:
            process.kill()
            process.wait(timeout=1.0)
        except Exception:
            pass


def _powershell_speak(text: str, rate: int = 175, *, cancel_event=None,
                      process_callback=None) -> bool:
    """Speak one utterance with a new offline Windows SAPI synthesizer."""
    executable = shutil.which("powershell.exe") or shutil.which("powershell")
    if executable is None:
        raise FileNotFoundError("Windows PowerShell was not found")

    # Keep arbitrary spoken text out of PowerShell source to avoid quoting or
    # command-injection issues. PowerShell's EncodedCommand uses UTF-16LE.
    payload = base64.b64encode(str(text).encode("utf-8")).decode("ascii")
    sapi_rate = max(-10, min(10, int(round((int(rate) - 180) / 15))))
    script = (
        "$ErrorActionPreference = 'Stop'; "
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "try { "
        f"$synth.Rate = {sapi_rate}; "
        f"$text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{payload}')); "
        "$synth.Speak($text) "
        "} finally { $synth.Dispose() }"
    )
    encoded_script = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    process = subprocess.Popen(
        [executable, "-NoLogo", "-NoProfile", "-NonInteractive",
         "-EncodedCommand", encoded_script],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if process_callback is not None:
        process_callback(process)
    timeout = max(30, min(120, int(math.ceil(len(str(text)) / 8)) + 15))
    deadline = time.monotonic() + timeout
    try:
        while process.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _stop_process(process)
                return False
            if time.monotonic() >= deadline:
                _stop_process(process)
                raise subprocess.TimeoutExpired(process.args, timeout)
            time.sleep(0.05)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args)
        return True
    finally:
        if process_callback is not None:
            process_callback(None)


def _native_speak(text: str, *, cancel_event=None, process_callback=None) -> bool:
    """Fallback when pyttsx3 is not installed (macOS/Linux)."""
    if sys.platform == "darwin":
        args = ["say", text]
    elif shutil.which("espeak"):
        args = ["espeak", text]
    else:
        raise RuntimeError("no native speech command is available")
    process = subprocess.Popen(args)
    if process_callback is not None:
        process_callback(process)
    deadline = time.monotonic() + 30
    try:
        while process.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _stop_process(process)
                return False
            if time.monotonic() >= deadline:
                _stop_process(process)
                raise subprocess.TimeoutExpired(args, 30)
            time.sleep(0.05)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)
        return True
    finally:
        if process_callback is not None:
            process_callback(None)


class Speaker:
    def __init__(self, rate: int = 175, enabled: bool = True):
        self.q: queue.Queue[_SpeechRequest] = queue.Queue()
        self.enabled = enabled
        self.rate = rate
        self._last = {}
        self._state_lock = threading.RLock()
        self._all_suppressed = threading.Event()
        self._thermal_suppressed = threading.Event()
        self._active_request = None
        self._active_process = None
        self._active_engine = None
        self._windows_powershell = (
            (shutil.which("powershell.exe") or shutil.which("powershell"))
            if sys.platform.startswith("win") else None
        )
        self._worker_thread = threading.Thread(
            target=self._worker, name="ThermalGPU-TTS", daemon=True
        )
        self._worker_thread.start()

    def _worker(self):
        engine = None
        if sys.platform.startswith("win"):
            # Prefer process-isolated SAPI on Windows. Each child owns and
            # disposes its COM synthesizer, so a stale engine loop cannot mute
            # subsequent utterances.
            if self._windows_powershell is None:
                print("[TTS] PowerShell not found; using fresh pyttsx3 instances")
        else:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
            except Exception as exc:
                print(f"[TTS] pyttsx3 unavailable: {exc}")

        while True:
            request = self.q.get()
            try:
                with self._state_lock:
                    self._active_request = request
                    self._active_process = None
                    self._active_engine = None
                    suppressed = self._all_suppressed.is_set() or (
                        request.kind == "thermal" and self._thermal_suppressed.is_set()
                    )
                    enabled = self.enabled
                stale_thermal = (
                    request.kind == "thermal"
                    and time.monotonic() - request.created_at > THERMAL_REQUEST_MAX_AGE_SECONDS
                )
                if not enabled or suppressed or stale_thermal:
                    continue
                print(f"[SPEAK] {request.text}")
                cancel_event = (self._thermal_suppressed
                                if request.kind == "thermal" else self._all_suppressed)
                if sys.platform.startswith("win"):
                    if self._windows_powershell is not None:
                        _powershell_speak(
                            request.text, self.rate,
                            cancel_event=cancel_event,
                            process_callback=self._set_active_process,
                        )
                    else:
                        self._speak_fresh_pyttsx3(request.text)
                elif engine is not None:
                    self._set_active_engine(engine)
                    try:
                        engine.say(request.text)
                        engine.runAndWait()
                    finally:
                        self._set_active_engine(None)
                else:
                    _native_speak(
                        request.text, cancel_event=cancel_event,
                        process_callback=self._set_active_process,
                    )
            except Exception as exc:
                print(f"[TTS ERROR] {type(exc).__name__}: {exc}")
            finally:
                with self._state_lock:
                    self._active_request = None
                    self._active_process = None
                    self._active_engine = None
                self.q.task_done()

    def _set_active_process(self, process) -> None:
        with self._state_lock:
            self._active_process = process

    def _set_active_engine(self, engine) -> None:
        with self._state_lock:
            self._active_engine = engine

    def _discard_pending(self, *, kind: str | None = None) -> int:
        """Remove queued speech safely while preserving Queue task accounting."""
        removed = 0
        with self.q.mutex:
            retained = deque()
            while self.q.queue:
                request = self.q.queue.popleft()
                if kind is None or request.kind == kind:
                    removed += 1
                else:
                    retained.append(request)
            self.q.queue.extend(retained)
            self.q.unfinished_tasks -= removed
            if self.q.unfinished_tasks == 0:
                self.q.all_tasks_done.notify_all()
            if removed:
                self.q.not_full.notify_all()
        return removed

    def suspend_for_listening(self) -> None:
        """Silence active output and flush queued speech during microphone capture."""
        self._all_suppressed.set()
        self._thermal_suppressed.set()
        self._discard_pending()
        with self._state_lock:
            process = self._active_process
            engine = self._active_engine if self._active_request is not None else None
        if process is not None:
            _stop_process(process)
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass

    def resume_after_listening(self) -> None:
        """Allow speech again after recording/classification has completed."""
        self._thermal_suppressed.clear()
        self._all_suppressed.clear()

    def _speak_fresh_pyttsx3(self, text: str) -> None:
        """Fallback for Windows installs without PowerShell; don't reuse SAPI."""
        import pyttsx3
        engine = pyttsx3.init()
        try:
            engine.setProperty("rate", self.rate)
            self._set_active_engine(engine)
            engine.say(text)
            engine.runAndWait()
        finally:
            self._set_active_engine(None)
            engine.stop()

    def say(self, text, urgent: bool = False, key=None, cooldown: float = 0):
        """Queue speech; ``key`` + ``cooldown`` can suppress repeated alerts."""
        now = time.time()
        with self._state_lock:
            if self._all_suppressed.is_set():
                return False
            if key and now - self._last.get(key, 0) < cooldown:
                return False
            if key:
                self._last[key] = now
        if urgent:
            self._discard_pending()
        self.q.put(_SpeechRequest(str(text), "command"))
        return True

    def say_thermal(self, text: str) -> bool:
        """Queue one replaceable background thermal warning, unless suppressed."""
        with self._state_lock:
            if self._all_suppressed.is_set() or self._thermal_suppressed.is_set():
                return False
            # Keep just the newest pending thermal summary; ordinary command
            # feedback remains a separate request and is never replaced here.
            self._discard_pending(kind="thermal")
            self.q.put(_SpeechRequest(str(text), "thermal"))
            return True
