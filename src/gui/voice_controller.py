"""Maps the six recognised voice commands onto the GUI / env bridge.

Commands (see ``src.voice.mfcc_extractor.COMMANDS``):

    cool   -> max cooling for OVERRIDE_STEPS steps
    eco    -> lowest cooling level for OVERRIDE_STEPS steps
    boost  -> max cooling for OVERRIDE_STEPS steps
    hold   -> pause / resume the simulation
    status -> speak a short cluster status report
    reset  -> reset the episode

The controller talks to the app through a small surface: ``app.bridge``
(an ``EnvBridge``), ``app.snap`` (the latest snapshot dict),
``app.speak``/``app.log`` and ``app.toggle_pause``/``app.reset_episode``.
"""

STATUS_TEMPLATE = ("Step {step}. Hottest rack is {hot_rack} at {hot_t:.0f} degrees. "
                   "{n_throttled} racks throttling. {queue} jobs queued. "
                   "Cooling override: {cool}.")

HELP = {
    "cool":   "Max cooling on all racks for a short burst",
    "eco":    "Switch HVAC to the lowest cooling level (save energy)",
    "boost":  "Max Emergency Cooling on all racks",
    "hold":   "Pause / resume the simulation",
    "status": "Speak a short cluster status report",
    "reset":  "Reset the episode",
}


class VoiceController:
    OVERRIDE_STEPS = 20           # a voice cooling override lasts this many steps

    def __init__(self, app):
        self.app = app

    def _override(self, level_index: int):
        n_levels = len(self.app.bridge.env.cfg.cooling_levels)
        idx = max(0, min(int(level_index), n_levels - 1))
        self.app.bridge.start_cooling_override(idx, steps=self.OVERRIDE_STEPS)
        # The override is applied on the next simulation step. Refresh the
        # view now so the pending level is visible even while the sim is paused.
        refresh = getattr(self.app, "refresh_view", None)
        if callable(refresh):
            refresh()

    def handle(self, cmd: str) -> None:
        app = self.app
        bridge = app.bridge
        snap = app.snap
        n_levels = len(bridge.env.cfg.cooling_levels)

        if cmd == "cool":
            self._override(n_levels - 1)
            app.speak("Maximum cooling engaged", urgent=True)
        elif cmd == "eco":
            self._override(0)
            app.speak("Eco cooling enabled", urgent=True)
        elif cmd == "boost":
            self._override(n_levels - 1)
            app.speak("Emergency cooling engaged", urgent=True)
        elif cmd == "hold":
            app.toggle_pause()
            app.speak("Simulation paused" if not app.running else "Simulation resumed",
                      urgent=True)
        elif cmd == "status":
            t = snap["rack_temps"]
            hot = max(range(len(t)), key=lambda r: t[r])
            n_throttled = sum(
                any(g.throttled for g in rack.gpus)
                for rack in bridge.env.dc.racks
            )
            app.speak(STATUS_TEMPLATE.format(
                step=snap["step"], hot_rack=hot, hot_t=t[hot],
                n_throttled=n_throttled,
                queue=snap["queue_len"],
                cool=("none" if snap.get("cooling_override") is None
                      else snap["cooling_levels_cfg"][snap["cooling_override"]])),
                urgent=True)
        elif cmd == "reset":
            app.reset_episode()
            app.speak("Episode reset", urgent=True)
        else:
            app.log(f"Unknown voice command ignored: {cmd}")
            return
        app.log(f"Voice command executed: {cmd.upper()}")
