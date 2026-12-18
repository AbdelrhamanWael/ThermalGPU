"""ThermalGPU F6 entry point: 2D floorplan GUI + voice control.

Launches the official F1 ``ThermalGPUEnv`` with every registered agent
(F1 baselines, F2 tabular/ensembles, F4 trained HRL) and the voice command
interface. Voice recognition degrades gracefully to the on-screen buttons
when no microphone or model is available.

    python app.py
"""
from src.gui.agent_bridge import EnvBridge, build_agent_registry
from src.gui.floorplan_app import App


def main() -> None:
    env_bridge = EnvBridge()
    agents = build_agent_registry(env_bridge.env)
    App(bridge=env_bridge, agents=agents).mainloop()


if __name__ == "__main__":
    main()
