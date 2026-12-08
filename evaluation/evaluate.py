import asyncio
import inspect
from typing import Any, Dict, Tuple

from server.logic import SpaceInvaders
from agents.heuristic_agent import HeuristicAgent
from agents.simple_agent import SimpleAgent
from agents.dummy_agent import DummyAgent

# Reuse a single event loop to avoid overhead across thousands of frames
_LOOP = asyncio.new_event_loop()


def _get_action(agent: Any, state: Dict[str, Any]) -> Dict[str, Any] | None:
    """Sets the agent's current state and invokes deliberate() (sync or async)."""
    agent.current_state = state
    if inspect.iscoroutinefunction(agent.deliberate):
        return _LOOP.run_until_complete(agent.deliberate())
    return agent.deliberate()


def _create_dummy_agent(agent_seed: int) -> DummyAgent:
    """Instantiates DummyAgent cleanly regardless of whether its __init__ accepts seed."""
    sig = inspect.signature(DummyAgent.__init__)
    if "seed" in sig.parameters:
        return DummyAgent(seed=agent_seed)
    return DummyAgent()


def run_episode(
    agent_type: str,
    game_seed: int,
    agent_seed: int = 42,
    params: Tuple[float, float, float] = (1.5, 3.0, 0.5),
    max_steps: int = 9000,  # 9000 steps at 30 FPS = 5 minutes of simulated gameplay
    fps: int = 30
) -> Dict[str, Any]:
    """
    Runs a single headless Space Invaders episode and returns performance metrics.
    Matches the exact server tick dynamics (dt = 1.0 / fps).
    """
    if agent_type == "random":
        agent = _create_dummy_agent(agent_seed)
    elif agent_type == "simple":
        agent = SimpleAgent()
    elif agent_type == "heuristic":
        agent = HeuristicAgent(
            danger_distance=float(params[0]),
            danger_height=float(params[1]),
            shoot_distance=float(params[2])
        )
    else:
        raise ValueError(f"Unknown agent_type: {agent_type}")

    game = SpaceInvaders(fps=fps, seed=game_seed)
    initial_lives = game.lives
    dt = 1.0 / float(fps)

    steps = 0
    truncated = False

    while not game.game_over and steps < max_steps:
        state = game.get_state()
        action_msg = _get_action(agent, state)

        if isinstance(action_msg, dict):
            act = action_msg.get("action")
            if act == "move":
                direction = action_msg.get("direction")
                if direction in ("WEST", "EAST"):
                    game.move_player(direction)
            elif act == "shoot":
                game.shoot_laser()

        game.update(dt)
        steps += 1

    if steps >= max_steps and not game.game_over:
        truncated = True

    waves_cleared = max(0, game.wave - 1)
    lives_lost = max(0, initial_lives - game.lives)

    return {
        "agent": agent_type,
        "game_seed": game_seed,
        "agent_seed": agent_seed if agent_type == "random" else None,
        "danger_distance": round(float(params[0]), 4) if agent_type == "heuristic" else None,
        "danger_height": round(float(params[1]), 4) if agent_type == "heuristic" else None,
        "shoot_distance": round(float(params[2]), 4) if agent_type == "heuristic" else None,
        "final_score": game.score,
        "waves_cleared": waves_cleared,
        "lives_lost": lives_lost,
        "steps": steps,
        "truncated": truncated
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    run_a = run_episode("heuristic", game_seed=1, params=(2.0, 4.0, 0.6))
    run_b = run_episode("heuristic", game_seed=1, params=(2.0, 4.0, 0.6))
    assert run_a == run_b, "Determinism check failed!"
    print(f"Determinism check passed in {time.time() - t0:.2f}s:", run_a)
