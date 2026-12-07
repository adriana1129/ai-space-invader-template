import asyncio
from agents.base_agent import BaseAgent


class SimpleAgent(BaseAgent):

    async def deliberate(self):

        # Check if the game is running
        if not self.current_state or self.current_state.get("game_over"):
            return None

        # Get game state
        player_x = self.current_state["player_x"]
        aliens = self.current_state["aliens"]
        valid_actions = self.current_state["valid_actions"]

        if not aliens:
            return None

        # Find the closest alien
        closest_alien = min(
            aliens,
            key=lambda alien: abs(alien["x"] - player_x)
        )

        alien_x = closest_alien["x"]
        distance = abs(alien_x - player_x)

        # Shoot if aligned
        if distance < 0.5:
            action = {"action": "shoot"}

        # Move left
        elif alien_x < player_x:
            action = {"action": "move", "direction": "WEST"}

        # Move right
        else:
            action = {"action": "move", "direction": "EAST"}

        # Check if the action is valid
        if action in valid_actions:
            return action

        return None


if __name__ == "__main__":
    asyncio.run(SimpleAgent().run())