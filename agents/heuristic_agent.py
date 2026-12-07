import asyncio
import argparse
from agents.base_agent import BaseAgent


class HeuristicAgent(BaseAgent):

    def __init__(self, danger_distance=1.5,
                 danger_height=3.0,
                 shoot_distance=0.5,
                 server_uri="ws://localhost:8765/ws"):

        super().__init__(server_uri=server_uri)

        # Agent parameters
        self.danger_distance = danger_distance
        self.danger_height = danger_height
        self.shoot_distance = shoot_distance

    async def deliberate(self):

        # Check if the game is running
        if not self.current_state or self.current_state.get("game_over"):
            return None

        # Get game state
        player_x = self.current_state["player_x"]
        player_y = self.current_state["player_y"]
        aliens = self.current_state["aliens"]
        valid_actions = self.current_state["valid_actions"]

        # Define actions
        west = {"action": "move", "direction": "WEST"}
        east = {"action": "move", "direction": "EAST"}
        shoot = {"action": "shoot"}

        # Detect dangerous aliens
        for alien in aliens:

            distance_x = abs(alien["x"] - player_x)
            distance_y = alien["y"] - player_y

            if alien["is_diving"]:

                if (distance_x < self.danger_distance
                        and 0 <= distance_y < self.danger_height):

                    # Move away from the alien
                    if alien["x"] <= player_x:

                        if east in valid_actions:
                            return east

                        if west in valid_actions:
                            return west

                    else:

                        if west in valid_actions:
                            return west

                        if east in valid_actions:
                            return east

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
        if distance < self.shoot_distance:

            if shoot in valid_actions:
                return shoot

        # Move towards the alien
        elif alien_x < player_x:

            if west in valid_actions:
                return west

        else:

            if east in valid_actions:
                return east

        return None


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--danger-distance", type=float, default=1.5)
    parser.add_argument("--danger-height", type=float, default=3.0)
    parser.add_argument("--shoot-distance", type=float, default=0.5)
    parser.add_argument("--uri", default="ws://localhost:8765/ws")

    args = parser.parse_args()

    agent = HeuristicAgent(
        danger_distance=args.danger_distance,
        danger_height=args.danger_height,
        shoot_distance=args.shoot_distance,
        server_uri=args.uri
    )

    asyncio.run(agent.run())