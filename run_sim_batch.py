"""Headless self-play benchmark: heuristic policy vs. the random baseline.

Usage:
    python run_sim_batch.py [num_games]

Prints win/loss/draw counts to give a concrete before/after comparison
whenever cg/policy.py's heuristics change.
"""

import sys
from collections import Counter

from kaggle_environments import make

from cg.api import Observation, to_observation_class
from cg.policy import choose_action, random_action
from main import read_deck_csv


def heuristic_agent(obs_dict: dict) -> list[int]:
    obs: Observation = to_observation_class(obs_dict)
    if obs.select is None:
        return read_deck_csv()
    return choose_action(obs)


def random_agent(obs_dict: dict) -> list[int]:
    obs: Observation = to_observation_class(obs_dict)
    if obs.select is None:
        return read_deck_csv()
    return random_action(obs)


def main() -> None:
    num_games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    deck = read_deck_csv()

    results = Counter()  # "heuristic", "random", "draw"
    for i in range(num_games):
        # Alternate which player index the heuristic agent plays as, so a
        # first-player-advantage in the engine can't bias the win rate.
        if i % 2 == 0:
            agents = [heuristic_agent, random_agent]
            heuristic_reward_index = 0
        else:
            agents = [random_agent, heuristic_agent]
            heuristic_reward_index = 1

        env = make("cabt", configuration={"decks": [deck, deck]}, debug=False)
        env.run(agents)

        heuristic_reward = env.state[heuristic_reward_index]["reward"]
        if heuristic_reward is None or heuristic_reward == 0:
            results["draw"] += 1
        elif heuristic_reward > 0:
            results["heuristic"] += 1
        else:
            results["random"] += 1

        print(f"game {i + 1}/{num_games}: {dict(results)}")

    print()
    print(f"Final over {num_games} games: {dict(results)}")
    win_rate = results["heuristic"] / num_games
    print(f"Heuristic agent win rate: {win_rate:.1%}")


if __name__ == "__main__":
    main()
