from kaggle_environments import make
# Import the agent function directly from the official main.py template
from main import agent

# 1. Parse the starter 60 card IDs out of the deck profile
with open("deck.csv") as f:
    deck = [int(line) for line in f.readlines() if line.strip()]

print(f"Loaded deck profile with {len(deck)} cards.")
print("Starting cabt simulation battle loop...")

# 2. Initialize the cabt environment pitting the agent against itself
env = make("cabt", configuration={"decks": [deck, deck]}, debug=True)
env.run([agent, agent])

print("Simulation finished successfully!")

# 3. Export the graphical state file
with open("result.html", "w") as f:
    f.write(env.render(mode="html"))

print("Match visual rendering saved to result.html.")
