import json
from agent_runner import RLAgent, ConversationEnv, run_agent_on_scenario

with open('test_scenarios.json') as f:
    scenarios = json.load(f)

agent = RLAgent(model_path='trained_agent.pt')
result = run_agent_on_scenario(agent, scenarios[0])

print('Actions:', result['actions_taken'])
print('Success:', result['success'])
print('Reward:', result['total_reward'])
