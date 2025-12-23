import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.base_env import ActionTuple
from torch.utils.tensorboard import SummaryWriter

OBS_SIZE = 6
ACTION_SIZE = 2
HIDDEN_SIZE = 256
LR_POLICY = 0.0003
LR_Q = 0.0003
GAMMA = 0.99
CLIP_EPS = 0.2
UPDATE_EPOCHS = 4
TRAJECTORY_LENGTH = 3072
MAX_EPISODES = 3000
BATCH_SIZE = 64
TARGET_UPDATE_FREQUENCY = 500

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class HybridPPOQNet(nn.Module):
    def __init__(self, obs_size, action_size, hidden_size=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        self.policy_logits = nn.Linear(hidden_size, action_size)
        self.q_values = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = self.shared(x)
        return self.policy_logits(x), self.q_values(x)

def select_action(policy_logits):
    probs = torch.softmax(policy_logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    return action.item(), dist.log_prob(action)

def compute_advantages(rewards, dones, q_values, gamma=GAMMA):
    advantages = []
    gae = 0.0
    q_vals = q_values.detach().cpu().numpy()
    rewards_np = rewards.detach().cpu().numpy() if isinstance(rewards, torch.Tensor) else np.array(rewards)
    dones_np = dones.detach().cpu().numpy() if isinstance(dones, torch.Tensor) else np.array(dones)
    
    for t in reversed(range(len(rewards))):
        v_t = np.max(q_vals[t])
        if dones_np[t]:
            next_v = 0.0
        elif t == len(rewards) - 1:
            next_v = v_t
        else:
            next_v = np.max(q_vals[t + 1])
        
        delta = rewards_np[t] + gamma * next_v - v_t
        gae = delta + gamma * gae
        advantages.insert(0, gae)
    
    advantages_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)
    advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)
    return advantages_tensor

print("Step 1: Creating engine configuration channel...")
engine_channel = EngineConfigurationChannel()
engine_channel.set_configuration_parameters(
    time_scale=25.0,
    target_frame_rate=-1
)
print("Step 2: Attempting to connect to Unity on port 5004...")
print("(Make sure Unity Editor is in Play mode!)")

try:
    env = UnityEnvironment(file_name=None, side_channels=[engine_channel], base_port=5004, timeout_wait=30)
    print("Step 3: Unity connection successful!")
except Exception as e:
    print(f"ERROR connecting to Unity: {e}")
    print("\nTroubleshooting:")
    print("- Is Unity Editor running?")
    print("- Is Unity Editor in Play mode?")
    print("- Is the port 5004 correct?")
    print("- Does your scene have an ML-Agents agent?")
    raise

print("Step 4: Resetting environment...")
env.reset()
print("Step 5: Environment reset complete")

print("Step 6: Waiting for Unity behaviors...")
start_wait = time.time()
while True:
    behavior_names = list(env.behavior_specs.keys())
    if len(behavior_names) > 0:
        behavior_name = behavior_names[0]
        print(f"Step 7: Unity connected! Behavior found: {behavior_name}")
        break
    if time.time() - start_wait > 10:
        raise RuntimeError("No behaviors found in Unity. Make sure Editor is in Play mode and behavior exists.")
    time.sleep(0.1)
    print(".", end="", flush=True)
print()

spec = env.behavior_specs[behavior_name]

model = HybridPPOQNet(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE).to(device)
target_model = HybridPPOQNet(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE).to(device)
target_model.load_state_dict(model.state_dict())
target_model.eval()

policy_params = list(model.shared.parameters()) + list(model.policy_logits.parameters())
q_params = list(model.shared.parameters()) + list(model.q_values.parameters())
optimizer_policy = optim.Adam(policy_params, lr=LR_POLICY)
optimizer_q = optim.Adam(q_params, lr=LR_Q)

writer = SummaryWriter(log_dir="runs/ppo_dqn_flappybird_4")
global_step = 0
global_game_count = 0

episode_rewards = []
game_rewards = []
current_game_reward = 0.0

print(f"\n{'='*60}")
print(f"Starting training for {MAX_EPISODES} episodes")
print(f"Trajectory length: {TRAJECTORY_LENGTH} steps per episode")
print(f"{'='*60}\n")

for episode in range(MAX_EPISODES):
    print(f"\n[Episode {episode}] Starting trajectory collection...")
    env.reset()
    decision_steps, terminal_steps = env.get_steps(behavior_name)

    obs_list, action_list, logprob_list, reward_list, done_list, qval_list = [], [], [], [], [], []
    episode_reward = 0.0
    current_game_reward = 0.0
    games_at_start = len(game_rewards)
    step = 0

    wait_start = time.time()
    while len(decision_steps) == 0:
        print("Waiting for first DecisionStep from Unity...")
        env.step()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        if time.time() - wait_start > 5:
            raise RuntimeError("No agents producing DecisionSteps. Ensure Unity Editor is in Play mode and Agent/Behavior is active.")
        time.sleep(0.01)

    while step < TRAJECTORY_LENGTH:
        if step > 0 and step % 100 == 0:
            print(f"  [Episode {episode}] Collected {step}/{TRAJECTORY_LENGTH} steps (Reward so far: {episode_reward:.2f})", end='\r')
        
        if len(decision_steps) == 0:
            env.step()
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            continue

        obs_np = decision_steps.obs[0][0]
        obs = torch.tensor(obs_np, dtype=torch.float32, device=device)
        
        obs_batch = obs.unsqueeze(0)
        policy_logits, q_values = model(obs_batch)
        policy_logits = policy_logits.squeeze(0)
        q_values = q_values.squeeze(0)
        action, log_prob = select_action(policy_logits)

        action_tuple = ActionTuple(discrete=np.array([[action]], dtype=np.int32))
        env.set_actions(behavior_name, action_tuple)
        env.step()

        next_decision_steps, next_terminal_steps = env.get_steps(behavior_name)

        reward = 0.0
        done = False
        if len(next_terminal_steps) > 0:
            reward = next_terminal_steps[0].reward
            done = True
        elif len(next_decision_steps) > 0:
            reward = next_decision_steps[0].reward
            done = False
        else:
            env.step()
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            continue

        obs_list.append(obs)
        action_list.append(action)
        logprob_list.append(log_prob)
        reward_list.append(float(reward))
        done_list.append(bool(done))
        qval_list.append(q_values)

        episode_reward += float(reward)
        current_game_reward += float(reward)

        if done:
            game_rewards.append(current_game_reward)
            current_game_reward = 0.0

        decision_steps, terminal_steps = next_decision_steps, next_terminal_steps
        step += 1

        if done:
            env.reset()
            decision_steps, terminal_steps = env.get_steps(behavior_name)
            wait_start2 = time.time()
            while len(decision_steps) == 0:
                env.step()
                decision_steps, terminal_steps = env.get_steps(behavior_name)
                if time.time() - wait_start2 > 5:
                    raise RuntimeError("Agent didn't reappear after terminal. Check Unity setup.")
                time.sleep(0.01)

    global_step += len(obs_list)

    if len(obs_list) < 1:
        print(f"\n[Episode {episode}] No experiences collected, skipping update")
        continue
    
    print(f"  [Episode {episode}] Trajectory collected: {len(obs_list)} steps. Computing advantages and training...")
    
    obs_tensor = torch.stack(obs_list)
    actions_tensor = torch.tensor(action_list, device=device, dtype=torch.long)
    logprobs_tensor = torch.stack(logprob_list).detach()
    rewards_tensor = torch.tensor(reward_list, device=device, dtype=torch.float32)
    dones_tensor = torch.tensor(done_list, device=device)
    q_values_tensor = torch.stack(qval_list)

    q_values_tensor_detached = q_values_tensor.detach()
    advantages = compute_advantages(rewards_tensor, dones_tensor, q_values_tensor_detached)
    value_estimates = torch.max(q_values_tensor_detached, dim=1).values
    returns = (advantages + value_estimates).detach()
    advantages = advantages.detach()

    last_loss_policy = None
    last_loss_q = None
    last_entropy = None
    last_kl = None

    trajectory_size = len(obs_tensor)
    indices = np.arange(trajectory_size)

    for epoch in range(UPDATE_EPOCHS):
        if epoch == 0:
            print(f"  [Episode {episode}] Training (epoch 1/{UPDATE_EPOCHS})...", end='\r')
        
        np.random.shuffle(indices)
        
        for start_idx in range(0, trajectory_size, BATCH_SIZE):
            end_idx = min(start_idx + BATCH_SIZE, trajectory_size)
            batch_indices = indices[start_idx:end_idx]
            
            batch_obs = obs_tensor[batch_indices]
            batch_actions = actions_tensor[batch_indices]
            batch_logprobs = logprobs_tensor[batch_indices]
            batch_advantages = advantages[batch_indices]
            batch_returns = returns[batch_indices]
            
            policy_logits, q_values = model(batch_obs)
            probs = torch.softmax(policy_logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(batch_actions)

            ratio = torch.exp(new_log_probs - batch_logprobs)
            surr1 = ratio * batch_advantages
            surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * batch_advantages
            loss_policy = -torch.min(surr1, surr2).mean()

            entropy = dist.entropy().mean()
            with torch.no_grad():
                kl = (batch_logprobs - new_log_probs).mean()

            optimizer_policy.zero_grad()
            loss_policy.backward(retain_graph=True)
            torch.nn.utils.clip_grad_norm_(policy_params, max_norm=0.5)
            optimizer_policy.step()

            _, q_values_for_loss = model(batch_obs)
            q_selected = q_values_for_loss.gather(1, batch_actions.unsqueeze(1)).squeeze(-1)
            if q_selected.dim() == 0:
                q_selected = q_selected.unsqueeze(0)
            if batch_returns.dim() == 0:
                batch_returns = batch_returns.unsqueeze(0)
            loss_q = nn.MSELoss()(q_selected, batch_returns)
            optimizer_q.zero_grad()
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(q_params, max_norm=0.5)
            optimizer_q.step()

            last_loss_policy = loss_policy.detach().item()
            last_loss_q = loss_q.detach().item()
            last_entropy = entropy.detach().item()
            last_kl = kl.detach().item()

    if global_step % TARGET_UPDATE_FREQUENCY == 0:
        target_model.load_state_dict(model.state_dict())

    episode_rewards.append(episode_reward)
    
    games_this_batch = game_rewards[games_at_start:] if len(game_rewards) > games_at_start else []
    
    if len(games_this_batch) > 0:
        avg_game_reward = float(np.mean(games_this_batch))
        max_game_reward = float(np.max(games_this_batch))
        min_game_reward = float(np.min(games_this_batch))
    else:
        avg_game_reward = 0.0
        max_game_reward = 0.0
        min_game_reward = 0.0
    
    if len(game_rewards) > 0:
        avg_last_100 = float(np.mean(game_rewards[-100:])) if len(game_rewards) >= 100 else float(np.mean(game_rewards))
    else:
        avg_last_100 = 0.0
    
    print(f"  [Episode {episode}] Training complete!                    ")
    print(f"Episode {episode} | Games: {len(games_this_batch)} | Avg/Game: {avg_game_reward:.2f} | Max: {max_game_reward:.2f} | Min: {min_game_reward:.2f} | Avg(100): {avg_last_100:.2f}")

    global_game_count += len(games_this_batch)

    writer.add_scalar("reward/episode_total", episode_reward, episode)
    writer.add_scalar("reward/avg_per_game_batch", avg_game_reward, episode)
    writer.add_scalar("reward/avg_last_100_games", avg_last_100, episode)
    writer.add_scalar("reward/games_in_batch", len(games_this_batch), episode)

    if last_loss_policy is not None:
        writer.add_scalar("loss/policy", last_loss_policy, episode)
    if last_loss_q is not None:
        writer.add_scalar("loss/q_value", last_loss_q, episode)
    if last_entropy is not None:
        writer.add_scalar("policy/entropy", last_entropy, episode)
    if last_kl is not None:
        writer.add_scalar("policy/kl_divergence", last_kl, episode)

    writer.add_scalar("env/steps", global_step, episode)
    writer.add_scalar("env/games_total", global_game_count, episode)

env.close()
