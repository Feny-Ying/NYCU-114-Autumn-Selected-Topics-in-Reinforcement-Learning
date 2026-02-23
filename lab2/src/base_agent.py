import torch
import torch.nn as nn
import numpy as np
import os
import time
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.replay_buffer import ReplayMemory
from abc import ABC, abstractmethod
import cv2


class DQNBaseAgent(ABC):
	def __init__(self, config):
		self.gpu = config["gpu"]
		self.device = torch.device("cuda" if self.gpu and torch.cuda.is_available() else "cpu")
		self.total_time_step = 0
		self.training_steps = int(config["training_steps"])
		self.batch_size = int(config["batch_size"])
		self.epsilon = 1.0
		self.eps_min = config["eps_min"]
		self.eps_decay = config["eps_decay"]
		self.eval_epsilon = config["eval_epsilon"]
		self.warmup_steps = config["warmup_steps"]
		self.eval_interval = config["eval_interval"]
		self.eval_episode = config["eval_episode"]
		self.gamma = config["gamma"]
		self.update_freq = config["update_freq"]
		self.update_target_freq = config["update_target_freq"]
		self.env_num = config["env_num"]
	
		self.replay_buffer = ReplayMemory(int(config["replay_buffer_capacity"]))
		self.writer = SummaryWriter(config["logdir"])

	@abstractmethod
	def decide_agent_actions(self, observation, epsilon=0.0, action_space=None):
		### TODO ###
		# get action from behavior net, with epsilon-greedy selection
		action = None
		
		return action
	
	def update(self):
		if self.total_time_step % self.update_freq == 0:
			self.update_behavior_network()
		if self.total_time_step % self.update_target_freq == 0:
			self.update_target_network()


	@abstractmethod
	def update_behavior_network(self):
		# sample a minibatch of transitions
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)
		### TODO ###
		# calculate the loss and update the behavior network

	def update_target_network(self):
		self.target_net.load_state_dict(self.behavior_net.state_dict())
	
	def epsilon_decay(self):
		self.epsilon -= (1 - self.eps_min) / self.eps_decay
		self.epsilon = max(self.epsilon, self.eps_min)
	'''
	# Parallelized
	def train(self):
		episode_idx = 0
		while self.total_time_step <= self.training_steps:
			observation, info = self.envs.reset()
			episode_reward = [0.0 for _ in range(self.env_num)]
			episode_len = [0 for _ in range(self.env_num)]
			episode_idx += self.env_num
			done_envs = np.zeros(self.env_num, dtype=bool)
			while True:
				if self.total_time_step < self.warmup_steps:
					#action = self.decide_agent_actions(observation, 1.0, self.envs.single_action_space)
					action = [self.decide_agent_actions(obs, 1.0, self.envs.single_action_space) for obs in observation]
				else:
					#action = self.decide_agent_actions(observation, self.epsilon, self.envs.single_action_space)
					action = [self.decide_agent_actions(obs, self.epsilon, self.envs.single_action_space) for obs in observation]
					self.epsilon_decay()

				next_observation, reward, terminate, truncate, info = self.envs.step(action)
				#self.replay_buffer.append(observation, [action], [reward], next_observation, [int(terminate)])
				#reward = np.clip(reward, -1, 1)


				for i in range(self.env_num):
					if not done_envs[i]:
						self.replay_buffer.append(
						observation[i],
						[action[i]],
						[reward[i]],
						next_observation[i],
						[int(terminate[i])]
						)
						episode_reward[i] += reward[i]
						episode_len[i] += 1
						self.total_time_step += 1

				
				done_envs |= np.logical_or(terminate, truncate)

				observation = next_observation

				if self.total_time_step >= self.warmup_steps:
					self.update()


				#要註解調
				if np.all(terminate) or np.all(truncate):
					self.writer.add_scalar('Train/Episode Reward', np.mean(episode_reward), self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', np.mean(episode_len), self.total_time_step)
					print(f"[{self.total_time_step}/{self.training_steps}]  episode: {episode_idx}  episode reward: {episode_reward}  episode len: {episode_len}  epsilon: {self.epsilon}")
					break
				#要註解調
				
				#parallelized

				if np.all(done_envs):
					self.writer.add_scalar('Train/Episode Reward', np.mean(episode_reward), self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', np.mean(episode_len), self.total_time_step)
					print(f"[{self.total_time_step}/{self.training_steps}]  episode: {episode_idx}  episode reward: {np.mean(episode_reward)}  episode len: {np.mean(episode_len)}  epsilon: {self.epsilon}")
					break

				
				
			if episode_idx % self.eval_interval == 0:
				# save model checkpoint
				avg_score = self.evaluate()
				self.save(os.path.join(self.writer.log_dir, f"dueling_model_{self.total_time_step}_{int(avg_score)}.pth"))
				self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)
	'''
	def train(self):
		episode_idx = 0
		while self.total_time_step <= self.training_steps:
			observation, info = self.env.reset() # observation: 即當前的遊戲畫面, shape: (210, 160, 3)
			episode_reward = 0 # total reward
			episode_len = 0 # length of path
			episode_idx += 1 # index of states in the current path
			while True:
				if self.total_time_step < self.warmup_steps:
					action = self.decide_agent_actions(observation, 1.0, self.env.action_space)
				else:
					action = self.decide_agent_actions(observation, self.epsilon, self.env.action_space)
					self.epsilon_decay() # 表示隨機選取action的發生機率會越來越低
				# terminated=True if environment terminates 
				# truncated=True if episode truncates due to a time limit or a reason that is not defined as part of the task MDP.
				next_observation, reward, terminate, truncate, info = self.env.step(action)
				self.replay_buffer.append(observation, [action], [reward], next_observation, [int(terminate)])

				if self.total_time_step >= self.warmup_steps: # 表示已經累積足夠的 experience
					self.update()

				episode_reward += reward
				episode_len += 1
				
				if terminate or truncate:
					self.writer.add_scalar('Train/Episode Reward', episode_reward, self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', episode_len, self.total_time_step)
					print(f"[{self.total_time_step}/{self.training_steps}]  episode: {episode_idx}  episode reward: {episode_reward}  episode len: {episode_len}  epsilon: {self.epsilon}")
					break
					
				observation = next_observation
				self.total_time_step += 1
				
			if episode_idx % self.eval_interval == 0:
				# save model checkpoint
				avg_score = self.evaluate()
				self.save(os.path.join(self.writer.log_dir, f"model_{self.total_time_step}_{int(avg_score)}.pth"))
				self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)
		
	def evaluate(self):
		print("==============================================")
		print("Evaluating...")
		all_rewards = []
		for i in range(self.eval_episode):
			observation, info = self.test_env.reset()
			total_reward = 0
			while True:
				self.test_env.render()
				action = self.decide_agent_actions(observation, self.eval_epsilon, self.test_env.action_space)
				next_observation, reward, terminate, truncate, info = self.test_env.step(action)
				total_reward += reward
				if terminate or truncate:
					print(f"episode {i+1} reward: {total_reward}")
					all_rewards.append(total_reward)
					break

				observation = next_observation
			

		avg = sum(all_rewards) / self.eval_episode
		print(f"average score: {avg}")
		print("==============================================")
		return avg
	
	# save model
	def save(self, save_path):
		torch.save(self.behavior_net.state_dict(), save_path)

	# load model
	def load(self, load_path):
		self.behavior_net.load_state_dict(torch.load(load_path))

	# load model weights and evaluate
	def load_and_evaluate(self, load_path):
		self.load(load_path)
		self.evaluate()




