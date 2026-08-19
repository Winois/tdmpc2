import gym
import numpy as np
import torch


class MultitaskWrapper(gym.Wrapper):
	"""
	Wrapper for multi-task environments.
	"""

	def __init__(self, cfg, envs): # 初始化多任务包装器
		super().__init__(envs[0])
		self.cfg = cfg
		self.envs = envs
		self._task = cfg.tasks[0]
		self._task_idx = 0
		self._obs_dims = [env.observation_space.shape[0] for env in self.envs]
		self._action_dims = [env.action_space.shape[0] for env in self.envs]
		self._episode_lengths = [env.max_episode_steps for env in self.envs]
		self._obs_shape = (max(self._obs_dims),) # 取所有环境中观察空间维度的最大值作为统一的观察空间维度，小于这个维度的就用0填充
		self._action_dim = max(self._action_dims)
		self.observation_space = gym.spaces.Box(
			low=-np.inf, high=np.inf, shape=self._obs_shape, dtype=np.float32
		)
		self.action_space = gym.spaces.Box(
			low=-1, high=1, shape=(self._action_dim,), dtype=np.float32
		)
	
	@property
	def task(self):
		return self._task
	
	@property
	def task_idx(self):
		return self._task_idx
	
	@property
	def _env(self):
		return self.envs[self.task_idx]

	def rand_act(self):
		return torch.from_numpy(self.action_space.sample().astype(np.float32))

	def _pad_obs(self, obs): 
		# 填充0使得所有环境的观察空间维度一致 在 reset和 step方法中被调用，确保返回给外部智能体的观测始终具有相同的形状。
		if obs.shape != self._obs_shape:
			obs = torch.cat((obs, torch.zeros(self._obs_shape[0]-obs.shape[0], dtype=obs.dtype, device=obs.device)))
		return obs
	
	def reset(self, task_idx=-1): # task_idx，指定要重置到哪个任务。如果为-1，则保持当前任务
		self._task_idx = task_idx
		self._task = self.cfg.tasks[task_idx]
		self.env = self._env
		return self._pad_obs(self.env.reset())

	def step(self, action): # 参数：action，一个符合统一动作空间维度的动作向量
		obs, reward, done, info = self.env.step(action[:self.env.action_space.shape[0]])
		# 对动作进行裁剪：action[:self.env.action_space.shape[0]]，只取前 n个维度（n是当前真实环境的动作维度）传递给内部环境
		return self._pad_obs(obs), reward, done, info
		# 对返回的观测进行维度统一（零填充）后，与其他信息一并返回。
		'''
		obs就是从底层环境（self.env.step()）返回的观测值。例如：
		在一个机器人控制任务中，观测可能是 [关节角度，关节速度，身体位置，朝向...]​ 等数值。
		在一个游戏任务中，观测可能是像素图像（图片的像素值）或者游戏状态的数值表示。
		这些观测值的维度可能因任务而异，例如一个任务可能有10维观测，而另一个任务可能有20维观测。
		通过 self._pad_obs(obs)，我们将这些不同维度的观测值统一成一个固定的维度（self._obs_shape），
		如果原始观测值的维度小于这个固定维度，就用0进行填充。
		这样无论底层环境返回的观测值是什么维度，外部智能体接收到的观测值始终具有相同的维度，方便智能体进行处理。
		'''