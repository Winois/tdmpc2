class Trainer:
	"""Base trainer class for TD-MPC2."""
	'''
	这个 base.py文件是代码设计模式“模板方法”​ 的体现。
	作为父类：其他具体的训练器（比如针对PWM算法的训练器、或TD-MPC2原版在线训练的训练器）会继承这个 Trainer类。
	强制接口：通过继承，子类必须覆盖（Override）父类中的 eval()和 train()方法，提供各自具体的训练循环和评估逻辑。
	复用代码：子类继承了 __init__方法，因此不需要重复编写接收和存储核心组件的代码，可以直接使用 self.cfg, self.agent等属性。
	'''

	def __init__(self, cfg, env, agent, buffer, logger):
		self.cfg = cfg
		self.env = env
		self.agent = agent
		self.buffer = buffer
		self.logger = logger
		print('Architecture:', self.agent.model)
		print("Learnable parameters: {:,}".format(self.agent.model.total_params))

	def eval(self):
		"""Evaluate a TD-MPC2 agent."""
		raise NotImplementedError

	def train(self):
		"""Train a TD-MPC2 agent."""
		raise NotImplementedError
