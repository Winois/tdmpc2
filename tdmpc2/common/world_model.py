# adapted from TDMPC2 repository but modified to support
# differentiating through reward two hot inversion
# https://github.com/nicklashansen/tdmpc2/

import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import SimNorm, mlp


def weight_init(m):
    """Custom weight initialization for TD-MPC2."""
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Embedding):
        nn.init.uniform_(m.weight, -0.02, 0.02)
    elif isinstance(m, nn.ParameterList):
        for i, p in enumerate(m):
            if p.dim() == 3:  # Linear
                nn.init.trunc_normal_(p, std=0.02)  # Weight
                nn.init.constant_(m[i + 1], 0)  # Bias


def zero_(params):
    """Initialize parameters to zero."""
    for p in params:
        p.data.fill_(0)


@torch.jit.script
def symexp(x):
    """
    Symmetric exponential function.
    Adapted from https://github.com/danijar/dreamerv3.
    """
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


DREG_BINS = None


class WorldModel(nn.Module):
    """
    TD-MPC2 implicit world model architecture.
    Can be used for both single-task and multi-task experiments.
    """

    def __init__(
        self,
        observation_dim,
        action_dim,
        latent_dim,
        units,
        encoder_units,
        encoder, # 状态编码器？
        dynamics,
        reward,
        action_dims=None,
        num_bins=None,
        vmin=None,
        vmax=None,
        multitask=False,
        tasks=None,
        task_dim=0,
        feature_dim=256, # 新增参数：动作特征维度
    ):
        super().__init__()
        self.multitask = multitask
        self.num_bins = num_bins
        self.vmin = vmin
        self.vmax = vmax
        self.feature_dim = feature_dim # 新增：保存维度信息
		# 在 world_model.py 的 __init__ 里偷偷加一个小桥梁层,强行把它的维度变成原版 action_dim (6) 的大小
		self.action_bridge = nn.Linear(self.latent_action_dim, action_dim)

        if self.multitask:
            self._task_emb = nn.Embedding(len(tasks), task_dim, max_norm=1)
            self._action_masks = torch.zeros(len(tasks), action_dim)
            for i in range(len(tasks)):
                self._action_masks[i, : action_dims[i]] = 1.0
        self._encoder = mlp(
            observation_dim + task_dim, # 
            encoder_units,
            latent_dim,
            last_layer=encoder["last_layer"],
            last_layer_kwargs=encoder["last_layer_kwargs"],
        )

        # 2. 【新增】动作编码器 (JSAE 核心)
        # 输入是 z + a，输出是一个压缩后的特征 feature
        self._action_encoder = mlp(
            latent_dim + action_dim,  # 输入端大小。浅状态维度+动作维度
            units,  # 隐藏层大小，保持和原作者的设计一致
            self.feature_dim # 输出端大小，动作压缩特征维度（指定的）
        )

        # self._dynamics = mlp(
        #     latent_dim + action_dim + task_dim,
        #     units,
        #     latent_dim,
        #     last_layer=dynamics["last_layer"],
        #     last_layer_kwargs=dynamics["last_layer_kwargs"],
        # )

        # 3. 【修改】动力学模型
        # 输入维度从 (latent_dim + action_dim + task_dim) # 或许这里原来是768+6+64
        # 变为 (latent_dim + feature_dim + task_dim) # 这里变成了768+？+64=，保持和原作者的设计逻辑一致，但用你更丰富的特征替代了原版的动作输入
        self._dynamics = mlp(
            latent_dim + self.feature_dim + task_dim,
            units,
            latent_dim,
            last_layer=dynamics["last_layer"],
            last_layer_kwargs=dynamics["last_layer_kwargs"],
        )

        # self._reward = mlp(
        #     latent_dim + action_dim + task_dim,
        #     units,
        #     max(num_bins, 1) if num_bins else 1,
        #     last_layer=reward["last_layer"],
        #     last_layer_kwargs=reward["last_layer_kwargs"],
        # )

        #4. 【修改】奖励模型
        #输入维度同样改为包含 feature_dim
        self._reward = mlp(
            latent_dim + self.feature_dim + task_dim,
            units,
            max(num_bins, 1) if num_bins else 1,
            last_layer=reward["last_layer"],
            last_layer_kwargs=reward["last_layer_kwargs"],
        )
        self.apply(weight_init)
        zero_([self._reward[-1].weight])

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to(self, *args, **kwargs):
        """
        Overriding `to` method to also move additional tensors to device.
        """
        super().to(*args, **kwargs)
        if self.multitask:
            self._action_masks = self._action_masks.to(*args, **kwargs)
        return self

    def train(self, mode=True):
        """
        Overriding `train` method to keep target Q-networks in eval mode.
        """
        super().train(mode)
        return self

    def task_emb(self, x, task):
        """
        Continuous task embedding for multi-task experiments.
        Retrieves the task embedding for a given task ID `task`
        and concatenates it to the input `x`.
        """
        if isinstance(task, int):
            task = torch.tensor([task], device=x.device)
        emb = self._task_emb(task.long())
        if x.ndim == 3: # 如果输入是一个批次的序列（例如，形状为 [batch_size, seq_len, feature_dim]），则需要将任务嵌入扩展到与输入的批次大小和序列长度匹配。 是广播吗
            emb = emb.unsqueeze(0).repeat(x.shape[0], 1, 1)
        elif emb.shape[0] == 1: # 如果输入是单个观测（例如，形状为 [feature_dim] 或 [1, feature_dim]），则只需将任务嵌入扩展到与输入的批次大小匹配即可。
            emb = emb.repeat(x.shape[0], 1)
        return torch.cat([x, emb], dim=-1) # 将输入 x 和任务嵌入 emb 在特征维度上拼接起来，形成一个新的张量，其中包含了原始输入和对应的任务信息。这种拼接方式允许模型在处理输入时同时考虑观测和任务的特征，从而实现多任务学习。

    def encode(self, obs, task): 
        """
        Encodes an observation into its latent representation.
        This implementation assumes a single state-based observation.
        原始观测x映射到潜空间z
        """
        if self.multitask:
            obs = self.task_emb(obs, task) # task_emb 会把 obs 的维度拉长（拼接了任务向量）
        return self._encoder(obs) 
        # _encoder 通常是一个预先定义好的神经网络（比如一个多层感知机 MLP 或卷积网络 CNN）。
        # 调用内部的神经网络将“观测+任务”的混合体，翻译成潜空间的向量 z

    def _get_joint_feat(self, z, a):
        """内部辅助函数：生成 JSAE 特征"""
        # 注意：JSAE 的核心是在这里将 z 和 a 结合映射
        return self._action_encoder(torch.cat([z, a], dim=-1))

    '''
    原来的
    def next(self, z, a, task):
        """
        Predicts the next latent state given the current latent state and action.
        """
        if self.multitask:
            z = self.task_emb(z, task)
        z = torch.cat([z, a], dim=-1) 
        # 将当前的潜状态 z 和你准备采取的动作 a 拼在一起，形成一个完整的“因果输入”：因为我在状态 z 做了动作 a...
        return self._dynamics(z)
        # self._dynamics 是一个神经网络（通常是多层全连接层）它根据上面的输入，计算出下一个时刻的潜状态 z_next
    '''
    # def next(self, z, a, task):
    #     # 1. 提取动作特征
    #     action_feat = self._get_joint_feat(z, a)
	# 	z_sa_projected = self.action_bridge(action_feat) # 强行把它的维度变成原版 action_dim (6) 的大小
        
    #     # 2. 注入任务信息
    #     if self.multitask:
    #         z = self.task_emb(z, task)
            
    #     # 3. 拼接：现在的输入是 z + action_feat (+ task_emb 已在第2步注入)
    #     z = torch.cat([z, z_sa_projected], dim=-1)
    #     return self._dynamics(z)

	def next(self, z, a, task):
        # 1. 扔进你的榨汁机，拿到 64 维的高级动作特征，确保送进 _dynamics 的是 JSAE 提纯出来的特征：
        action_feat = self._action_encoder(torch.cat([z, a], dim=-1))
        
        # 2. 融合任务
        if self.multitask:
            z_task = self.task_emb(z, task)
            # 3. 拼接：[(状态+任务), JSAE特征] = 896 维
            dyn_input = torch.cat([z_task, action_feat], dim=-1)
        else: # 如果不是多任务，就直接拼接原始潜状态和动作特征
            dyn_input = torch.cat([z, action_feat], dim=-1)
            
        return self._dynamics(dyn_input)

    '''
    原来的
    def reward(self, z, a, task):
        """
        Predicts instantaneous (single-step) reward.
        """
        if self.multitask:
            z = self.task_emb(z, task)
        z = torch.cat([z, a], dim=-1)
        return self._reward(z) # 和上面一样用一个神经网络来预测奖励r。但是这些神经网络在哪。。
    
    
    def reward(self, z, a, task):
        # 1. 提取动作特征
        action_feat = self._get_joint_feat(z, a)
        z_sa_projected = self.action_bridge(action_feat) # 强行把它的维度变成原版 action_dim (6) 的大小
		
        # 2. 注入任务信息
        if self.multitask:
            z = self.task_emb(z, task)
            
        # 3. 拼接并预测奖励
        z = torch.cat([z, z_sa_projected], dim=-1)
        return self._reward(z)
	'''
	def reward(self, z, a, task):
        # 1. 同样的提取与降维
        action_feat = self._get_get_joint_feat(z, a) # 或者是你写的方法名
        z_sa_projected = self.action_bridge(action_feat)
        
        # 2. 同样的严格顺序拼接
        if self.multitask:
            z_task = self.task_emb(z, task)
            rew_input = torch.cat([z_task, z_sa_projected], dim=-1)
        else:
            rew_input = torch.cat([z, z_sa_projected], dim=-1)
            
        # 3. 送入奖励网络
        return self._reward(rew_input)

    def step(self, z, a, task): # 在 PWM 算法的**策略提取（Policy Extraction）**阶段，这个函数被疯狂调用
        """
        Predicts the next latent state, reward, and termination signal.
        """
        # 确保输入的潜状态 z 和动作 a 的数量（Batch Size）是一致的，以避免在后续计算中出现维度不匹配的错误。
        assert z.shape[0] == a.shape[0]
        z_next = self.next(z, a, task)
        r = self.reward(z, a, task) # 调用 reward 函数，计算出这个“状态-动作”对能换回多少奖金
        return z_next, r # 把“脑补”出来的下一时刻状态和奖励一起扔给调用者

    def two_hot_inv(self, x):
        """Converts a batch of soft two-hot encoded vectors to scalars."""
        """把模型预测的一组“概率分布”翻译回一个具体的“奖励数值”，并且保证这个过程是可导的。"""
        global DREG_BINS
        if self.num_bins == 0: # 如果 num_bins 设置为 0 或 None，意味着我们不使用两热编码，而是直接预测一个标量奖励。在这种情况下，我们直接返回输入 x，因为它已经是一个标量了，不需要进行任何转换。
            return x
        elif self.num_bins == 1: # 
            return symexp(x)
        if DREG_BINS is None:
            DREG_BINS = torch.linspace(
                self.vmin, self.vmax, self.num_bins, device=x.device
            ) # DREG_BINS 是一个全局变量，用于存储奖励两热编码的离散值。它是通过在 vmin 和 vmax 之间均匀划分 num_bins 个点来创建的。这些点代表了奖励空间中的离散值，模型将预测这些值的概率分布。
              # 生成一把“尺子”。比如 vmin=0, vmax=10, num_bins=5，生成的尺子就是 [0, 2.5, 5, 7.5, 10]。
        x = F.softmax(x, dim=-1)
        x = torch.sum(x * DREG_BINS, dim=-1, keepdim=True)
        return symexp(x)

    def almost_two_hot_inv(self, x):
        """Converts a batch of soft two-hot encoded vectors to scalars."""
        if self.num_bins == 0 or self.num_bins == None: # 这个函数是为了支持 PWM 论文中提出的“奖励两热编码（Reward Two-Hot Encoding）”机制而设计的。它的作用是将模型预测的一组“概率分布”翻译回一个具体的“奖励数值”，并且保证这个过程是可导的。
            return x
        elif self.num_bins == 1: 
        # TODO this computation below can probably be optimized
        vals = torch.linspace(self.vmin, self.vmax, self.num_bins, device=x.device)
        x = F.softmax(x, dim=-1)
        x = torch.sum(x * vals, dim=-1, keepdim=True)
        return x
