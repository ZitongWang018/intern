# 大模型算法面试 · RL 手撕

每道题的脚本上半部分是参考实现，末尾的 `if __name__ == "__main__":` 是现场自测案例。输入直接用少量固定数字或固定随机种子构造，预期值用手算结果或梯度断言验证。

核心题在 `rl/`，实现和案例都逐行标了公式、张量形状和维度转换。经典 RL、训练循环和后训练延伸题都在 `rl/extra/`。

PPO、GRPO、DPO、Reward Model loss 和 SimPO 使用精炼的 PyTorch 函数，保留 `llm-scratch-code` 对应实现的公式、参数默认值和 loss 聚合方式。代码旁标注了 PyTorch 操作的用法，末尾可直接运行自测。

环境使用 Python 和 PyTorch，CPU 即可。在仓库根目录运行任意一题。

```powershell
python -B rl/ppo.py
python -B rl/gae.py
python -B rl/grpo.py
python -B rl/dpo.py
python -B rl/extra/training_loop.py
```

练习时先看函数签名和案例，自己写一遍实现，再运行脚本。张量题优先检查维度、mask 和梯度方向。

## 核心手撕

| 题目 | 自测案例 |
| --- | --- |
| [GAE](rl/gae.py) | 三步轨迹包含截断和终止，核对 advantage 与 value target。 |
| [REINFORCE](rl/reinforce.py) | 两个样本的优势一正一负，核对动作梯度方向及 baseline 的梯度。 |
| [Token 与序列 log-prob](rl/log_probs.py) | 手设两个词的概率，用 shift 和 mask 算回答概率。 |
| [Completion mask 与聚合](rl/completion_mask.py) | 两个回答长度不同，核对 token 均值和回答均值。 |
| [Entropy 与 KL](rl/entropy_kl.py) | 对两个二项分布枚举动作，比较精确 KL 和 k1、k2、k3 的期望。 |
| [重要性采样](rl/importance_sampling.py) | 从均匀采样出发，重加权得到非均匀策略的期望。 |
| [PPO](rl/ppo.py) | 一条短轨迹核对 GAE、clipped policy loss、critic loss 和 k3 正则。 |
| [PPO value loss 与 entropy bonus](rl/ppo_value.py) | 核对 critic 裁剪后的 loss、梯度和均匀分布的 entropy。 |
| [PPO-RLHF reward](rl/ppo_reward.py) | 核对逐 token KL 惩罚和最后一个有效 token 上的 reward。 |
| [GRPO group advantage](rl/grpo_advantage.py) | 用有对有错、全对、全错和单样本组检查标准化。 |
| [GRPO](rl/grpo.py) | 同一 prompt 下两个回答长度不同，核对 token 等权的 loss 和梯度。 |
| [Reward Model loss](rl/reward_model_loss.py) | 给一对回答打分，核对 pairwise loss 和两边梯度。 |
| [DPO](rl/dpo.py) | 四份 token log-prob 和两个 mask，核对序列级校正、loss 和梯度。 |

## 经典 RL 与训练循环

| 题目 | 自测案例 |
| --- | --- |
| [多臂老虎机](rl/extra/bandit.py) | 两个臂检查 UCB、贪心选择和增量均值。 |
| [Bellman 更新](rl/extra/bellman.py) | 两状态 MDP 手算固定策略价值和最优策略。 |
| [MC prediction 与 TD(0)](rl/extra/mc_td.py) | 用同一条短轨迹比较一轮更新后的价值。 |
| [SARSA 与 Q-learning](rl/extra/q_learning.py) | 选择的下一动作与贪心动作不同，核对两种 target。 |
| [DQN 与 Double DQN](rl/extra/dqn.py) | 让 online 和 target 网络偏好不同动作，核对两个 TD loss。 |
| [Actor–Critic](rl/extra/actor_critic.py) | 一次 SGD 更新后核对 actor 权重和 critic 预测。 |
| [PPO 与 GRPO 训练循环](rl/extra/training_loop.py) | 在二选一任务上复用同一批 rollout，验证好动作的概率上升。 |

## 后训练延伸

| 题目 | 自测案例 |
| --- | --- |
| [RLOO](rl/extra/rloo.py) | 同组有三个不同 reward，手算 leave-one-out 优势和梯度。 |
| [DAPO](rl/extra/dapo.py) | 在同一批中检查全对全错组过滤、非对称 clip 和 token 平均。 |
| [GSPO](rl/extra/gspo.py) | 用两个不同长度的回答核对长度归一化 ratio 和 clip。 |
| [SimPO](rl/extra/simpo.py) | 用长度不同的 chosen/rejected 检查平均 log-prob 与 margin。 |
| [Rollout 改错](rl/extra/rollout_debug.py) | 注入一处有效 token 的 log-prob 偏差，检查 padding 和零优势组。 |

## 参考

- 五份损失函数的公式与默认值参考 [llm-scratch-code 的 post_training](https://github.com/lss-1138/llm-scratch-code/tree/main/post_training)。手撕题组织也参考了 [TorchCode](https://github.com/duoan/TorchCode)。
- 公式可对照 [GAE](https://arxiv.org/abs/1506.02438)、[PPO](https://arxiv.org/abs/1707.06347)、[GRPO](https://arxiv.org/html/2402.03300v3)、[DPO](https://arxiv.org/abs/2305.18290)、[DAPO](https://arxiv.org/abs/2503.14476)、[GSPO](https://arxiv.org/abs/2507.18071)、[RLOO](https://arxiv.org/abs/2402.14740) 和 [SimPO](https://arxiv.org/abs/2405.14734)。
