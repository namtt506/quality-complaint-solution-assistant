import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
import random
from collections import deque

class PolicyNetwork(nn.Module):
    """策略网络，用于选择解决方案"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        """
        初始化策略网络
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            hidden_dim: 隐藏层维度
        """
        super(PolicyNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 策略网络
        self.policy_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态 [batch_size, state_dim]
            
        Returns:
            动作概率分布 [batch_size, action_dim]
        """
        action_probs = self.policy_network(state)
        return action_probs

class ValueNetwork(nn.Module):
    """价值网络，用于评估状态价值"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        """
        初始化价值网络
        
        Args:
            state_dim: 状态维度
            hidden_dim: 隐藏层维度
        """
        super(ValueNetwork, self).__init__()
        
        self.state_dim = state_dim
        
        # 价值网络
        self.value_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态 [batch_size, state_dim]
            
        Returns:
            状态价值 [batch_size, 1]
        """
        value = self.value_network(state)
        return value

class SolutionRecommender:
    """解决方案推荐器"""
    
    def __init__(self, solutions_db: List[Dict]):
        """
        初始化解决方案推荐器
        
        Args:
            solutions_db: 解决方案数据库
        """
        self.solutions_db = solutions_db
        self.solution_embeddings = self._generate_solution_embeddings()
        
    def _generate_solution_embeddings(self) -> np.ndarray:
        """
        生成解决方案嵌入向量（简化实现）
        
        Returns:
            解决方案嵌入矩阵 [num_solutions, embedding_dim]
        """
        # 简化实现：使用随机向量作为嵌入
        num_solutions = len(self.solutions_db)
        embedding_dim = 128
        return np.random.randn(num_solutions, embedding_dim)
    
    def retrieve_candidate_solutions(self, query_embedding: np.ndarray, 
                                   top_k: int = 10) -> List[Dict]:
        """
        检索候选解决方案
        
        Args:
            query_embedding: 查询嵌入 [embedding_dim]
            top_k: 返回前k个解决方案
            
        Returns:
            候选解决方案列表
        """
        # 计算相似度
        similarities = np.dot(self.solution_embeddings, query_embedding)
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # 返回候选解决方案
        candidates = [self.solutions_db[i] for i in top_indices]
        return candidates

class ComplaintEnvironment:
    """投诉处理环境"""
    
    def __init__(self, solutions_db: List[Dict]):
        """
        初始化环境
        
        Args:
            solutions_db: 解决方案数据库
        """
        self.solutions_db = solutions_db
        self.solution_recommender = SolutionRecommender(solutions_db)
        self.current_complaint = None
        self.current_state = None
        
    def reset(self, complaint: Dict) -> np.ndarray:
        """
        重置环境
        
        Args:
            complaint: 投诉信息
            
        Returns:
            初始状态
        """
        self.current_complaint = complaint
        self.current_state = self._complaint_to_state(complaint)
        return self.current_state
    
    def _complaint_to_state(self, complaint: Dict) -> np.ndarray:
        """
        将投诉转换为状态向量
        
        Args:
            complaint: 投诉信息
            
        Returns:
            状态向量
        """
        # 简化实现：使用随机向量作为状态
        return np.random.randn(256)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作
        
        Args:
            action: 动作索引
            
        Returns:
            (下一个状态, 奖励, 是否结束, 信息)
        """
        # 获取解决方案
        solution = self.solutions_db[action]
        
        # 计算奖励
        reward = self._calculate_reward(solution)
        
        # 生成下一个状态（简化实现）
        next_state = np.random.randn(256)
        
        # 简化实现：每次动作后结束
        done = True
        
        info = {
            'solution': solution,
            'reward_components': {
                'relevance': random.random(),
                'effectiveness': random.random(),
                'completeness': random.random(),
                'feasibility': random.random()
            }
        }
        
        return next_state, reward, done, info
    
    def _calculate_reward(self, solution: Dict) -> float:
        """
        计算奖励
        
        Args:
            solution: 解决方案
            
        Returns:
            奖励值
        """
        # 简化实现：使用随机奖励
        return random.random()

class PPOAgent:
    """PPO强化学习代理"""
    
    def __init__(self, state_dim: int, action_dim: int, 
                 lr: float = 3e-4, gamma: float = 0.99, 
                 clip_epsilon: float = 0.2, epochs: int = 10):
        """
        初始化PPO代理
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            lr: 学习率
            gamma: 折扣因子
            clip_epsilon: PPO裁剪参数
            epochs: 更新轮数
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        
        # 策略网络和价值网络
        self.policy_net = PolicyNetwork(state_dim, action_dim)
        self.value_net = ValueNetwork(state_dim)
        
        # 优化器
        self.policy_optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=lr)
        
        # 经验回放缓冲区
        self.memory = deque(maxlen=10000)
        
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """
        选择动作
        
        Args:
            state: 状态
            deterministic: 是否确定性选择
            
        Returns:
            动作索引
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        # 获取动作概率分布
        action_probs = self.policy_net(state_tensor)
        action_probs = action_probs.squeeze(0)
        
        if deterministic:
            # 确定性选择（选择概率最大的动作）
            action = torch.argmax(action_probs).item()
        else:
            # 随机采样
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample().item()
            
        return action
    
    def store_transition(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool):
        """
        存储转移经验
        
        Args:
            state: 状态
            action: 动作
            reward: 奖励
            next_state: 下一个状态
            done: 是否结束
        """
        self.memory.append((state, action, reward, next_state, done))
    
    def update(self):
        """
        更新网络参数
        """
        if len(self.memory) < 32:
            return
        
        # 从缓冲区采样批次数据
        batch_size = min(32, len(self.memory))
        batch = random.sample(self.memory, batch_size)
        
        states = torch.FloatTensor([transition[0] for transition in batch])
        actions = torch.LongTensor([transition[1] for transition in batch])
        rewards = torch.FloatTensor([transition[2] for transition in batch])
        next_states = torch.FloatTensor([transition[3] for transition in batch])
        dones = torch.BoolTensor([transition[4] for transition in batch])
        
        # 计算优势函数
        with torch.no_grad():
            values = self.value_net(states).squeeze()
            next_values = self.value_net(next_states).squeeze()
            td_targets = rewards + self.gamma * next_values * (~dones)
            advantages = td_targets - values
        
        # 多轮更新
        for _ in range(self.epochs):
            # 更新策略网络
            action_probs = self.policy_net(states)
            action_probs = action_probs.gather(1, actions.unsqueeze(1)).squeeze()
            
            # 计算旧策略概率（简化实现，实际应用中需要存储）
            old_action_probs = action_probs.detach()
            
            # PPO裁剪目标
            ratio = action_probs / (old_action_probs + 1e-8)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()
            
            # 更新价值网络
            values = self.value_net(states).squeeze()
            value_loss = F.mse_loss(values, td_targets)
            
            self.value_optimizer.zero_grad()
            value_loss.backward()
            self.value_optimizer.step()
        
        # 清空缓冲区
        self.memory.clear()

class RewardFunction:
    """奖励函数"""
    
    def __init__(self):
        """初始化奖励函数"""
        pass
    
    def calculate_reward(self, solution: Dict, complaint: Dict, 
                        feedback: Optional[Dict] = None) -> Dict[str, float]:
        """
        计算奖励
        
        Args:
            solution: 解决方案
            complaint: 投诉信息
            feedback: 用户反馈（可选）
            
        Returns:
            奖励字典
        """
        rewards = {}
        
        # 相关性奖励：解决方案与投诉的匹配度
        rewards['relevance'] = self._calculate_relevance_reward(solution, complaint)
        
        # 有效性奖励：历史类似投诉中方案的成功率
        rewards['effectiveness'] = self._calculate_effectiveness_reward(solution)
        
        # 完整性奖励：方案覆盖问题的全面程度
        rewards['completeness'] = self._calculate_completeness_reward(solution)
        
        # 可行性奖励：方案实施的难易程度
        rewards['feasibility'] = self._calculate_feasibility_reward(solution)
        
        # 创新性奖励：方案的新颖程度
        rewards['innovation'] = self._calculate_innovation_reward(solution)
        
        # 用户反馈奖励（如果有）
        if feedback is not None:
            rewards['user_feedback'] = self._calculate_feedback_reward(feedback)
        
        return rewards
    
    def _calculate_relevance_reward(self, solution: Dict, complaint: Dict) -> float:
        """计算相关性奖励"""
        # 简化实现：基于关键词匹配
        solution_text = solution.get('description', '').lower()
        complaint_text = complaint.get('problem_description', {}).get('event_description', '').lower()
        
        # 简单的关键词匹配
        common_words = len(set(solution_text.split()) & set(complaint_text.split()))
        total_words = len(set(complaint_text.split()))
        
        if total_words == 0:
            return 0.0
        
        return min(1.0, common_words / total_words)
    
    def _calculate_effectiveness_reward(self, solution: Dict) -> float:
        """计算有效性奖励"""
        # 简化实现：基于历史成功率
        success_rate = solution.get('historical_success_rate', 0.5)
        return success_rate
    
    def _calculate_completeness_reward(self, solution: Dict) -> float:
        """计算完整性奖励"""
        # 简化实现：基于措施数量
        actions = solution.get('actions', [])
        completeness_score = min(1.0, len(actions) / 5.0)  # 假设5个措施为完整
        return completeness_score
    
    def _calculate_feasibility_reward(self, solution: Dict) -> float:
        """计算可行性奖励"""
        # 简化实现：基于成本和时间
        cost = solution.get('estimated_cost', 1000)
        time = solution.get('estimated_time_days', 30)
        
        # 简单的可行性评分
        cost_score = max(0.0, 1.0 - cost / 10000.0)
        time_score = max(0.0, 1.0 - time / 90.0)
        
        return (cost_score + time_score) / 2.0
    
    def _calculate_innovation_reward(self, solution: Dict) -> float:
        """计算创新性奖励"""
        # 简化实现：基于新颖性
        is_novel = solution.get('is_novel', False)
        return 1.0 if is_novel else 0.5
    
    def _calculate_feedback_reward(self, feedback: Dict) -> float:
        """计算反馈奖励"""
        rating = feedback.get('rating', 3)  # 假设评分范围1-5
        return rating / 5.0

class ComplaintSolutionAgent:
    """完整的投诉解决方案代理"""
    
    def __init__(self, solutions_db: List[Dict], state_dim: int = 256, 
                 action_dim: int = 100):
        """
        初始化投诉解决方案代理
        
        Args:
            solutions_db: 解决方案数据库
            state_dim: 状态维度
            action_dim: 动作维度
        """
        self.solutions_db = solutions_db
        self.state_dim = state_dim
        self.action_dim = min(action_dim, len(solutions_db))
        
        # 环境和代理
        self.environment = ComplaintEnvironment(solutions_db)
        self.agent = PPOAgent(state_dim, self.action_dim)
        self.reward_function = RewardFunction()
        
        # 解决方案推荐器
        self.solution_recommender = SolutionRecommender(solutions_db)
        
    def recommend_solutions(self, complaint: Dict, top_k: int = 5) -> List[Dict]:
        """
        推荐解决方案
        
        Args:
            complaint: 投诉信息
            top_k: 返回前k个解决方案
            
        Returns:
            推荐的解决方案列表
        """
        # 重置环境
        state = self.environment.reset(complaint)
        
        # 选择最优动作
        action = self.agent.select_action(state, deterministic=True)
        
        # 获取解决方案
        solution = self.solutions_db[action]
        
        # 检索更多候选解决方案
        query_embedding = np.random.randn(128)  # 简化实现
        candidates = self.solution_recommender.retrieve_candidate_solutions(
            query_embedding, top_k * 2)
        
        # 使用强化学习代理重新排序
        ranked_solutions = self._rank_solutions(candidates, state, top_k)
        
        return ranked_solutions
    
    def _rank_solutions(self, solutions: List[Dict], state: np.ndarray, 
                       top_k: int) -> List[Dict]:
        """
        使用强化学习代理对解决方案进行排序
        
        Args:
            solutions: 解决方案列表
            state: 当前状态
            top_k: 返回前k个解决方案
            
        Returns:
            排序后的解决方案列表
        """
        # 简化实现：基于动作概率排序
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        action_probs = self.agent.policy_net(state_tensor).squeeze()
        
        # 为每个解决方案计算得分
        solution_scores = []
        for i, solution in enumerate(solutions[:self.action_dim]):
            score = action_probs[i].item() if i < len(action_probs) else 0.0
            solution_scores.append((solution, score))
        
        # 按得分排序
        solution_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 返回前k个解决方案
        ranked_solutions = [solution for solution, _ in solution_scores[:top_k]]
        return ranked_solutions
    
    def train_step(self, complaint: Dict, user_feedback: Optional[Dict] = None):
        """
        训练步骤
        
        Args:
            complaint: 投诉信息
            user_feedback: 用户反馈（可选）
        """
        # 重置环境
        state = self.environment.reset(complaint)
        
        # 选择动作
        action = self.agent.select_action(state)
        
        # 执行动作
        next_state, reward, done, info = self.environment.step(action)
        
        # 如果有用户反馈，更新奖励
        if user_feedback is not None:
            reward_components = self.reward_function.calculate_reward(
                info['solution'], complaint, user_feedback)
            # 组合奖励
            reward = sum(reward_components.values()) / len(reward_components)
        
        # 存储转移经验
        self.agent.store_transition(state, action, reward, next_state, done)
        
        # 更新代理
        self.agent.update()

def main():
    """主函数：演示强化学习模块使用"""
    print("强化学习模块演示")
    
    # 创建示例解决方案数据库
    solutions_db = [
        {
            'id': f'solution_{i}',
            'description': f'解决方案 {i} 描述',
            'actions': [f'措施 {j}' for j in range(i % 5 + 1)],
            'estimated_cost': random.randint(100, 5000),
            'estimated_time_days': random.randint(1, 60),
            'historical_success_rate': random.random(),
            'is_novel': random.random() > 0.7
        }
        for i in range(100)
    ]
    
    # 创建投诉解决方案代理
    agent = ComplaintSolutionAgent(solutions_db, state_dim=256, action_dim=50)
    
    # 创建示例投诉
    complaint = {
        'report_id': 'MDCC-2023-001',
        'product_and_customer_info': {
            'product_name': 'Scoop 18.1cc Light Blue Film Wrapped',
            'complaint_type': 'Micro test (SPC) result out of specification'
        },
        'problem_description': {
            'event_description': 'SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops'
        }
    }
    
    # 推荐解决方案
    recommended_solutions = agent.recommend_solutions(complaint, top_k=3)
    print(f"推荐了 {len(recommended_solutions)} 个解决方案")
    
    # 模拟训练步骤
    for i in range(5):
        agent.train_step(complaint)
        print(f"训练步骤 {i+1} 完成")
    
    print("强化学习模块演示完成")

if __name__ == "__main__":
    main()