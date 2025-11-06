import time
from auto_train_scheduler import AutoTrainScheduler
from knowledge_base import KnowledgeBase

def test_auto_train():
    """测试自动训练功能"""
    print("测试自动训练功能")
    print("=" * 30)
    
    # 创建自动训练调度器
    scheduler = AutoTrainScheduler(check_interval=10, min_training_samples=1)
    
    # 获取当前训练数据数量
    initial_count = scheduler.get_training_data_count()
    print(f"初始训练数据数量: {initial_count}")
    
    # 检查是否应该训练
    should_train = scheduler.should_train()
    print(f"是否应该训练: {should_train}")
    
    # 如果应该训练，执行一次训练
    if should_train:
        print("执行训练...")
        success = scheduler.train_model()
        print(f"训练结果: {'成功' if success else '失败'}")
    else:
        print("当前不需要训练")

if __name__ == "__main__":
    test_auto_train()