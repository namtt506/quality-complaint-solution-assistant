import json
import os
from data_integrity_and_kg_update import IntegratedDataManager, DataIntegrityChecker, KnowledgeGraphUpdater
from knowledge_base import KnowledgeBase

def test_data_integrity_and_kg_update():
    """测试数据完整性检查和知识图谱更新功能"""
    print("测试数据完整性检查和知识图谱更新功能")
    print("=" * 50)
    
    try:
        # 创建集成数据管理器
        print("1. 创建集成数据管理器...")
        data_manager = IntegratedDataManager()
        
        # 检查数据完整性
        print("2. 检查数据完整性...")
        completeness_stats = data_manager.integrity_checker.check_data_completeness()
        print(f"   数据完整性检查完成: {completeness_stats['total_files']} 个文件")
        
        # 验证训练数据
        print("3. 验证训练数据...")
        validation_result = data_manager.integrity_checker.validate_training_data()
        print(f"   训练数据验证完成:")
        print(f"     CCIR文件: {validation_result['ccir_file_exists']} (记录数: {validation_result['ccir_record_count']})")
        print(f"     Alpaca文件: {validation_result['alpaca_file_exists']} (记录数: {validation_result['alpaca_record_count']})")
        
        # 检查是否需要更新知识图谱
        print("4. 检查是否需要更新知识图谱...")
        needs_update = data_manager.kg_updater.check_if_update_needed()
        print(f"   知识图谱需要更新: {needs_update}")
        
        # 执行完整验证和更新流程
        print("5. 执行完整验证和更新流程...")
        result = data_manager.full_data_validation_and_update()
        print(f"   整体流程成功: {result['overall_success']}")
        
        print("\n测试完成!")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def test_with_sample_data():
    """使用示例数据测试功能"""
    print("\n使用示例数据测试功能")
    print("=" * 50)
    
    try:
        # 创建知识库实例
        kb = KnowledgeBase()
        
        # 添加一些测试数据
        print("1. 添加测试数据...")
        test_content = """
        投诉报告ID: TEST-001
        产品名称: 智能手机X1
        投诉类型: 性能问题
        问题描述: 设备在使用过程中频繁出现卡顿和死机现象，特别是在运行大型应用时。
        根本原因分析: 经过检测，发现是内存管理模块存在缺陷，导致内存泄漏。
        解决方案: 
        1. 更新系统固件至最新版本
        2. 优化内存管理算法
        预防措施: 
        1. 加强出厂前的性能测试
        2. 定期发布系统更新
        """
        
        # 添加测试文件
        success = kb.add_test_file("test_complaint_1.txt", test_content, ["性能问题", "内存管理"])
        if success:
            print("   测试文件添加成功")
        else:
            print("   测试文件添加失败")
        
        # 创建集成数据管理器
        print("2. 创建集成数据管理器...")
        data_manager = IntegratedDataManager()
        
        # 执行完整验证和更新流程
        print("3. 执行完整验证和更新流程...")
        result = data_manager.full_data_validation_and_update()
        print(f"   整体流程成功: {result['overall_success']}")
        
        print("\n示例数据测试完成!")
        
    except Exception as e:
        print(f"示例数据测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 运行测试
    test_data_integrity_and_kg_update()
    test_with_sample_data()