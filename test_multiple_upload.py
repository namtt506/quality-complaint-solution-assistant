import os
from knowledge_base import KnowledgeBase

def test_multiple_file_upload():
    """测试多文件上传功能"""
    print("多文件上传功能测试")
    print("=" * 30)
    
    # 初始化知识库
    kb = KnowledgeBase()
    
    # 准备测试文件
    test_files = [
        {
            'filename': 'test_complaint_1.pdf',
            'file_type': 'pdf',
            'tags': ['测试', '投诉1']
        },
        {
            'filename': 'test_complaint_2.pdf',
            'file_type': 'pdf',
            'tags': ['测试', '投诉2']
        }
    ]
    
    # 检查文件是否存在
    existing_files = []
    for file_info in test_files:
        if os.path.exists(file_info['filename']):
            with open(file_info['filename'], 'rb') as f:
                file_bytes = f.read()
                existing_files.append({
                    'filename': file_info['filename'],
                    'file_bytes': file_bytes,
                    'file_type': file_info['file_type'],
                    'tags': file_info['tags']
                })
        else:
            print(f"警告: 文件 {file_info['filename']} 不存在")
    
    if not existing_files:
        print("没有找到测试文件")
        return
    
    print(f"准备上传 {len(existing_files)} 个文件")
    
    # 批量上传文件
    results = kb.upload_multiple_files(existing_files)
    
    # 显示结果
    print("\n上传结果:")
    success_count = 0
    duplicate_count = 0
    error_count = 0
    
    for result in results:
        if result["status"] == "success":
            success_count += 1
            print(f"✅ {result['filename']}: 上传成功 (ID: {result['file_id']})")
        elif result["status"] == "duplicate":
            duplicate_count += 1
            print(f"🔄 {result['filename']}: 文件已存在")
        else:
            error_count += 1
            print(f"❌ {result['filename']}: {result['message']}")
    
    print(f"\n总结:")
    print(f"- 成功: {success_count} 个文件")
    print(f"- 重复: {duplicate_count} 个文件")
    print(f"- 失败: {error_count} 个文件")
    
    # 显示知识库统计
    stats = kb.get_statistics()
    print(f"\n知识库统计:")
    print(f"- 总文件数: {stats['total_files']}")
    print(f"- 总大小: {stats['total_size']//1024//1024} MB")

if __name__ == "__main__":
    test_multiple_file_upload()