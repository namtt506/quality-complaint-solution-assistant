import os
import json
import sqlite3
import hashlib
from datetime import datetime
from typing import List, Dict, Any, Optional
from io import BytesIO
import PyPDF2
import jieba

class KnowledgeBase:
    """知识库管理类，用于存储和检索客户投诉文件"""
    
    def __init__(self, db_path: str = "knowledge_base.db"):
        """
        初始化知识库
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """初始化数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 创建文件表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS complaint_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_hash TEXT UNIQUE NOT NULL,
                upload_time TIMESTAMP NOT NULL,
                file_size INTEGER NOT NULL,
                file_type TEXT NOT NULL,
                content TEXT,
                parsed_data TEXT,
                tags TEXT
            )
        ''')
        
        # 创建知识库元数据表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS knowledge_metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def extract_text_from_pdf(self, file_bytes: bytes) -> str:
        """
        从PDF文件字节中提取文本
        
        Args:
            file_bytes: PDF文件的字节内容
        
        Returns:
            提取的文本内容
        """
        try:
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            
            # 提取所有页面的文本
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    
                    # 处理可能的编码问题
                    if page_text:
                        # 尝试修复编码问题
                        page_text = self._fix_encoding(page_text)
                        
                        # 清理文本中的特殊字符
                        page_text = self._clean_text(page_text)
                        text += page_text + "\n"
                    else:
                        # 如果页面没有文本内容，添加一个占位符
                        text += f"[第{page_num + 1}页: 无可提取文本内容]\n"
                except Exception as page_error:
                    text += f"[第{page_num + 1}页提取错误: {str(page_error)}]\n"
        
            # 确保返回的是UTF-8编码的字符串
            if isinstance(text, bytes):
                text = text.decode('utf-8')
        
            # 检查是否提取到内容
            if not text.strip():
                # 尝试使用替代方法
                text = self._extract_text_alternative(file_bytes)
        
            return text
        except Exception as e:
            # 如果PyPDF2失败，返回一个错误信息而不是空字符串
            error_msg = f"[PDF提取失败: {str(e)}]"
            return error_msg

    def _fix_encoding(self, text: str) -> str:
        """
        修复文本编码问题
    
        Args:
            text: 原始文本
        
        Returns:
            修复后的文本
        """
        if not text:
            return text
        
        # 如果文本看起来像是乱码，尝试重新编码
        if self._contains_garbled_text(text):
            # 尝试不同的解码方式
            try:
                # 如果是bytes类型，尝试不同的解码
                if isinstance(text, bytes):
                    # 尝试UTF-8
                    try:
                        return text.decode('utf-8')
                    except:
                        # 尝试GBK
                        try:
                            return text.decode('gbk')
                        except:
                            # 尝试Latin1
                            try:
                                return text.decode('latin1')
                            except:
                                return str(text)
                else:
                    # 对于字符串，尝试重新编码
                    try:
                        # 转换为bytes再重新解码
                        byte_text = text.encode('latin1')
                        return byte_text.decode('utf-8')
                    except:
                        return text
            except:
                return text
        else:
            return text

    def _extract_text_alternative(self, file_bytes: bytes) -> str:
        """
        替代的文本提取方法
        
        Args:
            file_bytes: PDF文件的字节内容
        
        Returns:
            提取的文本内容
        """
        try:
            # 尝试使用不同的参数提取文本
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    # 尝试不同的提取参数
                    page_text = page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False)
                    if not page_text:
                        page_text = page.extract_text()
                        
                    if page_text:
                        # 清理文本
                        page_text = self._clean_text(page_text)
                        text += page_text + "\n"
                    else:
                        text += f"[第{page_num + 1}页: 无法提取文本内容]\n"
                except Exception as e:
                    text += f"[第{page_num + 1}页处理错误: {str(e)}]\n"
            
            return text
        except Exception as e:
            return f"[替代提取方法失败: {str(e)}]"

    def _clean_text(self, text: str) -> str:
        """
        清理文本中的特殊字符和乱码
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        if not text:
            return text
        
        # 移除明显的乱码字符模式
        # 例如：Ã¥Â®Â¢ (乱码的中文字符)
        import re
        
        # 移除连续的非打印字符
        text = re.sub(r'[^\x20-\x7E\u4e00-\u9fff\n\r\t]', '', text)
        
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 移除开头和结尾的空白字符
        text = text.strip()
        
        return text

    def calculate_file_hash(self, file_bytes: bytes) -> str:
        """
        计算文件的哈希值
        
        Args:
            file_bytes: 文件的字节内容
            
        Returns:
            文件的SHA256哈希值
        """
        return hashlib.sha256(file_bytes).hexdigest()
    
    def upload_file(self, filename: str, file_bytes: bytes, file_type: str = "pdf", tags: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        上传文件到知识库
        
        Args:
            filename: 文件名
            file_bytes: 文件字节内容
            file_type: 文件类型
            tags: 文件标签
            
        Returns:
            上传结果信息
        """
        # 计算文件哈希值
        file_hash = self.calculate_file_hash(file_bytes)
        
        # 检查文件是否已存在
        existing_file = self.get_file_by_hash(file_hash)
        if existing_file:
            return {
                "status": "duplicate",
                "message": "文件已存在于知识库中",
                "file_id": existing_file["id"]
            }
        
        # 提取文件内容（如果是PDF）
        content = ""
        if file_type.lower() == "pdf":
            content = self.extract_text_from_pdf(file_bytes)
        
        # 插入数据库
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO complaint_files 
            (filename, file_hash, upload_time, file_size, file_type, content, tags)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            filename,
            file_hash,
            datetime.now(),
            len(file_bytes),
            file_type,
            content,
            json.dumps(tags) if tags else None
        ))
        
        file_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return {
            "status": "success",
            "message": "文件上传成功",
            "file_id": file_id,
            "file_hash": file_hash
        }
    
    def upload_multiple_files(self, files: List[Dict[str, Any]], tags: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        批量上传文件到知识库
        
        Args:
            files: 文件列表，每个文件包含 'filename' 和 'file_bytes' 键
            tags: 所有文件的通用标签
            
        Returns:
            上传结果列表
        """
        results = []
        
        for file_info in files:
            try:
                filename = file_info['filename']
                file_bytes = file_info['file_bytes']
                file_type = file_info.get('file_type', 'pdf')
                file_tags = file_info.get('tags', tags)  # 使用文件特定标签或通用标签
                
                result = self.upload_file(filename, file_bytes, file_type, file_tags)
                result['filename'] = filename  # 添加文件名到结果中
                results.append(result)
            except Exception as e:
                results.append({
                    "status": "error",
                    "message": f"上传文件 {file_info.get('filename', 'unknown')} 失败: {str(e)}",
                    "filename": file_info.get('filename', 'unknown')
                })
        
        return results
    
    def get_file_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """
        根据哈希值获取文件信息
        
        Args:
            file_hash: 文件哈希值
            
        Returns:
            文件信息或None
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM complaint_files WHERE file_hash = ?', (file_hash,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return {
                "id": row[0],
                "filename": row[1],
                "file_hash": row[2],
                "upload_time": row[3],
                "file_size": row[4],
                "file_type": row[5],
                "content": row[6],
                "parsed_data": row[7],
                "tags": json.loads(row[8]) if row[8] else None
            }
        
        return None
    
    def get_file_by_id(self, file_id: int) -> Optional[Dict[str, Any]]:
        """
        根据ID获取文件信息
        
        Args:
            file_id: 文件ID
            
        Returns:
            文件信息或None
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM complaint_files WHERE id = ?', (file_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return {
                "id": row[0],
                "filename": row[1],
                "file_hash": row[2],
                "upload_time": row[3],
                "file_size": row[4],
                "file_type": row[5],
                "content": row[6],
                "parsed_data": row[7],
                "tags": json.loads(row[8]) if row[8] else None
            }
        
        return None
    
    def list_all_files(self) -> List[Dict[str, Any]]:
        """
        列出所有文件
        
        Returns:
            文件列表
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT id, filename, file_hash, upload_time, file_size, file_type, tags FROM complaint_files')
        rows = cursor.fetchall()
        
        conn.close()
        
        return [
            {
                "id": row[0],
                "filename": row[1],
                "file_hash": row[2],
                "upload_time": row[3],
                "file_size": row[4],
                "file_type": row[5],
                "tags": json.loads(row[6]) if row[6] else None
            }
            for row in rows
        ]
    
    def search_files(self, query: str, tags: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        搜索文件
        
        Args:
            query: 搜索查询
            tags: 标签过滤
            
        Returns:
            匹配的文件列表
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 构建查询条件
        sql = 'SELECT id, filename, file_hash, upload_time, file_size, file_type, tags FROM complaint_files WHERE '
        params = []
        
        conditions = []
        
        # 增强内容搜索 - 支持更灵活的匹配
        if query:
            # 分词搜索，提高检索准确性
            query_terms = list(jieba.cut(query))
            query_conditions = []
            
            # 对每个分词进行搜索
            for term in query_terms:
                if len(term.strip()) > 0:  # 忽略空字符串
                    query_conditions.append('(filename LIKE ? OR content LIKE ?)')
                    params.extend([f'%{term}%', f'%{term}%'])
            
            if query_conditions:
                conditions.append('(' + ' OR '.join(query_conditions) + ')')
        
        # 标签过滤
        if tags:
            tag_conditions = []
            for tag in tags:
                tag_conditions.append('tags LIKE ?')
                params.append(f'%{tag}%')
            conditions.append('(' + ' OR '.join(tag_conditions) + ')')
        
        if conditions:
            sql += ' AND '.join(conditions)
        else:
            sql = sql[:-7]  # 移除 WHERE
        
        sql += ' ORDER BY upload_time DESC'
        
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        
        conn.close()
        
        # 过滤掉包含乱码的文件
        filtered_results = []
        for row in rows:
            result = {
                "id": row[0],
                "filename": row[1],
                "file_hash": row[2],
                "upload_time": row[3],
                "file_size": row[4],
                "file_type": row[5],
                "tags": json.loads(row[6]) if row[6] else None
            }
            
            # 检查是否是有效结果（不包含乱码）
            if self._is_valid_search_result(result):
                filtered_results.append(result)
        
        return filtered_results

    def get_file_content_with_context(self, file_id: int, query: str = "", context_length: int = 1000) -> Dict[str, Any]:
        """
        获取文件内容及查询词的上下文（增加上下文长度）
        
        Args:
            file_id: 文件ID
            query: 查询词
            context_length: 上下文长度（从500增加到1000）
            
        Returns:
            文件内容和匹配信息
        """
        file_info = self.get_file_by_id(file_id)
        if not file_info or not file_info["content"]:
            return file_info or {}
        
        content = file_info["content"]
        matches = []
        
        if query:
            # 查找所有匹配位置
            start = 0
            while True:
                pos = content.lower().find(query.lower(), start)
                if pos == -1:
                    break
                # 获取匹配周围的上下文
                context_start = max(0, pos - context_length)
                context_end = min(len(content), pos + len(query) + context_length)
                context = content[context_start:context_end]
                matches.append({
                    "position": pos,
                    "context": context,
                    "matched_text": content[pos:pos+len(query)],
                    "context_start": context_start,
                    "context_end": context_end
                })
                start = pos + 1
    
        file_info["matches"] = matches
        return file_info

    def search_files_by_content(self, query: str) -> List[Dict[str, Any]]:
        """
        基于文件内容的精确搜索（增强搜索能力）
        
        Args:
            query: 搜索查询
            
        Returns:
            匹配的文件列表，包含匹配位置信息
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 获取所有文件的内容
            cursor.execute('SELECT id, filename, content, upload_time, file_size, file_type, tags FROM complaint_files')
            rows = cursor.fetchall()
            
            conn.close()
            
            matched_files = []
            for row in rows:
                file_id, filename, content, upload_time, file_size, file_type, tags_json = row
                
                if content:
                    # 分解查询字符串，支持多关键词搜索
                    # 移除中文连接词，只保留关键信息
                    search_query = query.replace("的", " ").replace("和", " ").replace("与", " ")
                    search_terms = [term.strip() for term in search_query.split() if term.strip()]
                    
                    # 如果没有有效的搜索词，使用原始查询
                    if not search_terms:
                        search_terms = [query]
                    
                    # 初始化变量
                    all_terms_found = True
                    term_matches = []
                    
                    # 检查是否所有搜索词都在内容中
                    for term in search_terms:
                        # 标准化术语以处理空格问题
                        normalized_term = term.replace("MDCC-", "MDCC -").replace(" - ", "-")
                        normalized_content = content.replace("MDCC -", "MDCC-")
                        
                        # 检查术语是否匹配（支持原始或标准化形式）
                        term_found = (term.lower() in content.lower() or 
                                    term.lower() in normalized_content.lower() or
                                    normalized_term.lower() in content.lower() or
                                    normalized_term.lower() in normalized_content.lower())
                        
                        if term_found:
                            # 找到术语的匹配位置
                            matches = []
                            search_strings = [term, normalized_term]
                            
                            for search_str in search_strings:
                                start = 0
                                while True:
                                    pos = content.lower().find(search_str.lower(), start)
                                    if pos == -1:
                                        break
                                    # 获取匹配周围的上下文（增加上下文长度）
                                    context_start = max(0, pos - 500)
                                    context_end = min(len(content), pos + len(search_str) + 500)
                                    context = content[context_start:context_end]
                                    matches.append({
                                        "position": pos,
                                        "context": context,
                                        "matched_text": content[pos:pos+len(search_str)]
                                    })
                                    start = pos + 1
                            
                            if matches:
                                term_matches.extend(matches)
                        else:
                            all_terms_found = False
                            break
                    
                    if all_terms_found and term_matches:
                        # 去重匹配项
                        unique_matches = []
                        seen_positions = set()
                        for match in term_matches:
                            if match["position"] not in seen_positions:
                                unique_matches.append(match)
                                seen_positions.add(match["position"])
                        
                        matched_files.append({
                            "id": file_id,
                            "filename": filename,
                            "upload_time": upload_time,
                            "file_size": file_size,
                            "file_type": file_type,
                            "tags": json.loads(tags_json) if tags_json else None,
                            "matches": unique_matches[:10],  # 增加匹配数量限制从5到10
                            "match_count": len(unique_matches)
                        })
            
            # 按匹配数量排序
            matched_files.sort(key=lambda x: x["match_count"], reverse=True)
            
            return matched_files
        except Exception as e:
            print(f"搜索文件内容时出错: {str(e)}")
            return []
    
    def _is_valid_search_result(self, result: Dict[str, Any]) -> bool:
        """
        检查搜索结果是否有效（不包含乱码）
        
        Args:
            result: 搜索结果
            
        Returns:
            是否有效
        """
        # 获取完整文件信息以检查内容
        full_file = self.get_file_by_id(result['id'])
        if not full_file or not full_file['content']:
            return True  # 没有内容的文件仍然有效
        
        content = full_file['content']
        
        # 检查是否包含大量乱码字符
        if self._contains_garbled_text(content):
            return False
        
        return True

    def _contains_garbled_text(self, text: str) -> bool:
        """
        检查文本是否包含乱码
        
        Args:
            text: 文本内容
            
        Returns:
            是否包含乱码
        """
        if not text:
            return False
        
        # 检查乱码字符的比例
        total_chars = min(len(text), 100)  # 只检查前100个字符
        if total_chars == 0:
            return False
        
        garbled_chars = 0
        for i in range(total_chars):
            char = text[i]
            # 检查是否是乱码字符（如 "Ã¥Â®Â¢" 这样的字符）
            if ord(char) > 127 and not ('\u4e00' <= char <= '\u9fff'):
                garbled_chars += 1
        
        # 如果乱码字符超过30%，则认为是乱码
        return (garbled_chars / total_chars) > 0.3

    def update_parsed_data(self, file_id: int, parsed_data: Dict[str, Any]) -> bool:
        """
        更新文件的解析数据
        
        Args:
            file_id: 文件ID
            parsed_data: 解析后的数据
            
        Returns:
            更新是否成功
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE complaint_files 
            SET parsed_data = ? 
            WHERE id = ?
        ''', (json.dumps(parsed_data), file_id))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return success
    
    def get_parsed_data_for_training(self) -> List[Dict[str, Any]]:
        """
        获取用于训练的解析数据
        
        Returns:
            解析数据列表
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT id, filename, parsed_data FROM complaint_files WHERE parsed_data IS NOT NULL')
        rows = cursor.fetchall()
        
        conn.close()
        
        result = []
        for row in rows:
            try:
                parsed_data = json.loads(row[2]) if row[2] else None
                if parsed_data:
                    result.append({
                        "file_id": row[0],
                        "filename": row[1],
                        "data": parsed_data
                    })
            except json.JSONDecodeError:
                continue
        
        return result
    
    def delete_file(self, file_id: int) -> bool:
        """
        删除文件
        
        Args:
            file_id: 文件ID
            
        Returns:
            删除是否成功
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM complaint_files WHERE id = ?', (file_id,))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return success
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取知识库统计信息
        
        Returns:
            统计信息
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 总文件数
        cursor.execute('SELECT COUNT(*) FROM complaint_files')
        total_files = cursor.fetchone()[0]
        
        # 总文件大小
        cursor.execute('SELECT SUM(file_size) FROM complaint_files')
        total_size = cursor.fetchone()[0] or 0
        
        # 按文件类型统计
        cursor.execute('SELECT file_type, COUNT(*) FROM complaint_files GROUP BY file_type')
        file_types = dict(cursor.fetchall())
        
        # 最近上传时间
        cursor.execute('SELECT MAX(upload_time) FROM complaint_files')
        last_upload = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "total_files": total_files,
            "total_size": total_size,
            "file_types": file_types,
            "last_upload": last_upload
        }
    
    def add_test_file(self, filename: str, content: str, tags: Optional[List[str]] = None) -> bool:
        """
        添加测试文件到知识库（用于测试目的）
        
        Args:
            filename: 文件名
            content: 文件内容
            tags: 文件标签
            
        Returns:
            是否添加成功
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 检查文件是否已存在
            cursor.execute('SELECT id FROM complaint_files WHERE filename = ?', (filename,))
            if cursor.fetchone():
                print(f"文件 {filename} 已存在")
                conn.close()
                return False
            
            # 插入测试文件
            cursor.execute('''
                INSERT INTO complaint_files 
                (filename, file_hash, upload_time, file_size, file_type, content, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                filename,
                f"test_hash_{filename}",  # 简单的哈希值
                datetime.now(),
                len(content),
                "txt",
                content,
                json.dumps(tags) if tags else None
            ))
            
            conn.commit()
            conn.close()
            print(f"测试文件 {filename} 添加成功")
            return True
        except Exception as e:
            print(f"添加测试文件失败: {str(e)}")
            return False

def main():
    """主函数：演示知识库使用"""
    print("知识库管理模块演示")
    
    # 创建知识库实例
    kb = KnowledgeBase()
    print("知识库初始化完成")
    
    # 显示统计信息
    stats = kb.get_statistics()
    print(f"知识库统计: {stats}")
    
    print("\n知识库管理模块初始化完成")

if __name__ == "__main__":
    main()