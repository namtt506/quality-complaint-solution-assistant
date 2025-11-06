from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
import os

def create_sample_pdf():
    """创建一个示例PDF文件"""
    # 创建PDF文件
    c = canvas.Canvas("sample_complaint.pdf", pagesize=letter)
    width, height = letter
    
    # 设置字体和大小
    c.setFont("Helvetica", 12)
    
    # 读取文本文件内容
    with open("sample_complaint.txt", "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    # 在PDF中绘制文本
    y_position = height - 50
    for line in lines:
        c.drawString(50, y_position, line.strip())
        y_position -= 15
    
    # 保存PDF
    c.save()
    print("sample_complaint.pdf 创建成功")

if __name__ == "__main__":
    create_sample_pdf()