import os
from write_agent_claude_only import ClaudeWriteAgent

def example_usage():
    """基本使用示例"""
    
    # 获取API密钥
    api_key = os.environ.get("CLAUDE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("请先设置 CLAUDE_API_KEY 环境变量")
        return
    
    # 创建Agent
    agent = ClaudeWriteAgent(
        api_key=api_key,
        model="claude-sonnet-4-20250514"  # 可选: claude-opus-4-20250514, claude-haiku-3-5-20241022
    )
    
    # ==================== 第一步：添加项目数据 ====================
    
    # 1. 添加项目描述
    agent.add_project_info("""
    本研究提出了一种基于图对比学习的节点分类方法。
    通过构建正负样本对，利用对比损失函数学习节点表示，
    在多个基准数据集上取得了优异的性能。
    """)
    
    # 2. 添加模型代码
    agent.add_project_code("""
import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphContrastiveLearning(nn.Module):
    def __init__(self, feature_dim, temperature=0.5):
        super(GraphContrastiveLearning, self).__init__()
        self.temperature = temperature
        self.feature_dim = feature_dim
        
    def forward(self, features):
        # 计算相似度矩阵
        sim_matrix = F.cosine_similarity(features.unsqueeze(1), 
                                         features.unsqueeze(0), dim=-1) / self.temperature
        labels = torch.arange(features.size(0)).cuda()
        
        # 计算对比损失
        loss = F.cross_entropy(sim_matrix, labels)
        return loss
    """)
    
    # 3. 添加实验数据
    agent.add_experiment_data("""
    数据集：Cora, Citeseer, Pubmed
    
    实验结果：
    | 方法 | Cora | Citeseer | Pubmed |
    |------|------|----------|--------|
    | GCN  | 81.5 | 70.3     | 79.0   |
    | GAT  | 83.0 | 72.5     | 79.0   |
    | Ours | 85.2 | 74.1     | 81.3   |
    
    消融实验显示对比损失贡献了约2%的性能提升。
    """)
    
    # 4. 添加图表描述
    agent.add_figure("模型整体架构图，展示了编码器、对比学习模块和分类器的连接关系")
    agent.add_figure("在三个数据集上的收敛曲线对比图")
    
    # 5. 添加表格
    agent.add_table(
        content="""
        | 方法 | Cora | Citeseer | Pubmed |
        |------|------|----------|--------|
        | GCN  | 81.5 | 70.3     | 79.0   |
        | GAT  | 83.0 | 72.5     | 79.0   |
        | Ours | 85.2 | 74.1     | 81.3   |
        """,
        caption="不同方法在三个数据集上的分类准确率对比"
    )
    
    # ==================== 第二步：生成论文各部分 ====================
    
    # 方式1：逐个生成（便于检查和修改）
    print("\n" + "="*50)
    print("开始逐个生成论文各部分...")
    print("="*50)
    
    # 生成框架
    print("\n>>> 生成论文框架...")
    framework = agent.generate_framework()
    print(framework[:500] + "...")
    
    # 生成方法部分
    print("\n>>> 生成方法部分...")
    method = agent.generate_method()
    print(method[:500] + "...")
    
    # 生成实验部分
    print("\n>>> 生成实验部分...")
    experiment = agent.generate_experiment()
    print(experiment[:500] + "...")
    
    # 方式2：一键生成完整论文（注释掉以避免重复生成）
    # print("\n>>> 生成完整中文论文...")
    # full_paper = agent.generate_full_paper_cn()
    
    # ==================== 第三步：保存输出 ====================
    
    agent.save_outputs("output")
    print("\n✅ 所有文件已保存到 output/ 目录")


def example_full_pipeline():
    """完整流程示例：从数据到LaTeX论文"""
    
    api_key = os.environ.get("CLAUDE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("请先设置 CLAUDE_API_KEY 环境变量")
        return
    
    agent = ClaudeWriteAgent(api_key=api_key)
    
    # 添加数据（简化版）
    agent.add_project_info("基于深度学习的图像分类研究")
    agent.add_project_code("# CNN模型代码...")
    agent.add_experiment_data("在ImageNet上达到95%准确率...")
    
    # 一键生成完整中文论文
    print(">>> 生成完整中文论文...")
    chinese_paper = agent.generate_full_paper_cn()
    
    # 一键生成完整LaTeX论文
    print(">>> 生成完整LaTeX论文...")
    latex_paper = agent.generate_full_latex()
    
    # 保存
    agent.save_outputs("output_full")
    print("✅ 完成！")


if __name__ == "__main__":
    print("="*60)
    print("科研论文写作Agent - 使用示例")
    print("="*60)
    
    print("\n选择示例：")
    print("1. 基本使用（逐步生成）")
    print("2. 完整流程（一键生成）")
    
    choice = input("\n请选择 (1/2): ").strip() or "1"
    
    if choice == "1":
        example_usage()
    else:
        example_full_pipeline()
