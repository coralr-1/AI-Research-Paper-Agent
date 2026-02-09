# 🎓 科研论文写作Agent - Claude单模型版

**只使用Claude完成所有论文写作任务**

## 主要改动

相比原双模型版本，这个版本：

| 特性 | 双模型版 | Claude单模型版 |
|------|---------|---------------|
| 协调/分析 | Claude | Claude |
| 内容生成 | ChatGPT | **Claude** |
| 翻译/LaTeX | ChatGPT | **Claude** |
| API依赖 | 2个API密钥 | **1个API密钥** |
| 配置复杂度 | 较高 | **简单** |

## 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                      用户输入                                │
│         (实验项目、代码、数据、图表、参考论文)                 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Claude (全能助手)                         │
│  • 理解用户意图                                              │
│  • 管理上下文/记忆                                           │
│  • 生成论文框架                                              │
│  • 生成各部分内容                                            │
│  • 翻译为英文                                                │
│  • LaTeX排版                                                 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      输出文件                                │
│     中文论文 (.md)  |  英文LaTeX (.tex)  |  参考文献 (.bib)   │
└─────────────────────────────────────────────────────────────┘
```

## 快速开始

### 1. 安装依赖

```bash
pip install anthropic gradio
```

### 2. 设置API密钥

```bash
export CLAUDE_API_KEY="your_claude_api_key"
# 或
export ANTHROPIC_API_KEY="your_anthropic_api_key"
```

### 3. 运行

**命令行交互：**
```bash
python write_agent_claude_only.py
```

**Python代码调用：**
```python
from write_agent_claude_only import ClaudeWriteAgent

# 创建Agent（可选不同模型）
agent = ClaudeWriteAgent(
    api_key="your_key",
    model="claude-sonnet-4-20250514"  # 推荐
    # model="claude-opus-4-20250514"   # 最强
    # model="claude-haiku-3-5-20241022"  # 快速
)

# 添加数据
agent.add_project_info("项目描述...")
agent.add_project_code("模型代码...")
agent.add_experiment_data("实验数据...")
agent.add_figure("图片描述")
agent.add_table("表格内容", "表格标题")

# 生成论文
full_paper = agent.generate_full_paper_cn()  # 中文版
latex_paper = agent.generate_full_latex()     # LaTeX版

# 保存
agent.save_outputs("output")
```

## 可选模型

| 模型 | 特点 | 适用场景 |
|------|------|---------|
| `claude-sonnet-4-20250514` | 性价比高，推荐 | 日常使用 |
| `claude-opus-4-20250514` | 最强能力 | 复杂论文、高质量要求 |
| `claude-haiku-3-5-20241022` | 快速、低成本 | 快速迭代、测试 |

## 工作流程

### 第一阶段：数据收集
- 用户上传实验代码/项目
- 用户上传实验数据
- 用户上传图表
- 用户上传参考论文

### 第二阶段：生成框架
- Claude分析用户输入
- Claude生成论文框架
- 确定图表放置位置

### 第三阶段：分模块生成
| 模块 | 输出 |
|------|------|
| 引言 | 引言部分（含参考文献引用） |
| 相关工作 | 3个小节的相关工作 |
| 方法 | 方法描述 + 公式 + 伪代码 |
| 实验结果 | 实验描述 + 图表引用 |
| 讨论 | 3个小节的讨论 |
| 结论 | 结论段落 |
| 摘要 | 摘要 + 关键词 |
| 参考文献 | 参考文献列表 |

### 第四阶段：翻译整合
- 引言相关工作 → LaTeX（带引用）
- 方法实验 → LaTeX（带图表、公式、算法）
- 参考文献 → BibTeX格式
- 尾部声明 → LaTeX

### 第五阶段：输出
- 完整中文论文
- 完整英文LaTeX论文
- 参考文献bib文件

## 输出文件

运行后在 `output/` 目录生成：

| 文件 | 说明 |
|------|------|
| `paper_chinese.md` | 完整中文论文 |
| `paper.tex` | 完整LaTeX论文 |
| `references.bib` | 参考文献BibTeX |
| `1_framework.md` | 论文框架 |
| `2_introduction_cn.md` | 中文引言 |
| `3_related_work_cn.md` | 中文相关工作 |
| `4_method_cn.md` | 中文方法 |
| `5_experiment_cn.md` | 中文实验 |
| `6_discussion_cn.md` | 中文讨论 |
| `7_conclusion_cn.md` | 中文结论 |
| `8_abstract_cn.md` | 中文摘要 |
| `9_references.md` | 参考文献列表 |

## 图表规则

- ✅ 方法部分：放置架构图、流程图
- ✅ 实验结果：放置结果图、对比表
- ❌ 引言：不放图
- ❌ 讨论：不放图
- ❌ 结论：不放图

## 命令行指令

```
📥 数据收集阶段
- 上传实验项目/代码/数据/图表
- 上传参考论文

📝 中文论文生成
- 生成框架
- 生成引言 / 相关工作 / 方法 / 实验结果 / 讨论 / 结论
- 生成摘要关键词
- 生成参考文献
- 生成完整论文

🔄 翻译为LaTeX
- 翻译引言相关工作
- 翻译方法实验（带图表）
- 翻译参考文献
- 生成尾部声明
- 生成完整LaTeX论文

💾 保存
- 保存所有文件
```

## API说明

### Claude API
- 获取地址：https://console.anthropic.com/
- 定价：https://www.anthropic.com/pricing

## 注意事项

1. **API费用**：Claude API会产生费用，Opus模型成本较高
2. **生成时间**：完整论文生成需要较长时间
3. **人工审核**：生成内容需要人工审核和修改
4. **学术诚信**：请合理使用，遵守学术规范

## 与双模型版本的对比

### 优点
- 只需要一个API密钥，配置更简单
- 不需要管理两个模型的协调
- Claude在长文本理解和学术写作方面表现优秀

### 可能的考虑
- 如果某些任务GPT-4表现更好，可以考虑回退到双模型版本
- 对于特定领域的论文，可能需要调整prompt

## License

MIT License
