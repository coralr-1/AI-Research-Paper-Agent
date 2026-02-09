"""
科研论文写作Agent - Claude单模型版本
只使用Claude完成所有任务：协调、内容生成、翻译、LaTeX排版

工作流程:
1. 接收用户输入 → Claude记住上下文
2. 用户发送指令 → Claude分析并生成内容
3. break分类 → 根据任务类型输出不同部分
4. 最终整合翻译 → 输出LaTeX格式论文
"""

import os
import json
import re
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import anthropic


# ==================== 数据模型 ====================

class TaskType(Enum):
    """任务类型枚举 - 对应流程图中的break分类"""
    COLLECT_DATA = "collect_data"           # 收集数据阶段
    FRAMEWORK = "framework"                  # 生成框架
    INTRODUCTION = "introduction"            # 引言部分
    RELATED_WORK = "related_work"           # 相关工作
    METHOD = "method"                        # 方法部分
    EXPERIMENT = "experiment"                # 实验结果
    DISCUSSION = "discussion"                # 讨论部分
    CONCLUSION = "conclusion"                # 结论部分
    ABSTRACT = "abstract"                    # 摘要关键词
    REFERENCES = "references"                # 参考文献
    TRANSLATE_INTRO = "translate_intro"      # 翻译引言相关工作
    TRANSLATE_METHOD = "translate_method"    # 翻译方法实验(带图表)
    TRANSLATE_REFS = "translate_refs"        # 翻译参考文献
    TRANSLATE_TAIL = "translate_tail"        # 翻译尾部声明
    FULL_LATEX = "full_latex"                # 完整LaTeX输出


@dataclass
class PaperContext:
    """论文上下文 - Claude记忆的所有信息"""
    # 用户输入的原始数据
    project_code: str = ""                # 实验代码项目
    project_description: str = ""          # 项目描述
    experiment_data: str = ""              # 实验数据
    model_method: str = ""                 # 模型主函数方法
    
    # 图表信息
    figures: List[Dict] = field(default_factory=list)
    tables: List[Dict] = field(default_factory=list)
    
    # 参考论文
    reference_papers: List[str] = field(default_factory=list)
    
    # 生成的中文内容
    framework: str = ""
    title: str = ""
    abstract_cn: str = ""
    keywords_cn: str = ""
    introduction_cn: str = ""
    related_work_cn: str = ""
    method_cn: str = ""
    experiment_cn: str = ""
    discussion_cn: str = ""
    conclusion_cn: str = ""
    references_list: str = ""
    
    # 生成的LaTeX内容
    intro_latex: str = ""
    related_latex: str = ""
    method_latex: str = ""
    experiment_latex: str = ""
    discussion_latex: str = ""
    conclusion_latex: str = ""
    abstract_latex: str = ""
    refs_latex: str = ""
    tail_latex: str = ""
    
    # 完整输出
    full_paper_cn: str = ""
    full_paper_latex: str = ""


# ==================== Claude客户端 ====================

class ClaudeClient:
    """Claude客户端 - 用于所有任务"""
    
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
    
    def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.7, max_tokens: int = 8192) -> str:
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt if system_prompt else "你是一个专业的科研论文写作助手。",
                messages=[{"role": "user", "content": prompt}]
            )
            return message.content[0].text
        except Exception as e:
            return f"❌ Claude API错误: {str(e)}"


# ==================== Prompt模板 ====================

class PromptTemplates:
    """Prompt模板集合"""
    
    SYSTEM_WRITER = """你是一个专业的SCI论文写作专家，同时精通中英文学术写作。
你擅长：
1. 撰写高质量的学术论文
2. 正确引用图表和参考文献
3. 使用专业的学术语言
4. 生成规范的LaTeX格式内容
5. 将中文学术内容准确翻译为英文

论文结构要求：
- 标题、摘要、关键词
- 1.引言 2.相关工作 3.方法 4.实验结果 5.讨论 6.结论
- 参考文献

图表规则：
- 引言、讨论、结论部分不放图
- 方法和实验结果部分放置图表
- 引用格式：如图X所示、如表X所示"""

    @staticmethod
    def framework_prompt(context: PaperContext) -> str:
        figures_info = "\n".join([f"图{i+1}: {f.get('description', '')}" for i, f in enumerate(context.figures)])
        tables_info = "\n".join([f"表{i+1}: {t.get('caption', '')}" for i, t in enumerate(context.tables)])
        
        return f"""请根据以下实验项目信息，生成一篇专业的SCI论文框架：

## 项目描述
{context.project_description}

## 实验代码/方法
{context.model_method}

## 实验数据
{context.experiment_data}

## 可用图表
{figures_info if figures_info else "暂无"}
{tables_info if tables_info else "暂无"}

## 要求
1. 生成中文论文框架
2. 结构：标题、摘要、关键词、1.引言、2.相关工作、3.方法、4.实验结果、5.讨论、6.结论
3. 需要重新整理图表顺序，以文章内容为准
4. 引言、讨论、结论部分不放图
5. 为每个章节写出主要内容概述
6. 标注图表的建议放置位置"""

    @staticmethod
    def method_prompt(context: PaperContext) -> str:
        figures_info = "\n".join([f"图{i+1}: {f.get('description', '')}" for i, f in enumerate(context.figures)])
        tables_info = "\n".join([f"表{i+1}: {t.get('caption', '')}\n内容:\n{t.get('content', '')}" for i, t in enumerate(context.tables)])
        
        return f"""请撰写论文的方法部分：

## 项目信息
{context.project_description}

## 模型/方法代码
{context.model_method}

## 可用图表
{figures_info}
{tables_info}

## 方法部分写作要求（非常重要）
1. 详细描述方法，需要加上公式
2. 详细说明每个图
3. 文章内容连贯
4. 在文章中引用图（如图X所示）
5. 加入一个核心算法的伪代码（英文），并在文章中引用（如算法1所示）
6. 公式需要清晰标注，使用 $公式$ 或 $$公式$$ 格式
7. 表格保持原样，在文章中引用并显示（如表X所示）
8. 告诉我图表的放置位置（用【图X放置于此】标注）
9. 表名也要显示出来

请用中文撰写，伪代码用英文。"""

    @staticmethod
    def experiment_prompt(context: PaperContext) -> str:
        figures_info = "\n".join([f"图{i+1}: {f.get('description', '')}" for i, f in enumerate(context.figures)])
        tables_info = "\n".join([f"表{i+1}: {t.get('caption', '')}\n内容:\n{t.get('content', '')}" for i, t in enumerate(context.tables)])
        
        return f"""请撰写论文的实验结果部分：

## 实验数据
{context.experiment_data}

## 可用图表
{figures_info}
{tables_info}

## 实验结果写作要求（非常重要）
1. 详细描述实验设置和结果
2. 详细说明每个图或表
3. 文章内容连贯
4. 描述顺序：先写使用图表的动机，再描述图表内容
5. 在文章中引用图表
6. 图表放置在合理位置（用【图X放置于此】标注）
7. 表格保持原样，需要在文章中显示
8. 表名也要显示出来

请用中文撰写。"""

    @staticmethod
    def introduction_prompt(context: PaperContext) -> str:
        refs = "\n".join([f"论文{i+1}:\n{p[:1500]}..." for i, p in enumerate(context.reference_papers)])
        
        return f"""请撰写论文的引言部分：

## 论文框架
{context.framework}

## 参考论文（必须引用）
{refs if refs else "暂无提供的参考论文"}

## 引言写作要求（按此模板）
第一段：研究背景+研究动机
- 介绍研究领域的重要性
- 说明当前研究的必要性

第二段：研究空白+研究不足，因此我们的研究解决了：
（1）xxx
（2）xxx
（3）xxx

第三段：本文文章安排如下：第二章xxxx；第三章xxxxx；.......

## 其他要求
- 引用格式：[1] [2]
- 引言部分不放图
- 我给你的论文必须引用
- 需要详细的研究背景和动机

请用中文撰写。"""

    @staticmethod
    def related_work_prompt(context: PaperContext) -> str:
        refs = "\n".join([f"论文{i+1}:\n{p[:1500]}..." for i, p in enumerate(context.reference_papers)])
        
        return f"""请撰写论文的相关工作部分：

## 论文主题
{context.project_description}

## 参考论文（必须引用）
{refs if refs else "暂无"}

## 相关工作写作要求
1. 分为3个小节，成段描述
2. 引用的参考文献需要和文章主题接近
3. 我给你的论文必须引用
4. 引用格式：[1] [2]
5. 相关工作部分不放图

请用中文撰写。"""

    @staticmethod
    def discussion_prompt(context: PaperContext) -> str:
        return f"""请撰写论文的讨论部分：

## 方法部分内容
{context.method_cn[:2000] if context.method_cn else "待生成"}

## 实验结果内容
{context.experiment_cn[:2000] if context.experiment_cn else "待生成"}

## 讨论写作要求
1. 分成三个小节
2. 需要引用合适的参考文献 [1] [2]
3. 讨论部分不放图
4. 分析实验结果的意义
5. 与现有工作对比
6. 讨论局限性和未来工作

请用中文撰写。"""

    @staticmethod
    def conclusion_prompt(context: PaperContext) -> str:
        return f"""请撰写论文的结论部分：

## 方法摘要
{context.method_cn[:1000] if context.method_cn else "待生成"}

## 实验结果摘要
{context.experiment_cn[:1000] if context.experiment_cn else "待生成"}

## 结论写作要求
1. 按照SCI要求撰写
2. 一段即可
3. 不需要引用参考文献
4. 不放图表
5. 总结主要贡献和发现

请用中文撰写。"""

    @staticmethod
    def abstract_prompt(context: PaperContext) -> str:
        return f"""请撰写论文的摘要和关键词：

## 论文各部分内容
引言：{context.introduction_cn[:500] if context.introduction_cn else "待生成"}
方法：{context.method_cn[:500] if context.method_cn else "待生成"}
实验：{context.experiment_cn[:500] if context.experiment_cn else "待生成"}
结论：{context.conclusion_cn if context.conclusion_cn else "待生成"}

## 摘要写作要求
1. 按照SCI要求撰写
2. 一段，约200-300字
3. 包含研究目的、方法、主要结果和结论
4. 提供5-8个关键词

输出格式：
摘要：
xxx

关键词：xxx; xxx; xxx; xxx; xxx

请用中文撰写。"""

    @staticmethod
    def references_prompt(context: PaperContext, num_refs: int = 20) -> str:
        refs = "\n".join([f"论文{i+1}:\n{p}" for i, p in enumerate(context.reference_papers)])
        
        return f"""请筛选和整理参考文献：

## 研究主题
{context.project_description}

## 提供的论文
{refs if refs else "无提供的论文，请基于研究主题生成相关参考文献"}

## 要求
1. 从提供的论文及其参考文献中筛选
2. 选择与主题最相关的{num_refs}篇
3. 参考文献从[1]开始按顺序编号
4. 使用标准学术格式

输出格式：
[1] 作者. 标题. 期刊/会议, 年份.
[2] ..."""

    @staticmethod
    def translate_with_citations_prompt(content: str, section_name: str) -> str:
        return f"""你是一名专业的科学翻译员，请将以下中文学术内容翻译成英文，并转换为LaTeX格式。

## 翻译要求
1. 准确且学术性地翻译
2. 按照原文翻译，不要改变内容和段落格式
3. 引用的参考文献按照LaTeX标准：\\cite{{ref1}}
4. 减少AI痕迹，保持学术风格

## 待翻译内容（{section_name}）
{content}

请直接输出翻译后的英文LaTeX代码（不需要\\section命令）。"""

    @staticmethod
    def translate_with_figures_prompt(content: str, section_name: str) -> str:
        return f"""你是一名专业的科学翻译员，请将以下中文学术内容翻译成英文，并转换为LaTeX格式。

## 翻译要求
1. 准确且学术性地翻译
2. 按照原文翻译，不要改变内容和段落格式
3. 公式使用LaTeX数学环境
4. 图表引用使用 \\ref{{fig:X}} 或 \\ref{{tab:X}}
5. 算法使用algorithm环境
6. 检查文中的【图X放置于此】，替换为LaTeX图片插入代码
7. 表格使用tabular环境
8. 减少AI痕迹

## 待翻译内容（{section_name}）
{content}

请直接输出翻译后的英文LaTeX代码。"""

    @staticmethod
    def translate_refs_prompt(refs: str) -> str:
        return f"""请将以下参考文献转换为LaTeX的bib格式：

{refs}

输出格式示例：
@article{{ref1,
  author = {{Author Name}},
  title = {{Paper Title}},
  journal = {{Journal Name}},
  year = {{2024}},
  volume = {{1}},
  pages = {{1-10}}
}}

请输出所有参考文献的bib格式。"""

    @staticmethod
    def tail_latex_prompt() -> str:
        return r"""请生成论文尾部的LaTeX代码，包含以下部分：

1. 作者无利益冲突声明
2. Funding: 本项研究没有获得资金支持
3. 数据可用性: 数据来源于公开数据集
4. 代码可用性: 代码可供要求找通讯作者寻求
5. 作者贡献说明

请用英文输出LaTeX格式：
\section*{Declaration of Competing Interest}
...
\section*{Funding}
...
等等"""


# ==================== 主Agent类 ====================

class ClaudeWriteAgent:
    """Claude单模型写作Agent
    
    只使用Claude完成所有任务：
    - 理解用户意图
    - 管理上下文
    - 生成论文内容
    - 翻译和LaTeX排版
    """
    
    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514"
    ):
        """
        初始化Claude写作Agent
        
        Args:
            api_key: Claude API密钥
            model: Claude模型名称，可选：
                   - claude-sonnet-4-20250514 (推荐，性价比高)
                   - claude-opus-4-20250514 (最强，成本高)
                   - claude-haiku-3-5-20241022 (快速，成本低)
        """
        self.claude = ClaudeClient(api_key, model)
        self.context = PaperContext()
        self.current_stage = "init"
        self.model = model
        
    # ==================== 数据收集方法 ====================
    
    def add_project_info(self, description: str) -> str:
        """添加项目描述"""
        self.context.project_description = description
        self.current_stage = "collecting"
        return "✅ 已记录项目描述。请继续上传实验数据、代码或图表，完成后输入下一个指令。"
    
    def add_project_code(self, code: str) -> str:
        """添加实验代码/模型方法"""
        self.context.model_method = code
        return "✅ 已记录实验代码/模型方法。请继续上传或输入下一个指令。"
    
    def add_experiment_data(self, data: str) -> str:
        """添加实验数据"""
        self.context.experiment_data = data
        return "✅ 已记录实验数据。请继续上传图表或输入下一个指令。"
    
    def add_figure(self, description: str, path: str = "") -> str:
        """添加图片信息"""
        self.context.figures.append({
            "path": path,
            "description": description,
            "index": len(self.context.figures) + 1
        })
        return f"✅ 已添加图{len(self.context.figures)}：{description[:50]}..."
    
    def add_table(self, content: str, caption: str = "") -> str:
        """添加表格"""
        self.context.tables.append({
            "content": content,
            "caption": caption,
            "index": len(self.context.tables) + 1
        })
        return f"✅ 已添加表{len(self.context.tables)}：{caption[:50] if caption else '无标题'}..."
    
    def add_reference_paper(self, paper_content: str) -> str:
        """添加参考论文"""
        self.context.reference_papers.append(paper_content)
        return f"✅ 已添加参考论文{len(self.context.reference_papers)}。"
    
    # ==================== Claude生成方法 ====================
    
    def generate_framework(self) -> str:
        """生成论文框架"""
        print(f"📝 [Claude/{self.model}] 正在生成论文框架...")
        prompt = PromptTemplates.framework_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.framework = result
        return result
    
    def generate_method(self) -> str:
        """生成方法部分"""
        print(f"📝 [Claude/{self.model}] 正在生成方法部分...")
        prompt = PromptTemplates.method_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.method_cn = result
        return result
    
    def generate_experiment(self) -> str:
        """生成实验结果"""
        print(f"📝 [Claude/{self.model}] 正在生成实验结果...")
        prompt = PromptTemplates.experiment_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.experiment_cn = result
        return result
    
    def generate_introduction(self) -> str:
        """生成引言"""
        print(f"📝 [Claude/{self.model}] 正在生成引言...")
        prompt = PromptTemplates.introduction_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.introduction_cn = result
        return result
    
    def generate_related_work(self) -> str:
        """生成相关工作"""
        print(f"📝 [Claude/{self.model}] 正在生成相关工作...")
        prompt = PromptTemplates.related_work_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.related_work_cn = result
        return result
    
    def generate_discussion(self) -> str:
        """生成讨论"""
        print(f"📝 [Claude/{self.model}] 正在生成讨论...")
        prompt = PromptTemplates.discussion_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.discussion_cn = result
        return result
    
    def generate_conclusion(self) -> str:
        """生成结论"""
        print(f"📝 [Claude/{self.model}] 正在生成结论...")
        prompt = PromptTemplates.conclusion_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.conclusion_cn = result
        return result
    
    def generate_abstract(self) -> str:
        """生成摘要关键词"""
        print(f"📝 [Claude/{self.model}] 正在生成摘要...")
        prompt = PromptTemplates.abstract_prompt(self.context)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.abstract_cn = result
        return result
    
    def generate_references(self, num_refs: int = 20) -> str:
        """生成参考文献"""
        print(f"📝 [Claude/{self.model}] 正在整理参考文献...")
        prompt = PromptTemplates.references_prompt(self.context, num_refs)
        result = self.claude.generate(prompt, PromptTemplates.SYSTEM_WRITER)
        self.context.references_list = result
        return result
    
    # ==================== 翻译方法 ====================
    
    def translate_intro_related(self) -> str:
        """翻译引言和相关工作为LaTeX"""
        print(f"🔄 [Claude/{self.model}] 正在翻译引言...")
        intro_latex = self.claude.generate(
            PromptTemplates.translate_with_citations_prompt(self.context.introduction_cn, "引言"),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.intro_latex = intro_latex
        
        print(f"🔄 [Claude/{self.model}] 正在翻译相关工作...")
        related_latex = self.claude.generate(
            PromptTemplates.translate_with_citations_prompt(self.context.related_work_cn, "相关工作"),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.related_latex = related_latex
        
        return f"% Introduction\n{intro_latex}\n\n% Related Work\n{related_latex}"
    
    def translate_method_experiment(self) -> str:
        """翻译方法和实验为LaTeX（带图表）"""
        print(f"🔄 [Claude/{self.model}] 正在翻译方法部分...")
        method_latex = self.claude.generate(
            PromptTemplates.translate_with_figures_prompt(self.context.method_cn, "方法"),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.method_latex = method_latex
        
        print(f"🔄 [Claude/{self.model}] 正在翻译实验结果...")
        exp_latex = self.claude.generate(
            PromptTemplates.translate_with_figures_prompt(self.context.experiment_cn, "实验结果"),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.experiment_latex = exp_latex
        
        return f"% Method\n{method_latex}\n\n% Experimental Results\n{exp_latex}"
    
    def translate_discussion_conclusion(self) -> str:
        """翻译讨论和结论"""
        print(f"🔄 [Claude/{self.model}] 正在翻译讨论...")
        disc_latex = self.claude.generate(
            PromptTemplates.translate_with_citations_prompt(self.context.discussion_cn, "讨论"),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.discussion_latex = disc_latex
        
        print(f"🔄 [Claude/{self.model}] 正在翻译结论...")
        conc_latex = self.claude.generate(
            PromptTemplates.translate_with_citations_prompt(self.context.conclusion_cn, "结论"),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.conclusion_latex = conc_latex
        
        return f"% Discussion\n{disc_latex}\n\n% Conclusion\n{conc_latex}"
    
    def translate_abstract(self) -> str:
        """翻译摘要"""
        print(f"🔄 [Claude/{self.model}] 正在翻译摘要...")
        abstract_latex = self.claude.generate(
            PromptTemplates.translate_with_citations_prompt(self.context.abstract_cn, "摘要"),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.abstract_latex = abstract_latex
        return abstract_latex
    
    def translate_references(self) -> str:
        """翻译参考文献为bib格式"""
        print(f"🔄 [Claude/{self.model}] 正在转换参考文献...")
        refs_latex = self.claude.generate(
            PromptTemplates.translate_refs_prompt(self.context.references_list),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.refs_latex = refs_latex
        return refs_latex
    
    def generate_tail_latex(self) -> str:
        """生成论文尾部LaTeX"""
        print(f"🔄 [Claude/{self.model}] 正在生成尾部声明...")
        tail_latex = self.claude.generate(
            PromptTemplates.tail_latex_prompt(),
            PromptTemplates.SYSTEM_WRITER,
            temperature=0.3
        )
        self.context.tail_latex = tail_latex
        return tail_latex
    
    # ==================== 完整生成方法 ====================
    
    def generate_full_paper_cn(self) -> str:
        """生成完整中文论文"""
        print("\n" + "="*60)
        print(f"开始生成完整中文论文 (使用 {self.model})...")
        print("="*60 + "\n")
        
        self.generate_framework()
        self.generate_introduction()
        self.generate_related_work()
        self.generate_method()
        self.generate_experiment()
        self.generate_discussion()
        self.generate_conclusion()
        self.generate_abstract()
        self.generate_references()
        
        full_paper = f"""# 论文

## 摘要
{self.context.abstract_cn}

## 1. 引言
{self.context.introduction_cn}

## 2. 相关工作
{self.context.related_work_cn}

## 3. 方法
{self.context.method_cn}

## 4. 实验结果
{self.context.experiment_cn}

## 5. 讨论
{self.context.discussion_cn}

## 6. 结论
{self.context.conclusion_cn}

## 参考文献
{self.context.references_list}
"""
        self.context.full_paper_cn = full_paper
        print("\n✅ 中文论文生成完成！")
        return full_paper
    
    def generate_full_latex(self) -> str:
        """生成完整LaTeX论文"""
        print("\n" + "="*60)
        print(f"开始生成LaTeX论文 (使用 {self.model})...")
        print("="*60 + "\n")
        
        # 先确保中文内容已生成
        if not self.context.method_cn:
            self.generate_full_paper_cn()
        
        # 翻译各部分
        self.translate_abstract()
        self.translate_intro_related()
        self.translate_method_experiment()
        self.translate_discussion_conclusion()
        self.translate_references()
        self.generate_tail_latex()
        
        # 组装LaTeX
        latex_template = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{algorithm}
\usepackage{algorithmic}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{cite}
\usepackage{float}

\title{Paper Title}
\author{Author Name}
\date{\today}

\begin{document}

\maketitle

\begin{abstract}
%ABSTRACT%
\end{abstract}

\textbf{Keywords:} keyword1; keyword2; keyword3

\section{Introduction}
%INTRODUCTION%

\section{Related Work}
%RELATED_WORK%

\section{Method}
%METHOD%

\section{Experimental Results}
%EXPERIMENT%

\section{Discussion}
%DISCUSSION%

\section{Conclusion}
%CONCLUSION%

%TAIL%

\bibliographystyle{plain}
\bibliography{references}

\end{document}
"""
        
        latex_content = latex_template
        latex_content = latex_content.replace("%ABSTRACT%", self.context.abstract_latex)
        latex_content = latex_content.replace("%INTRODUCTION%", self.context.intro_latex)
        latex_content = latex_content.replace("%RELATED_WORK%", self.context.related_latex)
        latex_content = latex_content.replace("%METHOD%", self.context.method_latex)
        latex_content = latex_content.replace("%EXPERIMENT%", self.context.experiment_latex)
        latex_content = latex_content.replace("%DISCUSSION%", self.context.discussion_latex)
        latex_content = latex_content.replace("%CONCLUSION%", self.context.conclusion_latex)
        latex_content = latex_content.replace("%TAIL%", self.context.tail_latex)
        
        self.context.full_paper_latex = latex_content
        print("\n✅ LaTeX论文生成完成！")
        return latex_content
    
    # ==================== 保存方法 ====================
    
    def save_outputs(self, output_dir: str = "output"):
        """保存所有输出文件"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存中文论文
        if self.context.full_paper_cn:
            with open(os.path.join(output_dir, "paper_chinese.md"), "w", encoding="utf-8") as f:
                f.write(self.context.full_paper_cn)
            print(f"✅ 中文论文已保存: {output_dir}/paper_chinese.md")
        
        # 保存LaTeX论文
        if self.context.full_paper_latex:
            with open(os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8") as f:
                f.write(self.context.full_paper_latex)
            print(f"✅ LaTeX论文已保存: {output_dir}/paper.tex")
        
        # 保存bib文件
        if self.context.refs_latex:
            with open(os.path.join(output_dir, "references.bib"), "w", encoding="utf-8") as f:
                f.write(self.context.refs_latex)
            print(f"✅ 参考文献已保存: {output_dir}/references.bib")
        
        # 保存各部分
        sections = {
            "1_framework.md": self.context.framework,
            "2_introduction_cn.md": self.context.introduction_cn,
            "3_related_work_cn.md": self.context.related_work_cn,
            "4_method_cn.md": self.context.method_cn,
            "5_experiment_cn.md": self.context.experiment_cn,
            "6_discussion_cn.md": self.context.discussion_cn,
            "7_conclusion_cn.md": self.context.conclusion_cn,
            "8_abstract_cn.md": self.context.abstract_cn,
            "9_references.md": self.context.references_list,
        }
        
        for filename, content in sections.items():
            if content:
                with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as f:
                    f.write(content)
        
        print(f"\n✅ 所有文件已保存到: {output_dir}/")
    
    # ==================== 交互式处理 ====================
    
    def process_message(self, user_input: str) -> str:
        """处理用户消息（交互式入口）"""
        user_lower = user_input.lower().strip()
        
        # 关键词匹配（优先）
        if any(kw in user_input for kw in ["实验项目", "实验代码", "项目描述"]):
            return self.add_project_info(user_input)
        
        if any(kw in user_input for kw in ["代码", "模型", "主函数"]):
            return self.add_project_code(user_input)
        
        if any(kw in user_input for kw in ["实验数据", "数据", "结果数据"]):
            return self.add_experiment_data(user_input)
        
        if "图" in user_input and ("这是" in user_input or "添加" in user_input or "上传" in user_input):
            return self.add_figure(user_input)
        
        if "表" in user_input and ("这是" in user_input or "添加" in user_input or "上传" in user_input):
            return self.add_table(user_input)
        
        if "参考论文" in user_input or "论文" in user_input and "参考" in user_input:
            return self.add_reference_paper(user_input)
        
        # 生成指令匹配
        if "框架" in user_input or "大纲" in user_input:
            return self.generate_framework()
        
        if "方法" in user_input and "翻译" not in user_input:
            return self.generate_method()
        
        if "实验结果" in user_input or "实验" in user_input and "翻译" not in user_input:
            return self.generate_experiment()
        
        if "引言" in user_input and "翻译" not in user_input:
            return self.generate_introduction()
        
        if "相关工作" in user_input and "翻译" not in user_input:
            return self.generate_related_work()
        
        if "讨论" in user_input and "翻译" not in user_input:
            return self.generate_discussion()
        
        if "结论" in user_input and "翻译" not in user_input:
            return self.generate_conclusion()
        
        if "摘要" in user_input or "关键词" in user_input:
            return self.generate_abstract()
        
        if "参考文献" in user_input and "翻译" not in user_input:
            return self.generate_references()
        
        # 翻译指令
        if "翻译" in user_input and ("引言" in user_input or "相关工作" in user_input):
            return self.translate_intro_related()
        
        if "翻译" in user_input and ("方法" in user_input or "实验" in user_input):
            return self.translate_method_experiment()
        
        if "翻译" in user_input and "参考文献" in user_input:
            return self.translate_references()
        
        if "尾部" in user_input or "声明" in user_input:
            return self.generate_tail_latex()
        
        # 完整生成
        if "完整论文" in user_input or "全部" in user_input:
            if "latex" in user_lower or "翻译" in user_input:
                return self.generate_full_latex()
            else:
                return self.generate_full_paper_cn()
        
        if "保存" in user_input:
            self.save_outputs()
            return "✅ 所有文件已保存到output目录。"
        
        # 默认帮助信息
        return """请输入您的指令，支持的操作包括：

📥 **数据收集阶段**
- 上传实验项目/代码/数据/图表
- 上传参考论文

📝 **中文论文生成**
- 生成框架
- 生成引言 / 相关工作 / 方法 / 实验结果 / 讨论 / 结论
- 生成摘要关键词
- 生成参考文献
- 生成完整论文

🔄 **翻译为LaTeX**
- 翻译引言相关工作
- 翻译方法实验（带图表）
- 翻译参考文献
- 生成尾部声明
- 生成完整LaTeX论文

💾 **保存**
- 保存所有文件
"""


# ==================== Gradio Web UI ====================

def create_gradio_ui(agent: ClaudeWriteAgent):
    """创建Gradio Web界面"""
    try:
        import gradio as gr
    except ImportError:
        print("请先安装gradio: pip install gradio")
        return None
    
    def update_status():
        """更新状态显示"""
        status = []
        if agent.context.project_description:
            status.append("✅ 项目描述已上传")
        if agent.context.model_method:
            status.append("✅ 模型代码已上传")
        if agent.context.experiment_data:
            status.append("✅ 实验数据已上传")
        if agent.context.figures:
            status.append(f"✅ 已添加 {len(agent.context.figures)} 张图")
        if agent.context.tables:
            status.append(f"✅ 已添加 {len(agent.context.tables)} 个表")
        if agent.context.reference_papers:
            status.append(f"✅ 已添加 {len(agent.context.reference_papers)} 篇参考论文")
        return "\n".join(status) if status else "等待上传数据..."
    
    with gr.Blocks(title="科研论文写作Agent - Claude版", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎓 科研论文写作Agent - Claude单模型版")
        gr.Markdown(f"**使用模型**: {agent.model}")
        
        with gr.Tabs():
            # Tab 1: 初始化
            with gr.TabItem("1️⃣ 初始化"):
                gr.Markdown("### API密钥已配置 ✅")
            
            # Tab 2: 输入数据
            with gr.TabItem("2️⃣ 输入数据"):
                gr.Markdown("### 上传项目信息")
                
                with gr.Row():
                    with gr.Column():
                        project_desc = gr.Textbox(
                            label="项目描述",
                            placeholder="描述你的研究项目...",
                            lines=5
                        )
                        add_desc_btn = gr.Button("添加项目描述")
                        
                    with gr.Column():
                        model_code = gr.Code(
                            label="模型代码/方法",
                            language="python",
                            lines=10
                        )
                        add_code_btn = gr.Button("添加代码")
                
                with gr.Row():
                    exp_data = gr.Textbox(
                        label="实验数据",
                        placeholder="粘贴实验数据或描述...",
                        lines=5
                    )
                    add_data_btn = gr.Button("添加实验数据")
                
                with gr.Row():
                    with gr.Column():
                        fig_desc = gr.Textbox(label="图片描述", placeholder="描述图片内容...")
                        add_fig_btn = gr.Button("添加图片")
                    with gr.Column():
                        table_content = gr.Textbox(label="表格内容", placeholder="粘贴表格数据...")
                        table_caption = gr.Textbox(label="表格标题")
                        add_table_btn = gr.Button("添加表格")
                
                status_box = gr.Textbox(label="状态", value=update_status(), interactive=False)
                
                # 事件绑定
                add_desc_btn.click(
                    lambda x: (agent.add_project_info(x), update_status()),
                    inputs=[project_desc],
                    outputs=[gr.Textbox(visible=False), status_box]
                )
                add_code_btn.click(
                    lambda x: (agent.add_project_code(x), update_status()),
                    inputs=[model_code],
                    outputs=[gr.Textbox(visible=False), status_box]
                )
                add_data_btn.click(
                    lambda x: (agent.add_experiment_data(x), update_status()),
                    inputs=[exp_data],
                    outputs=[gr.Textbox(visible=False), status_box]
                )
                add_fig_btn.click(
                    lambda x: (agent.add_figure(x), update_status()),
                    inputs=[fig_desc],
                    outputs=[gr.Textbox(visible=False), status_box]
                )
                add_table_btn.click(
                    lambda c, t: (agent.add_table(c, t), update_status()),
                    inputs=[table_content, table_caption],
                    outputs=[gr.Textbox(visible=False), status_box]
                )
            
            # Tab 3: 生成中文论文
            with gr.TabItem("3️⃣ 生成中文论文"):
                gr.Markdown("### 分模块生成或一键生成完整论文")
                
                with gr.Row():
                    gen_framework_btn = gr.Button("生成框架")
                    gen_intro_btn = gr.Button("生成引言")
                    gen_related_btn = gr.Button("生成相关工作")
                    gen_method_btn = gr.Button("生成方法")
                
                with gr.Row():
                    gen_exp_btn = gr.Button("生成实验")
                    gen_disc_btn = gr.Button("生成讨论")
                    gen_conc_btn = gr.Button("生成结论")
                    gen_abs_btn = gr.Button("生成摘要")
                
                gen_full_cn_btn = gr.Button("🚀 生成完整中文论文", variant="primary")
                
                output_cn = gr.Markdown(label="生成结果")
                
                gen_framework_btn.click(agent.generate_framework, outputs=[output_cn])
                gen_intro_btn.click(agent.generate_introduction, outputs=[output_cn])
                gen_related_btn.click(agent.generate_related_work, outputs=[output_cn])
                gen_method_btn.click(agent.generate_method, outputs=[output_cn])
                gen_exp_btn.click(agent.generate_experiment, outputs=[output_cn])
                gen_disc_btn.click(agent.generate_discussion, outputs=[output_cn])
                gen_conc_btn.click(agent.generate_conclusion, outputs=[output_cn])
                gen_abs_btn.click(agent.generate_abstract, outputs=[output_cn])
                gen_full_cn_btn.click(agent.generate_full_paper_cn, outputs=[output_cn])
            
            # Tab 4: 翻译为LaTeX
            with gr.TabItem("4️⃣ 翻译为LaTeX"):
                gr.Markdown("### 翻译并生成LaTeX格式")
                
                with gr.Row():
                    trans_intro_btn = gr.Button("翻译引言+相关工作")
                    trans_method_btn = gr.Button("翻译方法+实验")
                    trans_disc_btn = gr.Button("翻译讨论+结论")
                    trans_ref_btn = gr.Button("翻译参考文献")
                
                gen_full_latex_btn = gr.Button("🚀 生成完整LaTeX论文", variant="primary")
                
                output_latex = gr.Code(label="LaTeX输出", language="latex", lines=20)
                
                trans_intro_btn.click(agent.translate_intro_related, outputs=[output_latex])
                trans_method_btn.click(agent.translate_method_experiment, outputs=[output_latex])
                trans_disc_btn.click(agent.translate_discussion_conclusion, outputs=[output_latex])
                trans_ref_btn.click(agent.translate_references, outputs=[output_latex])
                gen_full_latex_btn.click(agent.generate_full_latex, outputs=[output_latex])
            
            # Tab 5: 保存文件
            with gr.TabItem("5️⃣ 保存文件"):
                gr.Markdown("### 保存所有生成的文件")
                
                output_dir = gr.Textbox(label="输出目录", value="output")
                save_btn = gr.Button("💾 保存所有文件", variant="primary")
                save_status = gr.Textbox(label="保存状态", interactive=False)
                
                save_btn.click(
                    lambda d: agent.save_outputs(d) or "✅ 保存成功！",
                    inputs=[output_dir],
                    outputs=[save_status]
                )
            
            # Tab 6: 使用说明
            with gr.TabItem("📖 使用说明"):
                gr.Markdown("""
## 使用流程

### 1. 准备数据
- 上传项目描述（研究内容简介）
- 上传模型代码（核心算法实现）
- 上传实验数据（性能指标、对比结果等）
- 添加图表（架构图、结果图等）
- 添加参考论文（可选）

### 2. 生成中文论文
- 可以逐个模块生成，便于检查和修改
- 也可以一键生成完整论文

### 3. 翻译为LaTeX
- 将中文内容翻译为英文
- 自动转换为LaTeX格式
- 包含图表引用和公式排版

### 4. 保存输出
- 中文论文 (.md)
- 英文LaTeX论文 (.tex)
- 参考文献 (.bib)

## 图表规则
- ✅ 方法部分：放置架构图、流程图
- ✅ 实验结果：放置结果图、对比表
- ❌ 引言：不放图
- ❌ 讨论：不放图
- ❌ 结论：不放图

## 注意事项
- 生成内容需要人工审核和修改
- 请遵守学术规范
- API调用会产生费用
""")
    
    return demo


# ==================== 主函数 ====================

def main():
    """主函数 - 交互式运行"""
    import sys
    
    # 获取API密钥
    api_key = os.environ.get("CLAUDE_API_KEY", "") or os.environ.get("ANTHROPIC_API_KEY", "")
    
    if not api_key:
        print("="*60)
        print("科研论文写作Agent - Claude单模型版")
        print("="*60)
        print("\n请设置API密钥环境变量：")
        print("export CLAUDE_API_KEY=your_api_key")
        print("\n或者直接输入：")
        api_key = input("Claude API Key: ").strip()
    
    if not api_key:
        print("❌ 需要提供Claude API密钥")
        return
    
    # 选择模型
    print("\n可选模型：")
    print("1. claude-sonnet-4-20250514 (推荐，性价比高)")
    print("2. claude-opus-4-20250514 (最强，成本高)")
    print("3. claude-haiku-3-5-20241022 (快速，成本低)")
    
    model_choice = input("\n选择模型 (1/2/3，默认1): ").strip() or "1"
    model_map = {
        "1": "claude-sonnet-4-20250514",
        "2": "claude-opus-4-20250514",
        "3": "claude-haiku-3-5-20241022"
    }
    model = model_map.get(model_choice, "claude-sonnet-4-20250514")
    
    # 创建Agent
    agent = ClaudeWriteAgent(api_key=api_key, model=model)
    
    # 选择运行模式
    print("\n运行模式：")
    print("1. 命令行交互")
    print("2. Web界面 (需要安装gradio)")
    
    mode = input("\n选择模式 (1/2，默认1): ").strip() or "1"
    
    if mode == "2":
        demo = create_gradio_ui(agent)
        if demo:
            demo.launch(share=False)
        return
    
    # 命令行交互模式
    print("\n" + "="*60)
    print(f"🎓 科研论文写作Agent 已启动 (模型: {model})")
    print("="*60)
    print("\n请上传您的实验数据、图表，然后我会帮您生成SCI论文。")
    print("输入 'quit' 或 'exit' 退出程序。")
    print("-"*60)
    
    while True:
        try:
            user_input = input("\n您: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("感谢使用，再见！")
                break
            
            if not user_input:
                continue
            
            response = agent.process_message(user_input)
            print(f"\nAgent: {response}")
            
        except KeyboardInterrupt:
            print("\n\n感谢使用，再见！")
            break
        except Exception as e:
            print(f"\n❌ 错误: {str(e)}")


if __name__ == "__main__":
    main()
