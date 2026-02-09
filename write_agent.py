"""
write_agent.py
科研论文写作 Agent - 核心逻辑（与当前 UI 兼容）
"""

import os
import re
import shutil
import zipfile
import base64
from typing import List, Dict, Tuple
from dataclasses import dataclass, field

import anthropic


@dataclass
class PaperContext:
    # User inputs
    project_description: str = ""
    model_method: str = ""
    experiment_data: str = ""
    figures: List[Dict] = field(default_factory=list)         # [{"description": "..."}]
    image_paths: List[str] = field(default_factory=list)      # ["/path/a.png", ...]
    reference_papers: List[str] = field(default_factory=list) # Uploaded file names / entries
    seed_references: str = ""                                 # User-provided ~5 seed references

    # Intermediate generated content
    framework: str = ""
    abstract: str = ""
    introduction: str = ""
    related_work: str = ""
    method: str = ""
    experiment: str = ""
    discussion: str = ""
    conclusion: str = ""
    references_list: str = ""

    # Final artifacts
    full_paper: str = ""
    full_latex: str = ""


class ClaudeWriteAgent:
    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-20241022"):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Missing API key. Pass api_key or set ANTHROPIC_API_KEY.")

        self.base_url = os.environ.get("ANTHROPIC_BASE_URL")
        self.model = model
        self.language = "English"

        if self.base_url:
            self.client = anthropic.Anthropic(api_key=self.api_key, base_url=self.base_url)
        else:
            self.client = anthropic.Anthropic(api_key=self.api_key)

        self.context = PaperContext()

        self.min_lengths = {
            "framework": {"en": 400, "zh": 600},
            "abstract": {"en": 150, "zh": 260},
            "introduction": {"en": 900, "zh": 1400},
            "related_work": {"en": 1000, "zh": 1600},
            "method": {"en": 1200, "zh": 1800},
            "experiment": {"en": 1200, "zh": 1800},
            "discussion": {"en": 800, "zh": 1200},
            "conclusion": {"en": 350, "zh": 500},
        }
        self.max_lengths = {
            "abstract": {"en": 220, "zh": 360},
        }

        self.max_tokens = int(os.environ.get("ANTHROPIC_MAX_TOKENS", "4096"))
        self.refine_attempts = int(os.environ.get("WRITE_AGENT_REFINE_ATTEMPTS", "2"))
        self.continue_rounds = int(os.environ.get("WRITE_AGENT_CONTINUE_ROUNDS", "3"))

        self.section_plans = {
            "related_work": {
                "en": [
                    ("2.1 Problem Setting & Data/Scenario Context in Prior Work", 280,
                     "Focus on problem definitions, data settings, and typical assumptions in prior studies."),
                    ("2.2 Core Method Families and Representative Pipelines", 350,
                     "Summarize mainstream approaches by categories; explain use cases."),
                    ("2.3 Limitations, Open Issues, and Motivation for This Work", 300,
                     "Discuss limitations concretely and connect to this paper."),
                    ("2.4 Summary of Gaps and Paper Positioning", 220,
                     "Provide a cohesive gap summary without fabricated citations."),
                ],
                "zh": [
                    ("2.1 研究问题与数据/场景设定脉络", 420, "围绕问题定义、数据设置、常见假设进行总结。"),
                    ("2.2 主流方法谱系与典型流程", 520, "按方法类别梳理：做什么、为什么有效、怎么做。"),
                    ("2.3 局限性与开放问题：引出本文动机", 450, "具体局限并与本文定位对齐。"),
                    ("2.4 小结：研究缺口与本文贡献衔接", 320, "总结本文要解决的关键缺口。"),
                ],
            },
            "method": {
                "en": [
                    ("3.1 Problem Formulation and Notation", 320,
                     "Define variables, I/O, objective; include 1–2 equations in LaTeX math."),
                    ("3.2 Overall Framework / Pipeline", 360,
                     "Step-by-step pipeline with stage input/output."),
                    ("3.3 Key Components / Modules", 520,
                     "For each module: purpose, design, interactions; include equations if applicable."),
                    ("3.4 Training Objective and Optimization", 320,
                     "Loss/regularization/optimization. Use placeholders if unknown."),
                    ("3.5 Implementation Details and Complexity", 300,
                     "Hyperparameters placeholders and qualitative complexity."),
                ],
                "zh": [
                    ("3.1 问题定义与符号约定", 500, "定义输入输出与目标；给出1–2个公式并解释符号。"),
                    ("3.2 总体框架与流程", 560, "逐步说明每阶段输入/输出并与代码要点对齐。"),
                    ("3.3 关键模块设计与交互机制", 850, "组件目的/结构/设计理由/模块交互，给2–3个公式可选。"),
                    ("3.4 训练目标与优化策略", 520, "损失函数、正则、优化器；未知则占位并注明。"),
                    ("3.5 实现细节与复杂度分析", 500, "超参占位、工程细节、复杂度定性分析。"),
                ],
            },
            "experiment": {
                "en": [
                    ("4.1 Experimental Setup", 320,
                     "Data/split/baselines/hyperparameters; list missing items if absent."),
                    ("4.2 Evaluation Metrics", 260,
                     "Explain chosen metrics and definitions if necessary."),
                    ("4.3 Main Results and Comparisons", 360,
                     "ONLY use provided results; no fabricated numbers."),
                    ("4.4 Figure/Table Analysis", 320,
                     "For each figure/table description: caption + interpretation."),
                    ("4.5 Additional Analyses (Ablation/Sensitivity/Error)", 300,
                     "Actionable design only, no fabricated outcomes."),
                ],
                "zh": [
                    ("4.1 实验设置", 500, "数据来源/划分/对比方法/参数；缺失则列清单。"),
                    ("4.2 评价指标", 420, "指标定义与选择理由，必要时给公式。"),
                    ("4.3 主结果对比分析", 560, "只用提供结果，不编造数值。"),
                    ("4.4 图表说明与解读", 520, "每图/表给caption+趋势解读。"),
                    ("4.5 补充实验设计（消融/敏感性/误差）", 480, "给可执行方案，不编结果。"),
                ],
            },
            # 讨论不分小节（你要求）
            "discussion": {
                "en": [
                    ("Discussion", 900,
                     "Write as normal multi-paragraph prose. Do NOT use subsection headings."),
                ],
                "zh": [
                    ("讨论", 1300, "按正常多段落撰写，不要使用小节标题。"),
                ],
            },
        }

    # ---------- Basic setters ----------
    def set_language(self, lang: str):
        self.language = lang or "English"

    def add_project_info(self, description: str):
        self.context.project_description = description or ""

    def add_project_code(self, code: str):
        self.context.model_method = code or ""

    def add_experiment_data(self, data: str):
        self.context.experiment_data = data or ""

    def add_figure(self, desc: str):
        if desc:
            self.context.figures.append({"description": desc})

    def add_image(self, path: str):
        if path:
            self.context.image_paths.append(path)

    def add_reference_paper(self, content: str):
        if content:
            self.context.reference_papers.append(content)

    def set_seed_references(self, seed_refs: str):
        self.context.seed_references = (seed_refs or "").strip()

    # ---------- Helpers ----------
    def _is_english(self) -> bool:
        return self.language.lower().startswith("en")

    def _system_prompt(self) -> str:
        if self._is_english():
            return (
                "You are a senior academic writing and editing assistant.\n"
                "Output language: English.\n"
                "Style: rigorous academic writing, clear logic, consistent terminology, SCI-level detail.\n"
                "Critical rules:\n"
                "- Do NOT fabricate experimental results or numbers.\n"
                "- For references: prefer real, searchable papers; if uncertain, mark [NEED VERIFY].\n"
                "- If information is missing, list missing items instead of guessing.\n"
            )
        return (
            "你是一名资深科研论文写作与润色助手。\n"
            "输出语言：中文。\n"
            "风格：学术严谨、逻辑清晰、术语统一。\n"
            "关键规则：不编造实验数值；信息不足列缺失项；参考文献不确定字段标注 [NEED VERIFY]。\n"
        )

    def _count_len(self, text: str) -> int:
        text = (text or "").strip()
        if not text:
            return 0
        if self._is_english():
            words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text)
            return len(words)
        return len(re.sub(r"\s+", "", text))

    def _length_requirement(self, section_key: str) -> str:
        lang = "en" if self._is_english() else "zh"
        mn = self.min_lengths.get(section_key, {}).get(lang, 0)
        mx = self.max_lengths.get(section_key, {}).get(lang, 0)
        lines = []
        if mn > 0:
            lines.append(f"- Minimum length: >= {mn} words." if self._is_english() else f"- 最少长度：>= {mn} 字（中文近似）")
        if mx > 0:
            lines.append(f"- Maximum length: <= {mx} words." if self._is_english() else f"- 最大长度：<= {mx} 字（中文近似）")
        if not lines:
            return ""
        return ("\nLength requirement:\n" if self._is_english() else "\n长度要求：\n") + "\n".join(lines) + "\n"

    def _build_prompt(self, task: str, requirements: str, extra: str = "") -> str:
        ctx = self.context
        figures_text = "\n".join([f"- {f.get('description', '')}" for f in ctx.figures]) if ctx.figures else "None"
        refs_text = "\n".join([f"- {r}" for r in ctx.reference_papers[:15]]) if ctx.reference_papers else "None"
        seed_text = ctx.seed_references if ctx.seed_references else "None"

        return f"""
[TASK]
{task}

[INPUT-1: Experiment Brief / Project Description]
{ctx.project_description or "MISSING"}

[INPUT-1b: Key Code / Method Hints]
{ctx.model_method or "MISSING"}

[INPUT-2: Experimental Results (text/table)]
{ctx.experiment_data or "MISSING"}

[INPUT-2b: Figure/Table Descriptions]
{figures_text}

[Optional References/Materials]
{refs_text}

[Seed References]
{seed_text}

[REQUIREMENTS]
{requirements}

[EXTRA]
{extra}
""".strip()

    def _get_image_content(self, path: str) -> Dict:
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        ext = os.path.splitext(path)[1].lower().replace(".", "")
        media_type = "image/jpeg" if ext in ["jpg", "jpeg"] else f"image/{ext}"
        if ext not in ["png", "jpeg", "jpg", "webp", "gif"]:
            media_type = "image/jpeg"
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data
            }
        }

    def _extract_text_from_message(self, message) -> str:
        parts = []
        for blk in getattr(message, "content", []) or []:
            if getattr(blk, "type", None) == "text":
                t = getattr(blk, "text", "")
                if t:
                    parts.append(t)
        return "\n".join(parts).strip()

    def _call_claude_once(self, prompt: str):
        content = []
        if self.context.image_paths and ("Experiment" in prompt or "实验" in prompt or "figure" in prompt.lower()):
            for p in self.context.image_paths[:3]:
                try:
                    if p and os.path.exists(p):
                        content.append(self._get_image_content(p))
                except Exception:
                    pass
        content.append({"type": "text", "text": prompt})

        return self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self._system_prompt(),
            messages=[{"role": "user", "content": content}]
        )

    def _call_claude(self, prompt: str) -> str:
        try:
            full_text = ""
            current_prompt = prompt
            for _ in range(self.continue_rounds):
                msg = self._call_claude_once(current_prompt)
                part = self._extract_text_from_message(msg)
                if part:
                    full_text = (full_text + "\n" + part).strip() if full_text else part

                stop_reason = getattr(msg, "stop_reason", None)
                if stop_reason != "max_tokens":
                    break

                tail = full_text[-1600:] if len(full_text) > 1600 else full_text
                if self._is_english():
                    current_prompt = (
                        "Continue exactly from where you stopped.\n"
                        "Hard rules:\n"
                        "- Do NOT repeat previous content.\n"
                        "- Keep same headings/format and style.\n"
                        "- Continue with complete paragraphs.\n\n"
                        f"Current text tail:\n{tail}"
                    )
                else:
                    current_prompt = (
                        "请从中断处继续写。\n"
                        "硬性要求：不重复；保持结构与风格；以完整段落续写。\n\n"
                        f"当前文本末尾：\n{tail}"
                    )

            return full_text.strip()
        except Exception as e:
            return f"❌ Claude API Error: {e}"

    # ---------- Postprocess ----------
    def _postprocess_abstract(self, text: str) -> str:
        if not text:
            return text
        t = text.strip()
        patterns = [
            r"^\s*Background\s*:\s*",
            r"^\s*Method(s)?\s*:\s*",
            r"^\s*Objective\s*:\s*",
            r"^\s*Results?\s*:\s*",
            r"^\s*Conclusion\s*:\s*",
        ]
        out_lines = []
        for line in t.splitlines():
            s = line.strip()
            for p in patterns:
                s = re.sub(p, "", s, flags=re.IGNORECASE)
            if s:
                out_lines.append(s)
        t = " ".join(out_lines)
        t = re.sub(r"\s{2,}", " ", t).strip()
        return t

    def _ensure_keywords_in_abstract(self, text: str) -> str:
        if not text:
            return text
        t = text.strip()
        if self._is_english():
            if re.search(r"\bKeywords?\b\s*:", t, flags=re.IGNORECASE):
                return t
            return t + "\n\nKeywords: [TO FILL], [TO FILL], [TO FILL]"
        if "关键词" in t:
            return t
        return t + "\n\n关键词：［待补充］、［待补充］、［待补充］"

    def _remove_md_subtitles_for_plain_section(self, text: str) -> str:
        # 删除 ### / #### 小节标题，保留段落
        if not text:
            return text
        out = re.sub(r"^\s*#{3,6}\s+.*?$", "", text, flags=re.MULTILINE)
        out = re.sub(r"\n{3,}", "\n\n", out).strip()
        return out

    def _refine_length(self, section_key: str, text: str) -> str:
        if not text:
            return text
        lang = "en" if self._is_english() else "zh"
        mn = self.min_lengths.get(section_key, {}).get(lang, 0)
        mx = self.max_lengths.get(section_key, {}).get(lang, 0)
        out = text

        for _ in range(max(1, self.refine_attempts)):
            n = self._count_len(out)

            if mx and n > mx:
                req = self._length_requirement(section_key)
                if self._is_english():
                    req += "Rewrite within range. Keep meaning. Do not add new facts.\n"
                else:
                    req += "请压缩到长度范围内，不新增事实。\n"
                prompt = self._build_prompt(
                    task=f"Rewrite section for length control: {section_key}",
                    requirements=req,
                    extra=f"Original text:\n{out}"
                )
                out = self._call_claude(prompt)
                if section_key == "abstract":
                    out = self._postprocess_abstract(out)
                    out = self._ensure_keywords_in_abstract(out)
                continue

            if mn and n < mn:
                req = self._length_requirement(section_key)
                if self._is_english():
                    req += "Expand with technical depth; do not fabricate results.\n"
                else:
                    req += "请扩写技术细节，不编造结果。\n"
                prompt = self._build_prompt(
                    task=f"Expand section to meet minimum length: {section_key}",
                    requirements=req,
                    extra=f"Current draft:\n{out}"
                )
                out = self._call_claude(prompt)
                if section_key == "abstract":
                    out = self._postprocess_abstract(out)
                    out = self._ensure_keywords_in_abstract(out)
                continue

            break

        return out

    # ---------- Section split generation ----------
    def _gen_subsection(self, parent_key: str, title: str, min_len: int, extra_req: str = "") -> str:
        # discussion 特殊：不要输出小节标题
        no_subtitle = (parent_key == "discussion")

        if self._is_english():
            req = (
                f"Write content for '{title}' in SCI style.\n"
                f"- Minimum length: >= {min_len} words.\n"
                f"- Multiple paragraphs.\n"
                f"- No fabricated numbers.\n"
                f"- No fake citation indices.\n"
            )
            if no_subtitle:
                req += "- IMPORTANT: Do NOT output subsection headings (no '###', no numbered subheadings).\n"
            if extra_req:
                req += f"Additional requirements:\n{extra_req}\n"
        else:
            req = (
                f"请写“{title}”对应内容。\n"
                f"- 最少长度 >= {min_len} 字（中文近似）\n"
                "- 多段落展开\n"
                "- 不编造数值\n"
                "- 不编造引用编号\n"
            )
            if no_subtitle:
                req += "- 重要：不要输出小节标题（不要###、不要5.1/5.2）。\n"
            if extra_req:
                req += f"额外要求：\n{extra_req}\n"

        prompt = self._build_prompt(
            task=f"Write subsection for {parent_key}: {title}",
            requirements=req,
            extra=""
        )
        out = self._call_claude(prompt)

        if self._count_len(out) < int(min_len * 0.75):
            if self._is_english():
                ex_req = f"Expand this to >= {min_len} words, with deeper technical explanation."
            else:
                ex_req = f"请扩写到 >= {min_len} 字，补充更充分技术解释。"
            prompt2 = self._build_prompt(
                task=f"Expand subsection for {parent_key}: {title}",
                requirements=req,
                extra=f"{ex_req}\n\nCurrent draft:\n{out}"
            )
            out = self._call_claude(prompt2)

        out = out.strip()
        if no_subtitle:
            out = self._remove_md_subtitles_for_plain_section(out)
            return f"{out}\n"
        return f"### {title}\n\n{out}\n"

    def _generate_section_by_plan(self, section_key: str) -> str:
        lang = "en" if self._is_english() else "zh"
        plan = self.section_plans.get(section_key, {}).get(lang, [])
        if not plan:
            return ""

        parts = []
        for title, min_len, extra in plan:
            parts.append(self._gen_subsection(section_key, title, min_len, extra))

        merged = "\n".join(parts).strip()
        overall_min = self.min_lengths.get(section_key, {}).get(lang, 0)
        if overall_min > 0 and self._count_len(merged) < overall_min:
            req = self._length_requirement(section_key)
            if self._is_english():
                req += "Expand whole section, keep style, no fabricated results."
            else:
                req += "保持风格扩写，不编造结果。"
            if section_key == "discussion":
                req += "\nDo NOT use subsection headings.\n" if self._is_english() else "\n不要使用小节标题。\n"
            prompt = self._build_prompt(
                task=f"Expand merged section: {section_key}",
                requirements=req,
                extra=f"Current merged draft:\n{merged}"
            )
            expanded = self._call_claude(prompt)
            merged = expanded.strip() if expanded.strip() else merged

        if section_key == "discussion":
            merged = self._remove_md_subtitles_for_plain_section(merged)
        return merged

    # ---------- Generation ----------
    def generate_framework(self):
        req = (
            "Provide SCI-style outline and a key information table.\n"
            "List missing items explicitly; do not fabricate numeric results.\n"
        ) if self._is_english() else (
            "给出SCI论文结构与关键信息表；明确缺失项；不编造数值结果。\n"
        )
        req += self._length_requirement("framework")
        out = self._call_claude(self._build_prompt("Generate paper outline + key information table", req))
        out = self._refine_length("framework", out)
        self.context.framework = out
        return out

    def generate_abstract(self):
        req = (
            "Write single-paragraph abstract (no labels like Background/Methods/Results/Conclusion).\n"
            "Target 150–220 words and end with 3–5 keywords.\n"
            "No fabricated numbers.\n"
        ) if self._is_english() else (
            "写单段摘要（不使用背景/方法/结果/结论前缀），结尾给3–5个关键词，不编造数值。\n"
        )
        req += self._length_requirement("abstract")
        out = self._call_claude(self._build_prompt("Generate Abstract", req))
        out = self._postprocess_abstract(out)
        out = self._ensure_keywords_in_abstract(out)
        out = self._refine_length("abstract", out)
        self.context.abstract = out
        return out

    def generate_introduction(self):
        req = (
            "Write Introduction with: background/significance, specific gaps, contributions, paper organization.\n"
            "No fake citation indices.\n"
        ) if self._is_english() else (
            "生成引言：背景意义、具体缺口、本文贡献、文章结构；不编造引用编号。\n"
        )
        req += self._length_requirement("introduction")
        out = self._call_claude(self._build_prompt("Generate Introduction", req))
        out = self._refine_length("introduction", out)
        self.context.introduction = out
        return out

    def generate_related_work(self):
        merged = self._generate_section_by_plan("related_work")
        if not merged:
            req = ("Write Related Work in themed subsections.\n" if self._is_english()
                   else "按主题小节写相关工作。\n")
            req += self._length_requirement("related_work")
            merged = self._call_claude(self._build_prompt("Generate Related Work", req))
            merged = self._refine_length("related_work", merged)
        self.context.related_work = merged
        return merged

    def generate_method(self):
        merged = self._generate_section_by_plan("method")
        if not merged:
            req = ("Write Method with equations and symbol explanations.\n" if self._is_english()
                   else "写方法部分，包含公式与符号解释。\n")
            req += self._length_requirement("method")
            merged = self._call_claude(self._build_prompt("Generate Method", req))
            merged = self._refine_length("method", merged)
        self.context.method = merged
        return merged

    def generate_experiment(self):
        merged = self._generate_section_by_plan("experiment")
        if not merged:
            req = ("Write Experiments and Results; no fabricated numbers.\n" if self._is_english()
                   else "写实验与结果分析，不编造数值。\n")
            req += self._length_requirement("experiment")
            merged = self._call_claude(self._build_prompt("Generate Experiments & Results", req))
            merged = self._refine_length("experiment", merged)
        self.context.experiment = merged
        return merged

    def generate_discussion(self):
        merged = self._generate_section_by_plan("discussion")
        if not merged:
            req = ("Write Discussion in normal paragraphs: why it works, limitations, future work.\n"
                   "Do NOT use subsection headings.\n" if self._is_english()
                   else "写讨论：按普通段落写有效原因、局限与未来工作，不要小节标题。\n")
            req += self._length_requirement("discussion")
            merged = self._call_claude(self._build_prompt("Generate Discussion", req))
        merged = self._remove_md_subtitles_for_plain_section(merged)
        merged = self._refine_length("discussion", merged)
        self.context.discussion = merged
        return merged

    def generate_conclusion(self):
        req = ("Write conclusion with summary + contributions + outlook.\n"
               "Normal paragraphs only; do NOT use subsection headings.\n" if self._is_english()
               else "写结论：总结+贡献+展望。按普通段落写，不要小节标题。\n")
        req += self._length_requirement("conclusion")
        out = self._call_claude(self._build_prompt("Generate Conclusion", req))
        out = self._remove_md_subtitles_for_plain_section(out)
        out = self._refine_length("conclusion", out)
        self.context.conclusion = out
        return out

    def expand_references_from_seed(self, seed_refs: str, n: int = 50, style: str = "IEEE") -> str:
        lines = [x.strip() for x in (seed_refs or "").splitlines() if x.strip()]
        if len(lines) < 5:
            return "❌ Please provide at least 5 seed references (one per line)." if self._is_english() else "❌ 请至少提供5条种子参考文献。"

        self.context.seed_references = "\n".join(lines)
        if self._is_english():
            req = (
                f"Expand to {n} relevant references in {style} style.\n"
                "Prefer real, searchable papers; uncertain fields mark [NEED VERIFY].\n"
                "Do NOT invent volume/issue/pages when unsure.\n"
            )
        else:
            req = (
                f"扩展到{n}条相关参考文献（{style}风格）。\n"
                "优先真实可检索，不确定字段标注[NEED VERIFY]，不确定时不要硬编卷期页码。\n"
            )
        out = self._call_claude(self._build_prompt(f"Reference Expansion (seed -> {n})", req))
        self.context.references_list = out
        return out

    def generate_references(self):
        if (not self.context.references_list) and self.context.seed_references:
            return self.expand_references_from_seed(self.context.seed_references, n=50, style="IEEE")
        if self.context.references_list and len(self.context.references_list.strip()) > 30:
            return self.context.references_list

        req = ("If no verifiable entries, output 'References To-Be-Filled' checklist.\n" if self._is_english()
               else "如果无可验证条目，输出“待补全文献清单”。\n")
        out = self._call_claude(self._build_prompt("Generate References (safe)", req))
        self.context.references_list = out
        return out

    # ---------- Assembly ----------
    def generate_full_paper(self):
        if not self.context.framework:
            self.generate_framework()
        if not self.context.abstract:
            self.generate_abstract()
        if not self.context.introduction:
            self.generate_introduction()
        if not self.context.related_work:
            self.generate_related_work()
        if not self.context.method:
            self.generate_method()
        if not self.context.experiment:
            self.generate_experiment()
        if not self.context.discussion:
            self.generate_discussion()
        if not self.context.conclusion:
            self.generate_conclusion()
        if not self.context.references_list:
            self.generate_references()

        self.context.full_paper = (
            "# Paper\n\n"
            f"## Outline / Framework\n{self.context.framework}\n\n"
            f"## Abstract\n{self.context.abstract}\n\n"
            f"## Introduction\n{self.context.introduction}\n\n"
            f"## Related Work\n{self.context.related_work}\n\n"
            f"## Method\n{self.context.method}\n\n"
            f"## Experiments and Results\n{self.context.experiment}\n\n"
            f"## Discussion\n{self.context.discussion}\n\n"
            f"## Conclusion\n{self.context.conclusion}\n\n"
            f"## References\n{self.context.references_list}\n"
        )
        return self.context.full_paper

    # ---------- Polishing ----------
    def _polish_one_section(self, section_name: str, text: str) -> str:
        if not text or len(text.strip()) < 20:
            return text

        in_len = self._count_len(text)
        if self._is_english():
            req = (
                f"Polish section '{section_name}' for academic quality.\n"
                "Hard constraints:\n"
                "- Preserve all headings and order.\n"
                "- Do NOT remove technical details.\n"
                "- Keep output length within 90%–115% of input.\n"
                "- Sentence-level edits only.\n"
                "- No fabricated results/citations.\n"
                "Output only polished section text.\n"
            )
            if section_name in ("Discussion", "Conclusion"):
                req += "- Keep as plain paragraphs, no subsection headings.\n"
        else:
            req = (
                f"润色章节“{section_name}”。\n"
                "硬性要求：保留标题顺序；不删技术细节；长度保持输入90%–115%；句级修改；不编造结果/引用。\n"
                "只输出润色后的章节文本。\n"
            )
            if section_name in ("Discussion", "Conclusion"):
                req += "保持普通段落，不要小节标题。\n"

        out = self._call_claude(self._build_prompt(
            task=f"Section-level polishing: {section_name}",
            requirements=req,
            extra=f"Input length={in_len}\n\nSection text:\n{text}"
        ))

        if section_name in ("Discussion", "Conclusion"):
            out = self._remove_md_subtitles_for_plain_section(out)

        out_len = self._count_len(out)
        if in_len > 0 and out_len < int(0.8 * in_len):
            return text
        return out

    def polish_sections_inplace(self):
        self.context.abstract = self._polish_one_section("Abstract", self.context.abstract)
        self.context.introduction = self._polish_one_section("Introduction", self.context.introduction)
        self.context.related_work = self._polish_one_section("Related Work", self.context.related_work)
        self.context.method = self._polish_one_section("Method", self.context.method)
        self.context.experiment = self._polish_one_section("Experiments and Results", self.context.experiment)
        self.context.discussion = self._polish_one_section("Discussion", self.context.discussion)
        self.context.conclusion = self._polish_one_section("Conclusion", self.context.conclusion)
        return True

    def polish_full_paper(self):
        draft = self.generate_full_paper()
        in_len = self._count_len(draft)

        if self._is_english():
            req = (
                "Polish full draft for consistency.\n"
                "Hard constraints:\n"
                "- Preserve ALL section/subsection headings.\n"
                "- Do NOT shorten manuscript.\n"
                "- Keep output length within 90%–115% of input length.\n"
                "- Sentence-level edits unless minimal local reordering needed.\n"
                "- No fabricated results/citations.\n"
                "Output only polished paper.\n"
            )
        else:
            req = (
                "全文润色一致性。\n"
                "硬性要求：保留全部标题；不得缩写；长度90%–115%；句级修改为主；不编造结果/引用。\n"
                "只输出润色后的全文。\n"
            )

        out = self._call_claude(self._build_prompt(
            task="Full-paper polishing",
            requirements=req,
            extra=f"Input length={in_len}\n\nDraft:\n{draft}"
        ))

        out_len = self._count_len(out)
        if in_len > 0 and out_len < int(0.8 * in_len):
            self.polish_sections_inplace()
            out = self.generate_full_paper()

        self.context.full_paper = out
        return out

    # ---------- LaTeX helpers ----------
    def _md_to_clean_plain(self, s: str) -> str:
        if not s:
            return ""
        t = s
        # 去掉 Markdown 小标题符号
        t = re.sub(r"^\s*#{1,6}\s+", "", t, flags=re.MULTILINE)
        # 去掉多余三反引号代码块标识（保留内容）
        t = t.replace("```latex", "```").replace("```tex", "```")
        return t.strip()

    def _latex_preamble(self) -> str:
        return (
            "\\documentclass[11pt]{article}\n"
            "\\usepackage[utf8]{inputenc}\n"
            "\\usepackage{amsmath,amssymb,amsfonts}\n"
            "\\usepackage{graphicx}\n"
            "\\usepackage{booktabs}\n"
            "\\usepackage{multirow}\n"
            "\\usepackage{array}\n"
            "\\usepackage{cite}\n"
            "\\usepackage{url}\n"
            "\\usepackage{hyperref}\n"
            "\\usepackage[margin=1in]{geometry}\n\n"
            "\\title{[Paper Title To Be Added]}\n"
            "\\author{[Author Names To Be Added]\\\\\n"
            "[Institution Affiliations To Be Added]}\n"
            "\\date{\\today}\n\n"
            "\\begin{document}\n"
            "\\maketitle\n\n"
        )

    def _latex_end(self) -> str:
        return "\n\\end{document}\n"

    def _ensure_required_sections_in_tex(self, tex: str) -> str:
        """如果缺少关键 section，自动补占位，避免导出后无 Conclusion。"""
        if not tex:
            tex = self._latex_preamble() + self._latex_end()

        required = [
            ("Introduction", self.context.introduction),
            ("Related Work", self.context.related_work),
            ("Methodology", self.context.method),
            ("Experimental Setup and Results", self.context.experiment),
            ("Discussion", self.context.discussion),
            ("Conclusion", self.context.conclusion),
        ]

        # 保证 \end{document}
        if "\\end{document}" not in tex:
            tex = tex.rstrip() + self._latex_end()

        for sec, fallback in required:
            marker = f"\\section{{{sec}}}"
            if marker not in tex:
                body = self._md_to_clean_plain(fallback) if fallback else "[TO FILL]"
                insert = f"\n\\section{{{sec}}}\n\n{body}\n"
                tex = tex.replace("\\end{document}", insert + "\n\\end{document}")

        return tex

    def inject_user_images_into_latex(self, tex: str) -> str:
        """
        简单注图：根据已有 figure 描述，在 Experiments 末尾追加 figure 环境占位（若有上传图片）
        """
        if not tex:
            return tex
        if not self.context.image_paths:
            return tex
        if "\\section{Experimental Setup and Results}" not in tex and "\\section{Experiments and Results}" not in tex:
            return tex

        blocks = []
        for i, p in enumerate(self.context.image_paths[:8], start=1):
            name = os.path.basename(p)
            cap = ""
            if i - 1 < len(self.context.figures):
                cap = self.context.figures[i - 1].get("description", "")
            if not cap:
                cap = f"Figure {i}"
            blocks.append(
                "\\begin{figure}[htbp]\n"
                "\\centering\n"
                f"\\includegraphics[width=0.8\\linewidth]{{figures/{name}}}\n"
                f"\\caption{{{cap}}}\n"
                f"\\label{{fig:user_{i}}}\n"
                "\\end{figure}\n"
            )
        figure_text = "\n".join(blocks)

        tex = tex.replace("\\end{document}", "\n" + figure_text + "\n\\end{document}")
        return tex

    # ---------- LaTeX ----------
    def generate_full_latex(self):
        """
        整篇一次生成（保留旧接口）
        """
        if not self.context.full_paper:
            self.generate_full_paper()

        req = (
            "Generate complete LaTeX manuscript from current draft.\n"
            "Include title placeholder, abstract, keywords, sections, references.\n"
            "Output LaTeX only. No fabricated results/citations.\n"
        ) if self._is_english() else (
            "根据当前草稿生成完整LaTeX；包含标题占位、摘要、关键词、章节、参考文献；只输出源码，不编造结果/引用。\n"
        )

        out = self._call_claude(self._build_prompt(
            task="Generate Full LaTeX Manuscript",
            requirements=req,
            extra=f"Draft:\n{self.context.full_paper}"
        ))
        out = self._ensure_required_sections_in_tex(out)
        self.context.full_latex = out
        return out

    def generate_body_only_latex(self):
        """
        新接口：仅生成 body（不含导言），供 UI 调用
        """
        if not self.context.full_paper:
            self.generate_full_paper()

        req = (
            "Convert the draft into LaTeX BODY ONLY.\n"
            "Do NOT output \\documentclass, \\begin{document}, \\end{document}.\n"
            "Must contain sections: Introduction, Related Work, Methodology, Experimental Setup and Results, Discussion, Conclusion.\n"
            "Discussion and Conclusion must be plain paragraphs (no subsection headings).\n"
            "Output only LaTeX body text.\n"
        ) if self._is_english() else (
            "把草稿转成仅正文LaTeX（不要导言、不要\\begin{document}/\\end{document}）。\n"
            "必须包含 Introduction/Related Work/Methodology/Experimental Setup and Results/Discussion/Conclusion。\n"
            "Discussion和Conclusion为普通段落，不要小节标题。\n"
            "只输出LaTeX正文。\n"
        )

        body = self._call_claude(self._build_prompt(
            task="Generate LaTeX Body Only",
            requirements=req,
            extra=f"Draft:\n{self.context.full_paper}"
        ))

        # 把可能带的完整文档壳剥掉
        body = re.sub(r"\\documentclass.*?\\begin\{document\}", "", body, flags=re.DOTALL)
        body = re.sub(r"\\end\{document\}", "", body)
        body = body.strip()

        # 保证关键 section 至少存在（缺失就补）
        temp_full = self._latex_preamble() + body + self._latex_end()
        temp_full = self._ensure_required_sections_in_tex(temp_full)
        # 再剥回 body
        temp_full = re.sub(r"^.*?\\begin\{document\}", "", temp_full, flags=re.DOTALL).strip()
        temp_full = re.sub(r"\\end\{document\}\s*$", "", temp_full, flags=re.DOTALL).strip()

        return temp_full

    def generate_body_only_latex_robust(self):
        """
        强鲁棒版本：分块生成并拼接，减少截断
        """
        if not self.context.full_paper:
            self.generate_full_paper()

        # 分块 prompt，避免一次超长
        chunks: List[Tuple[str, str]] = [
            ("abstract", self.context.abstract),
            ("introduction", self.context.introduction),
            ("related_work", self.context.related_work),
            ("methodology", self.context.method),
            ("experimental_setup_and_results", self.context.experiment),
            ("discussion", self.context.discussion),
            ("conclusion", self.context.conclusion),
            ("references", self.context.references_list),
        ]

        body_parts = []

        for key, src in chunks:
            src = src or ""
            if key == "discussion" or key == "conclusion":
                src = self._remove_md_subtitles_for_plain_section(src)

            req = (
                f"Convert ONLY the following section to LaTeX.\n"
                f"Section key: {key}\n"
                "Rules:\n"
                "- Output pure LaTeX for this section only.\n"
                "- Do not output document preamble or \\begin{document}/\\end{document}.\n"
                "- Keep academic style; do not invent new results.\n"
            )
            if key in ("discussion", "conclusion"):
                req += "- Keep plain paragraphs; no subsection headings.\n"

            prompt = self._build_prompt(
                task=f"Convert section to LaTeX: {key}",
                requirements=req,
                extra=f"Section content:\n{src}"
            )
            part = self._call_claude(prompt).strip()

            # 清壳
            part = re.sub(r"\\documentclass.*?\\begin\{document\}", "", part, flags=re.DOTALL)
            part = re.sub(r"\\end\{document\}", "", part).strip()

            # 若模型没给 section 标题，手动补
            sec_map = {
                "introduction": "Introduction",
                "related_work": "Related Work",
                "methodology": "Methodology",
                "experimental_setup_and_results": "Experimental Setup and Results",
                "discussion": "Discussion",
                "conclusion": "Conclusion",
            }
            if key in sec_map:
                marker = f"\\section{{{sec_map[key]}}}"
                if marker not in part:
                    part = marker + "\n\n" + (part if part else "[TO FILL]")

            # abstract / references 手工兜底
            if key == "abstract":
                if "\\begin{abstract}" not in part:
                    abs_text = self._md_to_clean_plain(self.context.abstract)
                    part = (
                        "\\begin{abstract}\n"
                        f"{abs_text}\n"
                        "\\end{abstract}\n\n"
                        "\\textbf{Keywords:} [TO FILL], [TO FILL], [TO FILL]\n"
                    )
            if key == "references":
                if "\\begin{thebibliography}" not in part:
                    refs_plain = self._md_to_clean_plain(self.context.references_list) or "[TO FILL]"
                    part = (
                        "\\begin{thebibliography}{99}\n"
                        f"\\item {refs_plain}\n"
                        "\\end{thebibliography}\n"
                    )

            body_parts.append(part)

        body = "\n\n".join([p for p in body_parts if p]).strip()

        # 组完整再补齐，再剥壳
        full_tex = self._latex_preamble() + body + self._latex_end()
        full_tex = self._ensure_required_sections_in_tex(full_tex)

        # Discussion/Conclusion 禁 subsection
        full_tex = re.sub(
            r"(\\section\{Discussion\}.*?)(?=\\section\{|\\end\{document\})",
            lambda m: re.sub(r"\\subsection\{.*?\}|\\subsubsection\{.*?\}", "", m.group(1), flags=re.DOTALL),
            full_tex,
            flags=re.DOTALL
        )
        full_tex = re.sub(
            r"(\\section\{Conclusion\}.*?)(?=\\section\{|\\end\{document\})",
            lambda m: re.sub(r"\\subsection\{.*?\}|\\subsubsection\{.*?\}", "", m.group(1), flags=re.DOTALL),
            full_tex,
            flags=re.DOTALL
        )

        # 存全量
        self.context.full_latex = full_tex

        # 返回 body-only（给 UI 里的 code tab）
        body_only = re.sub(r"^.*?\\begin\{document\}", "", full_tex, flags=re.DOTALL).strip()
        body_only = re.sub(r"\\end\{document\}\s*$", "", body_only, flags=re.DOTALL).strip()
        return body_only

    # ---------- Export ----------
    def save_outputs(self, output_dir: str, use_section_polish: bool = True):
        os.makedirs(output_dir, exist_ok=True)

        self.generate_full_paper()

        if use_section_polish:
            self.polish_sections_inplace()
            self.generate_full_paper()
        else:
            self.polish_full_paper()

        if not self.context.full_latex:
            try:
                self.generate_body_only_latex_robust()
            except Exception:
                try:
                    self.generate_full_latex()
                except Exception:
                    self.context.full_latex = ""

        with open(os.path.join(output_dir, "paper.md"), "w", encoding="utf-8") as f:
            f.write(self.context.full_paper or "")

        with open(os.path.join(output_dir, "main.tex"), "w", encoding="utf-8") as f:
            f.write(self.context.full_latex or "")

    def export_bundle_for_download(self, output_dir: str = "final_paper_single_input", include_latex: bool = True) -> str:
        """
        给 UI 的 DownloadButton 用：返回 zip 绝对路径
        """
        os.makedirs(output_dir, exist_ok=True)

        # 确保有内容
        if not self.context.full_paper:
            self.generate_full_paper()

        if include_latex:
            try:
                self.generate_body_only_latex_robust()
            except Exception:
                try:
                    self.generate_full_latex()
                except Exception:
                    pass

        # 写 md + tex
        with open(os.path.join(output_dir, "paper.md"), "w", encoding="utf-8") as f:
            f.write(self.context.full_paper or "")

        with open(os.path.join(output_dir, "main.tex"), "w", encoding="utf-8") as f:
            f.write(self.context.full_latex or "")

        # 拷图
        fig_dir = os.path.join(output_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        seen = set()
        for i, p in enumerate(self.context.image_paths or []):
            try:
                if p and os.path.exists(p):
                    name = os.path.basename(p)
                    dst = os.path.join(fig_dir, name)
                    if dst in seen or os.path.exists(dst):
                        stem, ext = os.path.splitext(name)
                        dst = os.path.join(fig_dir, f"{stem}_{i}{ext}")
                    shutil.copy2(p, dst)
                    seen.add(dst)
            except Exception:
                pass

        # zip
        zip_path = os.path.abspath(f"{output_dir}.zip")
        if os.path.exists(zip_path):
            os.remove(zip_path)

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(output_dir):
                for fn in files:
                    fpath = os.path.join(root, fn)
                    arcname = os.path.relpath(fpath, output_dir)
                    zf.write(fpath, arcname)

        return zip_path

    # ---------- Debug ----------
    def print_length_report(self):
        report = {
            "framework": self._count_len(self.context.framework),
            "abstract": self._count_len(self.context.abstract),
            "introduction": self._count_len(self.context.introduction),
            "related_work": self._count_len(self.context.related_work),
            "method": self._count_len(self.context.method),
            "experiment": self._count_len(self.context.experiment),
            "discussion": self._count_len(self.context.discussion),
            "conclusion": self._count_len(self.context.conclusion),
            "full_paper": self._count_len(self.context.full_paper),
        }
        print("Length report:", report)


if __name__ == "__main__":
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    agent = ClaudeWriteAgent(api_key=api_key, model=os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"))
    agent.set_language("English")

    agent.add_project_info("Your experiment brief here...")
    agent.add_project_code("Your core method code/pseudocode here...")
    agent.add_experiment_data("Your results text/tables summary here...")
    agent.add_figure("Fig.1 ROC comparison")
    agent.add_figure("Fig.2 Training curves")
    agent.add_figure("Table 1 Overall metrics")

    agent.generate_full_paper()
    agent.print_length_report()
    agent.save_outputs("./output_fixed", use_section_polish=True)
    print("Done. Files saved to ./output_fixed")
