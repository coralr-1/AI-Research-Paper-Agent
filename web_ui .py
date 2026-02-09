import os
import re
import time
import shutil
import zipfile
from datetime import datetime
import gradio as gr
from write_agent import ClaudeWriteAgent

custom_css = """
.container { max-width: 1400px; margin: auto; }
.main-header { text-align: center; padding: 26px; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); border-radius: 14px; margin-bottom: 18px; }
.panel { border: 1px solid #eee; border-radius: 12px; padding: 16px; background: #fff; }
.card { border: 1px solid #eee; border-radius: 12px; padding: 14px; background: #fcfcfc; }
.hint { color: #666; font-size: 12px; }

/* ===== Key code 区域：固定高度 + 内部滚动（核心修复） ===== */
#keycode_box {
  min-height: 360px !important;
}

/* gradio code 组件外壳 */
#keycode_box .cm-editor,
#keycode_box .cm-theme,
#keycode_box .cm-scroller,
#keycode_box .cm-content {
  max-height: 360px !important;
}

/* 真正滚动容器 */
#keycode_box .cm-scroller {
  overflow: auto !important;
}

/* 防止组件随内容无限变高 */
#keycode_box .wrap,
#keycode_box > div {
  height: 360px !important;
  max-height: 360px !important;
}
"""


# -------------------------- helpers -------------------------- #
def check_latex_completeness(tex: str):
    """
    返回缺失项列表；空列表表示结构完整
    兼容 section 标题的不同写法
    """
    content = tex or ""

    # 必须项（允许多个可接受标题）
    required_groups = {
        "intro": [r"\section{Introduction}"],
        "related": [r"\section{Related Work}"],
        "method": [r"\section{Methodology}", r"\section{Method}"],
        "exp": [
            r"\section{Experimental Setup and Results}",
            r"\section{Experiments and Results}",
            r"\section{Experiments}",
            r"\section{Results}",
        ],
        "discussion": [r"\section{Discussion}"],
        "conclusion": [r"\section{Conclusion}"],
        "enddoc": [r"\end{document}"],
    }

    missing = []
    for k, candidates in required_groups.items():
        if not any(c in content for c in candidates):
            missing.append(k)
    return missing


def _safe_write(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content or "")


def _build_zip_fallback(agent, out_dir: str) -> str:
    """
    不依赖 write_agent 的自定义导出函数，直接把当前内存内容打包成 zip 供下载。
    """
    os.makedirs(out_dir, exist_ok=True)

    paper_md = agent.context.full_paper or ""
    main_tex = agent.context.full_latex or ""

    _safe_write(os.path.join(out_dir, "paper.md"), paper_md)
    _safe_write(os.path.join(out_dir, "main.tex"), main_tex)

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    copied = 0
    for p in getattr(agent.context, "image_paths", []) or []:
        try:
            if p and os.path.exists(p):
                name = os.path.basename(p)
                dst = os.path.join(fig_dir, name)
                if os.path.exists(dst):
                    stem, ext = os.path.splitext(name)
                    dst = os.path.join(fig_dir, f"{stem}_{copied}{ext}")
                shutil.copy2(p, dst)
                copied += 1
        except Exception:
            pass

    zip_path = os.path.abspath(f"{out_dir}.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(out_dir):
            for fn in files:
                fpath = os.path.join(root, fn)
                arcname = os.path.relpath(fpath, out_dir)
                zf.write(fpath, arcname)

    return zip_path


def _strip_subsections_in_discussion_conclusion(tex: str) -> str:
    """
    把 Discussion / Conclusion 内的 \\subsection{...} 去掉，保留正文，满足“按段落写”要求
    """
    if not tex:
        return tex

    def _process_one_section(section_name: str, src: str) -> str:
        # 匹配该 section 到下一个 \section 或 \end{document}
        pattern = (
            rf"(\\section\{{{section_name}\}})"
            rf"(.*?)"
            rf"(?=(\\section\{{)|\\end\{{document\}})"
        )
        m = re.search(pattern, src, flags=re.DOTALL)
        if not m:
            return src

        head = m.group(1)
        body = m.group(2)

        # 删除 subsection/subsubsection 标题，只留文本
        body = re.sub(r"\\subsection\{.*?\}", "\n", body, flags=re.DOTALL)
        body = re.sub(r"\\subsubsection\{.*?\}", "\n", body, flags=re.DOTALL)
        body = re.sub(r"\n{3,}", "\n\n", body)

        replacement = f"{head}\n\n{body.strip()}\n\n"
        start, end = m.span()
        return src[:start] + replacement + src[end:]

    tex = _process_one_section("Discussion", tex)
    tex = _process_one_section("Conclusion", tex)
    return tex


def create_web_ui():
    with gr.Blocks(
        title="Manus Paper Agent - Single-Input Flow",
        elem_classes="container"
    ) as demo:

        agent_state = gr.State(None)

        # ---------------- Header ----------------
        with gr.Group(elem_classes="main-header"):
            gr.Markdown("# 🧪➡️📄 One-Click Academic Paper Writing System")
            gr.Markdown(
                "Provide only two kinds of inputs: "
                "**(1) experiment brief + key code** and **(2) figures/tables + results**. "
                "Everything else is automated: **outline → sections → integration → consistency polishing → LaTeX/export**."
            )

        with gr.Row():
            # ---------------- Left ----------------
            with gr.Column(scale=1):
                with gr.Group(elem_classes="panel"):
                    gr.Markdown("### ⚙️ Configuration")
                    api_key = gr.Textbox(
                        label="Anthropic API Key",
                        type="password",
                        value=os.environ.get("ANTHROPIC_API_KEY", "")
                    )
                    base_url = gr.Textbox(
                        label="Base URL (optional)",
                        value=os.environ.get("ANTHROPIC_BASE_URL", "")
                    )
                    model = gr.Dropdown(
                        choices=[
                            "claude-3-5-sonnet-20240620",
                            "claude-3-5-sonnet-20241022",
                            "claude-sonnet-4-20250514",
                        ],
                        value="claude-3-5-sonnet-20241022",
                        label="Model"
                    )

                    target_lang = gr.Radio(
                        choices=["English", "Chinese"],
                        value="English",
                        label="🎯 Output Language (affects generated content)"
                    )

                    init_btn = gr.Button("🚀 Initialize", variant="primary")
                    init_msg = gr.Markdown("⚪ Waiting for initialization...")

                with gr.Group(elem_classes="panel"):
                    gr.Markdown("### 📊 Status")
                    status_display = gr.Textbox(
                        value="Waiting for initialization...",
                        interactive=False,
                        lines=11,
                        label="Current input status / progress"
                    )

                with gr.Accordion("🧩 Advanced (optional)", open=False):
                    seed_refs = gr.Textbox(
                        label="Seed References (5 items, one per line: Authors / Title / Venue / Year / DOI optional)",
                        lines=7,
                        placeholder=(
                            "1) Author, Title, Venue, Year, DOI(optional)\n"
                            "2) ...\n"
                            "3) ...\n"
                            "4) ...\n"
                            "5) ..."
                        )
                    )
                    gen_refs_btn = gr.Button("Generate 50 References", variant="secondary", interactive=False)

                    ref_upload = gr.File(
                        label="Upload reference files (optional: PDF/TXT/BIB)",
                        file_count="multiple",
                        file_types=[".pdf", ".txt", ".bib"]
                    )
                    gr.Markdown(
                        "<span class='hint'>Tip: the main pipeline does not depend on reference files. "
                        "You can first generate a 50-item list from 5 seed references.</span>"
                    )

            # ---------------- Right ----------------
            with gr.Column(scale=3):
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Group(elem_classes="card"):
                            gr.Markdown("## (1) Experiment Brief + Key Code")
                            brief = gr.Textbox(
                                label="Experiment brief (goal / method idea / setup)",
                                lines=10,
                                placeholder="Paste your README/experiment description/task background/method description here."
                            )
                            # ✅ key code 单滚动，防双层“嵌套页面”感
                            with gr.Group(elem_id="keycode-wrap"):
                                code = gr.Code(
                                    label="Key code (core implementation / pseudo-code)",
                                    language="python",
                                    lines=14,
                                    max_lines=9999,  # 允许很长内容
                                    elem_id="keycode_box"  # 关键：给CSS精确定位
                                )

                            submit_material_1 = gr.Button("Save Input (1)", interactive=False)

                    with gr.Column(scale=1):
                        with gr.Group(elem_classes="card"):
                            gr.Markdown("## (2) Figures/Tables + Results")
                            results_text = gr.Textbox(
                                label="Results text / tables (optional)",
                                lines=6,
                                placeholder="Paste metrics tables, comparisons, and key findings (optional)."
                            )
                            figs_desc = gr.Textbox(
                                label="Figure/table descriptions (optional, one per line)",
                                lines=4,
                                placeholder="Fig.1: Architecture\nFig.2: Performance comparison\nFig.3: Ablation study"
                            )
                            img_upload = gr.File(
                                label="Upload images (optional, multiple)",
                                file_count="multiple",
                                file_types=["image"]
                            )
                            gallery = gr.Gallery(label="Image preview", columns=3, height=200)
                            submit_material_2 = gr.Button("Save Input (2)", interactive=False)

                with gr.Group(elem_classes="panel"):
                    gr.Markdown("## 🚀 One-Click Generation (automatic pipeline)")
                    with gr.Row():
                        auto_latex = gr.Checkbox(value=True, label="Also generate LaTeX (slower)")
                        run_btn = gr.Button("Generate Full Paper (with consistency polishing)", variant="primary", interactive=False)

                        # ✅ 点击后直接浏览器下载
                        export_btn = gr.DownloadButton(
                            label="📦 Export & Download ZIP",
                            value=None,
                            variant="secondary",
                            interactive=False
                        )

                    export_dir = gr.Textbox(label="Output folder name", value="final_paper_single_input")

                    run_log = gr.Textbox(
                        label="Runtime log / status (live)",
                        value="After initialization: save Input (1)/(2) (recommended both) → run one-click generation.",
                        lines=10,
                        interactive=False
                    )

                with gr.Tabs():
                    with gr.TabItem("📄 Paper (Polished)"):
                        paper_out = gr.Markdown(value="*Final polished paper will appear here.*")
                    with gr.TabItem("📚 References (50)"):
                        refs_out = gr.Textbox(
                            value="Generated reference list will appear here (use the left-side button).",
                            lines=24,
                            interactive=False,
                            label="Reference List"
                        )
                    with gr.TabItem("🧾 LaTeX (optional)"):
                        latex_out = gr.Code(language="latex", lines=24, label="LaTeX source")
                    with gr.TabItem("📝 Debug / Intermediate"):
                        mid_out = gr.Markdown(value="*Intermediate logs and debug info will appear here.*")

        # ---------------- Logic ----------------

        def initialize_logic(api_key_val, base_url_val, model_val, lang):
            if not api_key_val:
                return None, "❌ Please enter your API key."
            try:
                os.environ["ANTHROPIC_API_KEY"] = api_key_val
                if base_url_val:
                    os.environ["ANTHROPIC_BASE_URL"] = base_url_val
                else:
                    if "ANTHROPIC_BASE_URL" in os.environ:
                        del os.environ["ANTHROPIC_BASE_URL"]

                agent = ClaudeWriteAgent(api_key=api_key_val, model=model_val)
                agent.set_language("English" if lang == "English" else "Chinese")
                return agent, f"✅ Ready ({model_val} | Output: {lang})"
            except Exception as e:
                return None, f"❌ Initialization failed: {str(e)}"

        def update_status(agent):
            if not agent:
                return "Waiting for initialization..."
            stats = [
                f"🌐 Output language: {agent.language}",
                f"🧠 Model: {getattr(agent, 'model', 'unknown')}",
                "— Inputs —",
                f"(1) Brief: {'✅' if bool(agent.context.project_description) else '❌'}",
                f"(1) Code:  {'✅' if bool(agent.context.model_method) else '❌'}",
                f"(2) Results text: {'✅' if bool(agent.context.experiment_data) else '❌'}",
                f"(2) Figure desc count: {len(agent.context.figures)}",
                f"(2) Images count: {len(agent.context.image_paths)}",
                f"📚 Uploaded refs (files/entries): {len(agent.context.reference_papers)} (optional)",
                f"📚 Expanded refs (50): {'✅' if bool(getattr(agent.context, 'references_list', '')) else '❌'}",
                f"🧾 robust latex: {'✅' if hasattr(agent, 'generate_body_only_latex_robust') else '❌'}",
                f"📦 export_bundle_for_download: {'✅' if hasattr(agent, 'export_bundle_for_download') else '❌'}",
            ]
            return "\n".join(stats)

        def enable_after_init(agent):
            ok = agent is not None
            return (
                gr.update(interactive=ok),  # submit_material_1
                gr.update(interactive=ok),  # submit_material_2
                gr.update(interactive=ok),  # run_btn
                gr.update(interactive=ok),  # export_btn
                gr.update(interactive=ok),  # gen_refs_btn
            )

        def switch_language(agent, lang):
            if not agent:
                return agent, "Waiting for initialization... (language will apply after init)"
            agent.set_language("English" if lang == "English" else "Chinese")
            return agent, update_status(agent)

        def preview_imgs(imgs):
            if not imgs:
                return []
            if not isinstance(imgs, (list, tuple)):
                imgs = [imgs]
            paths = []
            for img in imgs:
                p = getattr(img, "path", None) or getattr(img, "name", None) or str(img)
                if p:
                    paths.append(p)
            return paths

        def save_material_1(agent, brief_text, code_text):
            if not agent:
                return agent, "❌ Please initialize first."
            if brief_text:
                agent.add_project_info(brief_text)
            if code_text:
                agent.add_project_code(code_text)
            return agent, update_status(agent)

        def save_material_2(agent, result_text, figs_val, imgs):
            if not agent:
                return agent, "❌ Please initialize first."

            # 防重复：每次保存(2)前清空
            agent.context.experiment_data = ""
            agent.context.figures = []
            agent.context.image_paths = []

            if result_text:
                agent.add_experiment_data(result_text)
            if figs_val:
                for line in figs_val.split("\n"):
                    if line.strip():
                        agent.add_figure(line.strip())
            if imgs:
                if not isinstance(imgs, (list, tuple)):
                    imgs = [imgs]
                for img in imgs:
                    path = getattr(img, "path", None) or getattr(img, "name", None) or str(img)
                    if path:
                        agent.add_image(path)
            return agent, update_status(agent)

        def attach_refs(agent, files):
            if not agent:
                return agent, "❌ Please initialize first."
            if not files:
                return agent, update_status(agent)
            if not isinstance(files, (list, tuple)):
                files = [files]
            for f in files:
                path = getattr(f, "path", None) or getattr(f, "name", None) or str(f)
                agent.add_reference_paper(f"Uploaded file: {os.path.basename(path)}")
            return agent, update_status(agent)

        def gen_refs_logic(agent, seed_text):
            if not agent:
                return "", "❌ Not initialized."
            out = agent.expand_references_from_seed(seed_text, n=50, style="IEEE")
            return out, update_status(agent)

        def _make_best_latex(agent):
            # 1) 生成 tex
            if hasattr(agent, "generate_body_only_latex_robust"):
                tex = agent.generate_body_only_latex_robust()
            elif hasattr(agent, "generate_body_only_latex"):
                tex = agent.generate_body_only_latex()
            else:
                tex = agent.generate_full_latex()

            # 2) 注图
            if hasattr(agent, "inject_user_images_into_latex") and isinstance(tex, str) and tex.strip():
                try:
                    tex = agent.inject_user_images_into_latex(tex)
                except Exception:
                    pass

            # 3) 规范 Discussion/Conclusion：去 subsection
            tex = _strip_subsections_in_discussion_conclusion(tex)

            # 4) 完整性检查，不完整则重试一次 robust
            missing = check_latex_completeness(tex)
            if missing and hasattr(agent, "generate_body_only_latex_robust"):
                retry_tex = agent.generate_body_only_latex_robust()
                if hasattr(agent, "inject_user_images_into_latex"):
                    try:
                        retry_tex = agent.inject_user_images_into_latex(retry_tex)
                    except Exception:
                        pass
                retry_tex = _strip_subsections_in_discussion_conclusion(retry_tex)
                if not check_latex_completeness(retry_tex):
                    tex = retry_tex

            if isinstance(tex, str):
                agent.context.full_latex = tex
            return tex

        def run_pipeline(agent, gen_latex: bool, progress=gr.Progress(track_tqdm=False)):
            if not agent:
                return "❌ Not initialized.", "", "❌ Not initialized.", "❌ Not initialized."
            if not agent.context.project_description:
                return (
                    "❌ Please provide at least Input (1): experiment brief.",
                    "",
                    "Missing: Input (1) brief",
                    "❌ Missing required input: (1) experiment brief."
                )

            t0 = time.time()
            start_ts = datetime.now().strftime("%H:%M:%S")

            def fmt(sec: float) -> str:
                if sec < 60:
                    return f"{sec:.1f}s"
                m = int(sec // 60)
                s = sec - 60 * m
                return f"{m}m {s:.1f}s"

            steps = [
                ("Outline", agent.generate_framework),
                ("Abstract", agent.generate_abstract),
                ("Introduction", agent.generate_introduction),
                ("Related Work", agent.generate_related_work),
                ("Method", agent.generate_method),
                ("Experiments", agent.generate_experiment),
                ("Discussion", agent.generate_discussion),
                ("Conclusion", agent.generate_conclusion),
                ("Draft integration", agent.generate_full_paper),
            ]

            if hasattr(agent, "polish_sections_inplace"):
                steps.append(("Consistency polishing (section-level)", agent.polish_sections_inplace))
                steps.append(("Re-integrate after polish", agent.generate_full_paper))
            else:
                steps.append(("Consistency polishing (full-paper)", agent.polish_full_paper))

            if gen_latex:
                steps.append(("LaTeX (best effort)", lambda: _make_best_latex(agent)))

            progress(0, desc="Starting…")
            live_log = []
            live_log.append(f"🚀 Started at {start_ts}")
            live_log.append("Pipeline: outline → abstract → intro → related work → method → experiments → discussion → conclusion → integrate → polish")
            if gen_latex:
                live_log[-1] += " → LaTeX"
            live_log.append("Status: running…")

            yield (
                "*Running… (you will see the final paper here after completion)*",
                "",
                "### Debug\n- Running…",
                "\n".join(live_log),
            )

            step_times = []
            final_text = ""
            latex_text = ""

            try:
                total_steps = len(steps)
                for i, (name, fn) in enumerate(steps, start=1):
                    progress((i - 1) / total_steps, desc=f"{name}…")
                    live_log[-1] = f"Status: running — {name}…"

                    yield ("*Running…*", latex_text, "### Debug\n- Running…", "\n".join(live_log))

                    ts = time.time()
                    out = fn()
                    cost = time.time() - ts
                    step_times.append((name, cost))

                    if name.startswith("Re-integrate") or name.startswith("Consistency polishing (full-paper)"):
                        final_text = out or final_text

                    if "LaTeX" in name and isinstance(out, str):
                        agent.context.full_latex = out
                        latex_text = out or latex_text

                    live_log.append(f"✅ {name} done ({fmt(cost)})")

                    dbg = "### Pipeline Log\n" + "\n".join([f"- {x}" for x in live_log])
                    dbg += "\n\n### Timing breakdown\n" + "\n".join([f"- {n}: {fmt(s)}" for n, s in step_times])
                    dbg += "\n\n### Current Status\n```\n" + update_status(agent) + "\n```"

                    progress(i / total_steps, desc=f"{name} ✓")
                    yield ("*Running…*", latex_text, dbg, "\n".join(live_log))

                total = time.time() - t0
                live_log[-1] = "Status: finished ✅"
                live_log.append(f"🎉 Finished. Total time: {fmt(total)}")

                dbg = "### Pipeline Log\n" + "\n".join([f"- {x}" for x in live_log])
                dbg += "\n\n### Timing breakdown\n" + "\n".join([f"- {n}: {fmt(s)}" for n, s in step_times])
                dbg += "\n\n### Current Status\n```\n" + update_status(agent) + "\n```"

                yield (
                    final_text or agent.context.full_paper or "*Done, but paper is empty (unexpected). Check Debug.*",
                    latex_text or agent.context.full_latex or "",
                    dbg,
                    "\n".join(live_log),
                )

            except Exception as e:
                total = time.time() - t0
                live_log[-1] = "Status: failed ❌"
                live_log.append(f"Error: {str(e)}")
                live_log.append(f"Time before crash: {fmt(total)}")

                dbg = "### ❌ Failed\n"
                dbg += "\n".join([f"- {x}" for x in live_log])
                dbg += "\n\n### Current Status\n```\n" + update_status(agent) + "\n```"

                yield ("❌ Generation failed. See Debug tab.", "", dbg, "\n".join(live_log))

        # ✅ DownloadButton 回调：返回 zip 路径，浏览器直接下载
        def export_logic_for_download(agent, out_dir):
            if not agent:
                return None

            # 先给日志一个短提示（这里不返回到 run_log，避免阻塞）
            # 确保 paper
            if not agent.context.full_paper:
                agent.generate_full_paper()
                if hasattr(agent, "polish_sections_inplace"):
                    agent.polish_sections_inplace()
                    agent.generate_full_paper()
                else:
                    agent.polish_full_paper()

            # 确保 latex（并规范 discussion/conclusion）
            try:
                _make_best_latex(agent)
            except Exception:
                pass

            # 优先 agent 自带导出
            try:
                if hasattr(agent, "export_bundle_for_download"):
                    return agent.export_bundle_for_download(output_dir=out_dir, include_latex=True)
            except Exception:
                pass

            # fallback
            return _build_zip_fallback(agent, out_dir)

        def export_log_hint(agent, out_dir):
            if not agent:
                return "❌ Not initialized."
            return f"📦 Preparing ZIP for browser download... ({out_dir}.zip)"

        # ---------------- Events ----------------
        init_btn.click(
            initialize_logic,
            [api_key, base_url, model, target_lang],
            [agent_state, init_msg]
        ).then(
            enable_after_init,
            [agent_state],
            [submit_material_1, submit_material_2, run_btn, export_btn, gen_refs_btn]
        ).then(
            lambda a: update_status(a),
            [agent_state],
            [status_display]
        )

        target_lang.change(
            switch_language,
            [agent_state, target_lang],
            [agent_state, status_display]
        )

        submit_material_1.click(
            save_material_1,
            [agent_state, brief, code],
            [agent_state, status_display]
        )

        submit_material_2.click(
            save_material_2,
            [agent_state, results_text, figs_desc, img_upload],
            [agent_state, status_display]
        )

        img_upload.change(preview_imgs, [img_upload], [gallery])

        ref_upload.change(
            attach_refs,
            [agent_state, ref_upload],
            [agent_state, status_display]
        )

        gen_refs_btn.click(
            gen_refs_logic,
            [agent_state, seed_refs],
            [refs_out, status_display]
        )

        run_btn.click(
            run_pipeline,
            [agent_state, auto_latex],
            [paper_out, latex_out, mid_out, run_log]
        )

        # ✅ 点击一次：日志提示 + 下载按钮直接返回 zip（浏览器下载）
        export_btn.click(
            export_log_hint,
            [agent_state, export_dir],
            [run_log]
        ).then(
            export_logic_for_download,
            [agent_state, export_dir],
            [export_btn]
        )

    demo.queue()
    return demo


if __name__ == "__main__":
    ui = create_web_ui()
    ui.launch(server_name="127.0.0.1", server_port=7861, theme=gr.themes.Soft(), css=custom_css)
