#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wan2.2 Video Generation Web Interface
基于 Gradio 的图形化界面，支持 Wan2.2 的 T2V、I2V 和 TI2V 模型
"""

import gradio as gr
import subprocess
import os
import sys
import datetime
import json
import argparse
from pathlib import Path
import shutil
from PIL import Image

# 添加父目录到 Python 路径
sys.path.append(str(Path(__file__).parent.parent))

class Wan2VideoGenerator:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.save_base_dir = self.base_dir / "save"
        self.default_ckpt_dirs = {
            "t2v-A14B": "/workspace/model/Wan-AI/Wan2.2-T2V-A14B",
            "i2v-A14B": "/workspace/model/Wan-AI/Wan2.2-I2V-A14B", 
            "ti2v-5B": "/workspace/model/Wan-AI/Wan2.2-TI2V-5B"
        }
        
        # 支持的视频尺寸配置
        self.size_configs = {
            "t2v-A14B": {
                "480P": "480*832",
                "720P": "1280*720"
            },
            "i2v-A14B": {
                "480P": "480*832", 
                "720P": "1280*720"
            },
            "ti2v-5B": {
                "720P (横屏)": "1280*704",
                "720P (竖屏)": "704*1280"
            }
        }
        
    def generate_videos(self, 
                       prompt, 
                       dash_api_key,
                       task="t2v-A14B",
                       size="480*832", 
                       ckpt_dir=None,
                       num_videos=5,
                       use_prompt_extend=True,
                       prompt_extend_method="dashscope",
                       prompt_extend_model="qwen-plus",
                       prompt_extend_target_lang="zh",
                       nproc_per_node=4,
                       ulysses_size=4,
                       image_input=None,
                       offload_model=False,
                       convert_model_dtype=False,
                       t5_cpu=False):
        """
        生成视频的主函数
        """
        try:
            # 验证输入
            if not prompt.strip() and task != "i2v-A14B":
                return "错误：请输入提示词", None, None
            
            if not dash_api_key.strip() and use_prompt_extend and prompt_extend_method == "dashscope":
                return "错误：使用 Dashscope 扩展时请输入 DASH API Key", None, None
            
            # 验证图像输入
            if task in ["i2v-A14B", "ti2v-5B"] and image_input is None:
                if task == "i2v-A14B":
                    return "错误：I2V 模式需要输入图像", None, None
                # TI2V 可以不输入图像，作为 T2V 使用
            
            # 设置检查点目录
            if not ckpt_dir:
                ckpt_dir = self.default_ckpt_dirs.get(task, self.default_ckpt_dirs["t2v-A14B"])
            
            if not os.path.exists(ckpt_dir):
                return f"错误：检查点目录不存在: {ckpt_dir}", None, None
            
            # 创建保存目录
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = self.save_base_dir / f"{timestamp}_{size.replace('*', 'x')}"
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # 构建命令
            generated_files = []
            log_messages = []
            
            for i in range(1, num_videos + 1):
                save_file = save_dir / f"{timestamp}_{i}.mp4"
                
                # 处理图像输入
                image_path = None
                if image_input is not None:
                    # 保存上传的图像
                    image_dir = save_dir / "images"
                    image_dir.mkdir(exist_ok=True)
                    image_path = image_dir / f"input_{i}.jpg"
                    
                    # 如果是 PIL Image 对象，直接保存
                    if hasattr(image_input, 'save'):
                        image_input.save(image_path)
                    else:
                        # 如果是文件路径，复制文件
                        shutil.copy2(image_input, image_path)
                
                # 构建命令 - 根据 GPU 数量选择单卡或多卡
                if nproc_per_node == 1:
                    # 单卡推理
                    cmd = [
                        "python", 
                        str(self.base_dir / "generate.py"),
                        "--task", task,
                        "--size", size,
                        "--ckpt_dir", ckpt_dir,
                        "--prompt", prompt,
                        "--save_file", str(save_file)
                    ]
                    
                    # 添加性能优化参数
                    if offload_model:
                        cmd.append("--offload_model")
                        cmd.append("True")
                    if convert_model_dtype:
                        cmd.append("--convert_model_dtype")
                    if t5_cpu:
                        cmd.append("--t5_cpu")
                else:
                    # 多卡推理
                    cmd = [
                        "torchrun", 
                        f"--nproc_per_node={nproc_per_node}",
                        str(self.base_dir / "generate.py"),
                        "--task", task,
                        "--size", size,
                        "--ckpt_dir", ckpt_dir,
                        "--dit_fsdp", "--t5_fsdp",
                        "--ulysses_size", str(ulysses_size),
                        "--prompt", prompt,
                        "--save_file", str(save_file)
                    ]
                
                # 添加图像参数
                if image_path:
                    cmd.extend(["--image", str(image_path)])
                
                # 添加提示词扩展参数
                if use_prompt_extend:
                    cmd.extend([
                        "--use_prompt_extend",
                        "--prompt_extend_method", prompt_extend_method,
                        "--prompt_extend_model", prompt_extend_model,
                        "--prompt_extend_target_lang", prompt_extend_target_lang
                    ])
                
                # 设置环境变量
                env = os.environ.copy()
                env["DASH_API_KEY"] = dash_api_key
                
                log_messages.append(f"正在生成第 {i}/{num_videos} 个视频...")
                log_messages.append(f"命令: {' '.join(cmd)}")
                
                # 执行命令
                try:
                    result = subprocess.run(
                        cmd,
                        cwd=str(self.base_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=3600  # 1小时超时
                    )
                    
                    if result.returncode == 0:
                        if save_file.exists():
                            generated_files.append(str(save_file))
                            log_messages.append(f"✅ 第 {i} 个视频生成成功: {save_file.name}")
                        else:
                            log_messages.append(f"❌ 第 {i} 个视频生成失败: 文件未创建")
                    else:
                        log_messages.append(f"❌ 第 {i} 个视频生成失败:")
                        log_messages.append(f"错误输出: {result.stderr}")
                        
                except subprocess.TimeoutExpired:
                    log_messages.append(f"❌ 第 {i} 个视频生成超时")
                except Exception as e:
                    log_messages.append(f"❌ 第 {i} 个视频生成异常: {str(e)}")
            
            # 生成结果摘要
            success_count = len(generated_files)
            summary = f"生成完成！成功生成 {success_count}/{num_videos} 个视频"
            
            if success_count > 0:
                summary += f"\n保存目录: {save_dir}"
                # 返回第一个生成的视频用于预览
                return summary, generated_files[0] if generated_files else None, "\n".join(log_messages)
            else:
                return "生成失败，请检查日志", None, "\n".join(log_messages)
                
        except Exception as e:
            return f"生成过程中发生错误: {str(e)}", None, str(e)

def create_interface():
    """创建 Gradio 界面"""
    generator = Wan2VideoGenerator()
    
    def update_size_choices(task):
        """根据任务类型更新尺寸选项"""
        if task in generator.size_configs:
            choices = list(generator.size_configs[task].values())
            labels = list(generator.size_configs[task].keys())
            return gr.Dropdown(choices=choices, value=choices[0], label=f"视频尺寸 ({', '.join(labels)})")
        return gr.Dropdown(choices=["480*832"], value="480*832", label="视频尺寸")
    
    def update_ckpt_dir(task):
        """根据任务类型更新默认检查点目录"""
        return generator.default_ckpt_dirs.get(task, "")
    
    def update_prompt_extend_model_choices(method):
        """根据扩展方法更新模型选项"""
        if method == "dashscope":
            return gr.Dropdown(
                choices=["qwen-plus", "qwen-turbo", "qwen-vl-max"],
                value="qwen-plus",
                label="扩展模型"
            )
        else:  # local_qwen
            return gr.Dropdown(
                choices=[
                    "Qwen/Qwen2.5-14B-Instruct", 
                    "Qwen/Qwen2.5-7B-Instruct", 
                    "Qwen/Qwen2.5-3B-Instruct",
                    "Qwen/Qwen2.5-VL-7B-Instruct",
                    "Qwen/Qwen2.5-VL-3B-Instruct"
                ],
                value="Qwen/Qwen2.5-7B-Instruct",
                label="扩展模型"
            )
    
    with gr.Blocks(title="Wan2.2 视频生成器", theme=gr.themes.Soft()) as interface:
        gr.Markdown("""
        # 🎬 Wan2.2 视频生成器
        
        支持文本到视频 (T2V)、图像到视频 (I2V) 和文本+图像到视频 (TI2V) 生成。
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                # 基本参数
                gr.Markdown("## 📝 基本设置")
                
                task = gr.Dropdown(
                    label="任务类型 (T2V: 文本到视频 | I2V: 图像到视频 | TI2V: 文本+图像到视频)",
                    choices=["t2v-A14B", "i2v-A14B", "ti2v-5B"],
                    value="t2v-A14B"
                )
                
                prompt = gr.Textbox(
                    label="提示词 (Prompt)",
                    placeholder="请输入视频描述，例如：一只小猫在森林中奔跑...",
                    lines=3,
                    value="Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
                )
                
                image_input = gr.Image(
                    label="输入图像 (I2V/TI2V 模式) - I2V 模式必需，TI2V 模式可选",
                    type="pil",
                    visible=False
                )
                
                dash_api_key = gr.Textbox(
                    label="DASH API Key (可选)",
                    placeholder="使用 Dashscope 扩展时需要",
                    type="password",
                    value="sk-bc9b9da4919542fbb7cda7721d41df20"
                )
                
                with gr.Row():
                    num_videos = gr.Slider(
                        label="生成视频数量",
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1
                    )
                    
                    size = gr.Dropdown(
                        label="视频尺寸",
                        choices=["480*832", "1280*720"],
                        value="480*832"
                    )
                
                # 高级参数
                with gr.Accordion("🔧 高级设置", open=False):
                    ckpt_dir = gr.Textbox(
                        label="模型检查点目录",
                        placeholder="留空使用默认路径",
                        value=""
                    )
                    
                    with gr.Row():
                        nproc_per_node = gr.Slider(
                            label="每节点进程数",
                            minimum=1,
                            maximum=8,
                            value=4,
                            step=1
                        )
                        
                        ulysses_size = gr.Slider(
                            label="Ulysses 大小",
                            minimum=1,
                            maximum=8,
                            value=4,
                            step=1
                        )
                    
                    # 性能优化设置
                    gr.Markdown("### 🚀 性能优化")
                    
                    with gr.Row():
                        offload_model = gr.Checkbox(
                            label="模型卸载 (将模型卸载到CPU以节省GPU内存)",
                            value=False
                        )
                        
                        convert_model_dtype = gr.Checkbox(
                            label="转换模型数据类型 (转换模型数据类型以优化性能)",
                            value=False
                        )
                        
                        t5_cpu = gr.Checkbox(
                            label="T5 使用 CPU (将T5编码器放在CPU上运行)",
                            value=False
                        )
                
                # 提示词扩展设置
                with gr.Accordion("🔧 提示词扩展", open=False):
                    use_prompt_extend = gr.Checkbox(
                        label="启用提示词扩展 (自动扩展和优化输入的提示词)",
                        value=False
                    )
                    
                    prompt_extend_method = gr.Dropdown(
                        label="扩展方法 (Dashscope: 在线API | Local Qwen: 本地模型)",
                        choices=["dashscope", "local_qwen"],
                        value="dashscope",
                        visible=False
                    )
                    
                    prompt_extend_model = gr.Dropdown(
                        label="扩展模型",
                        choices=["qwen-plus", "qwen-turbo", "qwen-vl-max"],
                        value="qwen-plus",
                        visible=False
                    )
                    
                    prompt_extend_target_lang = gr.Dropdown(
                        label="目标语言 (扩展后的提示词语言)",
                        choices=["en", "zh"],
                        value="en",
                        visible=False
                    )
                
                # 生成按钮
                generate_btn = gr.Button("🎬 开始生成视频", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                # 输出区域
                gr.Markdown("## 📊 生成结果")
                
                status_output = gr.Textbox(
                    label="状态",
                    lines=3,
                    interactive=False
                )
                
                video_output = gr.Video(
                    label="预览视频",
                    height=400
                )
                
                log_output = gr.Textbox(
                    label="详细日志",
                    lines=10,
                    interactive=False,
                    max_lines=20
                )
        
        # 事件处理
        def toggle_image_visibility(task):
            """根据任务类型显示/隐藏图像输入"""
            return gr.update(visible=task in ["i2v-A14B", "ti2v-5B"])
        
        def toggle_prompt_extend_visibility(use_extend):
            """切换提示词扩展选项的可见性"""
            return [
                gr.update(visible=use_extend),
                gr.update(visible=use_extend),
                gr.update(visible=use_extend)
            ]
        
        def update_prompt_extend_model_dynamic(method):
            """动态更新扩展模型选项"""
            return update_prompt_extend_model_choices(method)
        
        # 任务类型变化时的事件
        task.change(
            fn=lambda t: [update_size_choices(t), update_ckpt_dir(t), toggle_image_visibility(t)],
            inputs=[task],
            outputs=[size, ckpt_dir, image_input]
        )
        
        # 提示词扩展相关事件
        use_prompt_extend.change(
            toggle_prompt_extend_visibility,
            inputs=[use_prompt_extend],
            outputs=[prompt_extend_method, prompt_extend_model, prompt_extend_target_lang]
        )
        
        prompt_extend_method.change(
            update_prompt_extend_model_dynamic,
            inputs=[prompt_extend_method],
            outputs=[prompt_extend_model]
        )
        
        # 绑定生成函数
        generate_btn.click(
            fn=generator.generate_videos,
            inputs=[
                prompt, dash_api_key, task, size, ckpt_dir, num_videos,
                use_prompt_extend, prompt_extend_method, prompt_extend_model,
                prompt_extend_target_lang, nproc_per_node, ulysses_size,
                image_input, offload_model, convert_model_dtype, t5_cpu
            ],
            outputs=[status_output, video_output, log_output]
        )
        
        # 添加说明
        gr.Markdown("""
        ## 📋 使用说明
        
        1. **提示词**: 输入您想要生成的视频描述
        2. **API Key**: 输入有效的 DASH API Key
        3. **生成数量**: 选择要生成的视频数量（1-10个）
        4. **视频尺寸**: 选择输出视频的分辨率
        5. **高级设置**: 可调整模型参数和硬件配置
        6. **提示词扩展**: 可启用AI辅助优化提示词
        
        点击"开始生成视频"按钮开始生成过程。生成完成后，第一个视频将在右侧预览区域显示。
        
        ## 📁 文件保存
        
        生成的视频文件将保存在 `save/` 目录下，按时间戳分组。
        """)
    
    return interface

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Wan2.2 Video Generation Web Interface")
    parser.add_argument("--share", action="store_true", 
                       help="启用Gradio外网访问share功能，生成公共链接")
    parser.add_argument("--port", type=int, default=7860,
                       help="指定服务器端口 (默认: 7860)")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                       help="指定服务器主机地址 (默认: 127.0.0.1)")
    
    args = parser.parse_args()
    
    # 创建并启动界面
    interface = create_interface()
    
    print(f"启动Wan2.2视频生成Web界面...")
    print(f"服务器地址: {args.host}:{args.port}")
    if args.share:
        print("⚠️  外网访问已启用，将生成公共链接")
    else:
        print("💡 如需外网访问，请使用 --share 参数")
    
    interface.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=True
    )