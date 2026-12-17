"""
HOTVER MOTION CONTROL - Gradio Web Interface (100% Tiếng Việt)
Giao diện Dark Mode chuyên nghiệp với điểm nhấn xanh tím gradient,
tích hợp trực tiếp pipeline AI inference thực tế và hệ thống quản lý tác vụ.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Generator, Optional, Tuple

import gradio as gr

from config import (
    AVAILABLE_ASPECT_RATIOS,
    AVAILABLE_DURATIONS,
    AVAILABLE_FPS,
    AVAILABLE_UPSCALE_RESOLUTIONS,
    ENGINE_SPECS,
    GenerationConfig,
    PRESETS,
)
from core.task_manager import TaskManager
from utils.system_info import format_status_bar_html

_STYLE_PATH = Path(__file__).resolve().parent / "style.css"


def _render_progress_html(percent: float, status: str, stage: str, elapsed_sec: float) -> str:
    pct = max(0, min(100, int(round(percent))))
    return f"""
    <div class="hmc-progress-wrap">
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.88rem;">
        <span><b>Trạng thái:</b> {status}</span>
        <span><b>{pct}%</b> &bull; Thời gian: {elapsed_sec:.1f}s</span>
      </div>
      <div class="hmc-progress-track">
        <div class="hmc-progress-fill" style="width:{pct}%;"></div>
      </div>
      <div style="margin-top:8px;font-size:0.84rem;color:#cbd5e1;">{stage}</div>
    </div>
    """


def build_interface(task_manager: Optional[TaskManager] = None) -> gr.Blocks:
    """Khởi tạo ứng dụng Gradio HOTVER MOTION CONTROL."""
    tm = task_manager or TaskManager()
    css_text = _STYLE_PATH.read_text(encoding="utf-8") if _STYLE_PATH.exists() else ""

    engine_choices = [(spec.name, eid) for eid, spec in ENGINE_SPECS.items()]
    preset_choices = [(p.label, p.key) for p in PRESETS.values()]

    def _status_html() -> str:
        return format_status_bar_html(
            model_status=tm.engine.model_status,
            system_status=tm.get_system_status_label(),
        )

    def _on_preset_change(preset_key: str, engine_id: str):
        p = PRESETS.get(preset_key, PRESETS["fast"])
        spec = ENGINE_SPECS.get(engine_id, ENGINE_SPECS["mimicmotion"])
        native_res = p.native_resolution
        if native_res not in spec.supported_native_resolutions:
            native_res = spec.supported_native_resolutions[0]
        return (
            gr.update(value=native_res),
            gr.update(value=p.fps),
            gr.update(value=p.duration_sec),
            gr.update(value=p.inference_steps),
            gr.update(value=p.guidance_scale),
            gr.update(value=p.motion_strength),
            gr.update(value=p.interpolate_enabled),
            gr.update(value=p.interpolate_target_fps),
            gr.update(value=p.upscale_enabled),
            gr.update(value=p.upscale_target),
            f"**Chế độ đang chọn:** {p.description}",
        )

    def _on_engine_change(engine_id: str):
        spec = ENGINE_SPECS.get(engine_id, ENGINE_SPECS["mimicmotion"])
        info_md = (
            f"**{spec.name}**  \n"
            f"{spec.description}  \n"
            f"- **VRAM tối thiểu:** {spec.min_vram_gb:.0f} GB (Khuyên dùng: {spec.recommended_vram_gb:.0f} GB)  \n"
            f"- **Giấy phép:** {spec.license_name}"
        )
        return (
            gr.update(
                choices=spec.supported_native_resolutions,
                value=spec.supported_native_resolutions[0],
            ),
            gr.update(
                visible=spec.supports_motion_strength,
                value=spec.default_motion_strength,
                minimum=spec.motion_strength_range[0],
                maximum=max(spec.motion_strength_range[1], 0.01),
            ),
            gr.update(
                visible=spec.supports_guidance_scale,
                value=spec.default_guidance_scale,
                minimum=spec.guidance_range[0],
                maximum=spec.guidance_range[1],
            ),
            gr.update(
                value=spec.default_steps,
                minimum=spec.steps_range[0],
                maximum=spec.steps_range[1],
            ),
            info_md,
        )

    def _run_pose_preview(
        image_path: Optional[str],
        video_path: Optional[str],
        aspect_ratio: str,
        native_resolution: str,
        fps: int,
        duration_sec: int,
    ):
        if not image_path or not video_path:
            return None, "⚠️ Vui lòng tải lên cả ảnh nhân vật và video chuyển động mẫu trước khi xem trước Pose."
        try:
            preview_path = tm.engine.preview_pose_skeleton(
                image_path=image_path,
                video_path=video_path,
                aspect_ratio=aspect_ratio,
                native_resolution=native_resolution,
                fps=int(fps),
                duration_sec=int(min(duration_sec, 10)),
            )
            return str(preview_path), "✅ Đã trích xuất Pose Skeleton thành công! Bạn có thể kiểm tra chuyển động trước khi tạo video."
        except Exception as exc:
            return None, f"❌ Lỗi trích xuất Pose: {exc}"

    def _submit_and_stream(
        image_path: Optional[str],
        video_path: Optional[str],
        engine_id: str,
        preset_key: str,
        aspect_ratio: str,
        native_resolution: str,
        fps: int,
        duration_sec: int,
        seed: int,
        motion_strength: float,
        inference_steps: int,
        guidance_scale: float,
        keep_audio: bool,
        interpolate_fps: bool,
        target_fps: int,
        upscale_enabled: bool,
        upscale_resolution: str,
        hf_token: str,
    ) -> Generator[Tuple[Any, ...], None, None]:
        preset = PRESETS.get(preset_key, PRESETS["fast"])
        cfg = GenerationConfig(
            image_path=image_path or "",
            video_path=video_path or "",
            engine_id=engine_id,
            preset_key=preset_key,
            aspect_ratio=aspect_ratio,
            native_resolution=native_resolution,
            fps=int(fps),
            duration_sec=int(duration_sec),
            seed=int(seed),
            motion_strength=float(motion_strength),
            inference_steps=int(inference_steps),
            guidance_scale=float(guidance_scale),
            keep_audio=bool(keep_audio),
            interpolate_fps=bool(interpolate_fps),
            target_fps=int(target_fps),
            upscale_enabled=bool(upscale_enabled),
            upscale_resolution=upscale_resolution,
            hf_token=hf_token.strip() or None,
            tile_size=preset.tile_size,
            tile_overlap=preset.tile_overlap,
            decode_chunk_size=preset.decode_chunk_size,
        )

        record = tm.submit(cfg)
        while True:
            t = tm.get_task(record.task_id)
            if t is None:
                break

            progress_html = _render_progress_html(
                percent=t.progress * 100.0,
                status=f"Tác vụ #{t.task_id} — {t.status}",
                stage=t.stage_message,
                elapsed_sec=t.live_elapsed_sec(),
            )
            status_bar = _status_html()
            history_rows = tm.get_history_rows()
            completed_choices = tm.get_completed_choices()

            if t.is_terminal:
                out_video = str(t.result.output_video_path) if (t.result and t.result.output_video_path.exists()) else None
                pose_vid = str(t.result.pose_preview_path) if (t.result and t.result.pose_preview_path and t.result.pose_preview_path.exists()) else None
                detail_msg = (
                    f"✅ Hoàn tất tác vụ #{t.task_id} | Seed: {t.result.seed_used} | {t.result.notes}"
                    if t.status == "Hoàn thành" and t.result
                    else (f"⚠️ {t.stage_message}" if t.status == "Đã hủy" else f"❌ Thất bại:\n{t.error_message}")
                )
                yield (
                    out_video,
                    out_video,
                    pose_vid,
                    progress_html,
                    detail_msg,
                    status_bar,
                    history_rows,
                    gr.update(choices=completed_choices, value=completed_choices[0] if completed_choices else None),
                    t.task_id,
                )
                break

            yield (
                gr.update(),
                gr.update(),
                gr.update(),
                progress_html,
                f"⏳ Đang thực thi tác vụ #{t.task_id}...",
                status_bar,
                history_rows,
                gr.update(choices=completed_choices),
                t.task_id,
            )
            time.sleep(0.6)

    def _cancel_current(active_task_id: str):
        msg = tm.cancel_task(active_task_id or None)
        return msg, _status_html(), tm.get_history_rows()

    def _load_history_video(choice_label: Optional[str]):
        if not choice_label:
            return None, None, "Chưa chọn video từ lịch sử."
        path = tm.get_video_by_choice_label(choice_label)
        if path is None:
            return None, None, "File video không còn tồn tại trong phiên."
        return str(path), str(path), f"Đã nạp lại video từ lịch sử: {choice_label}"

    with gr.Blocks(
        title="HOTVER MOTION CONTROL",
        css=css_text,
        theme=gr.themes.Base(
            primary_hue="indigo",
            secondary_hue="purple",
            neutral_hue="slate",
        ),
    ) as demo:
        active_task_state = gr.State(value="")

        # Header
        gr.HTML(
            """
            <div class="hmc-header">
              <div>
                <h1 class="hmc-brand-title">HOTVER MOTION CONTROL</h1>
                <div class="hmc-brand-sub">
                  Chuyển chuyển động nhân vật bằng AI mã nguồn mở • Chạy trực tiếp trên Google Colab GPU
                </div>
              </div>
              <div>
                <span class="hmc-pill">MimicMotion v1.1 + DWPose</span>
                <span class="hmc-pill">Wan2.2-Animate-14B (GPU 24GB+)</span>
              </div>
            </div>
            """
        )

        # Thanh trạng thái hệ thống
        with gr.Row():
            status_bar_html = gr.HTML(value=_status_html())
        with gr.Row():
            refresh_status_btn = gr.Button("🔄 Cập nhật trạng thái GPU / Hệ thống", elem_classes=["hmc-secondary-btn"], scale=0)

        # Bố cục 2 cột chính
        with gr.Row(equal_height=False):
            # ==================== CỘT TRÁI — DỮ LIỆU ĐẦU VÀO ====================
            with gr.Column(scale=5, elem_classes=["hmc-panel"]):
                gr.HTML('<div class="hmc-section-title">1. Dữ liệu đầu vào</div>')

                with gr.Row():
                    image_input = gr.Image(
                        label="Ảnh nhân vật (JPG, JPEG, PNG, WEBP)",
                        type="filepath",
                        height=280,
                    )
                    video_input = gr.Video(
                        label="Video chuyển động mẫu (MP4, MOV, WEBM)",
                        height=280,
                    )

                with gr.Row():
                    pose_preview_btn = gr.Button(
                        "🦴 Xem trước Pose Skeleton (DWPose)",
                        elem_classes=["hmc-secondary-btn"],
                    )
                pose_status_md = gr.Markdown("")

                gr.HTML('<div class="hmc-section-title" style="margin-top:14px;">2. Chế độ tạo video & Model AI</div>')

                engine_dropdown = gr.Dropdown(
                    label="Model AI Motion Control",
                    choices=engine_choices,
                    value="mimicmotion",
                )
                engine_info_md = gr.Markdown(
                    f"**{ENGINE_SPECS['mimicmotion'].name}**  \n"
                    f"{ENGINE_SPECS['mimicmotion'].description}"
                )

                preset_radio = gr.Radio(
                    label="Chế độ tạo video",
                    choices=preset_choices,
                    value="fast",
                )
                preset_info_md = gr.Markdown(f"**Chế độ đang chọn:** {PRESETS['fast'].description}")

                with gr.Accordion("3. Cài đặt nâng cao", open=False):
                    with gr.Row():
                        aspect_ratio_dd = gr.Dropdown(
                            label="Tỷ lệ khung hình",
                            choices=AVAILABLE_ASPECT_RATIOS,
                            value="9:16",
                        )
                        native_res_dd = gr.Dropdown(
                            label="Độ phân giải tạo video gốc (Native)",
                            choices=ENGINE_SPECS["mimicmotion"].supported_native_resolutions,
                            value="480p",
                            info="Độ phân giải model AI trực tiếp sinh ra (ảnh hưởng trực tiếp đến VRAM).",
                        )

                    with gr.Row():
                        fps_dd = gr.Dropdown(
                            label="FPS tạo gốc",
                            choices=AVAILABLE_FPS,
                            value=12,
                        )
                        duration_dd = gr.Dropdown(
                            label="Thời lượng tối đa (giây)",
                            choices=AVAILABLE_DURATIONS,
                            value=5,
                        )

                    with gr.Row():
                        steps_slider = gr.Slider(
                            label="Inference Steps",
                            minimum=10,
                            maximum=50,
                            step=1,
                            value=15,
                        )
                        guidance_slider = gr.Slider(
                            label="Guidance Scale",
                            minimum=1.0,
                            maximum=5.0,
                            step=0.1,
                            value=2.0,
                        )

                    with gr.Row():
                        motion_strength_slider = gr.Slider(
                            label="Motion Strength (Noise Aug Strength)",
                            minimum=0.0,
                            maximum=0.3,
                            step=0.01,
                            value=0.05,
                            info="Chỉ hiển thị khi model hỗ trợ (MimicMotion).",
                        )
                        seed_number = gr.Number(
                            label="Seed (-1 = Ngẫu nhiên)",
                            value=-1,
                            precision=0,
                        )

                    keep_audio_chk = gr.Checkbox(
                        label="Giữ âm thanh từ video chuyển động gốc",
                        value=True,
                    )

                    with gr.Row():
                        interp_chk = gr.Checkbox(
                            label="Nội suy khung hình (FPS Interpolation)",
                            value=False,
                        )
                        interp_fps_dd = gr.Dropdown(
                            label="FPS sau nội suy",
                            choices=[24, 30],
                            value=24,
                        )

                    with gr.Row():
                        upscale_chk = gr.Checkbox(
                            label="Nâng cấp độ phân giải sau khi tạo (Post-Upscale)",
                            value=False,
                        )
                        upscale_res_dd = gr.Dropdown(
                            label="Độ phân giải sau Upscale",
                            choices=AVAILABLE_UPSCALE_RESOLUTIONS,
                            value="720p",
                        )

                    hf_token_box = gr.Textbox(
                        label="Hugging Face Token (cần cho base model SVD XT 1.1 nếu chưa đặt HF_TOKEN)",
                        placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxxx",
                        type="password",
                    )

                with gr.Row():
                    generate_btn = gr.Button(
                        "🚀 Tạo video Motion Control",
                        elem_classes=["hmc-primary-btn"],
                    )

            # ==================== CỘT PHẢI — KẾT QUẢ ====================
            with gr.Column(scale=5, elem_classes=["hmc-panel"]):
                gr.HTML('<div class="hmc-section-title">Kết quả video Motion Control</div>')

                output_video = gr.Video(
                    label="Video kết quả (MP4)",
                    height=380,
                )

                progress_html_box = gr.HTML(
                    value=_render_progress_html(0, "Sẵn sàng", "Chưa có tác vụ nào đang chạy.", 0.0)
                )

                result_log_box = gr.Textbox(
                    label="Chi tiết xử lý / Thông báo lỗi",
                    lines=4,
                    interactive=False,
                )

                with gr.Row():
                    download_file = gr.File(label="Tải video MP4")

                with gr.Row():
                    regenerate_btn = gr.Button("🔁 Tạo lại", elem_classes=["hmc-secondary-btn"])
                    cancel_btn = gr.Button("⛔ Hủy tác vụ", elem_classes=["hmc-danger-btn"])

                with gr.Accordion("Xem trước Pose Skeleton (DWPose)", open=False):
                    pose_preview_video = gr.Video(label="Video khung xương chuyển động", height=260)

                with gr.Accordion("Hàng đợi & Lịch sử video trong phiên", open=True):
                    history_table = gr.Dataframe(
                        headers=["Mã", "Giờ", "Engine", "Chế độ", "Độ phân giải", "Tiến trình", "Thời gian", "Trạng thái"],
                        datatype=["str"] * 8,
                        interactive=False,
                        value=[],
                    )
                    with gr.Row():
                        history_selector = gr.Dropdown(
                            label="Chọn video đã tạo để mở / tải lại",
                            choices=[],
                            value=None,
                            scale=3,
                        )
                        load_history_btn = gr.Button("📂 Mở lại kết quả", elem_classes=["hmc-secondary-btn"], scale=1)

        # ==================== KẾT NỐI SỰ KIỆN ====================
        refresh_status_btn.click(fn=_status_html, inputs=[], outputs=[status_bar_html])

        preset_radio.change(
            fn=_on_preset_change,
            inputs=[preset_radio, engine_dropdown],
            outputs=[
                native_res_dd,
                fps_dd,
                duration_dd,
                steps_slider,
                guidance_slider,
                motion_strength_slider,
                interp_chk,
                interp_fps_dd,
                upscale_chk,
                upscale_res_dd,
                preset_info_md,
            ],
        )

        engine_dropdown.change(
            fn=_on_engine_change,
            inputs=[engine_dropdown],
            outputs=[
                native_res_dd,
                motion_strength_slider,
                guidance_slider,
                steps_slider,
                engine_info_md,
            ],
        )

        pose_preview_btn.click(
            fn=_run_pose_preview,
            inputs=[image_input, video_input, aspect_ratio_dd, native_res_dd, fps_dd, duration_dd],
            outputs=[pose_preview_video, pose_status_md],
        )

        gen_inputs = [
            image_input,
            video_input,
            engine_dropdown,
            preset_radio,
            aspect_ratio_dd,
            native_res_dd,
            fps_dd,
            duration_dd,
            seed_number,
            motion_strength_slider,
            steps_slider,
            guidance_slider,
            keep_audio_chk,
            interp_chk,
            interp_fps_dd,
            upscale_chk,
            upscale_res_dd,
            hf_token_box,
        ]
        gen_outputs = [
            output_video,
            download_file,
            pose_preview_video,
            progress_html_box,
            result_log_box,
            status_bar_html,
            history_table,
            history_selector,
            active_task_state,
        ]

        generate_btn.click(fn=_submit_and_stream, inputs=gen_inputs, outputs=gen_outputs)
        regenerate_btn.click(fn=_submit_and_stream, inputs=gen_inputs, outputs=gen_outputs)

        cancel_btn.click(
            fn=_cancel_current,
            inputs=[active_task_state],
            outputs=[result_log_box, status_bar_html, history_table],
        )

        load_history_btn.click(
            fn=_load_history_video,
            inputs=[history_selector],
            outputs=[output_video, download_file, result_log_box],
        )

    return demo
