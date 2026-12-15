"""Ứng dụng web Gradio: chuyển giọng nói tiếng dân tộc (H'Mông, Ba Na, Ê Đê) thành văn bản tiếng Việt.

Chạy:
    python app/app.py                         # mở http://127.0.0.1:7860
    python app/app.py --host 0.0.0.0 --port 7860 --device cuda
    python app/app.py --share                 # tạo link công khai tạm thời của Gradio
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_engine import (  # noqa: E402
    DecodeOptions,
    ModelManager,
    load_audio,
    model_catalog,
    transcribe,
)

LANGS = ["Không xác định / tự động", "H'Mông", "Ba Na", "Ê Đê"]
DESC = """
# 🎙️ Chuyển giọng nói tiếng dân tộc thành văn bản tiếng Việt
Tải lên hoặc ghi âm một đoạn nói bằng **tiếng H'Mông, Ba Na hoặc Ê Đê**. Hệ thống dịch trực tiếp
giọng nói sang **văn bản tiếng Việt** (speech-to-text translation) và tạo phụ đề `.srt`.
Một mô hình dùng chung cho cả ba ngôn ngữ, không cần chọn ngôn ngữ nguồn.
"""

MANAGER: ModelManager | None = None


def _run(audio_path, model_name, lang, num_beams, max_len, rep_penalty, no_repeat, use_vad,
         progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Hãy tải lên hoặc ghi âm một đoạn audio.")
    progress(0.0, desc="Đang đọc audio...")
    wav = load_audio(audio_path)
    if len(wav) < 1600:
        raise gr.Error("Audio quá ngắn (< 0,1 giây).")
    progress(0.05, desc=f"Đang nạp mô hình {model_name}...")
    opt = DecodeOptions(num_beams=int(num_beams), max_new_tokens=225 if "Whisper" in model_name else 256,
                        repetition_penalty=float(rep_penalty), no_repeat_ngram_size=int(no_repeat))
    res = transcribe(MANAGER, model_name, wav, opt, max_len=float(max_len), use_silero=bool(use_vad),
                     progress=lambda f, m: progress(0.1 + 0.9 * f, desc=m))
    srt_file = Path(tempfile.mkdtemp()) / (Path(audio_path).stem + ".srt")
    srt_file.write_text(res.srt, encoding="utf-8")
    txt_file = srt_file.with_suffix(".txt")
    txt_file.write_text(res.text + "\n", encoding="utf-8")
    table = [[i + 1, f"{s.start:.2f}", f"{s.end:.2f}", s.text] for i, s in enumerate(res.segments)]
    info = (f"**Mô hình:** {res.model_name} · **Ngôn ngữ nguồn (người dùng chọn):** {lang}  \n"
            f"**Thời lượng audio:** {res.audio_sec:.1f} s · **Số đoạn:** {len(res.segments)} "
            f"({res.vad_method}) · **Thời gian xử lý:** {res.elapsed_sec:.1f} s · **RTF:** {res.rtf:.3f} · "
            f"**Thiết bị:** {MANAGER.device}")
    return res.text, table, [str(txt_file), str(srt_file)], info


def build_ui() -> gr.Blocks:
    names = list(model_catalog().keys())
    with gr.Blocks(title="ViEth Speech-to-Text") as demo:
        gr.Markdown(DESC)
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio đầu vào")
                model = gr.Dropdown(names, value=names[0], label="Mô hình")
                lang = gr.Dropdown(LANGS, value=LANGS[0], label="Ngôn ngữ nguồn (chỉ để ghi chú)")
                with gr.Accordion("Tuỳ chọn nâng cao", open=False):
                    beams = gr.Slider(1, 5, value=1, step=1, label="Beam size (lớn hơn: chậm hơn, có thể chính xác hơn)")
                    max_len = gr.Slider(5, 30, value=20, step=1, label="Độ dài tối đa mỗi đoạn (giây)")
                    rep = gr.Slider(1.0, 2.0, value=1.0, step=0.05, label="Repetition penalty")
                    nrep = gr.Slider(0, 6, value=0, step=1, label="No-repeat n-gram size (0 = tắt)")
                    vad = gr.Checkbox(value=True, label="Dùng Silero VAD để cắt audio dài (nếu đã cài)")
                btn = gr.Button("Chuyển thành văn bản", variant="primary")
            with gr.Column(scale=1):
                out_text = gr.Textbox(label="Văn bản tiếng Việt", lines=10)
                info = gr.Markdown()
                files = gr.File(label="Tải về (.txt, .srt)", file_count="multiple")
        seg_table = gr.Dataframe(headers=["#", "Bắt đầu (s)", "Kết thúc (s)", "Văn bản"],
                                 label="Các đoạn và mốc thời gian", wrap=True)
        btn.click(_run, [audio, model, lang, beams, max_len, rep, nrep, vad],
                  [out_text, seg_table, files, info])
        examples_dir = Path(__file__).resolve().parent / "examples"
        ex = sorted(str(p) for p in examples_dir.glob("*") if p.suffix.lower() in {".wav", ".mp3", ".flac"})
        if ex:
            gr.Examples([[p] for p in ex], inputs=[audio])
        gr.Markdown("Lưu ý: kết quả là bản **dịch** sang tiếng Việt do máy sinh ra, có thể sai lệch về nghĩa; "
                    "cần người kiểm tra trước khi sử dụng chính thức.")
    return demo


def main():
    global MANAGER
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--device", default=os.environ.get("DEVICE", "auto"), choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--max-cached", type=int, default=1, help="số mô hình giữ đồng thời trong bộ nhớ")
    ap.add_argument("--preload", action="store_true", help="nạp sẵn mô hình mặc định khi khởi động")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    MANAGER = ModelManager(device=a.device, max_cached=a.max_cached)
    if a.preload:
        MANAGER.get(next(iter(model_catalog())))
    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
