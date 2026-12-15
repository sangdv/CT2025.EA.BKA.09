"""Demo Gradio: nhận dạng file (offline) và nhận dạng trực tiếp từ micro (streaming).

  python infer/app.py --zipformer models/zipformer-vi                       # http://127.0.0.1:7860
  python infer/app.py --zipformer models/zipformer-vi --whisper exp/phowhisper-medium-ft --port 7860

Trình duyệt chỉ cho dùng micro trên localhost hoặc HTTPS: khi chạy trên máy chủ, dùng
`ssh -L 7860:localhost:7860 <máy chủ>` hoặc thêm --share.
"""
import argparse
import time

import gradio as gr

from inference import SR, StreamConfig, StreamingRecognizer, WhisperASR, ZipformerASR, load_audio, to_16k, transcribe_long


def fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def build(models: dict, stream_model, stream_cfg: StreamConfig):
    names = list(models)

    def run_file(path, name, decoding):
        if not path:
            return "", [], "Chưa có audio."
        asr = models[name]
        wav = load_audio(path)
        t = time.perf_counter()
        segs = transcribe_long(asr, wav, decoding=decoding if isinstance(asr, ZipformerASR) else None)
        dt = time.perf_counter() - t
        dur = len(wav) / SR
        info = f"Mô hình **{name}** · audio {dur:.1f} s · xử lý {dt:.2f} s · RTF {dt / max(dur, 1e-6):.3f} · {len(segs)} đoạn"
        return " ".join(s.text for s in segs), [[fmt(s.start), fmt(s.end), s.text] for s in segs], info

    def render(s: StreamingRecognizer) -> str:
        lines = [f"[{fmt(x.start)}] {x.text}" for x in s.finals]
        if s.partial:
            lines.append(f"… {s.partial}")
        return "\n".join(lines)

    def on_start():
        return "", StreamingRecognizer(stream_model, stream_cfg)

    def on_chunk(chunk, state):
        if chunk is None:
            return gr.skip(), state
        if state is None:
            state = StreamingRecognizer(stream_model, stream_cfg)
        sr, data = chunk
        state.accept(to_16k(data, sr))
        return render(state), state

    def on_stop(state):
        if state is None:
            return gr.skip(), None
        state.flush()
        return render(state), None

    with gr.Blocks(title="ASR tiếng Việt") as demo:
        gr.Markdown("## Nhận dạng tiếng nói tiếng Việt")
        with gr.Tab("Streaming (micro)"):
            gr.Markdown(f"Nói vào micro: dòng `…` là kết quả tạm thời, các dòng có mốc thời gian là kết quả đã chốt "
                        f"(sau khoảng lặng {stream_cfg.min_silence:.1f} s). Mô hình: **{stream_model.name}**.")
            mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Micro")
            live = gr.Textbox(label="Kết quả", lines=12, autoscroll=True)
            state = gr.State(None)
            mic.start_recording(on_start, outputs=[live, state])
            mic.stream(on_chunk, inputs=[mic, state], outputs=[live, state], stream_every=0.25,
                       time_limit=3600, concurrency_limit=4)
            mic.stop_recording(on_stop, inputs=[state], outputs=[live, state])
        with gr.Tab("Nhận dạng file"):
            with gr.Row():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                with gr.Column():
                    name = gr.Dropdown(names, value=names[0], label="Mô hình")
                    decoding = gr.Radio(["modified_beam_search", "greedy_search"], value="modified_beam_search",
                                        label="Giải mã (Zipformer)")
                    btn = gr.Button("Nhận dạng", variant="primary")
            info = gr.Markdown()
            text = gr.Textbox(label="Văn bản", lines=6)
            table = gr.Dataframe(headers=["Bắt đầu", "Kết thúc", "Văn bản"], wrap=True, label="Theo đoạn")
            btn.click(run_file, inputs=[audio, name, decoding], outputs=[text, table, info])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zipformer", required=True, help="thư mục Zipformer đã export (model.pt, bpe.model)")
    p.add_argument("--whisper", default=None, help="mô hình PhoWhisper (tuỳ chọn), vd exp/phowhisper-medium-ft")
    p.add_argument("--device", default="cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.add_argument("--min-silence", type=float, default=0.5)
    p.add_argument("--partial-every", type=float, default=0.5)
    a = p.parse_args()

    models = {"Zipformer": ZipformerASR(a.zipformer, device=a.device)}
    if a.whisper:
        models["PhoWhisper"] = WhisperASR(a.whisper, device=a.device)
    cfg = StreamConfig(min_silence=a.min_silence, partial_every=a.partial_every)
    build(models, models["Zipformer"], cfg).queue().launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
