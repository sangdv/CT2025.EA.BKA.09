"""Nhận dạng file audio bằng dòng lệnh (offline hoặc mô phỏng streaming).

Offline (tự cắt file dài theo khoảng lặng):
  python infer/transcribe.py --model models/zipformer-vi audio1.wav audio2.mp3
  python infer/transcribe.py --model exp/phowhisper-medium-ft audio.wav          # PhoWhisper

Streaming: đẩy file vào theo chunk 320 ms, in kết quả tạm thời và kết quả chốt:
  python infer/transcribe.py --model models/zipformer-vi --stream audio.wav
  python infer/transcribe.py --model models/zipformer-vi --stream --realtime audio.wav  # đúng tốc độ thực
"""
import argparse
import sys
import time

from inference import SR, StreamConfig, StreamingRecognizer, load_audio, load_model, transcribe_long


def fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def run_offline(asr, path: str, timestamps: bool):
    wav = load_audio(path)
    t = time.perf_counter()
    segs = transcribe_long(asr, wav)
    dt = time.perf_counter() - t
    print(f"# {path}  ({len(wav) / SR:.1f}s, {dt:.2f}s, RTF {dt / max(len(wav) / SR, 1e-6):.3f})", file=sys.stderr)
    if timestamps:
        for s in segs:
            print(f"[{fmt(s.start)} - {fmt(s.end)}] {s.text}")
    else:
        print(" ".join(s.text for s in segs))


def run_stream(asr, path: str, chunk: float, realtime: bool, cfg: StreamConfig):
    wav = load_audio(path)
    s = StreamingRecognizer(asr, cfg)
    step = int(chunk * SR)
    compute, t_start = 0.0, time.perf_counter()
    tty = sys.stdout.isatty()

    def show(events):
        for ev in events:
            if ev.kind == "partial":
                if tty:
                    print(f"\r\033[K  … {ev.segment.text}", end="", flush=True)
            else:
                print(("\r\033[K" if tty else "") +
                      f"[{fmt(ev.segment.start)} - {fmt(ev.segment.end)}] {ev.segment.text}"
                      f"   ({ev.compute_ms:.0f} ms)", flush=True)

    for i in range(0, len(wav), step):
        if realtime:  # chờ đến khi chunk "được thu" xong
            delay = t_start + (i + step) / SR - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        t = time.perf_counter()
        events = s.accept(wav[i:i + step])
        compute += time.perf_counter() - t
        show(events)
    t = time.perf_counter()
    show(s.flush())
    compute += time.perf_counter() - t
    dur = len(wav) / SR
    print(f"# {path}: {dur:.1f}s audio, {len(s.finals)} đoạn, thời gian tính {compute:.2f}s "
          f"(RTF {compute / max(dur, 1e-6):.3f})", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="+")
    p.add_argument("--model", required=True, help="thư mục Zipformer đã export, hoặc mô hình Whisper")
    p.add_argument("--device", default="cuda")
    p.add_argument("--decoding", default="modified_beam_search", choices=["greedy_search", "modified_beam_search"])
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--timestamps", action="store_true", help="offline: in mốc thời gian từng đoạn")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--realtime", action="store_true", help="streaming: đẩy audio đúng tốc độ thực")
    p.add_argument("--chunk", type=float, default=0.32, help="streaming: độ dài chunk (giây)")
    p.add_argument("--partial-every", type=float, default=0.5)
    p.add_argument("--min-silence", type=float, default=0.5)
    a = p.parse_args()

    asr = load_model(a.model, a.device, a.decoding, a.beam)
    for path in a.audio:
        if a.stream:
            run_stream(asr, path, a.chunk, a.realtime,
                       StreamConfig(partial_every=a.partial_every, min_silence=a.min_silence))
        else:
            run_offline(asr, path, a.timestamps)


if __name__ == "__main__":
    main()
