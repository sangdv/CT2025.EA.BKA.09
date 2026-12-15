"""Independent Vietnamese streaming ASR and chunked-text TTS services."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Callable

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from .audio import decode_pcm16, join_audio, tts_packet, wav_bytes
from .config import Config, ROOT
from .text_stream import TextSegmenter, segment_text


@dataclass
class Runtime:
    asr: object | None
    tts: object | None
    asr_guard: asyncio.Lock
    stream_factory: Callable[[], object] | None


def load_runtime(cfg: Config) -> Runtime:
    import logging
    asr = None
    tts = None
    stream_factory = None
    if cfg.mode in ('asr', 'both'):
        from .asr import make_asr, make_stream
        logging.info('Loading ASR: %s', cfg.asr_model)
        asr = make_asr(cfg.asr_model, cfg.device)
        stream_factory = lambda: make_stream(asr, cfg.min_silence, cfg.partial_every)
    if cfg.mode in ('tts', 'both'):
        from .tts import ZipVoiceTTS
        logging.info('Loading TTS: %s', cfg.tts_dir)
        tts = ZipVoiceTTS(cfg)
    return Runtime(asr=asr, tts=tts, asr_guard=asyncio.Lock(),
                   stream_factory=stream_factory)


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)


def create_app(cfg: Config, runtime_factory=None) -> FastAPI:
    factory = runtime_factory or load_runtime

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = factory(cfg)
        yield

    app = FastAPI(title='VietSpeech | Streaming ASR and TTS', version='2.0.0', lifespan=lifespan)

    @app.get('/', response_class=HTMLResponse)
    async def index():
        return (ROOT / 'web' / 'index.html').read_text(encoding='utf-8')

    @app.get('/api/health')
    async def health():
        rt: Runtime = app.state.runtime
        return {'ok': True, 'mode': cfg.mode, 'asr_enabled': rt.asr is not None,
                'tts_enabled': rt.tts is not None,
                'asr_sample_rate': 16000 if rt.asr is not None else None,
                'tts_sample_rate': rt.tts.sample_rate if rt.tts is not None else None,
                'streaming': 'segment-based'}

    @app.post('/api/tts')
    async def synthesize(req: TextRequest):
        rt: Runtime = app.state.runtime
        if rt.tts is None:
            raise HTTPException(status_code=503, detail='TTS is not enabled')
        try:
            def generate():
                waves = [rt.tts.synthesize(chunk)[0] for chunk in segment_text(req.text, cfg.tts_max_chars)]
                return join_audio(waves, rt.tts.sample_rate), rt.tts.sample_rate
            samples, sr = await asyncio.to_thread(generate)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f'TTS failed: {exc}') from exc
        return Response(wav_bytes(samples, sr), media_type='audio/wav',
                        headers={'Content-Disposition': 'attachment; filename=tts.wav'})

    @app.websocket('/ws/asr')
    async def stream_asr(ws: WebSocket):
        await ws.accept()
        rt: Runtime = app.state.runtime
        if rt.stream_factory is None:
            await ws.send_json({'type': 'error', 'message': 'ASR is not enabled'})
            await ws.close(code=1008)
            return
        stream = rt.stream_factory()

        async def report(events):
            for event in events:
                if event.kind not in ('partial', 'final') or not event.segment.text.strip():
                    continue
                await ws.send_json({'type': 'asr_' + event.kind,
                                    'text': event.segment.text.strip(),
                                    'start': round(event.segment.start, 3),
                                    'end': round(event.segment.end, 3)})
        try:
            await ws.send_json({'type': 'ready', 'sample_rate': 16000, 'service': 'asr'})
            while True:
                msg = await ws.receive()
                if msg['type'] == 'websocket.disconnect':
                    break
                if msg.get('bytes') is not None:
                    try:
                        samples = decode_pcm16(msg['bytes'])
                        async with rt.asr_guard:
                            events = await asyncio.to_thread(stream.accept, samples)
                        await report(events)
                    except (ValueError, RuntimeError) as exc:
                        await ws.send_json({'type': 'error', 'message': str(exc)})
                elif msg.get('text') is not None:
                    import json
                    try:
                        command = json.loads(msg['text'])
                        typ = command.get('type')
                    except (ValueError, AttributeError):
                        await ws.send_json({'type': 'error', 'message': 'Invalid JSON command'})
                        continue
                    if typ == 'stop':
                        async with rt.asr_guard:
                            events = await asyncio.to_thread(stream.flush)
                        await report(events)
                        await ws.send_json({'type': 'done'})
                    elif typ == 'reset':
                        stream = rt.stream_factory()
                        await ws.send_json({'type': 'reset_done'})
                    else:
                        await ws.send_json({'type': 'error', 'message': f'Unknown command: {typ}'})
        except (WebSocketDisconnect, RuntimeError):
            pass

    @app.websocket('/ws/tts')
    async def stream_tts(ws: WebSocket):
        await ws.accept()
        rt: Runtime = app.state.runtime
        if rt.tts is None:
            await ws.send_json({'type': 'error', 'message': 'TTS is not enabled'})
            await ws.close(code=1008)
            return
        segmenter = TextSegmenter(cfg.tts_max_chars)
        jobs: asyncio.Queue[tuple[int, str]] = asyncio.Queue(maxsize=64)
        seq = 0

        async def synth_worker():
            while True:
                num, text = await jobs.get()
                try:
                    await ws.send_json({'type': 'tts_segment', 'seq': num, 'text': text})
                    audio, sr = await asyncio.to_thread(rt.tts.synthesize, text)
                    await ws.send_bytes(tts_packet(num, audio, sr))
                except Exception as exc:
                    await ws.send_json({'type': 'error', 'source': 'tts', 'seq': num,
                                        'message': str(exc)})
                finally:
                    jobs.task_done()

        async def enqueue(segments):
            nonlocal seq
            for item in segments:
                seq += 1
                await jobs.put((seq, item))

        worker = asyncio.create_task(synth_worker())
        try:
            await ws.send_json({'type': 'ready', 'service': 'tts',
                                'sample_rate': rt.tts.sample_rate})
            while True:
                msg = await ws.receive()
                if msg['type'] == 'websocket.disconnect':
                    break
                if msg.get('bytes') is not None:
                    await ws.send_json({'type': 'error', 'message': 'TTS expects JSON text chunks'})
                    continue
                import json
                try:
                    command = json.loads(msg.get('text') or '')
                    typ = command.get('type')
                except (ValueError, AttributeError):
                    await ws.send_json({'type': 'error', 'message': 'Invalid JSON command'})
                    continue
                if typ == 'text':
                    fragment = command.get('text', '')
                    if not isinstance(fragment, str) or len(fragment) > 3000:
                        await ws.send_json({'type': 'error', 'message': 'Invalid text chunk'})
                        continue
                    await enqueue(segmenter.feed(fragment))
                elif typ == 'flush':
                    await enqueue(segmenter.flush())
                    await jobs.join()
                    await ws.send_json({'type': 'done', 'segments': seq})
                elif typ == 'reset':
                    await jobs.join()
                    segmenter.reset()
                    seq = 0
                    await ws.send_json({'type': 'reset_done'})
                else:
                    await ws.send_json({'type': 'error', 'message': f'Unknown command: {typ}'})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    return app
