import asyncio
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from viet_speech.config import Config
from viet_speech.server import create_app, Runtime


class FakeTTS:
    sample_rate = 24000

    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        return np.array([.1, -.1, .0], dtype=np.float32), 24000


class FakeStream:
    def __init__(self):
        self.count = 0

    def accept(self, samples):
        self.count += 1
        if self.count == 1:
            return [SimpleNamespace(kind='partial', segment=SimpleNamespace(
                start=0., end=.25, text='xin'))]
        if self.count == 2:
            return [SimpleNamespace(kind='final', segment=SimpleNamespace(
                start=0., end=.5, text='xin chào'))]
        return []

    def flush(self):
        return []


def make_app(mode='both'):
    tts = FakeTTS()
    rt = Runtime(asr=object() if mode != 'tts' else None,
                 tts=tts if mode != 'asr' else None,
                 asr_guard=asyncio.Lock(), stream_factory=FakeStream if mode != 'tts' else None)
    return create_app(Config(mode=mode), runtime_factory=lambda config: rt), tts


def test_health_and_onetime_tts():
    app, tts = make_app()
    with TestClient(app) as client:
        res = client.get('/api/health')
        assert res.status_code == 200
        assert res.json()['asr_enabled'] and res.json()['tts_enabled']
        assert res.json()['asr_sample_rate'] == 16000
        res = client.post('/api/tts', json={'text': 'Xin chào.'})
        assert res.status_code == 200
        assert res.content[:4] == b'RIFF'
        assert tts.calls == ['Xin chào.']


def test_asr_does_not_call_tts():
    app, tts = make_app()
    with TestClient(app) as client:
        with client.websocket_connect('/ws/asr') as ws:
            assert ws.receive_json()['service'] == 'asr'
            ws.send_bytes(b'\0\0' * 320)
            assert ws.receive_json()['type'] == 'asr_partial'
            ws.send_bytes(b'\0\0' * 320)
            final = ws.receive_json()
            assert final['type'] == 'asr_final'
            assert final['text'] == 'xin chào'
            ws.send_json({'type': 'stop'})
            assert ws.receive_json()['type'] == 'done'
    assert tts.calls == [], 'ASR must never feed TTS automatically'


def test_tts_accepts_incremental_text_and_streams_audio_in_order():
    app, tts = make_app()
    with TestClient(app) as client:
        with client.websocket_connect('/ws/tts') as ws:
            assert ws.receive_json()['service'] == 'tts'
            ws.send_json({'type': 'text', 'text': 'Xin '})
            ws.send_json({'type': 'text', 'text': 'chào. Câu thứ hai!'})
            ws.send_json({'type': 'flush'})
            packets = []
            while True:
                msg = ws.receive()
                if msg['type'] == 'websocket.send' and 'bytes' in msg and msg['bytes'] is not None:
                    packets.append(msg['bytes'])
                    continue
                data = msg['text']
                import json
                decoded = json.loads(data)
                if decoded['type'] == 'done':
                    assert decoded['segments'] == 2
                    break
                assert decoded['type'] == 'tts_segment'
            assert [p[:4] for p in packets] == [b'TTS1', b'TTS1']
            assert [int.from_bytes(p[4:8], 'little') for p in packets] == [1, 2]
    assert tts.calls == ['Xin chào.', 'Câu thứ hai!']


def test_tts_without_asr_and_asr_without_tts():
    tts_app, _ = make_app('tts')
    with TestClient(tts_app) as client:
        assert client.get('/api/health').json()['asr_enabled'] is False
        with client.websocket_connect('/ws/asr') as ws:
            assert ws.receive_json()['type'] == 'error'
        with client.websocket_connect('/ws/tts') as ws:
            assert ws.receive_json()['service'] == 'tts'
            ws.send_json({'type': 'text', 'text': 'Chào bạn.'})
            ws.send_json({'type': 'flush'})
            assert ws.receive_json()['type'] == 'tts_segment'
            assert ws.receive_bytes()[:4] == b'TTS1'
            assert ws.receive_json()['type'] == 'done'

    asr_app, _ = make_app('asr')
    with TestClient(asr_app) as client:
        assert client.get('/api/health').json()['tts_enabled'] is False
        assert client.post('/api/tts', json={'text': 'hello'}).status_code == 503
        with client.websocket_connect('/ws/tts') as ws:
            assert ws.receive_json()['type'] == 'error'


def test_static_demo():
    app, _ = make_app()
    with TestClient(app) as client:
        res = client.get('/')
        assert res.status_code == 200
        assert '/ws/asr' in res.text and '/ws/tts' in res.text
        assert 'Không gửi văn bản sang TTS' in res.text
