"""Testa a voz ZipVoice (processo separado com sherpa-onnx) sem GPU nem modelos."""

import wave

import numpy as np

from tradutor_voz import zipvoice
from tradutor_voz.config import Config
from tradutor_voz.pipeline import Pipeline
from tradutor_voz.voz import Voz


def test_so_lista_vozes_com_audio_e_transcricao(tmp_path):
    # A voice is a reference clip plus its transcript; a clip without the text
    # cannot be used by ZipVoice, so it must not show up in the GUI list.
    for nome in ("b-voz", "a-voz"):
        (tmp_path / f"{nome}.wav").write_bytes(b"")
        (tmp_path / f"{nome}.txt").write_text("olá", encoding="utf-8")
    (tmp_path / "sem-texto.wav").write_bytes(b"")
    assert zipvoice.listar_vozes(str(tmp_path)) == ["a-voz", "b-voz"]


def test_le_wav_estereo_16_bits_como_mono_float(tmp_path):
    caminho = str(tmp_path / "voz.wav")
    estereo = np.array([[16384, 0], [-32768, -32768]], dtype="<i2")
    with wave.open(caminho, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(estereo.tobytes())

    amostras, taxa = zipvoice.ler_wav(caminho)
    assert taxa == 24000
    assert amostras.dtype == np.float32
    assert np.allclose(amostras, [0.25, -1.0])


def test_queda_silenciosa_para_cpu_vira_erro():
    # sherpa-onnx only *logs* "Fallback to cpu" (native stderr) when the CUDA
    # provider cannot load and then runs ~5x slower than realtime. That must
    # fail loudly so the app falls back to Piper instead of lagging behind.
    import os
    import pytest

    def criar_com_queda():
        os.write(2, b"Failed to enable CUDA: cufft64_11.dll missing. Fallback to cpu\n")
        return "tts"

    with pytest.raises(RuntimeError, match="CUDA"):
        zipvoice._criar_exigindo_cuda(criar_com_queda)
    assert zipvoice._criar_exigindo_cuda(lambda: "tts") == "tts"


class ServidorFalso:
    def __init__(self):
        self.pedidos = []
        self.vozes = ["news-female", "news-female-2"]

    def gerar(self, texto, voz, caminho):
        self.pedidos.append((texto, voz))


def test_troca_de_voz_vale_na_frase_seguinte():
    # The GUI changes cfg.voz_zipvoice while running; the next sentence must
    # already use the new voice (no restart).
    cfg = Config(voz_zipvoice="news-female")
    voz = Voz(cfg, log=lambda m: None)
    voz._zipvoice = ServidorFalso()

    voz.gerar("一", atrasado=False)
    cfg.voz_zipvoice = "news-female-2"
    voz.gerar("二", atrasado=False)

    assert [p[1] for p in voz._zipvoice.pedidos] == ["news-female", "news-female-2"]


def test_sintese_sempre_usa_velocidade_normal():
    # sherpa-onnx's ZipVoice "speed" does not speed speech up: it cuts the
    # generated audio (measured: speed 1.2 -> a short sentence came out empty).
    # So synthesis must always call generate() with speed=1.0.
    chamadas = []

    class TTS:
        def generate(self, texto, texto_prompt, amostras, taxa, speed, num_steps):
            chamadas.append((texto, texto_prompt, taxa, speed))
            return "audio"

    assert zipvoice._sintetizar(TTS(), ("提示", [0.0], 24000), "你好") == "audio"
    assert chamadas == [("你好", "提示", 24000, 1.0)]


def test_se_o_zipvoice_nao_inicia_tenta_o_piper(monkeypatch):
    def falhar(self):
        raise FileNotFoundError("encoder.onnx not found")

    monkeypatch.setattr(zipvoice.ServidorZipVoice, "iniciar", falhar)
    mensagens = []
    voz = Voz(Config(motor_voz="zipvoice"), log=mensagens.append)
    voz.carregar()

    assert voz._zipvoice is None and voz.vozes == []
    assert any(m.startswith("⚠️ ZipVoice") for m in mensagens)
    # Piper was attempted next (it either loaded or logged its own failure)
    assert voz.descricao == "Piper (local)" or any("Local voice" in m for m in mensagens)


class ComponenteFalso:
    def __init__(self, descricao, vozes=None):
        self.descricao = descricao
        if vozes is not None:
            self.vozes = vozes

    def carregar(self):
        return self.descricao


def test_evento_carregado_leva_a_lista_de_vozes():
    # The GUI fills its voice menu from this event (it runs in another process).
    eventos = []
    pipeline = Pipeline(Config(), lambda t, d: eventos.append((t, d)),
                        transcritor=ComponenteFalso("w"), tradutor=ComponenteFalso("t"),
                        voz=ComponenteFalso("ZipVoice (GPU)", vozes=["news-female"]))
    pipeline.carregar()
    assert eventos[-1] == ("carregado", {"whisper": "w", "traducao": "t",
                                         "voz": "ZipVoice (GPU)", "vozes": ["news-female"]})
