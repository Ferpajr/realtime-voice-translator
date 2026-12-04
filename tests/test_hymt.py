"""Testa o tradutor Hy-MT3 (llama-server) sem iniciar o servidor nem a GPU."""

import types

from tradutor_voz import hymt
from tradutor_voz.config import Config
from tradutor_voz.traducao import Tradutor


def test_prompt_para_chines_usa_modelo_chines():
    # The model card asks for the Chinese template (with Chinese language
    # names) when Chinese is involved; the English one otherwise.
    prompt = hymt.montar_prompt("Hello there.", "zh")
    assert prompt == "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nHello there."


def test_prompt_para_outros_idiomas_usa_modelo_ingles():
    prompt = hymt.montar_prompt("Bonjour.", "pt")
    assert prompt.startswith("Translate the following text into Portuguese.")
    assert prompt.endswith("\n\nBonjour.")


def test_pedido_usa_parametros_recomendados_e_limpa_a_resposta():
    pedidos = []

    class Sessao:
        def post(self, url, json, timeout):
            pedidos.append((url, json))
            return types.SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"choices": [{"message": {"content": "  你好。\n"}}]})

    servidor = hymt.ServidorHyMT(Config(idioma_destino="zh"), log=lambda m: None)
    servidor._porta, servidor._sessao = 1234, Sessao()

    assert servidor.traduzir("Hello.") == "你好。"
    url, corpo = pedidos[0]
    assert url == "http://127.0.0.1:1234/v1/chat/completions"
    assert corpo["messages"] == [{"role": "user", "content": hymt.montar_prompt("Hello.", "zh")}]
    # Recommended sampling for the 1.8B model (model card)
    assert (corpo["temperature"], corpo["top_p"], corpo["top_k"], corpo["repeat_penalty"]) == \
        (0.7, 0.6, 20, 1.05)


def test_sem_gpu_o_modelo_roda_no_processador():
    # Without an NVIDIA GPU Hy-MT3 still beats NLLB (measured ~2 s/sentence on
    # a 16-thread CPU), so the server must start with no layers on the GPU
    # instead of being skipped.
    com_gpu = hymt.argumentos_servidor("srv.exe", "m.gguf", 1234, gpu=True)
    sem_gpu = hymt.argumentos_servidor("srv.exe", "m.gguf", 1234, gpu=False)
    assert com_gpu[com_gpu.index("-ngl") + 1] == "99"
    assert sem_gpu[sem_gpu.index("-ngl") + 1] == "0"
    assert sem_gpu[:3] == ["srv.exe", "-m", "m.gguf"] and "1234" in sem_gpu


class HyMTFalso:
    def __init__(self, resposta=None, erro=None):
        self.resposta, self.erro, self.textos = resposta, erro, []

    def traduzir(self, texto):
        self.textos.append(texto)
        if self.erro:
            raise self.erro
        return self.resposta


def test_tradutor_usa_hymt_quando_carregado():
    tradutor = Tradutor(Config(idioma_destino="zh"), log=lambda m: None)
    tradutor._hymt = HyMTFalso("你好。")
    assert tradutor.traduzir("Hello.", "en") == "你好。"


def test_falha_do_hymt_cai_para_a_traducao_online():
    # A translation must still come out if the llama-server dies mid-session.
    tradutor = Tradutor(Config(idioma_destino="zh"), log=lambda m: None)
    tradutor._hymt = HyMTFalso(erro=ConnectionError("server gone"))
    tradutor._google_api = lambda texto, origem: "你好（在线）"
    assert tradutor.traduzir("Hello.", "en") == "你好（在线）"


def test_se_o_hymt_nao_inicia_tenta_o_nllb(monkeypatch):
    # Hy-MT3 needs the llama-server files; without them the
    # app must fall back to NLLB instead of going straight to the internet.
    def falhar(self):
        raise FileNotFoundError("llama-server.exe not found")

    monkeypatch.setattr(hymt.ServidorHyMT, "iniciar", falhar)
    mensagens = []
    tradutor = Tradutor(Config(idioma_destino="zh", motor_traducao="hymt"), log=mensagens.append)
    tradutor.carregar()

    assert tradutor._hymt is None
    assert any("Hy-MT3" in m and m.startswith("⚠️") for m in mensagens)
    assert any(m.startswith("Preparing local translator") for m in mensagens)
