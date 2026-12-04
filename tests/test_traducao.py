"""Testa a tradução pela internet (reserva do NLLB) sem acessar a rede."""

import sys
import types

from tradutor_voz.config import Config
from tradutor_voz.traducao import Tradutor


class SessaoFalsa:
    """Imita requests.Session e guarda os parâmetros de cada pedido."""

    def __init__(self, json):
        self.pedidos = []
        self._json = json

    def get(self, url, params, timeout):
        self.pedidos.append(params)
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: self._json)


def _tradutor_para_chines():
    return Tradutor(Config(idioma_destino="zh"), log=lambda m: None)


# With Chinese as the target, the online fallback must send Google's code
# "zh-CN": deep-translator rejects plain "zh" (LanguageNotSupportedException),
# so the fallback chain would fail whenever the local translator is unavailable.

def test_google_recebe_zh_cn_como_destino():
    tradutor = _tradutor_para_chines()
    tradutor._sessao = SessaoFalsa([[["你好", "Hello"]]])
    assert tradutor._google_api("Hello", "en") == "你好"
    assert tradutor._sessao.pedidos[0]["tl"] == "zh-CN"


def test_deep_translator_recebe_zh_cn_como_destino(monkeypatch):
    destinos = []

    class GoogleTranslator:
        def __init__(self, source, target):
            destinos.append(target)

        def translate(self, texto):
            return "你好"

    monkeypatch.setitem(sys.modules, "deep_translator",
                        types.SimpleNamespace(GoogleTranslator=GoogleTranslator))
    assert _tradutor_para_chines()._deep_translator("Hello", "en") == "你好"
    assert destinos == ["zh-CN"]


def test_mymemory_recebe_zh_cn_como_destino():
    tradutor = _tradutor_para_chines()
    tradutor._sessao = SessaoFalsa({"responseData": {"translatedText": "你好"}})
    assert tradutor._mymemory("Hello.", "en") == "你好"
    assert tradutor._sessao.pedidos[0]["langpair"] == "en|zh-CN"
