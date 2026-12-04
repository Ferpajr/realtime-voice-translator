"""Testa a preparação da voz local (Piper) sem baixar modelos."""

import sys
import types

from tradutor_voz.config import Config
from tradutor_voz.voz import Voz


def _pacote(pasta):
    return types.SimpleNamespace(__file__=str(pasta / "__init__.py"))


def test_dados_do_espeak_vem_do_pacote_piper_tts(monkeypatch, tmp_path):
    # Regression: piper-tts 1.9 renamed the package to piper_tts and moved
    # espeak-ng-data into it; "piper" is now only an alias. Looking next to
    # piper/ pointed espeak at a missing folder, so the local voice always
    # failed and the app silently fell back to the online voice.
    novo = tmp_path / "piper_tts"
    (novo / "espeak-ng-data").mkdir(parents=True)
    velho = tmp_path / "piper"
    velho.mkdir()
    monkeypatch.setitem(sys.modules, "piper_tts", _pacote(novo))
    monkeypatch.setitem(sys.modules, "piper", _pacote(velho))

    pasta = Voz(Config(), log=lambda m: None)._preparar_espeak()
    assert pasta == str(novo / "espeak-ng-data")


def test_piper_antigo_sem_piper_tts_continua_funcionando(monkeypatch, tmp_path):
    # piper-tts < 1.9 has no piper_tts package; espeak-ng-data lives in piper/.
    velho = tmp_path / "piper"
    (velho / "espeak-ng-data").mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "piper_tts", None)     # import -> ImportError
    monkeypatch.setitem(sys.modules, "piper", _pacote(velho))

    pasta = Voz(Config(), log=lambda m: None)._preparar_espeak()
    assert pasta == str(velho / "espeak-ng-data")
