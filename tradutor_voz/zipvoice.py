"""Speech with ZipVoice-Distill (k2-fsa) via sherpa-onnx on the GPU.

The model runs in its own worker process (`python -m tradutor_voz.zipvoice`):
sherpa-onnx ships its own onnxruntime.dll, which must not share a process with
the onnxruntime used by Piper and faster-whisper. A Windows job object kills the
worker together with the engine. Protocol: JSON lines over stdin/stdout.

    engine -> worker: {"texto": ..., "voz": ..., "caminho": ...}
    worker -> engine: {"pronto": true} once loaded, then {"ok": true} | {"ok": false, "erro": ...}

ZipVoice has no built-in voices: a voice is a short reference clip plus its
transcript, stored as <name>.wav + <name>.txt in PASTA_ZIPVOICE/vozes.
"""

import json
import os
import subprocess
import sys
import threading
import wave

import numpy as np

from .config import Config

PASTA_ZIPVOICE = os.path.join(
    os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "tradutor_voz", "zipvoice")
ARQUIVOS_MODELO = ("encoder.onnx", "decoder.onnx", "tokens.txt", "lexicon.txt",
                   "vocos_24khz.onnx", "espeak-ng-data")


def listar_vozes(pasta: str) -> list:
    """Names of the voices that have both the clip and its transcript."""
    if not os.path.isdir(pasta):
        return []
    return sorted(nome[:-4] for nome in os.listdir(pasta)
                  if nome.endswith(".wav") and os.path.exists(os.path.join(pasta, nome[:-4] + ".txt")))


def ler_wav(caminho: str):
    """16-bit PCM wav -> (mono float32 samples in [-1, 1], sample rate)."""
    with wave.open(caminho, "rb") as arquivo:
        if arquivo.getsampwidth() != 2:
            raise ValueError(f"{caminho}: only 16-bit PCM wav is supported")
        canais, taxa = arquivo.getnchannels(), arquivo.getframerate()
        dados = np.frombuffer(arquivo.readframes(arquivo.getnframes()), dtype="<i2")
    amostras = dados.reshape(-1, canais).mean(axis=1) / 32768.0
    return amostras.astype(np.float32), taxa


class ServidorZipVoice:
    def __init__(self, cfg: Config, log=print):
        self.cfg = cfg
        self.log = log
        self.vozes = []
        self._processo = None
        self._job = None
        self._trava = threading.Lock()

    def iniciar(self):
        """Start the worker, which loads the model on the GPU and warms it up."""
        from .hymt import amarrar_ao_processo_atual
        from .transcricao import tem_gpu_nvidia
        if not tem_gpu_nvidia(self.cfg):
            raise RuntimeError("no usable NVIDIA GPU")
        faltando = [a for a in ARQUIVOS_MODELO if not os.path.exists(os.path.join(PASTA_ZIPVOICE, a))]
        if faltando:
            raise FileNotFoundError(f"missing in {PASTA_ZIPVOICE}: {', '.join(faltando)}")
        self.vozes = listar_vozes(os.path.join(PASTA_ZIPVOICE, "vozes"))
        if not self.vozes:
            raise FileNotFoundError(f"no voices (<name>.wav + <name>.txt) in "
                                    f"{os.path.join(PASTA_ZIPVOICE, 'vozes')}")

        self.log("Starting ZipVoice on the GPU...")
        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ambiente = dict(os.environ, PYTHONIOENCODING="utf-8",
                        PYTHONPATH=raiz + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self._processo = subprocess.Popen(
            [sys.executable, "-u", "-m", "tradutor_voz.zipvoice", PASTA_ZIPVOICE, self.vozes[0]],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,   # stderr -> terminal
            text=True, encoding="utf-8", bufsize=1, cwd=raiz, env=ambiente,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self._job = amarrar_ao_processo_atual(self._processo)
            resposta = self._ler_resposta()
            if not resposta.get("pronto"):
                raise RuntimeError(resposta.get("erro", "worker did not start"))
        except Exception:
            self._processo.kill()   # do not leave it holding VRAM next to the fallback
            raise

    def _ler_resposta(self) -> dict:
        linha = self._processo.stdout.readline()
        if not linha:
            raise RuntimeError(f"ZipVoice worker exited (code {self._processo.poll()})")
        return json.loads(linha)

    def gerar(self, texto: str, voz: str, caminho: str):
        """Synthesize 'texto' with 'voz' into the wav file 'caminho'."""
        with self._trava:
            self._processo.stdin.write(json.dumps(
                {"texto": texto, "voz": voz, "caminho": caminho},
                ensure_ascii=False) + "\n")
            self._processo.stdin.flush()
            resposta = self._ler_resposta()
        if not resposta.get("ok"):
            raise RuntimeError(resposta.get("erro", "ZipVoice failed"))


# ======================= Worker process =======================

def _criar_exigindo_cuda(criar):
    """Run criar() and fail if sherpa-onnx fell back to the CPU.

    When the CUDA provider cannot load (e.g. a missing DLL), sherpa-onnx only
    logs "Fallback to cpu" to the native stderr and runs far slower than
    realtime. Capture that log (and pass it through) to turn it into an error.
    """
    import tempfile
    original = os.dup(2)
    with tempfile.TemporaryFile() as registro:
        os.dup2(registro.fileno(), 2)
        try:
            resultado = criar()
        finally:
            os.dup2(original, 2)
            os.close(original)
        registro.seek(0)
        texto = registro.read().decode("utf-8", "replace")
    sys.stderr.write(texto)
    if "Fallback to cpu" in texto:
        motivo = next((l for l in texto.splitlines() if "Failed to enable CUDA" in l), "")
        raise RuntimeError(f"CUDA provider not available; {motivo[-200:]}")
    return resultado


def _sintetizar(tts, prompt, texto: str):
    """speed stays 1.0: in sherpa-onnx's ZipVoice a larger speed does not speak
    faster, it cuts the generated audio (1.2 already empties short sentences)."""
    texto_prompt, amostras, taxa = prompt
    return tts.generate(texto, texto_prompt, amostras, taxa, speed=1.0, num_steps=4)


def _gravar_wav(caminho: str, amostras, taxa: int):
    pcm = (np.clip(np.asarray(amostras, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    with wave.open(caminho, "wb") as arquivo:
        arquivo.setnchannels(1)
        arquivo.setsampwidth(2)
        arquivo.setframerate(taxa)
        arquivo.writeframes(pcm.tobytes())


def _executar_worker(pasta: str, voz_aquecimento: str):
    import faulthandler
    faulthandler.enable()
    # Keep the real stdout for replies only; native library output goes to stderr.
    canal = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def responder(**dados):
        canal.write(json.dumps(dados, ensure_ascii=False) + "\n")

    try:
        from .transcricao import configurar_cuda_windows
        configurar_cuda_windows()
        import sherpa_onnx
        tts = _criar_exigindo_cuda(lambda: sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                zipvoice=sherpa_onnx.OfflineTtsZipvoiceModelConfig(
                    tokens=os.path.join(pasta, "tokens.txt"),
                    encoder=os.path.join(pasta, "encoder.onnx"),
                    decoder=os.path.join(pasta, "decoder.onnx"),
                    vocoder=os.path.join(pasta, "vocos_24khz.onnx"),
                    data_dir=os.path.join(pasta, "espeak-ng-data"),
                    lexicon=os.path.join(pasta, "lexicon.txt")),
                num_threads=2, provider="cuda"))))
    except Exception as erro:
        responder(pronto=False, erro=f"{type(erro).__name__}: {erro}")
        return

    prompts = {}

    def prompt(voz):
        if voz not in prompts:
            base = os.path.join(pasta, "vozes", voz)
            amostras, taxa = ler_wav(base + ".wav")
            with open(base + ".txt", encoding="utf-8") as arquivo:
                prompts[voz] = (arquivo.read().strip(), amostras.tolist(), taxa)
        return prompts[voz]

    _sintetizar(tts, prompt(voz_aquecimento), "你好。")   # warm-up (first CUDA run is slow)
    responder(pronto=True)

    for linha in sys.stdin:
        try:
            pedido = json.loads(linha)
            audio = _sintetizar(tts, prompt(pedido["voz"]), pedido["texto"])
            _gravar_wav(pedido["caminho"], audio.samples, audio.sample_rate)
            responder(ok=True)
        except Exception as erro:
            responder(ok=False, erro=f"{type(erro).__name__}: {erro}")


if __name__ == "__main__":
    _executar_worker(sys.argv[1], sys.argv[2])
