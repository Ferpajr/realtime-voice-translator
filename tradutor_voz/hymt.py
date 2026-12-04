"""Translation with Hy-MT3 (Tencent) served by llama.cpp's llama-server.

The model runs on the GPU (or the CPU without NVIDIA) in its own llama-server process and is called over
HTTP on localhost. A Windows job object ties the server's lifetime to this
process, so it is killed even if the engine crashes (no orphan holding VRAM).

Expected files in PASTA_HYMT: the llama.cpp Windows CUDA 12 build
(llama-server.exe and its DLLs). The model itself is downloaded on first use.
The CUDA runtime DLLs come from the pip NVIDIA wheels (requirements-gpu.txt).
"""

import os
import socket
import subprocess
import time

from .config import Config
from .idiomas import nome_idioma

PASTA_HYMT = os.path.join(
    os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "tradutor_voz", "hymt")

# Prompt templates from the model card. It asks for the Chinese template when
# Chinese is involved; here only the target is checked (the app's target is fixed).
PROMPT_ZH = "将以下文本翻译为{idioma}，注意只需要输出翻译后的结果，不要额外解释：\n\n{texto}"
PROMPT_EN = ("Translate the following text into {idioma}. Note that you should only output "
             "the translated result without any additional explanation:\n\n{texto}")

# Recommended sampling for the 1.8B and 7B models (model card)
PARAMETROS = {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05,
              "max_tokens": 512}


def argumentos_servidor(executavel: str, modelo: str, porta: int, gpu: bool) -> list:
    """All layers on the GPU, or none at all ("-dev none": not even buffers),
    so it also runs on PCs without NVIDIA (~2 s/sentence on a 16-thread CPU)."""
    dispositivo = ["-ngl", "99"] if gpu else ["-ngl", "0", "-dev", "none"]
    return [executavel, "-m", modelo, *dispositivo, "-c", "1024", "-np", "1",
            "--host", "127.0.0.1", "--port", str(porta)]


def montar_prompt(texto: str, destino: str) -> str:
    if destino == "zh":
        return PROMPT_ZH.format(idioma="中文", texto=texto)
    return PROMPT_EN.format(idioma=nome_idioma(destino), texto=texto)


class ServidorHyMT:
    def __init__(self, cfg: Config, log=print):
        self.cfg = cfg
        self.log = log
        self._processo = None
        self._job = None
        self._porta = None
        self._sessao = None
        self.gpu = False

    def iniciar(self):
        """Start llama-server (GPU if available, else CPU) and wait until it answers."""
        from .transcricao import tem_gpu_nvidia
        self.gpu = tem_gpu_nvidia(self.cfg)
        executavel = os.path.join(PASTA_HYMT, "llama-server.exe")
        if not os.path.exists(executavel):
            raise FileNotFoundError(f"{executavel} not found (llama.cpp Windows CUDA 12 build)")
        modelo = self._baixar_modelo()

        import requests
        self._sessao = requests.Session()
        self._porta = _porta_livre()
        self.log(f"Starting Hy-MT3 translator on the {'GPU' if self.gpu else 'CPU'}...")
        registro = open(os.path.join(PASTA_HYMT, "server.log"), "w", encoding="utf-8")
        self._processo = subprocess.Popen(
            argumentos_servidor(executavel, modelo, self._porta, self.gpu),
            stdin=subprocess.DEVNULL, stdout=registro, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        registro.close()   # the child keeps its own handle
        try:
            self._job = amarrar_ao_processo_atual(self._processo)
            self._esperar_pronto()
            teste = self.traduzir("Hello, how are you?")   # warm-up
            self.log(f"Translator test: 'Hello, how are you?' → '{teste}'")
        except Exception:
            self._processo.kill()   # do not leave it holding VRAM next to the fallback
            raise

    def _baixar_modelo(self) -> str:
        caminho = os.path.join(PASTA_HYMT, self.cfg.arquivo_hymt)
        if not os.path.exists(caminho):
            from huggingface_hub import hf_hub_download
            self.log("Downloading Hy-MT3 model (first run only, ~1.9 GB)...")
            hf_hub_download(self.cfg.modelo_hymt, self.cfg.arquivo_hymt, local_dir=PASTA_HYMT)
        return caminho

    def _esperar_pronto(self, limite_seg: float = 120):
        fim = time.time() + limite_seg
        while time.time() < fim:
            if self._processo.poll() is not None:
                raise RuntimeError(f"llama-server exited (code {self._processo.returncode}); "
                                   f"see {os.path.join(PASTA_HYMT, 'server.log')}")
            try:
                if self._sessao.get(f"http://127.0.0.1:{self._porta}/health",
                                    timeout=2).status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server not ready after {limite_seg:.0f}s")

    def traduzir(self, texto: str) -> str:
        resposta = self._sessao.post(
            f"http://127.0.0.1:{self._porta}/v1/chat/completions",
            json={"messages": [{"role": "user",
                                "content": montar_prompt(texto, self.cfg.idioma_destino)}],
                  **PARAMETROS},
            timeout=30)
        resposta.raise_for_status()
        return resposta.json()["choices"][0]["message"]["content"].strip()


def _porta_livre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def amarrar_ao_processo_atual(processo):
    """Put the child in a job object that kills it when this process exits
    (any way, including a native crash). Returns the job handle, which must stay
    open for the lifetime of this process."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Basica(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Estendida(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basica),
                    ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JobObjectExtendedLimitInformation = 9

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                            ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = Estendida()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not k32.AssignProcessToJobObject(job, int(processo._handle)):
        raise ctypes.WinError(ctypes.get_last_error())
    return job
