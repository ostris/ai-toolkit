from .muse_glimmer import MuseGlimmerLLM
from .qwen25_omni import Qwen25OmniLLM
from .qwen35 import Qwen35LLM
from .qwen38 import Qwen38LLM
from .qwen4 import Qwen4LLM

AI_TOOLKIT_MODELS = [
    Qwen25OmniLLM,
    Qwen35LLM,
    Qwen38LLM,
    Qwen4LLM,
    MuseGlimmerLLM,
]
