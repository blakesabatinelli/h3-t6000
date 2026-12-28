"""
guesser.py - guesses the next words, so that the model can check several at once

Qwen trains its models together with one more layer. It sees what the whole model made of the last word, and the word that came out of it, and says
what could follow. It has 0.4 billion weights instead of 27, so a guess takes a few thousandths of a second. The model itself decides: a guess is
only used if the model says so, so the answers are the model's own.

If teach.py has taught it, it also sees how far the model was after some of its layers (looks). There a model thinks of more than the very next word.
"""
import dataclasses, json, os

import mlx.core as mx
import mlx.nn as nn

KNOWN = {5120: "mlx-community/Qwen3.8-27B-MTP-4bit"}                     # by the width of the model: 239 MB for all models made from Qwen3.8 27B


class Guesser(nn.Module):
    def __init__(self, args):
        from mlx_lm.models.qwen3_5 import DecoderLayer
        super().__init__()
        H, eps = args.hidden_size, args.rms_norm_eps
        self.fc = nn.Linear(2 * H, H, bias=False)
        self.pre_fc_norm_embedding, self.pre_fc_norm_hidden, self.norm = (nn.RMSNorm(H, eps=eps) for _ in range(3))
        self.layers = [DecoderLayer(dataclasses.replace(args, full_attention_interval=1), 0)]
        self.looks = ()                                                  # after which layers of the model it looks

    def look(self, looks, usual, seen=None, told=None, rank=128, guesses=4):
        """makes it one that also looks into the model, after these layers. usual: what the numbers there are on average, and how far they are from that,
        [len(looks) * H] each. seen [rank][len(looks) * H]: what is of use for guesses; told [guesses][H][rank]: what that adds for guess 1, 2, .."""
        n = len(looks) * self.norm.weight.shape[0]
        self.looks, self._usual, self._fast, self._size = tuple(looks), [a.reshape(-1).astype(mx.float32) for a in usual], None, 1.0      # _size: only while it learns
        self.seen = mx.random.normal((rank, n)) / n ** 0.5 if seen is None else seen.astype(mx.float32)
        self.told = mx.zeros((guesses, n // len(looks), rank)) if told is None else told.astype(mx.float32)

    def saw(self, middle):
        """middle: what the model has made of n words after each of these layers, [n][H] -> [n][rank]"""
        if self._fast is None:
            mean, far = self._usual
            self._fast = (self.seen / far).T, -(self.seen @ (mean / far)), self.told.astype(mx.float16)
            mx.eval(self._fast)
        return mx.concatenate(middle, axis=-1).astype(mx.float32) @ self._fast[0] + self._fast[1]

    def more(self, saw, j, fast=False):
        """what that adds for guess j"""
        told = self._fast[2] if fast else self.told * self._size
        return saw.astype(told.dtype) @ told[min(j, len(told) - 1)].T

    def __call__(self, hidden, word, cache):
        """hidden [1][n][H]: what the model made of n words, after its last norm. word [1][n][H]: the words that followed, as the model sees them.
        Returns the same as `hidden` for the words after those"""
        from mlx_lm.models.base import create_attention_mask
        h = self.fc(mx.concatenate([self.pre_fc_norm_embedding(word), self.pre_fc_norm_hidden(hidden)], axis=-1))
        return self.norm(self.layers[0](h, create_attention_mask(h, cache), cache))


def folder(name, fetch=True):
    """where it is; only the two files that are needed are fetched. None: not on this Mac"""
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(name, allow_patterns=["config.json", "model.safetensors"], local_files_only=not fetch)
    except Exception:
        if fetch:
            raise


TAUGHT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "guesser")


def taught(folder, what=".safetensors"):
    """what teach.py made of it for the model in this folder, or None"""
    from llm import fingerprint
    path = os.path.join(TAUGHT, fingerprint(folder).split()[-1] + what) if folder and os.path.isdir(folder) else None
    return path if path and os.path.exists(path) else None


def mark(folder):
    """tells the guessers of a model apart: as it came, or taught, and when"""
    path = taught(folder)
    return f"taught {os.path.getmtime(path):.0f}" if path else "as it came"


def load(model, name=None, say=lambda s: None, folder_=None, old=False):
    """the guesser for a loaded mlx_lm model, or None if there is none that fits. It is only downloaded if somebody asks for it by name. folder_: where the
    model is: if the guesser went to school with this very model (teach.py), that one. old: not that one"""
    args, asked = getattr(getattr(model, "language_model", model), "args", None), name
    name = name or KNOWN.get(getattr(args, "hidden_size", 0))
    if not name or not hasattr(args, "full_attention_interval"):
        return None
    from mlx_lm.models.qwen3_5 import TextModelArgs
    path = folder(name, bool(asked))
    if not path or not os.path.exists(os.path.join(path, "model.safetensors")):
        say(f"a small layer that guesses words would make this model write faster: --guesser {name} downloads it, 239 MB")
        return None
    config = json.load(open(os.path.join(path, "config.json")))
    mine = TextModelArgs.from_dict(config.get("text_config", config))
    if (mine.hidden_size, mine.vocab_size) != (args.hidden_size, args.vocab_size):
        raise ValueError(f"{name} belongs to another model")
    better = None if old else taught(folder_)
    weights, about = mx.load(better or os.path.join(path, "model.safetensors"), return_metadata=True)
    g = Guesser(dataclasses.replace(mine, intermediate_size=weights["layers.0.mlp.gate_proj.weight"].shape[0]))      # teach.py can make it slimmer
    q = config.get("quantization")
    if q:
        nn.quantize(g, group_size=q["group_size"], bits=q["bits"])
    look = {k: weights.pop("look." + k) for k in ("seen", "told", "mean", "far") if "look." + k in weights}
    g.load_weights(list(weights.items()))
    g.set_dtype(mx.float16)
    if look:
        g.look(json.loads(about["looks"]), (look["mean"], look["far"]), look["seen"], look["told"])
    mx.eval(g.parameters())
    return g
