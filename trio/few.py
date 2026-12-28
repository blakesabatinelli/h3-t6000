"""
few.py - which words can a guess be?

A guess is 5,120 numbers, and the word it means is the one whose row in the model's last matrix fits best. To read that matrix for the 65,536 most
frequent words takes a third of the time of a guess. But a guess that is right is nearly always one of 24,576 words, if they are chosen well, or a word
that stands in the question or in the answer already: a name, a variable. Those few are looked at, and they may come from anywhere in the vocabulary, so
rare words that come again can be guessed too. If the right word is not among them, the guess is wrong, and the model writes the word itself as always.

Of the frequent ones, too, only a few are looked at closely: those that look good in a rough copy (glance.py).

teach.py counts which words are frequent.
"""
import os

import mlx.core as mx

import glance

STATIC, NEAR = 24576, 2048                                               # the frequent words; those of this talk, at most


class Few:
    def __init__(self, head, ids, usual=None):
        """head: once.Once for all words. ids: the frequent words. usual: how long a guess usually is, or None: then all of them are looked at closely"""
        self.head, self.words = head, head.N
        ids = [i for i in ids if i < self.words]
        self.pick = None
        if usual and os.environ.get("TRIO_GLANCE") != "0" and glance.Glance.possible(head) and len(ids) >= 1024:
            ids = ids[:len(ids) // 32 * 32]
            self.pick = glance.Pick(head, ids, usual)
        self.frequent, self.ids = set(ids), mx.array(ids, mx.int32)
        self.static = None if self.pick else self.rows(self.ids)
        mx.eval(self.ids, self.static or [])
        self.begin([])

    @staticmethod
    def load(path, head, usual=None):
        """None if nobody has counted yet"""
        if not path or not os.path.exists(path) or not hasattr(head, "arrays"):
            return None
        return Few(head, mx.load(path)["ids"].tolist()[:STATIC], usual)

    def rows(self, ids):
        return [mx.contiguous(a[ids]) for a in self.head.arrays]

    def begin(self, tokens):
        """a new text: the words of the question, the last ones if there are too many"""
        new = [t for t in dict.fromkeys(reversed(tokens)) if t not in self.frequent and 0 <= t < self.words][:NEAR]
        self.near, self.known, self.part = list(new), set(new), None
        self.all = self.ids if self.static else mx.zeros((0,), mx.int32)
        if new:
            self.extend(new)

    def extend(self, new):
        ids = mx.array(new, mx.int32)
        rows = self.rows(ids)
        self.part = rows if self.part is None else [mx.concatenate([a, b]) for a, b in zip(self.part, rows)]
        self.all = mx.concatenate([self.all, ids])
        mx.async_eval(self.part, self.all)

    def add(self, tokens):
        """words that were just written"""
        new = [t for t in dict.fromkeys(tokens) if t not in self.frequent and t not in self.known]
        if new and len(self.near) + len(new) <= NEAR:
            self.near += new
            self.known |= set(new)
            self.extend(new)

    def __call__(self, h):
        """h [..][K], one guess -> the words it can be, and their scores [1][words]"""
        h = h.reshape(1, -1)
        y = [mx.quantized_matmul(h, *a, transpose=True, group_size=self.head.group, bits=self.head.bits) for a in (self.static, self.part) if a]
        if not self.pick:
            return self.all, y[0] if len(y) == 1 else mx.concatenate(y, axis=1)
        ids, best = self.pick(h)
        return (mx.concatenate([ids, self.all]), mx.concatenate([best, y[0].astype(mx.float32)], axis=1)) if y else (ids, best)
