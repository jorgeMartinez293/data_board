from __future__ import annotations


class NoAplica(Exception):
    """El test no se puede hacer con estos datos. Lleva el motivo y, si la hay, una alternativa."""

    def __init__(self, motivo: str, alternativa: str | None = None):
        super().__init__(motivo)
        self.motivo = motivo
        self.alternativa = alternativa
