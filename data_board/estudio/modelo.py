"""Estructura de un estudio guiado: objetivo, pasos, estados y dependencias.

Un estudio es una lista ordenada de pasos sacados de un catálogo cerrado (ver `plantillas.CATALOGO`). Cada paso
declara de qué pasos depende; el orden de la lista siempre respeta esas dependencias. El paso «conclusiones» es
especial: depende de todos los demás y va siempre el último.

Estados de un paso:

    propuesto -> aprobado -> en_curso -> hecho
    salidas:  omitido (el usuario lo quitó o no hace falta), no_aplica (el motor no pudo con estos datos),
              fallido (error), desactualizado (cambió el CSV o un paso del que depende)

Nada de aquí calcula: solo guarda y valida la estructura (sin Qwen y sin datos).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Any

TIPOS_OBJETIVO = ("describir", "explicar", "comparar", "relacionar", "predecir")
ESTADOS_PASO = ("propuesto", "aprobado", "en_curso", "hecho", "omitido", "no_aplica", "fallido", "desactualizado")
TERMINADOS = frozenset({"hecho", "omitido", "no_aplica"})       # un paso que depende de estos puede arrancar
ESTADOS_ESTUDIO = ("borrador", "aprobado", "en_curso", "parado", "terminado", "descartado")


class EdicionInvalida(ValueError):
    """Una edición del plan que no se puede aplicar (se le dice al usuario por qué; no se hace otra cosa)."""


@dataclass
class Objetivo:
    tipo: str                         # describir | explicar | comparar | relacionar | predecir
    texto: str = ""                   # la frase del usuario, tal cual
    respuesta: str | None = None      # X: lo que se quiere entender / predecir / comparar
    factores: list[str] = field(default_factory=list)   # vacío = los candidatos que elige el código
    fecha: str | None = None
    grupo: str | None = None          # comparar: la columna de grupos
    otra: str | None = None           # relacionar: la segunda variable (Y)
    horizonte: int | None = None      # predecir en el tiempo: cuántos periodos

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, [], "")}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Objetivo:
        return cls(**{k: copy.deepcopy(v) for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        """Una línea para la tarjeta y para Qwen."""
        partes = [self.tipo]
        if self.respuesta:
            partes.append(f"respuesta {self.respuesta}")
        if self.otra:
            partes.append(f"frente a {self.otra}")
        if self.grupo:
            partes.append(f"por {self.grupo}")
        if self.fecha:
            partes.append(f"fecha {self.fecha}")
        if self.factores:
            partes.append("factores " + ", ".join(self.factores))
        if self.horizonte:
            partes.append(f"horizonte {self.horizonte}")
        return " · ".join(partes)


@dataclass
class Paso:
    id: str
    tipo: str
    titulo: str = ""
    por_que: str = ""
    params: dict[str, Any] = field(default_factory=dict)   # peticiones exactas a los motores
    depende_de: list[str] = field(default_factory=list)
    estado: str = "propuesto"
    origen: str = "plantilla"        # plantilla | usuario | qwen
    quitado: bool = False            # lo quitó el usuario (estado «omitido» por decisión suya, no por el código)
    notas: list[str] = field(default_factory=list)          # adaptaciones del código, visibles en la interfaz
    claves: list[str] = field(default_factory=list)         # resultados de este paso (claves de Estudio.resultados)
    hallazgo: str = ""               # línea de cifras hecha por el código (memoria del estudio)
    texto: str = ""                  # lo que se le enseña al usuario (Qwen o, sin Qwen, el código)
    texto_origen: str = ""           # codigo | qwen | qwen_sin_comprobar
    verificacion: dict[str, Any] = field(default_factory=dict)
    huella: dict[str, Any] = field(default_factory=dict)    # {"fichero", "datos": [tamaño, mtime_ns], "params"}
    extra: dict[str, Any] = field(default_factory=dict)     # datos del código para rehacer sus textos
    motivo: str = ""                 # si no_aplica / fallido / desactualizado
    segundos: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Paso:
        return cls(**{k: copy.deepcopy(v) for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class Estudio:
    id: str
    objetivo: Objetivo
    pasos: list[Paso] = field(default_factory=list)
    estado: str = "borrador"
    excluidas: dict[str, str] = field(default_factory=dict)  # columna -> motivo (ids, redundantes con la respuesta...)
    derivadas: dict[str, dict] = field(default_factory=dict)  # columnas de calendario: nombre -> {fecha, tipo}
    resultados: dict[str, dict] = field(default_factory=dict)  # clave -> ResultadoTest/Modelo.to_dict()
    sugerencias: list[dict] = field(default_factory=list)      # pasos que propone Qwen (no se aplican solos)
    informe: str = ""
    informe_origen: str = ""
    titulo: str = ""
    creado: float = field(default_factory=time.time)
    actualizado: float = field(default_factory=time.time)

    # ------------------------------------------------------------------ consulta
    def paso(self, id_: str) -> Paso:
        for p in self.pasos:
            if p.id == id_:
                return p
        raise EdicionInvalida(f"No hay ningún paso «{id_}».")

    def ids(self) -> list[str]:
        return [p.id for p in self.pasos]

    def activos(self) -> list[Paso]:
        """Los pasos que forman parte del plan (no los quitados)."""
        return [p for p in self.pasos if not p.quitado]

    def dependencias(self, p: Paso) -> list[str]:
        if p.tipo == "conclusiones":
            return [q.id for q in self.pasos if q.id != p.id]
        return list(p.depende_de)

    def dependientes(self, id_: str) -> list[str]:
        """Todos los pasos que necesitan a `id_`, directa o indirectamente (sin contar «conclusiones»)."""
        out: list[str] = []
        frontera = [id_]
        while frontera:
            actual = frontera.pop()
            for q in self.pasos:
                if q.tipo != "conclusiones" and actual in q.depende_de and q.id not in out:
                    out.append(q.id)
                    frontera.append(q.id)
        return out

    def listo(self, p: Paso) -> bool:
        """¿Puede arrancar? Todas sus dependencias terminadas (hecho, omitido o no aplica)."""
        if p.estado != "aprobado":
            return False
        return all(self.paso(d).estado in TERMINADOS for d in self.dependencias(p))

    def bloqueado(self, p: Paso) -> str | None:
        """Si alguna dependencia falló o quedó desactualizada, el paso espera a que el usuario decida."""
        for d in self.dependencias(p):
            q = self.paso(d)
            if q.estado in ("fallido", "desactualizado"):
                return q.id
        return None

    def siguiente(self) -> Paso | None:
        for p in self.pasos:
            if self.listo(p):
                return p
        return None

    def terminado(self) -> bool:
        return all(p.estado in TERMINADOS for p in self.pasos)

    # ------------------------------------------------------------------ edición (antes de ejecutar)
    def _nuevo_id(self) -> str:
        n = max((int(p.id[1:]) for p in self.pasos if p.id[1:].isdigit()), default=0)
        return f"p{n + 1}"

    def validar(self) -> None:
        """El orden respeta las dependencias, no hay ciclos ni referencias rotas y «conclusiones» va el último."""
        vistos: set[str] = set()
        ids = set(self.ids())
        if len(ids) != len(self.pasos):
            raise EdicionInvalida("Hay pasos con el mismo id.")
        for i, p in enumerate(self.pasos):
            if p.tipo == "conclusiones" and i != len(self.pasos) - 1:
                raise EdicionInvalida("«Conclusiones» tiene que ser el último paso.")
            for d in p.depende_de:
                if d not in ids:
                    raise EdicionInvalida(f"El paso {p.id} depende de «{d}», que no existe.")
                if d not in vistos:
                    raise EdicionInvalida(f"El paso {p.id} va antes que {d}, del que depende.")
            vistos.add(p.id)

    def _editable(self) -> None:
        if self.estado not in ("borrador", "parado"):
            raise EdicionInvalida("El plan está en marcha: párelo antes de cambiarlo.")

    def quitar(self, id_: str) -> list[str]:
        """Marca el paso como omitido y, con él, los que lo necesitan. Devuelve los ids quitados."""
        self._editable()
        p = self.paso(id_)
        if p.tipo == "conclusiones":
            raise EdicionInvalida("Las conclusiones no se pueden quitar: son el resultado del estudio.")
        quitados = [id_] + self.dependientes(id_)
        for q in quitados:
            paso = self.paso(q)
            paso.estado, paso.quitado = "omitido", True
        self._tocar()
        return quitados

    def recuperar(self, id_: str) -> list[str]:
        """Vuelve a poner un paso quitado (y lo que necesita, si también estaba quitado)."""
        self._editable()
        p = self.paso(id_)
        vuelven = []
        pendientes = [p.id]
        while pendientes:
            q = self.paso(pendientes.pop())
            if q.quitado:
                q.estado, q.quitado = "propuesto", False
                vuelven.append(q.id)
                pendientes += q.depende_de
        self._tocar()
        return vuelven

    def mover(self, id_: str, a: int) -> None:
        """Mueve el paso a la posición `a` (desde 1) si las dependencias lo permiten."""
        self._editable()
        p = self.paso(id_)
        if p.tipo == "conclusiones":
            raise EdicionInvalida("Las conclusiones van siempre al final.")
        antes = list(self.pasos)
        self.pasos.remove(p)
        a = max(1, min(int(a), len(self.pasos)))   # nunca detrás de conclusiones
        if self.pasos and self.pasos[-1].tipo == "conclusiones":
            a = min(a, len(self.pasos))
        self.pasos.insert(a - 1, p)
        try:
            self.validar()
        except EdicionInvalida as e:
            self.pasos = antes
            raise EdicionInvalida(f"No se puede mover ahí: {e}") from None
        self._tocar()

    def anadir(self, paso: Paso, despues_de: str | None = None) -> Paso:
        """Añade un paso (con id nuevo) detrás de `despues_de` o, si no, justo antes de las conclusiones."""
        self._editable()
        paso = copy.deepcopy(paso)
        paso.id = self._nuevo_id()
        paso.origen = paso.origen if paso.origen in ("usuario", "qwen") else "usuario"
        paso.estado = "propuesto"
        if despues_de:
            pos = self.ids().index(self.paso(despues_de).id) + 1
        else:
            pos = len(self.pasos) - 1 if self.pasos and self.pasos[-1].tipo == "conclusiones" else len(self.pasos)
        ultimo_dep = max((self.ids().index(d) for d in paso.depende_de if d in self.ids()), default=-1)
        pos = max(pos, ultimo_dep + 1)
        if self.pasos and self.pasos[-1].tipo == "conclusiones":
            pos = min(pos, len(self.pasos) - 1)
        self.pasos.insert(pos, paso)
        self.validar()
        self._tocar()
        return paso

    # ------------------------------------------------------------------ ciclo de vida
    def aprobar(self) -> None:
        if self.estado not in ("borrador", "parado"):
            raise EdicionInvalida("Este estudio ya se aprobó.")
        self.validar()
        for p in self.pasos:
            if p.estado in ("propuesto", "desactualizado", "fallido") and not p.quitado:
                p.estado = "aprobado"
        self.estado = "aprobado"
        self._tocar()

    def rehacer_desde(self, id_: str) -> list[str]:
        """El paso y todos los que dependen de él vuelven a «aprobado» para recalcularse."""
        p = self.paso(id_)
        afectados = [p.id] + self.dependientes(p.id)
        fin = [q.id for q in self.pasos if q.tipo == "conclusiones"]
        for q in afectados + fin:
            paso = self.paso(q)
            if not paso.quitado:
                paso.estado, paso.motivo = "aprobado", ""
        if self.estado == "terminado":
            self.estado = "parado"
        self._tocar()
        return afectados

    def marcar_desactualizado(self, id_: str, motivo: str) -> list[str]:
        """Un paso hecho deja de valer: él y los que dependen de él quedan desactualizados."""
        out = []
        for q in [id_] + self.dependientes(id_) + [p.id for p in self.pasos if p.tipo == "conclusiones"]:
            paso = self.paso(q)
            if paso.estado == "hecho":
                paso.estado, paso.motivo = "desactualizado", motivo
                out.append(q)
        if out and self.estado == "terminado":
            self.estado = "parado"
        return out

    def reabrir(self) -> None:
        """Tras cargar de disco: un paso que estaba en marcha cuando se cerró la app vuelve a la cola."""
        for p in self.pasos:
            if p.estado == "en_curso":
                p.estado = "aprobado"
        if self.estado == "en_curso":
            self.estado = "parado"

    def _tocar(self) -> None:
        self.actualizado = time.time()

    # ------------------------------------------------------------------ disco
    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "version": 1, "titulo": self.titulo, "estado": self.estado,
                "objetivo": self.objetivo.to_dict(), "pasos": [p.to_dict() for p in self.pasos],
                "excluidas": dict(self.excluidas), "derivadas": copy.deepcopy(self.derivadas), "sugerencias": copy.deepcopy(self.sugerencias),
                "informe": self.informe, "informe_origen": self.informe_origen,
                "creado": self.creado, "actualizado": self.actualizado}

    @classmethod
    def from_dict(cls, d: dict[str, Any], resultados: dict[str, dict] | None = None) -> Estudio:
        e = cls(id=str(d["id"]), objetivo=Objetivo.from_dict(d.get("objetivo") or {"tipo": "describir"}),
                pasos=[Paso.from_dict(p) for p in d.get("pasos") or []], estado=d.get("estado", "borrador"),
                excluidas=dict(d.get("excluidas") or {}), derivadas=dict(d.get("derivadas") or {}), sugerencias=list(d.get("sugerencias") or []),
                informe=d.get("informe", ""), informe_origen=d.get("informe_origen", ""),
                titulo=d.get("titulo", ""), creado=d.get("creado", time.time()),
                actualizado=d.get("actualizado", time.time()), resultados=dict(resultados or {}))
        return e
