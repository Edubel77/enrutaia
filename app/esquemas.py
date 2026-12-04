"""Esquemas de entrada y salida de la API de EnrutaIA (validados con Pydantic)."""
from pydantic import BaseModel, Field, field_validator

LARGO_MAXIMO = 500   # caracteres; los textos de MASSIVE tienen 7 palabras de mediana


class Solicitud(BaseModel):
    text: str = Field(..., min_length=1, max_length=LARGO_MAXIMO,
                      description="Texto de la solicitud en español",
                      examples=["pon una alarma a las siete"])

    @field_validator("text")
    @classmethod
    def no_solo_espacios(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("el texto no puede estar vacío ni tener solo espacios")
        return valor.strip()


class Alternativa(BaseModel):
    dominio: str
    probabilidad: float


class Prediccion(BaseModel):
    dominio: str
    probabilidad: float
    top3: list[Alternativa]
    revision_modelo: str


class InfoModelo(BaseModel):
    repo_id: str
    revision: str
    experimento: str
    val_macro_f1: float
    test_macro_f1: float
    dominios: list[str]
