"""Tokenización de EnrutaIA para el fine-tuning de la Semana 3."""

MODELO_BASE = "dccuchile/bert-base-spanish-wwm-uncased"
MAX_LENGTH = 32          # Día 7: percentil 99 = 20 tokens + [CLS] y [SEP], con margen


def tokenizar(textos, tokenizador, max_length=MAX_LENGTH):
    """Convierte textos en input_ids y attention_mask de largo fijo."""
    return tokenizador(list(textos), max_length=max_length, truncation=True, padding="max_length")


def contar_truncados(textos, tokenizador, max_length=MAX_LENGTH):
    """Cuántos textos tienen MÁS tokens que max_length (y por lo tanto se recortarían)."""
    largos = [len(ids) for ids in tokenizador(list(textos), truncation=False)["input_ids"]]
    return sum(l > max_length for l in largos), max(largos)
