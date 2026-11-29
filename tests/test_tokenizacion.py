import pytest
from src.tokenizacion import tokenizar, MAX_LENGTH, MODELO_BASE


@pytest.fixture(scope="module")
def tok():
    """Descarga el tokenizador; si no hay conexión a Hugging Face, se omiten estas pruebas."""
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODELO_BASE)
    except Exception as e:
        pytest.skip(f"No se pudo descargar el tokenizador: {e}")


def test_todas_las_secuencias_tienen_max_length(tok):
    salida = tokenizar(["pon una alarma", "qué tiempo hará mañana en barranquilla"], tok)
    assert all(len(ids) == MAX_LENGTH for ids in salida["input_ids"])


def test_la_mascara_marca_tokens_reales_y_relleno(tok):
    salida = tokenizar(["pon una alarma"], tok)
    mascara = salida["attention_mask"][0]
    assert mascara[0] == 1 and mascara[-1] == 0      # empieza con tokens reales, termina con relleno


def test_un_texto_largo_se_recorta(tok):
    salida = tokenizar(["palabra " * 100], tok)
    assert len(salida["input_ids"][0]) == MAX_LENGTH
