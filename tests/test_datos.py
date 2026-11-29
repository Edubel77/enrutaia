from src.verificar_datos import verificar


def test_datos_limpios_integros_y_sin_fugas():
    problemas = verificar()
    assert problemas == [], "\n".join(problemas)
