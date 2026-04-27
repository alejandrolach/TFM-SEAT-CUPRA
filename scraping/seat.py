from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import json
import pandas as pd
import boto3
from pathlib import Path

VER_MAS_CLICS = 4  # cada clic carga ~27 coches más
OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extraer_coches(soup):
    coches = []
    articles = soup.find_all("article", attrs={"data-configuration": True})

    for article in articles:
        c = json.loads(article.get("data-configuration", "{}"))
        p = json.loads(article.get("data-partner", "{}"))
        fin_p = article.find("p", class_="financeDatesBis")

        coche = {
            # Identificación
            "fabricante":          c.get("VehicleManufacturer", ""),
            "carline":             c.get("Carline", {}).get("Name", ""),
            "modelo":              c.get("Model", {}).get("Name", ""),
            "descripcion":         c.get("Model", {}).get("Description", ""),
            "linea_equipamiento":  c.get("Model", {}).get("EquipmentLine", ""),
            "año_modelo":          c.get("Model", {}).get("Year", ""),
            # Vehículo
            "matricula":           c.get("Vehicle", {}).get("Registration", ""),
            "fecha_matricula":     c.get("Vehicle", {}).get("RegistrationDate", ""),
            "km":                  c.get("Vehicle", {}).get("Milage", ""),
            "num_puertas":         c.get("Vehicle", {}).get("Doornumber", ""),
            "num_asientos":        c.get("Vehicle", {}).get("Seats", ""),
            "propietarios":        c.get("Vehicle", {}).get("Owner", ""),
            "tipo_vehiculo":       c.get("Vehicle", {}).get("Type", ""),
            "tipo_carroceria":     c.get("BodyType", {}).get("Name", ""),
            # Motor
            "combustible":         c.get("Engine", {}).get("FuelType", {}).get("Main", ""),
            "potencia":            c.get("Engine", {}).get("Power", {}).get("HPKW", ""),
            "cilindrada":          c.get("Engine", {}).get("Capacity", ""),
            "eficiencia":          c.get("Engine", {}).get("Efficiency", ""),
            # Transmisión y color
            "transmision":         c.get("Gear", {}).get("NumberType", ""),
            "color":               c.get("Exterior", {}).get("Color", {}).get("Name", ""),
            "año_produccion":      c.get("Production", {}).get("Year", ""),
            # Precio
            "precio_eur":          c.get("Budget", {}).get("Price", {}).get("price", ""),
            # Consumo y emisiones
            "consumo_l100km":      c.get("Consumption", {}).get("Primary", {}).get("Combined", ""),
            "co2_g_km":            c.get("Emission", {}).get("Co2", {}).get("Combined", ""),
            # Concesionario
            "concesionario":       p.get("InformationName", ""),
            "ciudad":              p.get("InformationCity", ""),
            "cp":                  p.get("InformationZIP", ""),
            # Enlace
            "url":                 "https://www.dasweltauto.es" + article.get("data-url", ""),
            # Financiación (texto crudo para limpiar más adelante)
            "financiacion_texto":  fin_p.get_text().strip() if fin_p else "",
        }
        coches.append(coche)

    return coches


with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=False)
    page = browser.new_page()

    page.goto("https://www.dasweltauto.es/esp/seat")
    page.wait_for_timeout(8000)

    boton_cookies = page.query_selector(".dwa-cms-ui-cookie__container .dwa-cms-ui-cookie__accept-all")
    if boton_cookies:
        boton_cookies.click()
        page.wait_for_timeout(1000)
        print("Cookies aceptadas.")

    for i in range(VER_MAS_CLICS):
        boton = page.query_selector("#enlaceVerMas")
        if boton:
            boton.click()
            page.wait_for_timeout(2000)
            print(f"Clic {i + 1}/{VER_MAS_CLICS} — cargando más coches...")
        else:
            print(f"Botón 'Ver más' desaparecido tras {i} clics.")
            break

    soup = BeautifulSoup(page.content(), "html.parser")
    browser.close()

coches = extraer_coches(soup)
print(f"\nTotal coches extraídos: {len(coches)}")

df = pd.DataFrame(coches)
df.to_csv(OUTPUT_DIR / "seat.csv", index=False, encoding="utf-8-sig")
df.to_parquet(OUTPUT_DIR / "seat.parquet", index=False)
print(f"Guardado en {OUTPUT_DIR}/seat.csv y seat.parquet")
print(df.head())

s3 = boto3.client("s3", region_name="eu-west-1")
BUCKET = "tfm-dasweltauto-seat-cupra-skoda"
s3.upload_file(str(OUTPUT_DIR / "seat.parquet"), BUCKET, "raw/seat/seat.parquet")
print(f"Subido a s3://{BUCKET}/raw/seat/seat.parquet")
