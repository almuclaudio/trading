from openai import OpenAI
import base64
import json
import csv
import os
import re
from PIL import Image
from datetime import datetime

# Configuración
API_KEY = ''
client = OpenAI(api_key=API_KEY)

def encode_image(image_path):
    """Convierte una imagen a base64 para la API"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def extract_data_from_image(image_path):
    """Extrae datos de trading incluyendo colores usando GPT-4o"""
    base64_image = encode_image(image_path)
    
    prompt = """Analiza esta imagen completa de una pantalla de trading de energía. Busca las tablas de DEALS (transacciones) y ORDERBOOK (libro de órdenes) en cualquier parte de la imagen.

CRÍTICO: Debes extraer TODOS los datos visibles en la pantalla. NO omitas ningún producto, deal o fila de datos. 

MÉTODO DE EXTRACCIÓN:
1. Primero, cuenta mentalmente cuántos productos diferentes ves en el orderbook
2. Luego, extrae CADA UNO de esos productos, sin excepción
3. Si ves productos repetidos con diferentes datos, extráelos como entradas separadas

INSTRUCCIONES ESPECÍFICAS:
1. Para DEALS: Extrae TODAS las filas visibles en la tabla de deals, sin importar cuántas sean. Si hay scroll o múltiples páginas visibles, extrae todo. NO omitas ninguna transacción visible.

2. Para ORDERBOOK: Extrae TODOS los productos visibles. Esto incluye ABSOLUTAMENTE TODOS:
   - Todos los meses (Jan-26, Feb-26, Mar-26, Apr-26, May-26, Jun-26, Jul-26, Aug-26, Sep-26, Oct-26, Nov-26, Dec-25, Dec-26, etc.)
   - Todos los trimestres (Q1-26, Q2-26, Q3-26, Q4-26, Q1-27, Q2-27, Q3-27, Q4-27, etc.)
   - Todos los años (Year-25, Year-26, Year-27, Year-28, Year-29, Year-30, etc.)
   - Productos especiales (WkEnd, Wk48, Sat, Sun, "WkEnd 22/11-23/20", etc.)
   - CUALQUIER otro producto que veas en la pantalla, sin excepción

3. PROFUNDIDAD DEL ORDERBOOK: Para cada producto, extrae TODAS las filas de datos asociadas. Esto incluye:
   - TODOS los niveles de bid (puede haber múltiples filas con diferentes precios bid, cantidades y venues)
   - TODOS los niveles de ask (puede haber múltiples filas con diferentes precios ask, cantidades y venues)
   - Si un producto tiene 5 filas de bids diferentes, extráelas TODAS como entradas separadas
   - Si un producto tiene 3 filas de asks diferentes, extráelas TODAS como entradas separadas
   - El precio Last (último precio transado) debe estar asociado al PRODUCTO, no a cada fila individual
   - Si hay múltiples filas para el mismo producto pero con diferentes datos de bid/ask, crea una entrada separada para cada fila, pero el Last debe ser el mismo para todas las filas del mismo producto

4. ESTRUCTURA DEL LAST PRICE:
   - El Last price es único por producto, no por fila
   - Si ves "Dec-25" con múltiples filas de bid/ask, todas esas filas deben tener el mismo Last price
   - El Last price aparece típicamente en la última columna o cerca del nombre del producto
   - Si no hay Last price visible para un producto, usa null

5. NO dejes ningún producto sin extraer. Revisa toda la pantalla sistemáticamente de arriba hacia abajo, de izquierda a derecha.

6. Si hay productos que parecen similares pero tienen datos diferentes, extráelos TODOS como entradas separadas.

7. Si ves más de 10 productos, asegúrate de extraerlos TODOS. Si ves más de 20 productos, extráelos TODOS también.

8. IMPORTANTE: Si un producto tiene múltiples niveles de profundidad (múltiples filas de bid/ask), extráelos TODOS. No omitas ningún nivel.

CRÍTICO - DETECCIÓN DE COLORES:
Para cada dato que extraigas, DEBES identificar el COLOR del texto/dato observando cuidadosamente la imagen.

INSTRUCCIONES PARA DETECTAR COLORES:
1. Observa el COLOR REAL del texto en la imagen, no asumas que es negro o blanco
2. Los colores comunes en trading son:
   - "red" o "darkred" (rojo) - típicamente para precios bajos o pérdidas
   - "green" o "darkgreen" (verde) - típicamente para precios altos o ganancias
   - "blue" o "darkblue" (azul) - para información general
   - "yellow" o "gold" (amarillo) - para destacar información importante
   - "white" (blanco) - texto sobre fondo oscuro
   - "black" (negro) - texto sobre fondo claro
   - "orange" (naranja) - para alertas o información especial
   - "gray" o "grey" (gris) - texto secundario
   - "cyan" (cian) - para información adicional
   - "magenta" o "purple" (magenta/morado) - para información especial
   - "brown" (marrón) - ocasionalmente usado

3. NO uses "unknown" a menos que realmente no puedas determinar el color después de observar cuidadosamente
4. Compara el color del texto con otros elementos en la pantalla para determinar el color real
5. Si el texto es claramente rojo, verde, azul, amarillo, etc., identifícalo como tal
6. Los precios suelen tener colores específicos: rojo para bids bajos, verde para asks altos, etc.

Para DEALS (transacciones), extrae TODAS las filas visibles:
- Deal ID (número de identificación) y su COLOR
- Date (fecha) y su COLOR
- Time (hora) y su COLOR
- Instrument (nombre del instrumento) y su COLOR
- Price (precio) y su COLOR
- Qty (cantidad) y su COLOR
- Aggressor (si aparece [B], [S], etc.) y su COLOR
- Paid/Given (si es "Paid" o "Given") y su COLOR

Para ORDERBOOK (libro de órdenes), extrae TODOS los productos y TODAS las filas de datos visibles con PROFUNDIDAD COMPLETA:

CRÍTICO - PROFUNDIDAD DEL ORDERBOOK:
- Si un producto tiene múltiples niveles de bid (diferentes precios bid con diferentes cantidades), extráelos TODOS como filas separadas
- Si un producto tiene múltiples niveles de ask (diferentes precios ask con diferentes cantidades), extráelos TODOS como filas separadas
- Si un producto tiene 10 filas de datos diferentes (bids y asks), extráelas TODAS
- El Last price es ÚNICO por producto: todas las filas del mismo producto deben tener el mismo Last price
- Si ves "Dec-25" con 5 filas diferentes de bid/ask, crea 5 entradas separadas pero todas con el mismo Last price de "Dec-25"

Para cada fila extrae:
- Product/Contract (ej: "Jan-26", "Feb-26", "Mar-26", "Q1-26", "Q2-26", "Q3-26", "Q4-26", "Year-26", "Year-27", etc.) y su COLOR
- Venue1 y su COLOR
- Qty1 (cantidad bid) y su COLOR
- Bid (precio bid) y su COLOR
- Ask (precio ask) y su COLOR
- Qty2 (cantidad ask) y su COLOR
- Venue2 y su COLOR
- Last (último precio - ÚNICO por producto, repite el mismo Last para todas las filas del mismo producto) y su COLOR

INSTRUCCIONES DETALLADAS:
- Si hay múltiples filas para el mismo producto, crea una entrada separada para cada fila
- Si hay productos como "WkEnd", "Wk48", "Sat", "Sun", "WkEnd 22/11-23/20", etc., también extráelos TODOS
- Revisa TODA la pantalla de arriba a abajo, de izquierda a derecha
- NO omitas ningún producto, incluso si parece duplicado o similar
- Si ves productos como "Q36-26", "Q37-26", o cualquier variación, extráelos
- Si un campo está vacío o no es visible, usa null o string vacío pero siempre incluye el campo
- Si hay scroll o múltiples secciones visibles, extrae TODO lo que puedas ver
- Cuenta mentalmente cuántos productos ves y asegúrate de extraer esa cantidad exacta

Devuelve SOLO un JSON válido con esta estructura exacta:
{
  "deals": [
    {
      "Deal ID": "string o número",
      "Deal ID Color": "color del Deal ID",
      "Date": "DD/MM/YYYY o string vacío",
      "Date Color": "color de la fecha",
      "Time": "HH:MM:SS",
      "Time Color": "color de la hora",
      "Instrument": "nombre completo del instrumento",
      "Instrument Color": "color del instrumento",
      "Price": "precio como string",
      "Price Color": "color del precio",
      "Qty": "cantidad como string",
      "Qty Color": "color de la cantidad",
      "Aggressor": "[B] o [S] o string vacío",
      "Aggressor Color": "color del agresor",
      "Paid/Given": "Paid o Given",
      "Paid/Given Color": "color de Paid/Given"
    }
  ],
  "market_data": [
    {
      "Product": "Jan-26",
      "Product Color": "color del producto",
      "Venue1": "EEX",
      "Venue1 Color": "color del venue1",
      "Qty1": "cantidad como string o null",
      "Qty1 Color": "color de qty1",
      "Bid": "precio como string",
      "Bid Color": "color del bid",
      "Ask": "precio como string",
      "Ask Color": "color del ask",
      "Qty2": "cantidad como string o null",
      "Qty2 Color": "color de qty2",
      "Venue2": "venue o null",
      "Venue2 Color": "color del venue2",
      "Last": "precio como string o null",
      "Last Color": "color del last"
    }
  ]
}

IMPORTANTE:
- Si no encuentras datos, devuelve {"deals": [], "market_data": []}
- Los colores deben ser en inglés (red, green, blue, etc.)
- Si no puedes identificar el color, usa "unknown"
- Los precios pueden usar coma o punto como separador decimal
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # GPT-4o tiene mejor capacidad de detección de colores que gpt-4o-mini
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=16000,  # Aumentado para capturar TODOS los datos
            response_format={"type": "json_object"}
        )
        
        content = response.choices[0].message.content
        data = json.loads(content)
        return data
        
    except Exception as e:
        print(f"Error extrayendo datos: {e}")
        return {"deals": [], "market_data": []}

# Ejemplo de uso
if __name__ == "__main__":
    import sys
    
    # Obtener la ruta de la imagen desde los argumentos de línea de comandos
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Ruta por defecto si no se proporciona
        image_path = '/Users/almudenaclaudio/Documents/ia_predict/data/capturas/2025-11-20/105001.jpg'
    
    if not os.path.exists(image_path):
        print(f"❌ Imagen no encontrada: {image_path}")
        print(f"Uso: python3 {sys.argv[0]} <ruta_a_imagen.jpg>")
        sys.exit(1)
    else:
        print(f"🔄 Procesando: {image_path}")
        
        # Extraer timestamp del nombre del archivo o ruta
        # Formato esperado: YYYY-MM-DD/HHMMSS.jpg o similar
        timestamp_str = None
        filename = os.path.basename(image_path)
        dirname = os.path.basename(os.path.dirname(image_path))
        
        # Intentar extraer fecha de la carpeta (YYYY-MM-DD)
        date_match = re.match(r'(\d{4})-(\d{2})-(\d{2})', dirname)
        if date_match:
            year, month, day = date_match.groups()
            
            # Intentar extraer hora del nombre del archivo (HHMMSS.jpg)
            time_match = re.match(r'(\d{2})(\d{2})(\d{2})\.jpg', filename)
            if time_match:
                hour, minute, second = time_match.groups()
                timestamp_str = f"{year}_{month}_{day}_{hour}:{minute}:{second}"
            else:
                # Intentar formato alternativo (HHMMSS sin extensión)
                time_match2 = re.match(r'(\d{6})', filename)
                if time_match2:
                    time_str = time_match2.group(1)
                    hour, minute, second = time_str[:2], time_str[2:4], time_str[4:6]
                    timestamp_str = f"{year}_{month}_{day}_{hour}:{minute}:{second}"
                else:
                    # Si no hay hora en el nombre, usar hora actual
                    now = datetime.now()
                    timestamp_str = f"{year}_{month}_{day}_{now.hour:02d}:{now.minute:02d}:{now.second:02d}"
        else:
            # Si no se puede extraer, usar timestamp actual
            now = datetime.now()
            timestamp_str = now.strftime("%Y_%m_%d_%H:%M:%S")
        
        # Extraer datos con colores
        extracted_data = extract_data_from_image(image_path)
        
        # Guardar en JSON con formato YYYY_MM_DD_HH:mm:ss.json
        output_dir = '/Users/almudenaclaudio/Documents/ia_predict/data'
        os.makedirs(output_dir, exist_ok=True)
        json_output_path = os.path.join(output_dir, f"{timestamp_str}.json")
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(extracted_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Datos extraídos y guardados en: {json_output_path}")
        print(f"   - Deals encontrados: {len(extracted_data.get('deals', []))}")
        print(f"   - Market data encontrado: {len(extracted_data.get('market_data', []))}")
        
        # Guardar también en CSV (sin colores para compatibilidad)
        csv_file_path = os.path.join(output_dir, f"{timestamp_str}.csv")
        with open(csv_file_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            # Escribir deals
            if extracted_data.get('deals'):
                writer.writerow(['Type', 'Deal ID', 'Date', 'Time', 'Instrument', 'Price', 'Qty', 'Aggressor', 'Paid/Given'])
                for deal in extracted_data['deals']:
                    writer.writerow([
                        'Deal',
                        deal.get('Deal ID', ''),
                        deal.get('Date', ''),
                        deal.get('Time', ''),
                        deal.get('Instrument', ''),
                        deal.get('Price', ''),
                        deal.get('Qty', ''),
                        deal.get('Aggressor', ''),
                        deal.get('Paid/Given', '')
                    ])
            
            # Escribir market data
            if extracted_data.get('market_data'):
                if not extracted_data.get('deals'):
                    writer.writerow(['Type', 'Product', 'Venue1', 'Qty1', 'Bid', 'Ask', 'Qty2', 'Venue2', 'Last'])
                for market in extracted_data['market_data']:
                    writer.writerow([
                        'Market',
                        market.get('Product', ''),
                        market.get('Venue1', ''),
                        market.get('Qty1', ''),
                        market.get('Bid', ''),
                        market.get('Ask', ''),
                        market.get('Qty2', ''),
                        market.get('Venue2', ''),
                        market.get('Last', '')
                    ])
        
        print(f"✅ Datos también guardados en CSV: {csv_file_path}")
        
        # Mostrar ejemplo de datos con colores
        if extracted_data.get('deals'):
            print("\n📊 Ejemplo de Deal con colores:")
            first_deal = extracted_data['deals'][0]
            print(json.dumps(first_deal, indent=2, ensure_ascii=False))
        
        if extracted_data.get('market_data'):
            print("\n📊 Ejemplo de Market Data con colores:")
            first_market = extracted_data['market_data'][0]
            print(json.dumps(first_market, indent=2, ensure_ascii=False))
