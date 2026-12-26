from flask import Flask, render_template, request, redirect, url_for
from PIL import Image
import io
import base64

app = Flask(__name__)

def encrypt_image(image):
    # Lógica simple de cifrado: invertir colores (RGB -> 255-RGB)
    img = image.convert('RGB')
    width, height = img.size
    new_img = Image.new("RGB", (width, height))
    
    for y in range(height):
        for x in range(width):
            r, g, b = img.getpixel((x, y))
            # Cifrado básico: invertir valores de color
            new_r, new_g, new_b = 255 - r, 255 - g, 255 - b
            new_img.putpixel((x, y), (new_r, new_g, new_b))
            
    return new_img

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files['file']
        if file.filename == '':
            return redirect(url_for('index'))
            
        image = Image.open(io.BytesIO(file.read()))
        
        # Procesar la imagen cifrada
        encrypted_image = encrypt_image(image)
        
        # Guardar en buffer como JPEG
        output_buffer = io.BytesIO()
        encrypted_image.save(output_buffer, format='JPEG')
        output_buffer.seek(0)
        
        # CORRECCIÓN: Codificar los bytes a Base64 en formato string para el HTML
        image_data_encoded = base64.b64encode(output_buffer.getvalue()).decode('utf-8')
        
        return render_template('index.html', 
                               image_data=image_data_encoded,
                               message="Imagen cifrada exitosamente.")
    
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)