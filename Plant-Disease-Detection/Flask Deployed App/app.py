import os
import uuid
from flask import Flask, redirect, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError
import torchvision.transforms.functional as TF
import CNN
import numpy as np
import torch
import pandas as pd
import io
from PIL import ImageOps


disease_info = pd.read_csv('disease_info.csv' , encoding='cp1252')
supplement_info = pd.read_csv('supplement_info.csv',encoding='cp1252')

model = CNN.CNN(39)    
model.load_state_dict(torch.load("plant_disease_model_1_latest.pt"))
model.eval()

def prediction(image_path):
    # prediction accepts either a file path or a PIL Image
    if isinstance(image_path, str):
        image = Image.open(image_path).convert('RGB')
    elif isinstance(image_path, Image.Image):
        image = image_path.convert('RGB')
    else:
        # try to handle file-like objects
        try:
            image = Image.open(io.BytesIO(image_path)).convert('RGB')
        except Exception:
            raise ValueError('Unsupported image input for prediction')

    # try to detect leaf region and crop to it for better prediction
    leaf_img = _extract_leaf_region(image)

    leaf_img = leaf_img.resize((224, 224))
    input_data = TF.to_tensor(leaf_img)
    # ensure batch dimension
    input_data = input_data.view((-1, 3, 224, 224))
    output = model(input_data)
    output = output.detach().numpy()
    index = np.argmax(output)
    return index


def _extract_leaf_region(pil_img):
    """Return a cropped PIL Image focusing on the largest green region (leaf).
    If no green region is detected, return the original image.
    This uses a simple color-threshold heuristic in RGB space (no OpenCV dependency).
    """
    try:
        arr = np.array(pil_img.convert('RGB'))
    except Exception:
        return pil_img

    # split channels
    r = arr[:, :, 0].astype(int)
    g = arr[:, :, 1].astype(int)
    b = arr[:, :, 2].astype(int)

    # heuristic: green channel significantly higher than red and blue and above absolute threshold
    green_mask = (g > 90) & (g > r * 1.1) & (g > b * 1.1)

    # if very few green pixels, assume no leaf detected
    count = np.count_nonzero(green_mask)
    h, w = green_mask.shape
    if count < max(50, 0.001 * h * w):
        return pil_img

    ys, xs = np.where(green_mask)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()

    # add padding
    pad_y = int(0.05 * (y2 - y1 + 1))
    pad_x = int(0.05 * (x2 - x1 + 1))
    y1 = max(0, y1 - pad_y)
    x1 = max(0, x1 - pad_x)
    y2 = min(h - 1, y2 + pad_y)
    x2 = min(w - 1, x2 + pad_x)

    try:
        cropped = pil_img.crop((x1, y1, x2, y2))
        # If crop is too small, return original
        if cropped.size[0] < 20 or cropped.size[1] < 20:
            return pil_img
        return cropped
    except Exception:
        return pil_img


app = Flask(__name__)
# Directory to store uploaded images
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
# Ensure the upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home_page():
    return render_template('home.html')

@app.route('/contact')
def contact():
    return render_template('contact-us.html')

@app.route('/index')
def ai_engine_page():
    return render_template('index.html')

@app.route('/mobile-device')
def mobile_device_detected_page():
    return render_template('mobile-device.html')

@app.route('/submit', methods=['GET', 'POST'])
def submit():
    if request.method == 'POST':
        image = request.files['image']
        # sanitize filename and ensure we have a name
        raw_filename = image.filename if image and hasattr(image, 'filename') else ''
        filename = secure_filename(raw_filename)
        if not filename:
            # generate a fallback filename when client didn't send one
            filename = f"upload_{uuid.uuid4().hex}.jpg"
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        # Validate uploaded file is an image before saving
        try:
            # Ensure stream is at start
            image.stream.seek(0)
            img = Image.open(image.stream)
            img.verify()  # verify will raise if not an image
        except UnidentifiedImageError:
            # return a user-friendly page without crashing the server
            return render_template('submit.html', title="Invalid Image",
                                   desc="The uploaded file is not a valid image. Please upload a JPG/PNG image.",
                                   prevent="", image_url="", pred=-1, sname="", simage="", buy_link="#")
        except Exception as e:
            return render_template('submit.html', title="Invalid Image",
                                   desc=f"Could not process the uploaded file: {str(e)}",
                                   prevent="", image_url="", pred=-1, sname="", simage="", buy_link="#")

        # Reset stream and save to disk
        image.stream.seek(0)
        image.save(file_path)
        print(file_path)
        pred = prediction(file_path)
        title = disease_info['disease_name'][pred]
        description =disease_info['description'][pred]
        prevent = disease_info['Possible Steps'][pred]
        image_url = disease_info['image_url'][pred]
        supplement_name = supplement_info['supplement name'][pred]
        supplement_image_url = supplement_info['supplement image'][pred]
        supplement_buy_link = supplement_info['buy link'][pred]
        return render_template('submit.html' , title = title , desc = description , prevent = prevent , 
                               image_url = image_url , pred = pred ,sname = supplement_name , simage = supplement_image_url , buy_link = supplement_buy_link)

@app.route('/market', methods=['GET', 'POST'])
def market():
    return render_template('market.html', supplement_image = list(supplement_info['supplement image']),
                           supplement_name = list(supplement_info['supplement name']), disease = list(disease_info['disease_name']), buy = list(supplement_info['buy link']))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0',port=80)
