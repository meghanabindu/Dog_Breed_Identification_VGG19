import os
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

# 1. Load the model you saved
model = load_model('dogbreed.h5')

# 2. The 20 breeds in the exact order used during your training
classes = ['affenpinscher', 'beagle', 'appenzeller', 'basset', 'bluetick', 
           'boxer', 'cairn', 'doberman', 'german_shepherd', 'golden_retriever', 
           'kelpie', 'komondor', 'leonberg', 'mexican_hairless', 'pug', 
           'redbone', 'shih-tzu', 'toy_poodle', 'vizsla', 'whippet']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    if request.method == 'POST':
        f = request.files['file']
        basepath = os.path.dirname(__file__)
        
        # Ensure the uploads folder is used
        file_path = os.path.join(basepath, 'uploads', f.filename)
        f.save(file_path)

        # Preprocessing the image to match our model's training
        img = image.load_img(file_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = x / 255.0 

        # Making the prediction
        preds = model.predict(x)
        result = classes[np.argmax(preds)]
        
        return render_template('output.html', prediction=result)
    return None

if __name__ == '__main__':
    app.run(debug=True)