from flask import Flask,render_template,request
import pickle
import numpy as np
from skimage.feature import hog
import cv2
import os

app=Flask(__name__)
svc = pickle.load(open('svc.pkl','rb'))
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route("/")
def home():
    return render_template('index.html',prediction=None)

@app.route("/submit",methods=['POST','GET'])
def helper():
    if request.method=='POST':
        file=request.files['image']
        if file:
            # Get full file path
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            
            # Save the file
            file.save(file_path)
            
        print("image",file_path)
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64, 64))
        hog_features = hog(img, orientations=9, pixels_per_cell=(18, 18), cells_per_block=(2, 2))
        hog_features = np.array(hog_features).reshape(1, -1)
        prediction = svc.predict(hog_features)[0]
        print("prediction",prediction)
        return render_template("index.html", prediction=prediction)

if __name__=='__main__':
    app.run(debug=True)