from flask import Flask,render_template,request
import pickle
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import re
import nltk
nltk.download('stopwords')

app=Flask(__name__)
pipeline = pickle.load(open('pipeline.pkl','rb'))
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def process_review(review):
    tokens = word_tokenize(review)  # Tokenize
    filtered_tokens = [word for word in tokens if word.isalnum() and word.lower() not in stop_words] 
    lemmatized_tokens = [lemmatizer.lemmatize(word.lower()) for word in filtered_tokens] 
    return " ".join(lemmatized_tokens)

@app.route("/")
def home():
    return render_template('index.html',prediction=None)

@app.route("/submit",methods=['POST','GET'])
def helper():
    if request.method=='POST':
        text=request.form['text']
        test=process_review(text)
        pred=pipeline.predict([test])[0]
        if pred==0:
            res='Negative Sentiment'
        else:
            res='Postive Sentiment'
        print(res)
        return render_template("index.html", prediction=res)

if __name__=='__main__':
    app.run(debug=True)