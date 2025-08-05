from flask import Flask,render_template,request
import pickle
import numpy as np

app=Flask(__name__)
rfc = pickle.load(open('rfc.pkl','rb'))
@app.route("/")
def home():
    return render_template('index.html',prediction=None)

@app.route("/submit",methods=['POST','GET'])
def helper():
    if request.method=='POST':
        gender=request.form['gender']
        sc=request.form['SeniorCitizen']
        Partner=request.form['Partner']
        Dependents=request.form['Dependents']
        tenure=request.form['tenure']
        PhoneService=request.form['PhoneService']
        MultipleLines=request.form['MultipleLines']
        InternetService=request.form['InternetService']
        OnlineSecurity=request.form['OnlineSecurity']
        OnlineBackup=request.form['OnlineBackup']
        DeviceProtection=request.form['DeviceProtection']
        TechSupport=request.form['TechSupport']
        StreamingTV=request.form['StreamingTV']
        StreamingMovies=request.form['StreamingMovies']
        Contract=request.form['Contract']
        PaymentMethod=request.form['PaymentMethod']
        MonthlyCharges=request.form['MonthlyCharges']
        TotalCharges=request.form['TotalCharges']
        PaperlessBilling=request.form['PaperlessBilling']
        input_data = np.array([[
            gender, sc, Partner, Dependents, tenure, PhoneService, 
            MonthlyCharges, TotalCharges, PaperlessBilling, 
            InternetService, Contract,MultipleLines,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,PaymentMethod
        ]])
        print("input data",input_data)
        prediction = rfc.predict(input_data)
        if prediction==1:
            res='Going to Churned'
        else:
            res='Not Going to Churned'
        return render_template("index.html", prediction=res)


if __name__=='__main__':
    app.run(debug=True)