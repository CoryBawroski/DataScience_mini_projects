import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from flask import Flask,request,render_template

app = Flask(__name__)

with open('../Analysis/zip_dict.json','r') as f:
    zip_dict = json.load(f)

model = joblib.load('../Analysis/model.pkl')
LOWQ = -145096.10
HIGHQ = 137492.64

@app.route('/',methods=['GET','POST'])
def home():
    return render_template('index.html')

@app.route('/getdata',methods=['POST'])
def get_data():
    if request.method == 'POST':
        # Get the form data as Python ImmutableDict datatype 
        data = request.form

        bedrooms = int(data['userBedrooms']),
        bathrooms = float(data['userBathrooms']),
        sqftliving = int(data['userSqftliving']),
        sqftlot = int(data['userSqftlot']),
        floors = int(data['userFloors']),
        waterfront = 1 if len(data.getlist('iswaterfront')) > 0 else 0,
        condition = int(data['condition']),
        basement = 1 if len(data.getlist('hasbasement')) > 0 else 0,
        zipcode = data['userZipcode']

        zip_code_cat = zip_dict[zipcode]

        myl = np.array([[*bedrooms,*bathrooms,*sqftliving,*sqftlot,*floors,*waterfront,*condition,*basement,zip_code_cat]])
        price = model.predict(myl)
        
        lowprice = price + LOWQ
        highprice = price + HIGHQ
        price_data = {
            'lowprice':round(*lowprice,2),
            'price':round(*price,2),
            'highprice':round(*highprice,2)
        }

        return render_template('results.html',data=price_data)

if __name__ == '__main__':
    app.run()