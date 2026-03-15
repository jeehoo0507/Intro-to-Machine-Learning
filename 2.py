import pandas as pd

train_file_path = r'train.csv'
train_data = pd.read_csv(train_file_path)

print(train_data.columns)
y = train_data['SalePrice']

feature_names = ['LotArea','YearBuilt','1stFlrSF','2ndFlrSF','FullBath', 'BedroomAbvGr' ,'TotRmsAbvGrd']
X = train_data[feature_names]

from sklearn.tree import DecisionTreeRegressor
iowa_model = DecisionTreeRegressor(random_state = 1) #모델 객체 생성
iowa_model.fit(X, y) #모델 학습

predictions = iowa_model.predict(X)
print(predictions)

print("Predictions for the following 5 houses:")
print(iowa_model.predict(X.head())) #상위 5개의 예측값 출력
 
print("\nActual values for the same houses:")
print(y.head().tolist()) #실제값을 리스트로 변환하여 출력