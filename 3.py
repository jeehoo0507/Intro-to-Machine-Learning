import pandas as pd

train_file_path = r'train.csv'
train_data = pd.read_csv(train_file_path)

print(train_data.columns)
y = train_data['SalePrice']

feature_names = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF', 'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
X = train_data[feature_names]

from sklearn.model_selection import train_test_split

print(X.shape)
print(y.shape)

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state = 1) #학습용(75%)과 검증용(25%) 데이터로 분할


from sklearn.tree import DecisionTreeRegressor
iowa_model = DecisionTreeRegressor(random_state = 1) #모델 객체 생성
iowa_model.fit(X, y) #모델 학습

val_predictions = iowa_model.predict(val_X)

print(iowa_model.predict(val_X.head()))
print(val_y.head().tolist())


from sklearn.metrics import mean_absolute_error
val_mae = mean_absolute_error(val_y, val_predictions)
print(val_mae)
