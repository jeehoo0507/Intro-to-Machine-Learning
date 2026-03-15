import pandas as pd

train_file_path = r'train.csv'
train_data = pd.read_csv(train_file_path)

print(train_data.head()) #상위 5개의 데이터 출력
print(train_data.info()) #데이터의 정보 출력
print(train_data.describe()) #데이터의 통계 정보 출력

max_price = train_data['SalePrice'].max()
print(f"Max Price: {max_price}")

min_price = train_data['SalePrice'].min()
print(f"Min Price: {min_price}")

mean_price = round(train_data['SalePrice'].mean(), 3)
print(f"Mean Price: {mean_price}")

train_data['HouseAge'] = 2026 - train_data['YearBuilt']
print(train_data[['YearBuilt', 'HouseAge']].head())

print(f"Max House Age: {train_data['HouseAge'].max()}")