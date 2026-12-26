import numpy as np
import matplotlib.pyplot as plt

import Pandas as pd
from matplotlib.ticker import PercentFormatter
from narwhals import Array



from sklearn.datasets import load_iris
#
# dict  = {}
#
# nums = [2, 6, 11, 15,7]
# target = 9
#
# for i in range(0, len(nums)):
#     if(target - nums[i] in dict.keys()):
#         print(dict[target - nums[i]][1],i)
#     else:
#         dict[nums[i]] = (target - nums[i],i)



arr = np.array([10, 20, 30, 40])

# print(arr.ndim)
# print(arr.shape)
# print(arr.size)
# print(arr.dtype)

# Массив из нулей
a = np.zeros((3, 4))

# Массив из единиц
b = np.ones((3, 4))
# Массив, заполненный числом 7
c = np.full((3, 4),7)
# Последовательность чисел
d = np.arange(0,10,2)

# 5 равномерно распределённых значений
e = np.linspace(0, 10, 5)


# Единичная матрица
# f = np.eye(5)
#
# rng = np.random.default_rng(42)
#
# Y = rng.integers(0,10,size = (3,4))
#
# X = np.array([
#     [10, 20, 30, 40],
#     [50, 60, 70, 80],
#     [90, 100, 110, 120]
# ])
#
# ar = np.arange(0,12)
# ar1 = np.reshape(ar,(3,4))
#
#
#
# X = np.array([
#     [25, 60000, 3, 10000],
#     [32, 85000, 5, 25000],
#     [41, 120000, 8, 50000],
#     [19, 35000, 1, 5000],
#     [52, 150000, 20, 70000],
#     [28, 75000, 4, 15000]
# ])





# print(f"Среднее - {np.mean(X,axis = 0)}")
# print(f"Мин - {np.min(X,axis = 0)}")
# print(f"Max - {np.max(X,axis = 0)}")
# print(X[(X[:,0] > 30) & (X[:,1] > 80000)])
# print(X[:,-1]/X[:,1])
# print(np.where((X[:,-1]/X[:,1]) > 0.3))
#
# print(np.column_stack((X,X[:,-1]/X[:,1])))
#
#
# def standardize(X: np.ndarray) -> np.ndarray:
#     return (X - X.mean(axis = 0))/np.std(X,axis = 0)



# X = np.array([10, 20, 30, 40, 50])
# y = np.array([25, 45, 65, 85, 105])
# weights = np.array([0.5, 1, 1.5, 2, 2.5, 3])
# biases = np.array([0, 1, 2, 3, 4, 5, 6])
#
# predict_y = (
#     weights.reshape(-1, 1, 1)
#     * X.reshape(1, 1, -1)
#     + biases.reshape(1, -1, 1)
# )
#
# MSE = ((y - predict_y)**2).mean(axis = 2)
# index = MSE.argmin()
#
# row, col = np.unravel_index(index,MSE.shape)
# print(weights[row])
# print(biases[col])


#Реализуем упрощённую рекомендательную систему для игр.

# users = np.array([
#     [10, 20, 5, 0],
#     [100, 200, 50, 0],
#     [5, 0, 30, 10],
#     [12, 18, 6, 1],
#     [0, 5, 10, 50]
# ])
#
# target = np.array([8, 16, 4, 0])
#
#
# cos = np.dot(users, target)/(np.linalg.norm(users,ord =2) * np.linalg.norm(target,ord =2))
# print(cos.max())
#
# #Поиск ближайших соседей
#
# X = np.array([
#     [1, 2],
#     [2, 3],
#     [3, 1],
#     [8, 9],
#     [9, 8],
#     [10, 10]
# ])
#
# y = np.array([0, 0, 0, 1, 1, 1])
#
# new_client = np.array([3, 4])
#
# evclid_dst =  np.sqrt(((X - new_client)**2).sum(axis=1))
#
# index = evclid_dst.argsort()
# y = y[index][:3]
# # print(np.bincount(y).argmax())
#
#
#
# #Линейная модель с несколькими признаками
#
# X = np.array([
#     [10, 1],
#     [20, 2],
#     [15, 3],
#     [30, 4],
#     [25, 2]
# ])
#
# y = np.array([28, 51, 44, 77, 61])
#
# weights = np.array([
#     [1, 2],
#     [2, 3],
#     [3, 4],
#     [2, 5]
# ])
#
# biases = np.array([0, 2, 5, 10])
#
# predictions = weights @ X.T
#
# predict_y = (
#     predictions.reshape(4, 1, 5)
#     + biases.reshape(1, 4, 1)
# )
#
# mse = ((y - predict_y) ** 2).mean(axis=2)
#
# index = mse.argmin()
#
# row, col = np.unravel_index(index, mse.shape)
#
# # print("Weights:", weights[row])
# # print("Bias:", biases[col])
# # print("MSE:", mse[row, col])

# df = pd.read_csv("clients.csv")
# df["annual_salary"] = df["salary"] * 12
# print(df)

# df = pd.DataFrame({
#     "name": ["Ivan", "Anna", "Max", "Olga", "Oleg"],
#     "age": [25, np.nan, 41, 28, 35],
#     "salary": [60000, 85000, np.nan, 75000, 90000],
#     "city": ["Moscow", "Kazan", None, "Moscow", "Kazan"],
#     "has_credit": [1, 0, 1, 0, 1]
# })
#
# print(df["salary"].shape)
#
# df["age"] = df["age"].fillna(df["age"].mean())


#Задание №1. Исследование датасета

df = pd.read_csv('bank_clients.csv')
# print(df.shape, df.dtypes,df.describe())
# print(df.isna().sum(),df.isna().mean() * 100)
# print(df.duplicated().sum())
# print(df.sort_values(by=["salary"],ascending=False).head())
# print(df[(df["age"]>30) & (df["monthly_payment"] > 25000) ])
# print(df.groupby("city")["salary"].mean())
# print(df.groupby('city')["default"].mean()*100)
#
#
# #Задание №2. Очистка данных
#
# def clean_data(df: pd.DataFrame) -> pd.DataFrame:
#     copy_df= df.copy()
#     copy_df.drop_duplicates(inplace=True)
#     copy_df["age"] = copy_df["age"].fillna(copy_df["age"].median())
#     copy_df["salary"] = copy_df["salary"].fillna(copy_df["salary"].median())
#     copy_df["city"] = copy_df["city"].fillna(copy_df["city"].mode().iloc[0])
#     copy_df = copy_df.reset_index(drop=True)
#     return copy_df
#
#
# #Задание №3. Feature Engineering и подготовка к ML
#
# df["payment_ratio"] = df["monthly_payment"]/df['salary']
#
# payment_ratio  = df["payment_ratio"]
#
# risk_group = pd.cut(
#     payment_ratio,
#     bins=[0,20,40,100],
#     labels=["low","medium","high"]
# )
# df["risk_group"] = risk_group
# df = pd.get_dummies(
#     df,
#     columns =["city","risk_group"],
#     dtype = int
# )
# df.drop(columns=['client_id'])
#
# y = df["default"].to_numpy()
# x = df.drop(columns=["default"]).to_numpy()
#
# print(y.shape, x.shape)
#
# df.to_csv('bank_clients_clean.csv', index=False)





# fig, ax = plt.subplots()
# ax.plot([1,2,3],[10,20,30])
# plt.show()

#X = np.array([10, 20, 30, 40,50])
#
# y = 2 * X + 5
#
# fig, ax = plt.subplots(figsize=(8,5))
#
# ax.plot(X, y,color='blue', linewidth=2, marker='o', label="Линейная  модель")
# ax.set_title("Линейнеая регрессия")
# ax.set_xlabel("Признак X")
# ax.set_ylabel("Предсказание Y")
# ax.grid(True)
# ax.legend()
#
# plt.show()


# fig, ax = plt.subplots()
#
# ax.plot(X, 2 * X + 5, label="Модель 1")
# ax.plot(X, 1.5 * X + 5, label="Модель 2")
# ax.plot(X, 2 * X + 15, label="Модель 3")
#
# ax.legend()
# ax.grid(True)
#
# plt.show()
# fig, ax = plt.subplots(figsize=(8, 5))

# ax.scatter(
#     df["salary"],
#     df["monthly_payment"],
#     color="blue",
#     s=60,
#     alpha=0.7
# )
#
# ax.set_xlabel("Зарплата")
# ax.set_ylabel("Ежемесячный платёж")
# ax.set_title("Зависимость платежа от зарплаты")
#
# ax.grid(True)
#
# plt.show()

# normal = df[df["default"] == 0]
# defaulted = df[df["default"] == 1]
#
# ax.scatter(normal["salary"]/1000,normal["monthly_payment"],label="Без дефолта",color="teal")
#
# ax.scatter(
#     defaulted["salary"] / 1000,
#     defaulted["monthly_payment"],
#     label="Дефолт",
#     color="red",
#     marker="^"
# )
#
# ax.axhline(0.2, linestyle="--", color="gray")
# ax.axhline(0.4, linestyle="--", color="gray")
#
# ax.yaxis.set_major_formatter(
#    PercentFormatter(xmax=1)
# )
#
# ax.legend()
#
# plt.show()


# ax.hist(
#     df["salary"],
#     bins=2,
#     color="teal",
#     edgecolor="black"
# )
#
# ax.set_xlabel("Зарплата")
# ax.set_ylabel("Количество клиентов")
# ax.set_title("Распределение зарплат")
#
# plt.show()

# ax.boxplot(df["salary"])
#
# ax.set_title("Распределение зарплат")
# ax.set_ylabel("Зарплата")
#
# plt.show()

# columns = [
#     "age",
#     "experience",
#     "salary",
#     "monthly_payment"
# ]
#
# corr = df[columns].corr()
#
# print(corr)
#
# image = ax.imshow(
#     corr,
#     cmap="RdBu",
#     vmin=-1,
#     vmax=1
# )
#
# ax.set_xticks(
#     range(len(columns)),
#     columns,
#     rotation=45
# )
#
# ax.set_yticks(
#     range(len(columns)),
#     columns
# )
#
# fig.colorbar(image)
#
# plt.show()

#
# group_df = df.groupby("city")["client_id"]
# print(df.groupby("city")['default'].mean()*100)
# print(group_df.count())
#
# fig, ax = plt.subplots()
# ax.bar(group_df["city"],group_df[""], width=0.5, color='blue')
#
# plt.show()


# X = np.array([
#     10, 15, 20, 25, 30,
#     35, 40, 45, 50
# ])
#
#
# def mean(X: np.ndarray) -> float:
#     if(len(X) !=0):
#         return X.sum() / len(X)
#     else:
#         return 0
#
#
#
# def variance(X: np.ndarray, ddof=0) -> float:
#     if(len(X) !=0):
#         if(ddof==0):
#             return ((X - mean(X))**2).sum()/len(X)
#         else:
#             return ((X - mean(X)) ** 2).sum() / (len(X) -1)
#     else:
#         return 0
#
#
# def standard_deviation(X: np.ndarray, ddof=0) -> float:
#     return np.sqrt(variance(X, ddof))
#
#
# def median(X: np.ndarray) -> float:
#     if(len(X)%2==0):
#         return (X[len(X)//2] + X[len(X)//2 - 1])/2
#     else:
#         return X[len(X)//2]
#
#
# print(X.mean(), median(X), "\n")
# print(X.var(), variance(X),'\n')
# print(X.std(), standard_deviation(X),"\n")
# print(median(X), np.median(X), "\n")
#
#
# df = pd.DataFrame({
#     "age": [
#         25, 32, 41, 19, 52,
#         28, 35, 29, 45, 38,
#         23, 31, 40, 27, 36
#     ],
#     "salary": [
#         60000, 85000, 120000,
#         35000, 150000, 75000,
#         95000, 65000, 110000,
#         100000, 45000, 80000,
#         900000, 70000, 92000
#     ]
# })
#
# print(df['salary'].mean(),df['salary'].median())
# print(df["salary"].var(ddof=0),df["salary"].std(ddof=0),"\n")
# q1,q3 = df['salary'].quantile([0.25,0.75])
# iqr = q3 - q1
# lower = q1 - 1.5 * iqr
# upper = q3 + 1.5 * iqr
# salary = df["salary"]
# outliers = salary[(salary > upper) | (salary < lower)]
# print(outliers)
#
# df_copy = df.copy()[df["salary"] != outliers.iloc[0]]
# print(df_copy)
# print(df_copy['salary'].mean(),df_copy['salary'].median())
# print(df_copy["salary"].var(ddof=0),df_copy["salary"].std(ddof=0),"\n")
#
#
#
# money = np.array([10,30,100,500])
# procent = np.array([0.5,0.3,0.15,0.05])
#
#
# E = ((money * procent).sum())/len(money)
# E = (money @ procent)/len(money)
# print(E)
# rng = np.random.default_rng(42)
#
# res = rng.choice(
#     money,
#     100000,
#     p=procent
# )
# print(res.mean(),"\n")
# print(money.mean())
#
#
# nums = [1, 2, 3,1]
#
#
# def func(nums: list[int]):
#     for i, num in enumerate(nums):
#         if(nums.index(num) != i):
#             return True
#     return False
#
# print(func(nums))


# a = np.array([1, 2, 3, 4, 5])
# b = np.array([2, 1, 4, 3, 5])
#
# def covariance(
#     x: np.ndarray,
#     y: np.ndarray
# ) -> float:
#     return ((x - x.mean())*(y - y.mean())).mean()
#
#
# def correlation(
#     x: np.ndarray,
#     y: np.ndarray
# ) -> float:
#     return covariance(x, y) /(x.std() * y.std())
#
# print(covariance(a, b))
# print(np.cov(a, b,ddof=0))
#
#
# print(correlation(a, b))
# print(np.corrcoef(a, b))
#
# b = b * -10
#
# print(covariance(a, b))
# print(np.cov(a, b,ddof=0))
#
#
# print(correlation(a, b))
# print(np.corrcoef(a, b))
#
#
#
#
# def is_anagram(s: str, t: str) -> bool:
#     letters = {}
#     if(len(s) != len(t)):
#         return False
#     for i in range(len(s)):
#         if(s[i] not in letters):
#             letters[s[i]] = [1,0]
#         else:
#             letters[s[i]][0] += 1
#
#         if (t[i] not in letters):
#             letters[t[i]] = [0, 1]
#         else:
#             letters[t[i]][1] += 1
#
#
#     for v in letters.values():
#         if(v[0] != v[1]):
#             return False
#
#     return True
#
# s = "anagram"
# t = "nagaram"
# print(is_anagram(s, t))
# from sklearn.model_selection import train_test_split
# iris = load_iris()
# from sklearn.neighbors import KNeighborsClassifier
#
# X = iris.data
# y = iris.target
# #
# # print(iris.feature_names)
# # print(X.shape)
# # print(y.shape)
# df = pd.DataFrame(
#     X,
#     columns=iris.feature_names
# )
#
# df["target"] = y
#
# # print(df.head())
# # print(df.describe())
# # print(df.isna().sum())
# # print(df["target"].value_counts())
#
#
# X_dev, X_test, y_dev, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
#
# X_train, X_val, y_train, y_val = train_test_split(
#     X_dev,
#     y_dev,
#     test_size=0.25,
#     random_state=42,
#     stratify=y_dev
# )
#
# model = KNeighborsClassifier(n_neighbors=5)
# model.fit(X_train, y_train)
#
# predictions = model.predict(X_val)
# print(predictions)
#
#
# result = pd.DataFrame({
#     "actual": y_val,
#     "predicted": predictions,
#     "correct": y_val == predictions
#
# }
# )
#
# print(result)
# from sklearn.metrics import accuracy_score
#
# accuracy = accuracy_score(y_val, predictions)
#
#
# new_flower = np.array([
#     [5.9, 3.2, 4.8, 1.8]
# ])
#
# prediction = model.predict(new_flower)
#
# #print(iris.target_names[prediction])
# from sklearn.preprocessing import StandardScaler
# scaler = StandardScaler()
#
# scaler.fit(X_train)
#
# X_train_scaled = scaler.transform(X_train)
#
# X_val_scaled = scaler.transform(X_val)
#
# from sklearn.pipeline import make_pipeline
#
#
# model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
#
#
# ks = [1, 3, 5, 7, 9, 15, 25, 65]
#
# train_scores = []
# val_scores = []
#
# for k in ks:
#
#     model = make_pipeline(
#         StandardScaler(),
#         KNeighborsClassifier(n_neighbors=k)
#     )
#
#     model.fit(X_train, y_train)
#
#     train_acc = model.score(X_train, y_train)
#     val_acc = model.score(X_val, y_val)
#
#     train_scores.append(train_acc)
#     val_scores.append(val_acc)
#
# #    print(k, train_acc, val_acc)
#
# final_model = make_pipeline(
#     StandardScaler(),
#     KNeighborsClassifier(n_neighbors=7)
# )
#
# final_model.fit(X_dev, y_dev)
#
# test_predictions = final_model.predict(X_test)
#
# accuracy = (test_predictions == y_test).mean()
#
# #print(f"Test accuracy: {accuracy:.2%}")
#
#
# flower = X_val[27:28]
#
# model = make_pipeline(StandardScaler(), KNeighborsClassifier(
#     n_neighbors=5,
# ))
#
# model.fit(X_train, y_train)
# predictions = model.predict(flower)
# correct_type = y_val[27]
# print(prediction,correct_type,'\n')
#
# flower_standart = (flower - flower.mean())/flower.std()
# print(flower_standart,'\n')
#
# dist = np.linalg.norm(flower - X_val, axis=1)
# dist1 = np.sqrt(((flower- X_val)**2).sum(axis=1))
#
# dist = np.sort(dist)[:5]
# classes = iris.target_names[y_val[dist.argsort()]]
# print(dist,classes)
#
# res = np.bincount(y_val[dist.argsort()])
# print(iris.target_names[res.argmax()])
#
#
#
# X_train_modified = X_train.copy()
# X_val_modified = X_val.copy()
#
# X_train_modified[:, 0] *= 10
# X_val_modified[:,0]*=10
#
# modelA =  KNeighborsClassifier(n_neighbors=5)
# modelB = KNeighborsClassifier(n_neighbors=5)
# modelC = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
# modelD = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
#
# modelA.fit(X_train, y_train)
# modelB.fit(X_train_modified, y_train)
# modelC.fit(X_train, y_train)
# modelD.fit(X_train_modified, y_train)
#
# predictionA = modelA.predict(X_val_modified)
# predictionB = modelB.predict(X_val_modified)
# predictionC = modelC.predict(X_val_modified)
# predictionD = modelD.predict(X_val_modified)
#
# print(modelA.score(X_val_modified, y_val))
# print(modelB.score(X_val_modified, y_val))
# print(modelC.score(X_val_modified, y_val))
# print(modelD.score(X_val_modified, y_val))
#
#
# print(predictionA)
# print(predictionB)
# print(predictionC)
# print(predictionD)
# print(len(predictionA[predictionA != predictionB]))
# print(len(predictionC[predictionC != predictionD]), "\n\n\n")
#
#
# from sklearn.datasets import load_wine
#
# wine = load_wine()
#
# X = wine.data
# y = wine.target
#
#
# print(X.shape)
# print(y.shape)
#
# df = pd.DataFrame(
#     X,
#     columns=wine.feature_names,
# )
# df["target"] = y
#
# print(df.isna().sum())
# print(df.describe())
# print(df["target"].value_counts())
#
#
# X_dev, X_test, y_dev, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )
#
# X_train, X_val, y_train, y_val = train_test_split(
#     X_dev,
#     y_dev,
#     test_size=0.25,
#     random_state=42,
#     stratify=y_dev
#
# )
#
#
# ks = range(1,51)
# accuracies_train = []
# accuracies_valid = []
# for k in ks:
#     model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
#     model.fit(X_train, y_train)
#     model.score(X_train, y_train)
#     accuracies_train.append( model.score(X_train, y_train))
#     accuracies_valid.append(model.score(X_val, y_val))
#
# print(accuracies_train)
# print(accuracies_valid)
#
# best_k = ks[np.argmax(accuracies_valid)]
#
#
#
# final_model = make_pipeline(
#     StandardScaler(),
#     KNeighborsClassifier(n_neighbors=best_k),
# )
#
# final_model.fit(X_dev, y_dev)
# predict = final_model.predict(X_test)
# print(predict)
# print(final_model.score(X_test, y_test))
#
#
#
#
# def majority_element(nums: list[int]) -> int:
#     counts = {}
#     for num in nums:
#         if num not in counts:
#             counts[num] = 1
#         else:
#             counts[num] += 1
#     return max(counts, key=counts.get)
# print(majority_element([3, 2, 3]))





dist = np.array([8, 2, 7, 1, 5])
print(np.sort(dist))
print(dist.argsort())

print(dist.argsort())






