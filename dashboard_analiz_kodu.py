import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


data = pd.read_csv("dashboard_dataset.csv")


X = data[["Kullanim_Suresi_Dk", "Hata_Sayisi"]]
y = data["Memnuniyet_Puani"]


model = LinearRegression()
model.fit(X, y)


tahmin = model.predict([[12, 2]])
print("Tahmini Memnuniyet:", tahmin)


plt.scatter(data["Hata_Sayisi"], data["Memnuniyet_Puani"])
plt.title("Hata Sayısı ve Memnuniyet")
plt.xlabel("Hata Sayısı")
plt.ylabel("Memnuniyet")
plt.show()
