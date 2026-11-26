import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pandasgui import show

# Завантаження даних

df = pd.read_csv("./Data/Lab_08_Var_01.csv")

statistics = df.describe()

x = df[["x", "y"]]

# Створення моделі

model = KMeans(
    n_clusters=4,
    n_init=20,
    random_state=42
)

# Кластеризація

df["Cluster"] = model.fit_predict(x)

# Центроїди

centers = pd.DataFrame(
    model.cluster_centers_,
    columns=["x", "y"]
)

# Оцінка кластеризації

print("Inertia:", model.inertia_)
print("Silhouette Score:", silhouette_score(x, df["Cluster"]))

print("\nЦентроїди:")
print(centers)

# Початковий розподіл точок

plt.figure(figsize=(7, 7))

plt.scatter(df["x"], df["y"], s=15)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Початковий розподіл точок")
plt.axis("equal")
plt.grid(alpha=0.3)

# Результат кластеризації

plt.figure(figsize=(7, 7))

for cluster in range(model.n_clusters):

    points = df[df["Cluster"] == cluster]

    plt.scatter(
        points["x"],
        points["y"],
        s=15,
        label=f"Cluster {cluster}"
    )

plt.scatter(
    centers["x"],
    centers["y"],
    c="black",
    marker="X",
    s=150,
    label="Centroids"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("K-means clustering")
plt.axis("equal")
plt.legend()
plt.grid(alpha=0.3)

# Виведення таблиць

show(
    Dataset=df,
    Statistics=statistics,
    Centroids=centers,
    settings={"block": False}
)

plt.show()