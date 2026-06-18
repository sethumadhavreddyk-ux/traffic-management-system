import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

roads = ["North", "South", "East", "West"]

vehicle_count = np.random.randint(20, 200, 4)
average_speed = np.random.randint(10, 60, 4)
waiting_time = np.random.randint(5, 120, 4)
emergency_vehicle = np.random.randint(0, 2, 4)

df = pd.DataFrame({
    "Road": roads,
    "Vehicle_Count": vehicle_count,
    "Average_Speed": average_speed,
    "Waiting_Time": waiting_time,
    "Emergency_Vehicle": emergency_vehicle
})

features = df[[
    "Vehicle_Count",
    "Average_Speed",
    "Waiting_Time"
]]

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Traffic_Level"] = kmeans.fit_predict(
    scaled_features
)

green_time = []

for _, row in df.iterrows():

    score = (
        row["Vehicle_Count"] * 0.5 +
        row["Waiting_Time"] * 0.4 -
        row["Average_Speed"] * 0.2
    )

    if row["Emergency_Vehicle"] == 1:
        signal = 120

    elif score > 120:
        signal = 90

    elif score > 80:
        signal = 60

    else:
        signal = 30

    green_time.append(signal)

df["Green_Signal_Time"] = green_time

priority_road = df.loc[
    df["Green_Signal_Time"].idxmax()
]

total_vehicles = df["Vehicle_Count"].sum()

average_waiting = df["Waiting_Time"].mean()

congestion_index = (
    df["Vehicle_Count"].sum() /
    df["Average_Speed"].sum()
)

print("\nSMART TRAFFIC MANAGEMENT SYSTEM\n")

print(df)

print("\nTRAFFIC ANALYTICS\n")

print(
    "Total Vehicles:",
    total_vehicles
)

print(
    "Average Waiting Time:",
    round(average_waiting, 2),
    "seconds"
)

print(
    "Congestion Index:",
    round(congestion_index, 2)
)

print("\nPRIORITY ROAD")

print(
    priority_road["Road"]
)

print(
    "Allocated Green Time:",
    priority_road["Green_Signal_Time"],
    "seconds"
)

if priority_road["Emergency_Vehicle"] == 1:
    print(
        "Emergency Vehicle Detected"
    )

print("\nSIGNAL PLAN")

for _, row in df.iterrows():

    print(
        row["Road"],
        "->",
        row["Green_Signal_Time"],
        "seconds"
    )