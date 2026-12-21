import csv
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/results.csv")))

labels = []
values = []
for r in rows:
    labels.append(r["version"] + " (" + r["flags"] + ")")
    values.append(float(r["gops"]))

print(len(rows))
print(rows[0])
print(labels)
print(values)




plt.figure(figsize=(10, 6))
plt.bar(labels, values)
plt.yscale("log")
plt.ylabel("GOPS (Giga Operations per Second, log scale)")
plt.title("Matrix Multiplication Performance at n=1024")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

for i in range(len(values)):
    plt.text(i, values[i], f"{values[i]:.2f}", ha="center", va="bottom")

plt.savefig("results/chart.png")