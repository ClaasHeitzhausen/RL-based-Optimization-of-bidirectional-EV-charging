import matplotlib.pyplot as plt
import numpy as np

# ---- Example data (replace with your real values) ----
months = ["Aug","Sep","Oct","Nov","Dec","Jan","Feb","Mar","Apr","May","Jun","Jul"]

# 3 series (12 values each)
#series1 = [896.5, 417, 443, 519, -179.5, -781.5, 76.5, 176, 1290, 135, 110, 1110]

series1 = [
    -12.585679083888722,
    -68.29605123239779,
    -62.42890979514577,
    -49.00061746443551,
    -68.68803173290782,
    -45.338905927776246,
    -50.24724577075012,
    -76.25690462535688,
    -50.3327,
    -58.63993696674569,
    -67.69,
    -52.22370831642987
] #bfa 

 #charge only #


series11 =[-39.8, -56, -41, -57, -84, -42, -74, -29, -33, -42, -83, -25] #130

series111 = [-25.171358167777438,
-142.99256107880964,
-125.00859513489792,
-104.76607386647596,
-146.43534976199194,
-90.6778118555525,
-100.49449154150024,
-152.51380925071382,
-100.47815090961184,
-117.27987393349136,
-135.38611750961365,
-104.47209085521834] #bfa original


series2 =  [182.11764706,   0.60705881,  -3.68470588,  47.79529412,
        14.18823529,  18.16941176,  13.03058825,  30.38117646,
        45.88235293,  64.94117646,  27.14823529,  49.69411763] #bfa

   

series22= [ 69.24705882,  63.6       ,  61.83529411,  -7.98988235,
       -58.02352941,   9.64941177, -28.99058824,  85.69411765,
       97.2       ,  59.08235294,  14.32235293,  54.09882354] #130schnitt

series222= [110.564706, -77.482353, -70.517647, -27.162353, -98.376471, -50.058824, -45.705882, -74.870588, -32.821176, -16.236471, -59.783529, -24.855294] #bfa original

        

#[65.6470588235294, 59.71764705882352, 64.37647058823529, -3.3035294117647056, -60.56470588235294, 5.5058823529411764, -28.8, 97.41176470588235, 80, 71.15294117647059, 12.705882352941176, 64.37647058823529]

series4 =  [100, -3.35011765, -11.30823529, -15.50117647, -19.05882353,
         -8.38588235, -25.96235294,  11.85882353,  35.53411765,
         21.85411765,  24.35294118,  41.37882353] #bfa



series44=[44.32941178,  49.97647059,  21.85411765, -20.62588235,
        -72.84705882,  -4, -42.77647059,  51.24705882,
        74.96470588,  33.79764706, -15.24705882,  39.09176471] #130#bangbang

series444= [
    57.600000,
    -83.435294,
    -69.882353,
    -52.705882,
    -93.788235,
    -43.776471,
    -58.752941,
    -75.611765,
    -41.294118,
    -39.948235,
    -49,
    -27.783529
] #[57.6, -74.541176, -69.882353, -48.705882, -93.176471, -40.616471, -56.752941, -65.647059, -31.849412, -6.649412, -47.858824, -21.515294]


        
    

series3 = [239.0, 25.3, 31.2, 81.6, 59.0, 71.8, 68.5, 49.0, 76.6, 97.6, 84.4, 66.6] #bfa
 #milp

series33 = [93, 108, 116, 12, -48, 89, 19, 135, 102, 80, 27, 89] #130

series333= [160.0, -54.1, -39.8, 7.78, -43.8, 8.94, -1.9, -43.0, -4.18, 8.11, -46.6, -10.6] # bfa original


"""
[
    44.470588235294116,
    49.976470588235294,
    21.811764705882354,
    -20.32941176470588,
    -72.0,
    -12.705882352941176,
    -42.35294117647059,
    50.8235294117647,
    74.96470588235293,
    33.88235294117647,
    15.24705882352941,
    38.96470588235294
] 
"""
# -----------------------------------------------------


sum11, sum22, sum33, sum44 = map(np.sum, [series11, series22, series33, series44])
sum1, sum2, sum3, sum4 = map(np.sum, [series1, series2, series3, series4])
sum111, sum222, sum333, sum444 = map(np.sum, [series111, series222, series333, series444])

print(sum1)
print(sum2)
print(sum3)
print(sum4)


print(sum11)
print(sum22)
print(sum33)
print(sum44)

print(sum111)
print(sum222)
print("what")
print(sum333)
print(sum444)





x = np.arange(1)  # -> [0]
w = 0.22

fig, ax = plt.subplots(figsize=(4,6))

ax.axhline(sum3, linestyle="--", linewidth=2, label="MIQP", color="0.7")
ax.bar(x + w,     [sum2], width=w/2, label="RL", color="tab:blue")
ax.bar(x , [sum4], width=w/2, label="bangbang", color="0.5")
ax.bar(x - w, [sum1], width=w/2, label="charge only", color="0.3")

ax.axhline(0, color="black", linewidth=1) 


# sum1 als horizontale gestrichelte Linie


ax.set_xticks([])
ax.set_ylabel("EUR")
ax.legend()

plt.tight_layout()
plt.show()

x = np.arange(1)  # -> [0]
w = 0.22

fig, ax = plt.subplots(figsize=(4,6))

ax.axhline(sum33, linestyle="--", linewidth=2, label="MIQP", color="0.7")
ax.bar(x + 3*w,     [sum22], width=w/2, label="RL", color="tab:blue")
ax.bar(x + 2*w,     246 , width=w/2, label="RL-PV-G-H", color="lightskyblue")
ax.bar(x + w, [sum44], width=w/2, label="bangbang", color="0.5")
ax.bar(x ,    -141 , width=w/2, label="RL-PV", color="cornflowerblue")
ax.bar(x - w, [sum11], width=w/2, label="charge only", color="0.3")




ax.axhline(0, color="black", linewidth=1) 


# sum1 als horizontale gestrichelte Linie


ax.set_xticks([])
ax.set_ylabel("EUR")
ax.legend()

plt.tight_layout()
plt.show()

x = np.arange(1)  # -> [0]
w = 0.22

fig, ax = plt.subplots(figsize=(4,6))

ax.axhline(sum333, linestyle="--", linewidth=2, label="MIQP", color="0.7")
ax.bar(x + w,     [sum222], width=w/2, label="RL", color="tab:blue")
ax.bar(x , [sum444], width=w/2, label="bangbang", color="0.5")
ax.bar(x - w, [sum111], width=w/2, label="charge only", color="0.3")

#ax.bar(x, [sum1], width=w/2, label="bangbang", color="0.5", hatch="///")
#ax.bar(x + w, [sum1], width=w/2, label="RL", color="tab:blue", hatch="///")


ax.axhline(0, color="black", linewidth=1) 


# sum1 als horizontale gestrichelte Linie


ax.set_xticks([])
ax.set_ylabel("EUR")
ax.legend()

plt.tight_layout()
plt.show()

all_values = series1 + series2 + series3
y_min, y_max = min(all_values), max(all_values)

x = np.arange(len(months))

plt.figure(figsize=(10, 5))

# 3 points per month, different markers
plt.plot(x, series3, marker="o", linestyle="--", label="MIQP", markersize=4, color="0.7")
plt.plot(x, series2, marker="^", linestyle="-", label="RL", markersize=4, color="tab:blue")
plt.plot(x, series4, marker=".", linestyle="-", label="bangbang", markersize=4, color="0.5")
plt.plot(x, series1, marker="s", linestyle="-", label="charge only", markersize=4, color="0.3")


plt.xticks(x, months)
plt.ylabel("EUR")

# axis limits with small padding
padding = (y_max - y_min) * 0.05 if y_max != y_min else 1
plt.ylim(y_min - padding, y_max + padding)

plt.legend(fontsize=8, loc="best")
plt.tight_layout()
plt.show()

ax.set_xticks([])
ax.set_ylabel("EUR")
ax.legend()

plt.tight_layout()
plt.show()

all_values = series11 + series22 + series33
y_min, y_max = min(all_values), max(all_values)

x = np.arange(len(months))

plt.figure(figsize=(10, 5))

plt.plot(x, series33, marker="o", linestyle="--", label="MIQP", markersize=4, color="0.7")
plt.plot(x, series22, marker="^", linestyle="-", label="RL", markersize=4, color="tab:blue")
plt.plot(x, series44, marker=".", linestyle="-", label="bangbang", markersize=4, color="0.5")
plt.plot(x, series11, marker="s", linestyle="-", label="charge only", markersize=4, color="0.3")



plt.xticks(x, months)
plt.ylabel("EUR")

# axis limits with small padding
padding = (y_max - y_min) * 0.05 if y_max != y_min else 1
plt.ylim(y_min - padding, y_max + padding)

plt.legend(fontsize=8, loc="best")
plt.tight_layout()
plt.show()

ax.set_xticks([])
ax.set_ylabel("EUR")
ax.legend()

plt.tight_layout()
plt.show()

all_values = series111 + series222 + series333
y_min, y_max = min(all_values), max(all_values)

x = np.arange(len(months))

plt.figure(figsize=(10, 5))

plt.plot(x, series333, marker="o", linestyle="--", label="MIQP", markersize=4, color="0.7")
plt.plot(x, series222, marker="^", linestyle="-", label="RL", markersize=4, color="tab:blue")
plt.plot(x, series444, marker=".", linestyle="-", label="bangbang", markersize=4, color="0.5")
plt.plot(x, series111, marker="s", linestyle="-", label="charge only", markersize=4, color="0.3")

plt.xticks(x, months)
plt.ylabel("EUR")

# axis limits with small padding
padding = (y_max - y_min) * 0.05 if y_max != y_min else 1
plt.ylim(y_min - padding, y_max + padding)

plt.legend(fontsize=8, loc="best")
plt.tight_layout()
plt.show()