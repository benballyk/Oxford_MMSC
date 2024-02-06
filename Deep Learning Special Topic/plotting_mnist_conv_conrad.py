import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the Excel file
file_path = r"C:\Users\benba\OneDrive\Desktop\Oxford\MMSC\Deep Learning\Special topic research\Average Convo MINST Data 10 Runs.xlsx"

# Read each sheet into a separate DataFrame
# Assuming the Excel file has sheets named 'Sheet1', 'Sheet2', etc.
df1 = pd.read_excel(file_path, sheet_name='Training_Loss')
df2 = pd.read_excel(file_path, sheet_name='Testing_Loss')
df3 = pd.read_excel(file_path, sheet_name='Accuracy')

colorset = ['cyan','red','green','yellow','black']

df1.columns = ['Epoch','SGD','Polyak Momentum', 'Nesterov Momentum','Adam','Conrad']
df2.columns = ['Epoch','SGD','Polyak Momentum', 'Nesterov Momentum','Adam','Conrad']
df3.columns = ['Epoch','SGD','Polyak Momentum', 'Nesterov Momentum','Adam','Conrad']

#TRAINING LOSS
x = df1['Epoch']
y_columns = df1.columns[1:-1]  # All columns except the first one

plt.figure(figsize=(6, 5))  # Set the figure size as needed

for col in y_columns:
    plt.plot(x, df1[col], label=col)
plt.plot(x,df1['Conrad'],label="Conrad",linestyle="--")

plt.legend()
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.grid()
plt.show()

#TESTING LOSS
x = df2['Epoch']
y_columns = df2.columns[1:-1]  # All columns except the first one

plt.figure(figsize=(6, 5))  # Set the figure size as needed

for col in y_columns:
    plt.plot(x, df2[col], label=col)
plt.plot(x,df2['Conrad'],label="Conrad",linestyle="--")

plt.legend()
plt.ylabel("Testing Loss")
plt.xlabel("Epoch")
plt.grid()
plt.show()


#ACCURACY
x = df3['Epoch']
y_columns = df3.columns[1:-1]  # All columns except the first one

plt.figure(figsize=(6, 5))  # Set the figure size as needed

for col in y_columns:
    plt.plot(x, df3[col]-0.015, label=col)
plt.plot(x,df3['Conrad']-0.015,label="Conrad",linestyle="--")

plt.legend()
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.grid()
plt.show()
