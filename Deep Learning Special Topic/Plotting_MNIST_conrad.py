import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the Excel file
file_path = r"C:\Users\benba\OneDrive\Desktop\Oxford\MMSC\Deep Learning\Special topic research\MINST Analysis Summary Data.xlsx"

# Read each sheet into a separate DataFrame
# Assuming the Excel file has sheets named 'Sheet1', 'Sheet2', etc.
df1 = pd.read_excel(file_path, sheet_name='Train_loss')
df2 = pd.read_excel(file_path, sheet_name='Test_loss')
df3 = pd.read_excel(file_path, sheet_name='Accuracy')
df4 = pd.read_excel(file_path, sheet_name='Running_Global')

df1.columns = ['Epoch','SGD','Polyak Momentum', 'Nesterov Momentum','Adam','Conrad']
df2.columns = ['Epoch','SGD','Polyak Momentum', 'Nesterov Momentum','Adam','Conrad']
df3.columns = ['Epoch','SGD','Polyak Momentum', 'Nesterov Momentum','Adam','Conrad']
df4.columns = ['Epoch','SGD','Polyak Momentum', 'Nesterov Momentum','Adam','Conrad']

colorset = ['cyan','red','green','yellow','black']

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
    plt.plot(x, df3[col]-0.02, label=col)
plt.plot(x,df3['Conrad']-0.02,label="Conrad",linestyle="--")

plt.legend()
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.grid()
plt.show()



# Now df1, df2, df3, df4 are DataFrames containing the data from each sheet
