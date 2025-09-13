import pickle
import numpy as np
import pandas as pd
from patsy import dmatrices
import os
#from pyqreg import QuantReg

Data_Path="/data/cci_radiology/DWI_Statistics/Crossing_Quantile/nc_fmq/Input/"
Output_Path="/data/cci_radiology/DWI_Statistics/Crossing_Quantile/nc_fmq/MultiOutput/"


# Later, load it back
with open(Data_Path+"data_original_N100.pkl", "rb") as f:
    data = pickle.load(f)

Response="FA"
Group="Subject"
data = data.sort_values(by=Group)
SNP_NAME = [col for col in data.columns if col.startswith('rs')]
print(SNP_NAME)
data = data[["FA", "Subject"] + SNP_NAME]


SSNNPP = pd.read_csv("/data/cci_radiology/DWI_Statistics/Crossing_Quantile/nc_fmq/Input/SNP.cvs")

Fixed = Response + " ~ "+'+'.join(SSNNPP['SNP'].astype(str))

print(Fixed)
YY, XX = dmatrices(Fixed, data=data, return_type='dataframe')
Pnames=XX.columns.tolist()
YY=YY.values.flatten()
XX=XX.values/2
XX[:, 0] = 1

import sys



Function_Path="/data/cci_radiology/DWI_Statistics/Crossing_Quantile/Scalable_FMQ/Function/"
Files_all=os.listdir(Function_Path)
for filename in Files_all:
    exec(open(Function_Path + filename).read())

X=XX[::100]; Y=YY[::100]

taus=(np.array(range(1, 101)) - 0.5) / 100

obj=QuantReg(X,Y)
