
import pandas as pd
from sklearn.model_selection import train_test_split
def load_dataset(path):
    df=pd.read_csv(path)
    train,val=train_test_split(df,test_size=0.2,random_state=42)
    return train,val
