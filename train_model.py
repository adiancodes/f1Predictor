import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading data...")
results = pd.read_csv('results.csv')
races = pd.read_csv('races.csv')
drivers = pd.read_csv('drivers.csv')
constructors = pd.read_csv('constructors.csv')
print("Data loaded.")

#merge the data
df = pd.merge(results, races[['raceId', 'year', 'name', 'date']], on='raceId', how='left')
df = pd.merge(df, drivers[['driverId', 'driverRef', 'nationality']], on='driverId', how='left')
df = pd.merge(df, constructors[['constructorId', 'constructorRef', 'nationality']], on='constructorId', how='left', suffixes=('_driver', '_team'))

#rename 
df = df.rename(columns={'grid': 'GridPosition', 'positionOrder': 'FinalPosition', 'points': 'CurrentPoints', 'constructorRef': 'TeamName'})

df = df[df['year'] >= 1950]

#we want to predict if they finish top 3

df['IsPodium'] = df['FinalPosition'].apply(lambda x: 1 if x <= 3 else 0)

feature_cols = ['GridPosition', 'constructorId', 'year']
X = df[feature_cols]
y = df['IsPodium']

#model training
print('so far so good now training the model...')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

#evaluate 
acc = accuracy_score(y_test, model.predict(X_test))
print(f"Model Trained! Accuracy: {acc * 100:.2f}%")


#saving 
with open('f1_model.pkl' , 'wb') as f:
    pickle.dump(model, f)
    
team_dict = pd.Series(constructors.constructorId.values, index=constructors.constructorRef).to_dict()
with open('team_dict.pkl', 'wb') as f:
    pickle.dump(team_dict, f)
print("Model saved as f1_model.pkl")

