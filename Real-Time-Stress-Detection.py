import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import time
from datetime import datetime
import warnings
import threading
import smtplib
from email.mime.text import MIMEText
from twilio.rest import Client # Requires twilio package

warnings.filterwarnings('ignore')

# Configuration
CONFIG = {
"data_path": "stress_data.csv",

"model_path": "stress_model.pkl",
"alert_threshold": 2, # 2=severe stress
"monitoring_interval": 60, # seconds
"emergency_contacts": {
"primary": "+1234567890",
"secondary": "contact@example.com"
},
"twilio_config": {
"account_sid": "YOUR_TWILIO_SID",
"auth_token": "YOUR_TWILIO_TOKEN",
"from_number": "YOUR_TWILIO_NUMBER"
},
"smtp_config": {
"server": "smtp.example.com",
"port": 587,
"username": "your_email@example.com",
"password": "your_password"
}
}

class StressDataGenerator:
"""Simulates wearable device data collection"""

def _init_(self, baseline_stress_prob=0.1):
self.baseline_stress_prob = baseline_stress_prob
self.stress_episode = False
self.episode_duration = 0
self.max_episode_duration = 5 # max consecutive stress readings

def generate_sample(self):
# Base physiological values

heart_rate = np.random.normal(75, 5)
gsr = np.random.normal(5, 1)
temperature = np.random.normal(98.6, 0.2)
motion = np.random.uniform(0, 1)

# Simulate stress episodes
if np.random.random() < self.baseline_stress_prob or self.stress_episode:
if not self.stress_episode:
self.stress_episode = True
self.episode_duration = 0

# Amplify stress signals
stress_intensity = min(1.0, self.episode_duration / self.max_episode_duration)
heart_rate += 20 * stress_intensity + np.random.normal(0, 5)
gsr += 5 * stress_intensity + np.random.normal(0, 1)
temperature += 0.5 * stress_intensity
motion += 0.3 * stress_intensity

self.episode_duration += 1
if self.episode_duration >= self.max_episode_duration:
self.stress_episode = False

stress_level = 2 if stress_intensity > 0.7 else 1
else:
stress_level = 0

return {
"timestamp": datetime.now().isoformat(),
"heart_rate": max(60, min(heart_rate, 120)),
"gsr": max(2, min(gsr, 20)),
"temperature": max(97, min(temperature, 100)),

"motion": max(0, min(motion, 1)),
"stress_level": stress_level
}

class StressModel:
"""Machine learning model for stress detection"""

def _init_(self):
self.model = None
self.scaler = StandardScaler()
self.features = ['heart_rate', 'gsr', 'temperature', 'motion']
self.target = 'stress_level'

def train(self, data):
"""Train the model with grid search for best parameters"""
X = data[self.features]
y = data[self.target]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.3, random_state=42)

# Pipeline with preprocessing and model
pipeline = Pipeline([
('scaler', StandardScaler()),
('classifier', RandomForestClassifier(random_state=42))
])

# Hyperparameter tuning
param_grid = {
'classifier__n_estimators': [50, 100, 200],

'classifier__max_depth': [None, 10, 20],
'classifier__min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
pipeline, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1)
grid_search.fit(X_train, y_train)

self.model = grid_search.best_estimator_

# Evaluate
y_pred = self.model.predict(X_test)
print("Model Evaluation:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

return self.model

def predict(self, X):
"""Predict stress level from input features"""
if self.model is None:
raise ValueError("Model not trained yet")
return self.model.predict(X)

def save(self, path):
"""Save trained model to file"""
joblib.dump(self.model, path)

def load(self, path):
"""Load trained model from file"""

self.model = joblib.load(path)
return self.model

class AlertSystem:
"""Handles emergency notifications"""

def _init_(self, config):
self.config = config

def send_sms(self, message, recipient):
"""Send SMS alert using Twilio"""
try:
client = Client(
self.config['twilio_config']['account_sid'],
self.config['twilio_config']['auth_token'])

message = client.messages.create(
body=message,
from_=self.config['twilio_config']['from_number'],
to=recipient
)
print(f"SMS alert sent to {recipient}")
return True
except Exception as e:
print(f"Failed to send SMS: {str(e)}")
return False

def send_email(self, subject, message, recipient):
"""Send email alert"""
try:
msg = MIMEText(message)

msg['Subject'] = subject
msg['From'] = self.config['smtp_config']['username']
msg['To'] = recipient

with smtplib.SMTP(
self.config['smtp_config']['server'],
self.config['smtp_config']['port']) as server:

server.starttls()
server.login(
self.config['smtp_config']['username'],
self.config['smtp_config']['password'])
server.send_message(msg)

print(f"Email alert sent to {recipient}")
return True
except Exception as e:
print(f"Failed to send email: {str(e)}")
return False

def trigger_emergency_alerts(self, user_id, stress_level):
"""Coordinate all alert mechanisms"""
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
message = (f"EMERGENCY ALERT\n\n"
f"User: {user_id}\n"
f"Time: {timestamp}\n"
f"Stress Level: {stress_level}\n"
f"Action Required: Immediate attention needed!")

# Send SMS to primary contact
self.send_sms(message, self.config['emergency_contacts']['primary'])

# Send email to secondary contact
self.send_email(
"Stress Emergency Alert",
message,
self.config['emergency_contacts']['secondary']
)

class StressMonitor:
"""Real-time monitoring system"""

def _init_(self, config):
self.config = config
self.model = StressModel()
self.alert_system = AlertSystem(config)
self.running = False
self.data_buffer = []
self.user_id = "user_001" # In real system, would authenticate user

try:
self.model.load(config['model_path'])
print("Loaded trained model")
except:
print("No trained model found, generating synthetic data...")
self.generate_training_data()
self.model.train(pd.read_csv(config['data_path']))
self.model.save(config['model_path'])

def generate_training_data(self):
"""Generate synthetic training data if no real data exists"""
generator = StressDataGenerator(baseline_stress_prob=0.2)

records = [generator.generate_sample() for _ in range(1000)]
df = pd.DataFrame(records)
df.to_csv(self.config['data_path'], index=False)
print(f"Generated training data at {self.config['data_path']}")

def process_sample(self, sample):
"""Process a single data sample"""
# Convert to DataFrame for model input
sample_df = pd.DataFrame([{
'heart_rate': sample['heart_rate'],
'gsr': sample['gsr'],
'temperature': sample['temperature'],
'motion': sample['motion']
}])

# Predict stress level
stress_level = self.model.predict(sample_df)[0]

# Log the data
sample['predicted_stress'] = stress_level
self.data_buffer.append(sample)

# Check for emergency
if stress_level >= self.config['alert_threshold']:
print(f"EMERGENCY: Severe stress detected (Level {stress_level})")
self.alert_system.trigger_emergency_alerts(self.user_id, stress_level)

return stress_level

def start_monitoring(self):
"""Start the real-time monitoring loop"""

self.running = True
generator = StressDataGenerator(baseline_stress_prob=0.1)

print("Starting stress monitoring...")
try:
while self.running:
sample = generator.generate_sample()
stress_level = self.process_sample(sample)

print(f"Status: {datetime.now().isoformat()} - ", end='')
if stress_level == 0:
print("Normal")
elif stress_level == 1:
print("Mild stress detected")
else:
print("SEVERE STRESS DETECTED")

time.sleep(self.config['monitoring_interval'])

except KeyboardInterrupt:
print("Monitoring stopped by user")
finally:
self.running = False

def start_in_thread(self):
"""Start monitoring in a separate thread"""
monitor_thread = threading.Thread(target=self.start_monitoring)
monitor_thread.daemon = True
monitor_thread.start()
return monitor_thread

if _name_ == "_main_":
# Initialize and start the system
monitor = StressMonitor(CONFIG)

# Start monitoring in background thread
monitor.start_in_thread()

# Keep main thread alive
try:
while True:
time.sleep(1)
except KeyboardInterrupt:
print("Shutting down system...")

Dataset

timestamp
user_id
activity
heart_rate
gsr
temperature
motion
noise_level
light_level
stress_level
2023-05-15 08:23:12
user_001
working

78.2
5.1
98.6
0.15
65.3
420.1
0
2023-05-15 08:24:45
user_001
working
92.7
8.3
99.1
0.18
67.8
425.5
1
2023-05-15 08:26:33
user_001
working
104.5
12.6
99.8
0.22
70.2
430.0
2
