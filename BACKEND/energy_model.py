"""
AI-Based Energy Consumption Prediction Model
Uses Random Forest Regressor for EV energy prediction
"""

import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class EnergyPredictionModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def generate_synthetic_data(self, n_samples=10000):
        """Generate synthetic EV energy consumption data"""
        np.random.seed(42)
        
        # Features
        distance = np.random.uniform(1, 500, n_samples)  # km
        elevation_gain = np.random.uniform(0, 1000, n_samples)  # meters
        avg_speed = np.random.uniform(20, 120, n_samples)  # km/h
        traffic_index = np.random.uniform(0, 10, n_samples)  # 0-10 scale
        temperature = np.random.uniform(0, 45, n_samples)  # Celsius
        
        # Base energy consumption formula
        # Base consumption: ~0.18 kWh/km
        # Elevation adds ~0.02 kWh per 100m gain
        # Speed affects: optimal around 60-80 km/h
        # Traffic adds ~10-20% more energy
        # Temperature: extreme temps increase consumption
        
        base_energy = distance * 0.18
        elevation_factor = (elevation_gain / 100) * 0.02 * distance
        speed_factor = np.where(avg_speed < 60, 
                               (60 - avg_speed) * 0.001 * distance,
                               (avg_speed - 80) * 0.002 * distance)
        traffic_factor = traffic_index * 0.03 * distance
        temp_factor = np.where(temperature < 10,
                              (10 - temperature) * 0.001 * distance,
                              (temperature - 30) * 0.001 * distance) if temperature > 30 else 0
        
        energy = base_energy + elevation_factor + speed_factor + traffic_factor + temp_factor
        energy = np.maximum(energy, distance * 0.1)  # Minimum energy
        
        X = np.column_stack([distance, elevation_gain, avg_speed, traffic_index, temperature])
        y = energy
        
        return X, y
    
    def train(self, X=None, y=None):
        """Train the Random Forest model"""
        if X is None or y is None:
            print("Generating synthetic training data...")
            X, y = self.generate_synthetic_data()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Train model
        print("Training Random Forest model...")
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        
        # Evaluate
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"Training R² Score: {train_score:.4f}")
        print(f"Testing R² Score: {test_score:.4f}")
        
        self.is_trained = True
        return self
    
    def predict(self, distance, elevation_gain=0, avg_speed=60, traffic_index=5, temperature=25):
        """Predict energy consumption for given conditions"""
        if not self.is_trained:
            self.train()
        
        X = np.array([[distance, elevation_gain, avg_speed, traffic_index, temperature]])
        X_scaled = self.scaler.transform(X)
        
        energy = self.model.predict(X_scaled)[0]
        return max(energy, distance * 0.1)  # Ensure minimum energy
    
    def predict_batch(self, distances, elevations=None, speeds=None, traffic=None, temps=None):
        """Predict energy for multiple points"""
        n = len(distances)
        
        if elevations is None:
            elevations = [0] * n
        if speeds is None:
            speeds = [60] * n
        if traffic is None:
            traffic = [5] * n
        if temps is None:
            temps = [25] * n
        
        X = np.column_stack([distances, elevations, speeds, traffic, temps])
        X_scaled = self.scaler.transform(X)
        
        energies = self.model.predict(X_scaled)
        return np.maximum(energies, np.array(distances) * 0.1)
    
    def save_model(self, filepath='energy_model.pkl'):
        """Save trained model to file"""
        if not self.is_trained:
            self.train()
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
        return filepath
    
    def load_model(self, filepath='energy_model.pkl'):
        """Load trained model from file"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.is_trained = model_data['is_trained']
            
            print(f"Model loaded from {filepath}")
            return True
        return False


# Global model instance
energy_model = None

def get_energy_model():
    """Get or create the global energy model instance"""
    global energy_model
    
    if energy_model is None:
        energy_model = EnergyPredictionModel()
        
        # Try to load existing model, otherwise train new one
        model_path = os.path.join(os.path.dirname(__file__), 'energy_model.pkl')
        if not energy_model.load_model(model_path):
            print("Training new energy model...")
            energy_model.train()
            energy_model.save_model(model_path)
    
    return energy_model


if __name__ == "__main__":
    # Test the model
    model = get_energy_model()
    
    # Test predictions
    test_cases = [
        (50, 0, 60, 5, 25),    # 50km, flat, normal speed
        (100, 500, 80, 3, 20),  # 100km, hilly
        (200, 0, 100, 8, 35),   # 200km, fast, hot
    ]
    
    print("\nTest Predictions:")
    for distance, elev, speed, traffic, temp in test_cases:
        energy = model.predict(distance, elev, speed, traffic, temp)
        print(f"Distance: {distance}km, Elevation: {elev}m, Speed: {speed}km/h, Traffic: {traffic}, Temp: {temp}°C")
        print(f"  → Energy: {energy:.2f} kWh, Cost: ₹{energy * 8:.2f}")