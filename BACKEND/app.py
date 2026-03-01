"""
EV Energy-Efficient Route Planner Backend
Uses OSMnx for road network data and A* algorithm for route calculation
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import networkx as nx
import osmnx as ox
import numpy as np
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable
import math
import time
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

# Import ML Energy Model
from energy_model import get_energy_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configure OSMnx
ox.settings.use_cache = True
ox.settings.log_console = False

# Global road network cache
road_network = {}
DEFAULT_CITY = "Vijayawada, Andhra Pradesh, India"

# Global road network cache - loaded per city
GLOBAL_GRAPHS = {}

# City coordinates bounds and names
CITIES = {
    'Mumbai, Maharashtra, India': {
        'lat_range': (18.9, 19.3), 'lng_range': (72.7, 73.0)
    },
    'Delhi, India': {
        'lat_range': (28.4, 28.9), 'lng_range': (76.8, 77.4)
    },
    'Bangalore, Karnataka, India': {
        'lat_range': (12.8, 13.2), 'lng_range': (77.4, 77.8)
    },
    'Hyderabad, Telangana, India': {
        'lat_range': (17.2, 17.6), 'lng_range': (78.3, 78.6)
    },
    'Chennai, Tamil Nadu, India': {
        'lat_range': (12.9, 13.2), 'lng_range': (80.1, 80.3)
    },
    'Kolkata, West Bengal, India': {
        'lat_range': (22.5, 22.7), 'lng_range': (88.2, 88.5)
    },
    'Ahmedabad, Gujarat, India': {
        'lat_range': (22.9, 23.1), 'lng_range': (72.5, 72.8)
    },
    'Pune, Maharashtra, India': {
        'lat_range': (18.4, 18.7), 'lng_range': (73.7, 74.0)
    },
    'Surat, Gujarat, India': {
        'lat_range': (21.1, 21.3), 'lng_range': (72.7, 72.95)
    },
    'Jaipur, Rajasthan, India': {
        'lat_range': (26.8, 27.0), 'lng_range': (75.7, 75.95)
    },
    'Lucknow, Uttar Pradesh, India': {
        'lat_range': (26.8, 27.0), 'lng_range': (80.9, 81.2)
    },
    'Kanpur, Uttar Pradesh, India': {
        'lat_range': (26.35, 26.55), 'lng_range': (80.2, 80.5)
    },
    'Nagpur, Maharashtra, India': {
        'lat_range': (21.1, 21.2), 'lng_range': (79.0, 79.2)
    },
    'Visakhapatnam, Andhra Pradesh, India': {
        'lat_range': (17.5, 17.9), 'lng_range': (82.9, 83.5)
    },
    'Vijayawada, Andhra Pradesh, India': {
        'lat_range': (16.4, 16.6), 'lng_range': (80.5, 80.7)
    },
    'Indore, Madhya Pradesh, India': {
        'lat_range': (22.6, 22.8), 'lng_range': (75.6, 75.9)
    },
    'Bhopal, Madhya Pradesh, India': {
        'lat_range': (23.2, 23.3), 'lng_range': (77.3, 77.5)
    },
    'Patna, Bihar, India': {
        'lat_range': (25.5, 25.7), 'lng_range': (85.0, 85.3)
    },
    'Vadodara, Gujarat, India': {
        'lat_range': (22.25, 22.4), 'lng_range': (73.1, 73.3)
    },
    'Ghaziabad, Uttar Pradesh, India': {
        'lat_range': (28.6, 28.75), 'lng_range': (77.3, 77.5)
    },
    'Ludhiana, Punjab, India': {
        'lat_range': (30.85, 31.0), 'lng_range': (75.7, 75.95)
    },
    'Coimbatore, Tamil Nadu, India': {
        'lat_range': (10.9, 11.1), 'lng_range': (76.9, 77.2)
    },
    'Madurai, Tamil Nadu, India': {
        'lat_range': (9.9, 10.1), 'lng_range': (78.0, 78.2)
    },
    'Nashik, Maharashtra, India': {
        'lat_range': (19.9, 20.1), 'lng_range': (73.7, 74.0)
    },
    'Faridabad, Haryana, India': {
        'lat_range': (28.35, 28.5), 'lng_range': (77.2, 77.5)
    },
    'Chandigarh, India': {
        'lat_range': (30.65, 30.8), 'lng_range': (76.7, 77.0)
    },
    # Andhra Pradesh Cities
    'Vijayawada, Andhra Pradesh, India': {
        'lat_range': (16.3, 16.7), 'lng_range': (80.3, 80.8)
    },
    'Guntur, Andhra Pradesh, India': {
        'lat_range': (16.1, 16.6), 'lng_range': (80.1, 80.7)
    },
    'Tirupati, Andhra Pradesh, India': {
        'lat_range': (13.6, 13.7), 'lng_range': (79.3, 79.5)
    },
    'Rajahmundry, Andhra Pradesh, India': {
        'lat_range': (16.9, 17.1), 'lng_range': (81.7, 82.0)
    },
    'Kakinada, Andhra Pradesh, India': {
        'lat_range': (16.9, 17.1), 'lng_range': (82.2, 82.4)
    },
    'Nellore, Andhra Pradesh, India': {
        'lat_range': (14.4, 14.6), 'lng_range': (79.9, 80.1)
    },
    'Kurnool, Andhra Pradesh, India': {
        'lat_range': (15.8, 16.0), 'lng_range': (78.0, 78.2)
    },
    'Tadepalligudem, Andhra Pradesh, India': {
        'lat_range': (16.8, 17.0), 'lng_range': (81.5, 81.7)
    },
    'Chittoor, Andhra Pradesh, India': {
        'lat_range': (13.2, 13.4), 'lng_range': (79.1, 79.3)
    },
    'Eluru, Andhra Pradesh, India': {
        'lat_range': (16.7, 16.9), 'lng_range': (80.9, 81.2)
    },
    'Visakhapatnam, India': {
        'lat_range': (17.5, 17.9), 'lng_range': (82.9, 83.5)
    },
    'Mangalagiri, Andhra Pradesh, India': {
        'lat_range': (16.4, 16.55), 'lng_range': (80.5, 80.65)
    }
}

DEFAULT_CITY = "Visakhapatnam, Andhra Pradesh, India"

# Initialize geocoder for reverse geocoding
geolocator = Nominatim(user_agent="ev_route_planner_india_v2", timeout=10)

def get_city_from_coordinates(lat, lon):
    """
    Use reverse geocoding to determine city from coordinates.
    Returns city name suitable for OSMnx.
    """
    try:
        logger.info(f"Reverse geocoding for coordinates: {lat}, {lon}")
        location = geolocator.reverse(f"{lat}, {lon}", exactly_one=True, language='en', addressdetails=True)
        
        if not location:
            logger.warning(f"No location found for {lat}, {lon}")
            return None
        
        logger.info(f"Geocoding result: {location.raw}")
        
        address = location.raw.get('address', {})
        
        # Try to get city/town/village - be more specific
        city = address.get('city') or address.get('town') or address.get('village') or address.get('municipality') or address.get('county')
        state = address.get('state')
        country = address.get('country')
        
        # Only return if it's in India
        if country and 'india' not in country.lower():
            logger.warning(f"Coordinates are not in India: {country}")
            return None
        
        if city and state:
            city_name = f"{city}, {state}, India"
            logger.info(f"Detected city: {city_name}")
            return city_name
        elif city:
            city_name = f"{city}, India"
            logger.info(f"Detected city: {city_name}")
            return city_name
        elif state:
            # If no city found, return state (will load state-level network)
            city_name = f"{state}, India"
            logger.info(f"Detected state: {city_name}")
            return city_name
        else:
            display_name = location.raw.get('display_name', '')
            logger.warning(f"Could not extract city from address: {address}")
            return None
            
    except Exception as e:
        logger.error(f"Error in reverse geocoding: {e}")
        return None


def get_city_for_coordinates(lat, lon):
    """
    Determine which city network to use based on coordinates.
    Supports ALL cities in India using reverse geocoding + predefined cities.
    """
    logger.info(f"get_city_for_coordinates called with: lat={lat}, lon={lon}")
    
    # First check predefined cities (faster) - use exact bounds matching
    # Check larger cities first to avoid overlap issues
    city_priority = [
        ('Delhi, India', (28.4, 28.9), (76.8, 77.4)),
        ('Mumbai, Maharashtra, India', (18.9, 19.3), (72.7, 73.0)),
        ('Bangalore, Karnataka, India', (12.8, 13.2), (77.4, 77.8)),
        ('Hyderabad, Telangana, India', (17.2, 17.6), (78.3, 78.6)),
        ('Chennai, Tamil Nadu, India', (12.9, 13.2), (80.1, 80.3)),
        ('Kolkata, West Bengal, India', (22.5, 22.7), (88.2, 88.5)),
        ('Pune, Maharashtra, India', (18.4, 18.7), (73.7, 74.0)),
        ('Ahmedabad, Gujarat, India', (22.9, 23.1), (72.5, 72.8)),
        ('Jaipur, Rajasthan, India', (26.8, 27.0), (75.7, 75.95)),
        ('Visakhapatnam, Andhra Pradesh, India', (17.5, 17.9), (82.9, 83.5)),
        ('Vijayawada, Andhra Pradesh, India', (16.3, 16.7), (80.3, 80.8)),
    ]
    
    for city_name, lat_range, lng_range in city_priority:
        lat_min, lat_max = lat_range
        lng_min, lng_max = lng_range
        in_lat = lat_min <= lat <= lat_max
        in_lng = lng_min <= lon <= lng_max
        logger.info(f"Checking {city_name}: lat {lat_min}-{lat_max} (actual: {lat}, in: {in_lat}), lng {lng_min}-{lng_max} (actual: {lon}, in: {in_lng})")
        if in_lat and in_lng:
            logger.info(f"City found in predefined list: {city_name}")
            return city_name
    
    # If not found in predefined, try reverse geocoding
    logger.info("Coordinates not in predefined cities, trying reverse geocoding...")
    city_name = get_city_from_coordinates(lat, lon)
    
    if city_name:
        return city_name
    
    # Default to Visakhapatnam
    logger.warning("Could not detect city, using default: Visakhapatnam")
    return 'Visakhapatnam, Andhra Pradesh, India'

def load_graph_for_city(city_name):
    """Load road network for a specific city, with caching and fallback queries."""
    if city_name in GLOBAL_GRAPHS:
        logger.info(f"Using cached network for {city_name}")
        return GLOBAL_GRAPHS[city_name]
    
    # Try different query formats for the city
    query_variations = [
        city_name,  # Original
    ]
    
    # Add common variations based on city
    if 'Mumbai' in city_name:
        query_variations.extend([
            "Mumbai, India",
            "Greater Mumbai, Maharashtra, India",
            "Mumbai City, Maharashtra, India",
        ])
    elif 'Bangalore' in city_name:
        query_variations.extend([
            "Bengaluru, Karnataka, India",
            "Bangalore Urban, Karnataka, India",
        ])
    elif 'Delhi' in city_name:
        query_variations.extend([
            "New Delhi, Delhi, India",
            "Delhi, India",
        ])
    elif 'Kolkata' in city_name:
        query_variations.extend([
            "Kolkata, West Bengal, India",
            "Calcutta, West Bengal, India",
        ])
    elif 'Chennai' in city_name:
        query_variations.extend([
            "Chennai, Tamil Nadu, India",
            "Madras, Tamil Nadu, India",
        ])
    elif 'Hyderabad' in city_name:
        query_variations.extend([
            "Hyderabad, Telangana, India",
            "Secunderabad, Telangana, India",
        ])
    elif 'Visakhapatnam' in city_name:
        query_variations.extend([
            "Visakhapatnam, Andhra Pradesh, India",
            "Vizag, Andhra Pradesh, India",
        ])
    elif 'Vijayawada' in city_name:
        query_variations.extend([
            "Vijayawada, Andhra Pradesh, India",
            "Vijayawada, Krishna, Andhra Pradesh, India",
        ])
    
    # Remove duplicates while preserving order
    seen = set()
    unique_queries = []
    for q in query_variations:
        if q not in seen:
            seen.add(q)
            unique_queries.append(q)
    
    query_variations = unique_queries
    
    # Try each query variation
    for query in query_variations:
        try:
            logger.info(f"Trying to download road network for {query}...")
            G = ox.graph_from_place(query, network_type='drive', simplify=True)
            ox.add_edge_speeds(G)
            ox.add_edge_travel_times(G)
            GLOBAL_GRAPHS[city_name] = G  # Cache under original city name
            logger.info(f"Network loaded for {city_name}: {len(G.nodes)} nodes, {len(G.edges)} edges")
            return G
        except Exception as e:
            logger.warning(f"Failed to load network for {query}: {str(e)[:100]}")
            continue
    
    # If all variations fail, try using coordinates-based graph
    logger.warning(f"All place queries failed for {city_name}, trying coordinate-based approach...")
    
    # Get center coordinates for the city
    city_center = get_city_center(city_name)
    if city_center:
        try:
            lat, lon, distance = city_center
            logger.info(f"Trying graph_from_point for {city_name} at ({lat}, {lon}) with distance={distance}")
            G = ox.graph_from_point((lat, lon), dist=distance, network_type='drive', simplify=True)
            ox.add_edge_speeds(G)
            ox.add_edge_travel_times(G)
            GLOBAL_GRAPHS[city_name] = G
            logger.info(f"Network loaded via point for {city_name}: {len(G.nodes)} nodes, {len(G.edges)} edges")
            return G
        except Exception as e:
            logger.warning(f"Point approach also failed: {str(e)[:100]}")
    
    # If all approaches fail, raise the original error
    logger.error(f"Error loading network for {city_name}: all query variations failed")
    raise Exception(f"Could not load road network for {city_name}")


def get_city_center(city_name):
    """Get center coordinates and radius for a city."""
    # Use predefined centers for major cities (lat, lon, distance in meters)
    city_centers = {
        'Mumbai, Maharashtra, India': (19.076, 72.8777, 25000),  # 25km radius
        'Delhi, India': (28.6139, 77.209, 30000),  # 30km
        'Bangalore, Karnataka, India': (12.9716, 77.5946, 25000),
        'Hyderabad, Telangana, India': (17.385, 78.4867, 25000),
        'Chennai, Tamil Nadu, India': (13.0827, 80.2707, 20000),
        'Kolkata, West Bengal, India': (22.5726, 88.3639, 20000),
        'Pune, Maharashtra, India': (18.5204, 73.8567, 20000),
        'Ahmedabad, Gujarat, India': (23.0225, 72.5714, 15000),
        'Jaipur, Rajasthan, India': (26.9124, 75.7873, 15000),
        'Visakhapatnam, Andhra Pradesh, India': (17.6868, 83.2185, 20000),
        'Vijayawada, Andhra Pradesh, India': (16.5062, 80.6480, 15000),
    }
    return city_centers.get(city_name)

def load_global_graph():
    """Load the default road network at startup."""
    global GLOBAL_GRAPHS
    try:
        logger.info("=== Loading default road network for Visakhapatnam ===")
        G = ox.graph_from_place(
            DEFAULT_CITY,
            network_type='drive',
            simplify=True
        )
        ox.add_edge_speeds(G)
        ox.add_edge_travel_times(G)
        GLOBAL_GRAPHS[DEFAULT_CITY] = G
        logger.info(f"Global network loaded: {len(G.nodes)} nodes, {len(G.edges)} edges")
    except Exception as e:
        logger.error(f"Failed to load global graph: {e}")
        raise

# EV Physics Constants
EV_EFFICIENCY = 0.85  # Motor efficiency
AIR_DENSITY = 1.225  # kg/m^3
DEFAULT_VEHICLE = {
    'battery_capacity_kwh': 60,
    'current_soc_kwh': 45,
    'mass_kg': 1800,
    'drag_coeff': 0.28,
    'frontal_area': 2.5,  # m^2
    'rolling_resistance': 0.015,
    'auxiliary_power': 0.15  # kW for AC, lights, etc.
}


def get_road_network(place_name, distance_meters=10000):
    """
    Download and cache road network for a given place using OSMnx
    """
    if place_name in road_network:
        logger.info(f"Using cached network for {place_name}")
        return road_network[place_name]
    
    try:
        logger.info(f"Downloading road network for {place_name}...")
        
        # Download driving network using the correct OSMnx API
        G = ox.graph_from_place(
            place_name,
            network_type='drive',
            simplify=True
        )
        
        # Add edge speeds and travel times
        ox.add_edge_speeds(G)
        ox.add_edge_travel_times(G)
        
        road_network[place_name] = G
        logger.info(f"Network downloaded: {len(G.nodes)} nodes, {len(G.edges)} edges")
        
        return G
        
    except Exception as e:
        logger.error(f"Error downloading network: {e}")
        # Fallback to a smaller network
        try:
            logger.info("Trying fallback to Vijayawada...")
            G = ox.graph_from_place("Vijayawada, Andhra Pradesh, India", network_type='drive', simplify=True)
            ox.add_edge_speeds(G)
            ox.add_edge_travel_times(G)
            return G
        except Exception as e2:
            logger.error(f"Fallback also failed: {e2}")
            raise ValueError(f"Could not download road network for {place_name}")


def calculate_energy_consumption(distance_km, avg_speed_kmh, vehicle):
    """
    Calculate energy consumption using EV physics model
    
    Energy = Rolling Resistance + Aerodynamic Drag + Climbing Work + Auxiliary
    """
    mass = vehicle['mass_kg']
    Cd = vehicle['drag_coeff']
    A = vehicle['frontal_area']
    Cr = vehicle['rolling_resistance']
    aux_power = vehicle['auxiliary_power']
    efficiency = EV_EFFICIENCY
    
    # Convert units
    distance_m = distance_km * 1000
    avg_speed_ms = avg_speed_kmh / 3.6
    
    # Time calculation
    time_h = distance_km / avg_speed_kmh if avg_speed_kmh > 0 else 0
    
    # 1. Rolling resistance energy (J)
    # E_roll = Cr * m * g * d
    g = 9.81
    E_roll = Cr * mass * g * distance_m
    
    # 2. Aerodynamic drag energy (J)
    # E_aero = 0.5 * rho * Cd * A * v^2 * d
    E_aero = 0.5 * AIR_DENSITY * Cd * A * (avg_speed_ms ** 2) * distance_m
    
    # 3. Acceleration energy (assume 10% for stops/starts)
    # E_accel = 0.1 * (0.5 * m * v^2)
    E_accel = 0.1 * (0.5 * mass * (avg_speed_ms ** 2))
    
    # 4. Auxiliary energy (kWh)
    E_aux = aux_power * time_h
    
    # Total energy in Joules
    E_total_j = E_roll + E_aero + E_accel
    
    # Convert to kWh and apply efficiency
    E_kwh = (E_total_j / 3600000) / efficiency + E_aux
    
    return max(E_kwh, 0.01)  # Minimum energy


# =============================================================================
# ML ENERGY PREDICTION MODEL
# =============================================================================

# Initialize ML model (will be trained on first use)
ml_model = None
scaler = None


def create_training_data():
    """
    Create synthetic training data for the ML model
    Based on real EV energy consumption patterns
    """
    np.random.seed(42)
    n_samples = 1000
    
    # Features:
    # distance_km, avg_speed, elevation_gain, road_type_score, 
    # traffic_factor, temperature, battery_soc, vehicle_mass
    
    distances = np.random.uniform(1, 100, n_samples)
    speeds = np.random.uniform(20, 120, n_samples)
    elevation_gains = np.random.uniform(0, 500, n_samples)
    road_scores = np.random.uniform(0, 1, n_samples)  # 0=highway, 1=city
    traffic_factors = np.random.uniform(1.0, 2.0, n_samples)
    temperatures = np.random.uniform(15, 35, n_samples)  # Celsius
    battery_socs = np.random.uniform(0.2, 1.0, n_samples)
    masses = np.random.uniform(1200, 2500, n_samples)
    
    # Calculate energy using physics model + noise
    base_energy = []
    for i in range(n_samples):
        # Physics-based calculation
        mass = masses[i]
        speed = speeds[i]
        dist = distances[i]
        
        # Basic energy formula
        energy = (0.05 * dist * (mass / 1500) + 
                  0.001 * dist * speed + 
                  0.0001 * elevation_gains[i] * mass)
        
        # Adjust for road type
        energy *= (1 + 0.2 * road_scores[i])
        
        # Adjust for traffic
        energy *= traffic_factors[i]
        
        # Temperature impact (extreme temps reduce efficiency)
        temp_factor = 1 + 0.01 * abs(temperatures[i] - 25)
        energy *= temp_factor
        
        # Battery SOC impact (low SOC = less efficient)
        soc_factor = 1 + 0.1 * (1 - battery_socs[i])
        energy *= soc_factor
        
        # Add some noise
        energy *= np.random.uniform(0.95, 1.05)
        
        base_energy.append(max(energy, 0.5))
    
    X = np.column_stack([
        distances, speeds, elevation_gains, road_scores,
        traffic_factors, temperatures, battery_socs, masses
    ])
    y = np.array(base_energy)
    
    return X, y


def train_ml_model():
    """
    Train the ML model for energy prediction
    """
    global ml_model, scaler
    
    logger.info("Training ML energy prediction model...")
    
    X, y = create_training_data()
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Random Forest model
    ml_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    ml_model.fit(X_scaled, y)
    
    # Calculate training score
    train_score = ml_model.score(X_scaled, y)
    logger.info(f"ML model trained with R² score: {train_score:.4f}")
    
    return ml_model


def predict_energy_ml(G, route, vehicle, use_ml=True):
    """
    Predict energy consumption using ML model
    
    Features considered:
    - Distance
    - Average speed
    - Elevation changes
    - Road types
    - Traffic factors
    - Temperature (simulated)
    - Battery SOC
    - Vehicle mass
    """
    if not use_ml or ml_model is None:
        # Fallback to physics model
        return calculate_energy_consumption_from_route(G, route, vehicle)
    
    try:
        # Extract features from route
        total_distance = 0
        total_elevation_gain = 0
        speeds = []
        road_types = []
        
        for i in range(len(route) - 1):
            u = route[i]
            v = route[i + 1]
            
            edge_data = G.edges[u, v, 0]
            
            # Distance
            distance = edge_data.get('length', 0) / 1000  # km
            total_distance += distance
            
            # Speed
            speed = edge_data.get('speed_kph', 40)
            speeds.append(speed)
            
            # Elevation
            u_elev = G.nodes[u].get('elev', 0)
            v_elev = G.nodes[v].get('elev', 0)
            if v_elev > u_elev:
                total_elevation_gain += (v_elev - u_elev)
            
            # Road type score
            road_type = edge_data.get('highway', 'tertiary')
            if 'motorway' in str(road_type):
                road_types.append(0.1)
            elif 'trunk' in str(road_type):
                road_types.append(0.2)
            elif 'primary' in str(road_type):
                road_types.append(0.4)
            elif 'secondary' in str(road_type):
                road_types.append(0.5)
            elif 'tertiary' in str(road_type):
                road_types.append(0.7)
            else:
                road_types.append(0.9)
        
        avg_speed = np.mean(speeds) if speeds else 40
        avg_road_score = np.mean(road_types) if road_types else 0.5
        
        # Simulated temperature (could be fetched from API)
        temperature = 25  # Default 25°C
        
        # Battery SOC ratio
        battery_soc = vehicle.get('current_soc_kwh', 45) / vehicle.get('battery_capacity_kwh', 60)
        
        # Create feature vector
        features = np.array([[
            total_distance,
            avg_speed,
            total_elevation_gain,
            avg_road_score,
            1.2,  # Traffic factor (default)
            temperature,
            battery_soc,
            vehicle.get('mass_kg', 1800)
        ]])
        
        # Scale and predict
        features_scaled = scaler.transform(features)
        predicted_energy = ml_model.predict(features_scaled)[0]
        
        logger.info(f"ML Energy Prediction: {predicted_energy:.2f} kWh (Distance: {total_distance:.1f} km)")
        
        return max(predicted_energy, 0.1)
        
    except Exception as e:
        logger.error(f"ML prediction error: {e}")
        # Fallback to physics
        return calculate_energy_consumption_from_route(G, route, vehicle)


def calculate_energy_consumption_from_route(G, route, vehicle):
    """
    Calculate energy using physics model from route data
    """
    total_distance = 0
    speeds = []
    
    for i in range(len(route) - 1):
        u = route[i]
        v = route[i + 1]
        edge_data = G.edges[u, v, 0]
        total_distance += edge_data.get('length', 0) / 1000
        speeds.append(edge_data.get('speed_kph', 40))
    
    avg_speed = np.mean(speeds) if speeds else 40
    return calculate_energy_consumption(total_distance, avg_speed, vehicle)


def find_nearest_node(G, lat, lon):
    """
    Find the nearest road network node to given coordinates
    """
    try:
        # Get the nearest node using the correct OSMnx API
        # In newer versions, use ox.distance.nearest_nodes
        nearest_node = ox.distance.nearest_nodes(G, lon, lat)
        return nearest_node
    except Exception as e:
        logger.error(f"Error finding nearest node: {e}")
        # Fallback: find nearest node manually
        min_dist = float('inf')
        nearest = None
        for node, data in G.nodes(data=True):
            dist = ((data['x'] - lon)**2 + (data['y'] - lat)**2)
            if dist < min_dist:
                min_dist = dist
                nearest = node
        return nearest


def astar_route(G, start_node, end_node, weight='travel_time'):
    """
    Implement A* algorithm for route finding
    """
    try:
        # Use NetworkX's A* algorithm
        route = nx.astar_path(G, start_node, end_node, weight=weight)
        return route
    except nx.NetworkXNoPath:
        logger.warning("No path found between nodes")
        return None
    except Exception as e:
        logger.error(f"Error in A* routing: {e}")
        return None


def find_energy_optimal_route(G, start_node, end_node):
    """
    Find energy-optimal route by considering road types and calculating energy consumption.
    Prefers smaller roads (tertiary, residential) which are better for energy efficiency
    at lower, consistent speeds.
    """
    try:
        # Create a copy of the graph with modified weights for energy optimization
        # Energy-efficient routing prefers roads that are:
        # - Lower speed limits (less aerodynamic drag)
        # - More consistent speed (less acceleration/deceleration)
        # - Shorter distance (less total energy)
        
        # Create weighted graph for energy optimization
        def energy_weight(u, v, edge_data):
            length = edge_data.get('length', 100)  # meters
            highway = str(edge_data.get('highway', 'tertiary'))
            speed = edge_data.get('speed_kph', 40)
            
            # Road type factor - prefer smaller roads for energy efficiency
            # Motorway: factor 1.5 (fast but more energy)
            # Primary: factor 1.3
            # Secondary: factor 1.1
            # Tertiary/Residential: factor 0.9 (slower but more efficient)
            road_factor = 1.0
            if 'motorway' in highway:
                road_factor = 1.5
            elif 'trunk' in highway:
                road_factor = 1.4
            elif 'primary' in highway:
                road_factor = 1.2
            elif 'secondary' in highway:
                road_factor = 1.1
            elif 'tertiary' in highway or 'residential' in highway or 'service' in highway:
                road_factor = 0.9
            
            # Energy weight = length * road_factor
            # This balances distance with road type for energy efficiency
            return length * road_factor
        
        # Try to find route using energy-optimized weights
        try:
            route = nx.astar_path(G, start_node, end_node, weight=energy_weight)
            if route:
                return route
        except Exception as e:
            logger.warning(f"Energy-optimized routing failed, falling back to shortest: {e}")
        
        # Fallback to shortest route if energy routing fails
        return astar_route(G, start_node, end_node, weight='length')
        
    except Exception as e:
        logger.error(f"Error in energy-optimal routing: {e}")
        # Fallback to shortest route
        return astar_route(G, start_node, end_node, weight='length')


def get_route_details(G, route, vehicle, use_ml=False):
    """
    Get detailed route information including distance, time, energy
    """
    if not route or len(route) < 2:
        return None
    
    total_distance = 0
    total_time = 0
    route_coords = []
    edge_details = []
    
    speeds = []
    
    for i in range(len(route) - 1):
        u = route[i]
        v = route[i + 1]
        
        edge_data = G.edges[u, v, 0]
        
        # Get distance
        distance = edge_data.get('length', 0) / 1000  # Convert to km
        total_distance += distance
        
        # Get travel time
        travel_time = edge_data.get('travel_time', 0) / 60  # Convert to minutes
        total_time += travel_time
        
        # Get speed
        speed = edge_data.get('speed_kph', 40)
        speeds.append(speed)
        
        # Get coordinates
        u_data = G.nodes[u]
        v_data = G.nodes[v]
        route_coords.append([u_data['y'], u_data['x']])
        route_coords.append([v_data['y'], v_data['x']])
        
        edge_details.append({
            'from': {'lat': float(u_data['y']), 'lon': float(u_data['x'])},
            'to': {'lat': float(v_data['y']), 'lon': float(v_data['x'])},
            'distance_km': round(float(distance), 3),
            'speed_kph': int(speed) if speed else 40,
            'road_type': str(edge_data.get('highway', 'unknown'))
        })
    
    # Calculate average speed
    avg_speed = np.mean(speeds) if speeds else 40
    
    # Calculate energy consumption (use ML if enabled)
    if use_ml and ml_model is not None:
        energy_kwh = predict_energy_ml(G, route, vehicle, use_ml)
    else:
        energy_kwh = calculate_energy_consumption(total_distance, avg_speed, vehicle)
    
    # Get unique coordinates
    unique_coords = []
    seen = set()
    for coord in route_coords:
        key = f"{coord[0]},{coord[1]}"
        if key not in seen:
            seen.add(key)
            unique_coords.append([float(coord[0]), float(coord[1])])
    
    return {
        'path': [int(n) for n in route],
        'coordinates': unique_coords,
        'total_distance_km': round(float(total_distance), 2),
        'total_time_min': round(float(total_time), 1),
        'total_energy_kwh': round(float(energy_kwh), 2),
        'avg_speed_kph': round(float(avg_speed), 1),
        'edge_details': edge_details
    }


def find_charging_stations_along_route(G, route, radius_m=3000):
    """
    Find EV charging stations along the route
    """
    charging_stations = []
    
    try:
        # Search for charging stations near route nodes
        for node in route[::max(1, len(route)//10)]:  # Check every 10th node
            try:
                # Get area around this node
                node_data = G.nodes[node]
                lat = node_data['y']
                lon = node_data['x']
                
                # Download POIs (charging stations)
                tags = {'amenity': 'charging_station'}
                gdf = ox.geometries_from_point((lat, lon), tags=tags, distance=radius_m)
                
                if not gdf.empty:
                    for idx, station in gdf.iterrows():
                        station_info = {
                            'name': station.get('name', 'EV Charging Station'),
                            'lat': station.geometry.y,
                            'lon': station.geometry.x,
                            'operator': station.get('operator', 'Unknown'),
                            'distance_from_route_m': 0  # Would need more complex calculation
                        }
                        charging_stations.append(station_info)
            except Exception as e:
                continue
                
    except Exception as e:
        logger.warning(f"Error finding charging stations: {e}")
    
    # Remove duplicates
    seen = set()
    unique_stations = []
    for station in charging_stations:
        key = f"{station['lat']},{station['lon']}"
        if key not in seen:
            seen.add(key)
            unique_stations.append(station)
    
    return unique_stations[:10]  # Return max 10 stations


def geocode_location(location_str):
    """
    Convert location string to coordinates using Nominatim
    """
    geolocator = Nominatim(user_agent="ev_route_planner")
    
    try:
        # Add India context if not present
        if 'india' not in location_str.lower():
            location_str = f"{location_str}, India"
        
        time.sleep(1)  # Rate limiting
        location = geolocator.geocode(location_str)
        
        if location:
            return {
                'lat': location.latitude,
                'lon': location.longitude,
                'address': location.address
            }
        else:
            return None
            
    except (GeocoderTimedOut, GeocoderUnavailable) as e:
        logger.error(f"Geocoding error: {e}")
        return None


# API Routes

@app.route('/find_route', methods=['POST'])
def find_route():
    """Find route between two points using A* algorithm"""
    data = request.json
    
    start_lat = float(data.get('start_lat'))
    start_lng = float(data.get('start_lng'))
    end_lat = float(data.get('end_lat'))
    end_lng = float(data.get('end_lng'))
    
    try:
        # Use Visakhapatnam as default city
        city = "Visakhapatnam, Andhra Pradesh, India"
        
        # Get road network
        G = get_road_network(city)
        
        # Find nearest nodes
        origin = find_nearest_node(G, start_lat, start_lng)
        destination = find_nearest_node(G, end_lat, end_lng)
        
        # Calculate route using A* algorithm with length as weight
        route = nx.astar_path(G, origin, destination, weight="length")
        
        if not route:
            return jsonify({"error": "No route found"}), 404
        
        # Get route coordinates and distance
        route_coords = []
        total_distance = 0
        
        for i in range(len(route) - 1):
            u = route[i]
            v = route[i + 1]
            
            u_data = G.nodes[u]
            v_data = G.nodes[v]
            
            route_coords.append([u_data['y'], u_data['x']])
            
            edge_data = G.edges[u, v, 0]
            distance = edge_data.get('length', 0) / 1000  # Convert to km
            total_distance += distance
        
        # Add final point
        final_node = route[-1]
        final_data = G.nodes[final_node]
        route_coords.append([final_data['y'], final_data['x']])
        
        return jsonify({
            "route": route_coords,
            "distance": round(total_distance, 2)
        })
        
    except nx.NetworkXNoPath:
        return jsonify({"error": "No path found between the given locations"}), 404
    except Exception as e:
        logger.error(f"Route calculation error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/geocode', methods=['POST'])
def geocode():
    """Geocode a location string to coordinates"""
    data = request.json
    location = data.get('location', '')
    
    result = geocode_location(location)
    
    if result:
        return jsonify(result)
    return jsonify({'error': 'Location not found'}), 404


@app.route('/api/route', methods=['POST'])
def calculate_route():
    """Calculate optimal route between two points"""
    data = request.json
    
    start_lat = data.get('start_lat')
    start_lon = data.get('start_lon')
    end_lat = data.get('end_lat')
    end_lon = data.get('end_lon')
    city = data.get('city', DEFAULT_CITY)
    vehicle_data = data.get('vehicle', {})
    use_ml = data.get('use_ml', False)
    
    # Train ML model if requested
    if use_ml and ml_model is None:
        train_ml_model()
    
    # Merge with defaults to ensure all parameters exist
    vehicle = {**DEFAULT_VEHICLE, **vehicle_data}
    
    # Validate inputs
    if not all([start_lat, start_lon, end_lat, end_lon]):
        return jsonify({'error': 'Missing coordinates'}), 400
    
    try:
        # Get road network (using cached version)
        G = load_graph_for_city(city)
        
        # Find nearest nodes
        start_node = find_nearest_node(G, start_lat, start_lon)
        end_node = find_nearest_node(G, end_lat, end_lon)
        
        if start_node is None or end_node is None:
            return jsonify({'error': 'Could not find nearest road nodes'}), 400
        
        # Calculate routes
        # Shortest distance route (using length as weight)
        shortest_route = astar_route(G, start_node, end_node, weight='length')
        
        # Energy-optimal route - use a custom weight that considers road type
        # Prefer smaller roads (tertiary, residential) for better energy efficiency
        # Create a copy of graph with modified weights
        energy_route = find_energy_optimal_route(G, start_node, end_node)
        
        # Fastest route (using travel_time as weight)
        fastest_route = astar_route(G, start_node, end_node, weight='travel_time')
        
        if not shortest_route:
            return jsonify({'error': 'No route found. Please try different locations.'}), 404
        
        # Get route details for each route
        shortest_details = get_route_details(G, shortest_route, vehicle, False) if shortest_route else None
        energy_details = get_route_details(G, energy_route, vehicle, use_ml) if energy_route else None
        fastest_details = get_route_details(G, fastest_route, vehicle, False) if fastest_route else None
        
        # If energy or fastest failed, use shortest as fallback
        if not energy_details and shortest_details:
            energy_details = shortest_details
        if not fastest_details and shortest_details:
            fastest_details = shortest_details
        
        if not energy_details:
            return jsonify({'error': 'Could not calculate route details'}), 500
        
        # Find charging stations along energy route
        charging_stations = find_charging_stations_along_route(G, energy_route)
        
        # Check if battery is sufficient
        battery_sufficient = energy_details['total_energy_kwh'] <= vehicle['current_soc_kwh']
        
        return jsonify({
            'shortest_route': shortest_details,
            'energy_route': energy_details,
            'fastest_route': fastest_details,
            'charging_stations': charging_stations,
            'battery_sufficient': battery_sufficient,
            'vehicle': vehicle,
            'used_ml': use_ml
        })
        
    except Exception as e:
        logger.error(f"Route calculation error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/charging-stations', methods=['GET'])
def get_charging_stations():
    """Get EV charging stations near a location"""
    lat = float(request.args.get('lat', 12.9716))
    lon = float(request.args.get('lon', 77.5946))
    radius = int(request.args.get('radius', 5000))
    city = request.args.get('city', DEFAULT_CITY)
    
    try:
        G = get_road_network(city)
        stations = find_charging_stations_along_route(G, list(G.nodes())[:100], radius)
        return jsonify(stations)
    except Exception as e:
        logger.error(f"Error getting charging stations: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/cities', methods=['GET'])
def get_cities():
    """Get list of supported Indian cities"""
    cities = [
        'Visakhapatnam, Andhra Pradesh, India',
        'Guntur, Andhra Pradesh, India',
        'Vijayawada, Andhra Pradesh, India',
        'KL University, Guntur, Andhra Pradesh, India',
        'Bangalore, Karnataka, India',
        'Delhi, India',
        'Chennai, Tamil Nadu, India',
        'Hyderabad, Telangana, India',
        'Kolkata, West Bengal, India',
        'Ahmedabad, Gujarat, India',
        'Jaipur, Rajasthan, India',
        'Chandigarh, India',
        'Kochi, Kerala, India',
        'Mysore, Karnataka, India',
        'Surat, Gujarat, India',
        'Lucknow, Uttar Pradesh, India',
        'Tirupati, Andhra Pradesh, India',
        'Mangalagiri, Andhra Pradesh, India'
    ]
    return jsonify(cities)


@app.route('/api/nearest-charging', methods=['POST'])
def nearest_charging():
    """Find nearest charging station to a location"""
    data = request.json
    lat = data.get('lat')
    lon = data.get('lon')
    city = data.get('city', DEFAULT_CITY)
    
    try:
        G = get_road_network(city)
        
        # Get nearby charging stations
        tags = {'amenity': 'charging_station'}
        gdf = ox.geometries_from_point((lat, lon), tags=tags, distance=10000)
        
        if gdf.empty:
            return jsonify({'error': 'No charging stations found nearby'}), 404
        
        stations = []
        for idx, station in gdf.iterrows():
            station_lat = station.geometry.y
            station_lon = station.geometry.x
            
            # Find distance to station
            try:
                station_node = find_nearest_node(G, station_lat, station_lon)
                user_node = find_nearest_node(G, lat, lon)
                distance = nx.shortest_path_length(G, user_node, station_node, weight='length')
            except:
                distance = 999999
            
            stations.append({
                'name': station.get('name', 'EV Charging Station'),
                'lat': station_lat,
                'lon': station_lon,
                'distance_km': round(distance / 1000, 2),
                'operator': station.get('operator', 'Unknown')
            })
        
        # Sort by distance
        stations.sort(key=lambda x: x['distance_km'])
        
        return jsonify(stations[:5])
        
    except Exception as e:
        logger.error(f"Error finding nearest charging: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'cached_networks': len(road_network)})


# =============================================================================
# NEW: /calculate_route endpoint (as requested)
# =============================================================================

def get_city_for_coordinates(lat, lon):
    """
    Determine which city network to use based on coordinates.
    Supports ALL cities in India using reverse geocoding + predefined cities.
    """
    logger.info(f"get_city_for_coordinates called with: lat={lat}, lon={lon}")
    
    # City name mapping - use OSM-friendly names
    city_queries = {
        'Delhi, India': 'Delhi, India',
        'Mumbai, Maharashtra, India': 'Mumbai, Maharashtra, India',
        'Bangalore, Karnataka, India': 'Bangalore, Karnataka, India',
        'Hyderabad, Telangana, India': 'Hyderabad, Telangana, India',
        'Chennai, Tamil Nadu, India': 'Chennai, Tamil Nadu, India',
        'Kolkata, West Bengal, India': 'Kolkata, West Bengal, India',
        'Pune, Maharashtra, India': 'Pune, Maharashtra, India',
        'Ahmedabad, Gujarat, India': 'Ahmedabad, Gujarat, India',
        'Jaipur, Rajasthan, India': 'Jaipur, Rajasthan, India',
        'Lucknow, Uttar Pradesh, India': 'Lucknow, Uttar Pradesh, India',
        'Kanpur, Uttar Pradesh, India': 'Kanpur, Uttar Pradesh, India',
        'Nagpur, Maharashtra, India': 'Nagpur, Maharashtra, India',
        'Indore, Madhya Pradesh, India': 'Indore, Madhya Pradesh, India',
        'Bhopal, Madhya Pradesh, India': 'Bhopal, Madhya Pradesh, India',
        'Patna, Bihar, India': 'Patna, Bihar, India',
        'Vadodara, Gujarat, India': 'Vadodara, Gujarat, India',
        'Ghaziabad, Uttar Pradesh, India': 'Ghaziabad, Uttar Pradesh, India',
        'Ludhiana, Punjab, India': 'Ludhiana, Punjab, India',
        'Coimbatore, Tamil Nadu, India': 'Coimbatore, Tamil Nadu, India',
        'Madurai, Tamil Nadu, India': 'Madurai, Tamil Nadu, India',
        'Nashik, Maharashtra, India': 'Nashik, Maharashtra, India',
        'Faridabad, Haryana, India': 'Faridabad, Haryana, India',
        'Chandigarh, India': 'Chandigarh, India',
        'Surat, Gujarat, India': 'Surat, Gujarat, India',
        'Visakhapatnam, Andhra Pradesh, India': 'Visakhapatnam, Andhra Pradesh, India',
        'Vijayawada, Andhra Pradesh, India': 'Vijayawada, Andhra Pradesh, India',
        'Guntur, Andhra Pradesh, India': 'Guntur, Andhra Pradesh, India',
        'Tirupati, Andhra Pradesh, India': 'Tirupati, Andhra Pradesh, India',
        'Rajahmundry, Andhra Pradesh, India': 'Rajahmundry, Andhra Pradesh, India',
        'Nellore, Andhra Pradesh, India': 'Nellore, Andhra Pradesh, India',
        'Kurnool, Andhra Pradesh, India': 'Kurnool, Andhra Pradesh, India',
    }
    
    # First check predefined cities (faster) - use exact bounds matching
    city_priority = [
        ('Delhi, India', (28.4, 28.9), (76.8, 77.4)),
        ('Mumbai, Maharashtra, India', (18.9, 19.3), (72.7, 73.0)),
        ('Bangalore, Karnataka, India', (12.8, 13.2), (77.4, 77.8)),
        ('Hyderabad, Telangana, India', (17.2, 17.6), (78.3, 78.6)),
        ('Chennai, Tamil Nadu, India', (12.9, 13.2), (80.1, 80.3)),
        ('Kolkata, West Bengal, India', (22.5, 22.7), (88.2, 88.5)),
        ('Pune, Maharashtra, India', (18.4, 18.7), (73.7, 74.0)),
        ('Ahmedabad, Gujarat, India', (22.9, 23.1), (72.5, 72.8)),
        ('Jaipur, Rajasthan, India', (26.8, 27.0), (75.7, 75.95)),
        ('Lucknow, Uttar Pradesh, India', (26.8, 27.0), (80.9, 81.2)),
        ('Kanpur, Uttar Pradesh, India', (26.35, 26.55), (80.2, 80.5)),
        ('Nagpur, Maharashtra, India', (21.1, 21.2), (79.0, 79.2)),
        ('Indore, Madhya Pradesh, India', (22.6, 22.8), (75.6, 75.9)),
        ('Bhopal, Madhya Pradesh, India', (23.2, 23.3), (77.3, 77.5)),
        ('Patna, Bihar, India', (25.5, 25.7), (85.0, 85.3)),
        ('Vadodara, Gujarat, India', (22.25, 22.4), (73.1, 73.3)),
        ('Ghaziabad, Uttar Pradesh, India', (28.6, 28.75), (77.3, 77.5)),
        ('Ludhiana, Punjab, India', (30.85, 31.0), (75.7, 75.95)),
        ('Coimbatore, Tamil Nadu, India', (10.9, 11.1), (76.9, 77.2)),
        ('Madurai, Tamil Nadu, India', (9.9, 10.1), (78.0, 78.2)),
        ('Nashik, Maharashtra, India', (19.9, 20.1), (73.7, 74.0)),
        ('Faridabad, Haryana, India', (28.35, 28.5), (77.2, 77.5)),
        ('Chandigarh, India', (30.65, 30.8), (76.7, 77.0)),
        ('Surat, Gujarat, India', (21.1, 21.3), (72.7, 72.95)),
        ('Visakhapatnam, Andhra Pradesh, India', (17.5, 17.9), (82.9, 83.5)),
        ('Vijayawada, Andhra Pradesh, India', (16.3, 16.7), (80.3, 80.8)),
        ('Guntur, Andhra Pradesh, India', (16.1, 16.6), (80.1, 80.7)),
        ('Tirupati, Andhra Pradesh, India', (13.6, 13.7), (79.3, 79.5)),
        ('Rajahmundry, Andhra Pradesh, India', (16.9, 17.1), (81.7, 82.0)),
        ('Nellore, Andhra Pradesh, India', (14.4, 14.6), (79.9, 80.1)),
        ('Kurnool, Andhra Pradesh, India', (15.8, 16.0), (78.0, 78.2)),
    ]
    
    for city_name, lat_range, lng_range in city_priority:
        lat_min, lat_max = lat_range
        lng_min, lng_max = lng_range
        in_lat = lat_min <= lat <= lat_max
        in_lng = lng_min <= lon <= lng_max
        if in_lat and in_lng:
            logger.info(f"City found in predefined list: {city_name}")
            # Return the OSM-friendly query
            return city_queries.get(city_name, city_name)
    
    # If not found in predefined, try reverse geocoding
    logger.info("Coordinates not in predefined cities, trying reverse geocoding...")
    city_name = get_city_from_coordinates(lat, lon)
    
    if city_name:
        # For any location in Andhra Pradesh / Telangana region, use major cities
        # based on coordinates, not the detected place name
        if 13.0 <= lat <= 19.0 and 78.0 <= lon <= 84.0:
            # Andhra Pradesh / Telangana region - use major city based on coordinates
            if lon < 81.0:
                # West AP - use Vijayawada
                logger.info(f"Using Vijayawada network for coordinates ({lat}, {lon})")
                return 'Vijayawada, Andhra Pradesh, India'
            else:
                # East AP - use Visakhapatnam
                logger.info(f"Using Visakhapatnam network for coordinates ({lat}, {lon})")
                return 'Visakhapatnam, Andhra Pradesh, India'
        
        return city_name
    
    # Default to Visakhapatnam
    logger.warning("Could not detect city, using default: Visakhapatnam")
    return 'Visakhapatnam, Andhra Pradesh, India'


def find_nearby_charging_stations(lat, lng, count=5):
    """
    Find nearby EV charging stations near the destination.
    Uses predefined charging stations database for major Indian cities.
    """
    # Predefined EV charging stations in India (simulated data)
    # In production, this would use an external API like NITI Aayog's charging station API
    charging_stations_db = [
        # Visakhapatnam
        {'name': 'EV Charging Station - MVP Colony', 'lat': 17.7602, 'lng': 83.3203, 'city': 'Visakhapatnam'},
        {'name': 'Tata Power EV Charging - Dwaraka Nagar', 'lat': 17.7215, 'lng': 83.3126, 'city': 'Visakhapatnam'},
        {'name': 'Bharat Petroleum EV Hub - Beach Road', 'lat': 17.6941, 'lng': 83.2837, 'city': 'Visakhapatnam'},
        {'name': 'ChargePoint - RK Beach', 'lat': 17.6889, 'lng': 83.2699, 'city': 'Visakhapatnam'},
        {'name': 'IOCL EV Charging - Gajuwaka', 'lat': 17.6297, 'lng': 83.2189, 'city': 'Visakhapatnam'},
        # Vijayawada
        {'name': 'EV Zone - MG Road', 'lat': 16.5062, 'lng': 80.6480, 'city': 'Vijayawada'},
        {'name': 'Tata Power - Benz Circle', 'lat': 16.5114, 'lng': 80.6306, 'city': 'Vijayawada'},
        {'name': 'Bharat Petroleum - Governorpet', 'lat': 16.5186, 'lng': 80.6197, 'city': 'Vijayawada'},
        # Hyderabad
        {'name': 'EV Charging - Jubilee Hills', 'lat': 17.4239, 'lng': 78.4088, 'city': 'Hyderabad'},
        {'name': 'Tata Power - Gachibowli', 'lat': 17.4401, 'lng': 78.3487, 'city': 'Hyderabad'},
        {'name': 'ChargePoint - Hitech City', 'lat': 17.4415, 'lng': 78.3912, 'city': 'Hyderabad'},
        {'name': 'IOCL - Madhapur', 'lat': 17.4489, 'lng': 78.3908, 'city': 'Hyderabad'},
        {'name': 'Bharat Petroleum - Cyberabad', 'lat': 17.4544, 'lng': 78.3696, 'city': 'Hyderabad'},
        # Mumbai
        {'name': 'Tata Power - Nariman Point', 'lat': 18.9438, 'lng': 72.8234, 'city': 'Mumbai'},
        {'name': 'EV Charging - Bandra Kurla', 'lat': 19.0544, 'lng': 72.8517, 'city': 'Mumbai'},
        {'name': 'ChargePoint - Andheri East', 'lat': 19.1197, 'lng': 72.8468, 'city': 'Mumbai'},
        # Delhi
        {'name': 'EV Charging - Connaught Place', 'lat': 28.6315, 'lng': 77.2197, 'city': 'Delhi'},
        {'name': 'Tata Power - Nehru Place', 'lat': 28.5492, 'lng': 77.2561, 'city': 'Delhi'},
        {'name': 'IOCL - Rajouri Garden', 'lat': 28.6469, 'lng': 77.1193, 'city': 'Delhi'},
        # Bangalore
        {'name': 'EV Charging - MG Road', 'lat': 12.9755, 'lng': 77.6060, 'city': 'Bangalore'},
        {'name': 'Tata Power - Whitefield', 'lat': 12.9698, 'lng': 77.7499, 'city': 'Bangalore'},
        {'name': 'ChargePoint - Koramangala', 'lat': 12.9352, 'lng': 77.6245, 'city': 'Bangalore'},
        # Chennai
        {'name': 'EV Charging - T Nagar', 'lat': 13.0418, 'lng': 80.2341, 'city': 'Chennai'},
        {'name': 'Tata Power - Anna Nagar', 'lat': 13.0838, 'lng': 80.2696, 'city': 'Chennai'},
        # Pune
        {'name': 'EV Charging - Koregaon Park', 'lat': 18.5362, 'lng': 73.9109, 'city': 'Pune'},
        {'name': 'Tata Power - Hinjewadi', 'lat': 18.5907, 'lng': 73.7387, 'city': 'Pune'},
    ]
    
    # Calculate distance to each station and sort by proximity
    def haversine_distance(lat1, lon1, lat2, lon2):
        """Calculate distance between two points in km"""
        R = 6371  # Earth's radius in km
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        delta_lat = math.radians(lat2 - lat1)
        delta_lon = math.radians(lon2 - lon1)
        
        a = math.sin(delta_lat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return R * c
    
    # Add distance to each station
    stations_with_distance = []
    for station in charging_stations_db:
        dist = haversine_distance(lat, lng, station['lat'], station['lng'])
        station['distance'] = round(dist, 1)
        stations_with_distance.append(station)
    
    # Sort by distance and return nearest 'count' stations
    stations_with_distance.sort(key=lambda x: x['distance'])
    return stations_with_distance[:count]


@app.route('/calculate_route', methods=['POST'])
def calculate_route_new():
    """
    Calculate optimal route between two points using A* algorithm.
    
    Expected JSON input:
    {
        "start_lat": float,
        "start_lng": float,
        "end_lat": float,
        "end_lng": float,
        "vehicle": {
            "battery_capacity_kwh": float,
            "current_battery_percent": float,
            "efficiency_kwh_per_km": float
        }
    }
    
    Returns:
    {
        "status": "success",
        "routes": {
            "shortest": {...},
            "energy_efficient": {...},
            "fastest": {...}
        }
    }
    """
    logger.info("=== /calculate_route called ===")
    
    # Get JSON data
    data = request.get_json()
    
    if not data:
        logger.error("No JSON data provided")
        return jsonify({"status": "error", "error": "No JSON data provided"}), 400
    
    # Support both origin/destination and start_lat/start_lng formats
    origin = data.get('origin')
    destination = data.get('destination')
    
    if origin and destination:
        start_lat = origin.get('lat') or origin.get('latitude')
        start_lng = origin.get('lng') or origin.get('lon') or origin.get('longitude')
        end_lat = destination.get('lat') or destination.get('latitude')
        end_lng = destination.get('lng') or destination.get('lon') or destination.get('longitude')
    else:
        start_lat = data.get('start_lat')
        start_lng = data.get('start_lng')
        end_lat = data.get('end_lat')
        end_lng = data.get('end_lng')
    
    # Get vehicle parameters
    vehicle_data = data.get('vehicle', {})
    battery_capacity = vehicle_data.get('battery_capacity_kwh', 60)
    battery_percent = vehicle_data.get('current_battery_percent', 75)
    vehicle_mass = vehicle_data.get('vehicle_mass_kg', 1800)  # Default EV mass
    drag_coefficient = vehicle_data.get('drag_coefficient', 0.28)  # Default Cd for SUVs
    efficiency = vehicle_data.get('efficiency_kwh_per_km', 0.15)  # Default 0.15 kWh/km
    
    # Validate required fields
    if start_lat is None or start_lng is None or end_lat is None or end_lng is None:
        logger.error("Missing required coordinates")
        return jsonify({
            "status": "error", 
            "error": "Missing required coordinates. Required: origin.lat, origin.lng, destination.lat, destination.lng"
        }), 400
    
    try:
        start_lat = float(start_lat)
        start_lng = float(start_lng)
        end_lat = float(end_lat)
        end_lng = float(end_lng)
    except (ValueError, TypeError) as e:
        logger.error(f"Invalid coordinate format: {e}")
        return jsonify({"status": "error", "error": "Invalid coordinate format"}), 400
    
    # Validate coordinate ranges
    if not (-90 <= start_lat <= 90) or not (-90 <= end_lat <= 90):
        return jsonify({"status": "error", "error": "Latitude must be between -90 and 90"}), 400
    if not (-180 <= start_lng <= 180) or not (-180 <= end_lng <= 180):
        return jsonify({"status": "error", "error": "Longitude must be between -180 and 180"}), 400
    
    try:
        # Determine which city to use based on coordinates
        start_city = get_city_for_coordinates(start_lat, start_lng)
        end_city = get_city_for_coordinates(end_lat, end_lng)
        
        # Use the city that covers start point
        city = start_city
        
        logger.info(f"Using city network: {city}")
        
        # Load graph for the city (cached)
        try:
            G = load_graph_for_city(city)
        except Exception as e:
            logger.error(f"Failed to load city network: {e}")
            return jsonify({
                "status": "error", 
                "error": f"Could not load road network for {city}. Please try again or select a different city."
            }), 500
        
        logger.info(f"Network ready: {len(G.nodes)} nodes, {len(G.edges)} edges")
        
        # Find nearest nodes to start and end coordinates
        source_node = ox.distance.nearest_nodes(G, start_lng, start_lat)
        target_node = ox.distance.nearest_nodes(G, end_lng, end_lat)
        
        logger.info(f"Source node: {source_node}")
        logger.info(f"Target node: {target_node}")
        
        if source_node is None or target_node is None:
            logger.error("Could not find nearest road nodes")
            return jsonify({"status": "error", "error": "Could not find nearest road nodes to the given coordinates"}), 400
        
        # Calculate all three types of routes
        routes = {}
        
        # 1. Shortest Distance Route (using length as weight)
        logger.info("Calculating shortest route...")
        shortest_route = nx.astar_path(G, source_node, target_node, weight='length')
        routes['shortest'] = calculate_route_details(G, shortest_route, efficiency)
        
        # 2. Energy Efficient Route (using length as proxy, will calculate energy)
        logger.info("Calculating energy efficient route...")
        energy_route = nx.astar_path(G, source_node, target_node, weight='length')
        routes['energy_efficient'] = calculate_route_details(G, energy_route, efficiency)
        
        # 3. Fastest Route (using travel_time as weight)
        logger.info("Calculating fastest route...")
        try:
            fastest_route = nx.astar_path(G, source_node, target_node, weight='travel_time')
            routes['fastest'] = calculate_route_details(G, fastest_route, efficiency)
        except Exception as e:
            logger.warning(f"Could not calculate fastest route: {e}, using shortest")
            routes['fastest'] = routes['shortest']
        
        # Calculate remaining battery
        current_battery_kwh = (battery_percent / 100) * battery_capacity
        
        # Calculate battery remaining for each route
        for route_key in routes:
            route = routes[route_key]
            if route and 'energy_kwh' in route:
                battery_remaining = current_battery_kwh - route['energy_kwh']
                route['battery_remaining_kwh'] = max(0, round(battery_remaining, 2))
                route['battery_remaining_percent'] = max(0, round((battery_remaining / battery_capacity) * 100, 1))
        
        # Find nearby EV charging stations (simulated for India)
        charging_stations = find_nearby_charging_stations(end_lat, end_lng)
        
        # Check if battery is low and suggest charging
        low_battery_alert = None
        best_route = routes['shortest']
        if best_route and best_route.get('battery_remaining_percent', 100) < 20:
            low_battery_alert = {
                'message': 'Low battery! Consider charging at destination.',
                'nearest_station': charging_stations[0] if charging_stations else None
            }
        
        # Select best route (shortest by default)
        best_route_type = 'shortest'
        
        # Return success response
        return jsonify({
            "status": "success",
            "routes": routes,
            "best_route": best_route_type,
            "charging_stations": charging_stations,
            "low_battery_alert": low_battery_alert,
            "vehicle": {
                "battery_capacity_kwh": battery_capacity,
                "current_battery_percent": battery_percent,
                "current_battery_kwh": current_battery_kwh,
                "efficiency_kwh_per_km": efficiency,
                "vehicle_mass_kg": vehicle_mass,
                "drag_coefficient": drag_coefficient
            }
        })
        
    except nx.NetworkXNoPath:
        logger.error("No path found between the given locations")
        return jsonify({"status": "error", "error": "No path found between the given locations. Please try different locations."}), 404
    except Exception as e:
        logger.error(f"Route calculation error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({"status": "error", "error": str(e)}), 500


def calculate_route_details(G, route, efficiency_kwh_per_km):
    """Calculate route details including distance, time, and energy"""
    if not route or len(route) < 2:
        return None
    
    route_coords = []
    total_distance = 0
    total_time = 0
    speeds = []
    
    for i in range(len(route) - 1):
        u = route[i]
        v = route[i + 1]
        
        u_data = G.nodes[u]
        v_data = G.nodes[v]
        
        # Add coordinates (lat, lng format)
        route_coords.append([u_data['y'], u_data['x']])
        
        # Get edge data
        edge_data = G.edges[u, v, 0]
        distance = edge_data.get('length', 0) / 1000  # Convert meters to km
        travel_time = edge_data.get('travel_time', 0) / 60  # Convert seconds to minutes
        speed = edge_data.get('speed_kph', 40)
        
        total_distance += distance
        total_time += travel_time
        speeds.append(speed)
    
    # Add final point
    final_node = route[-1]
    final_data = G.nodes[final_node]
    route_coords.append([final_data['y'], final_data['x']])
    
    # Calculate energy using formula: Energy = Distance × Efficiency
    energy_kwh = total_distance * efficiency_kwh_per_km
    
    avg_speed = sum(speeds) / len(speeds) if speeds else 40
    
    return {
        "route": route_coords,
        "distance_km": round(total_distance, 2),
        "time_min": round(total_time, 1),
        "energy_kwh": round(energy_kwh, 2),
        "avg_speed_kph": round(avg_speed, 1)
    }


if __name__ == '__main__':
    # Load global graph at startup
    load_global_graph()
    app.run(debug=True, host='0.0.0.0', port=5001)
