# EV Route Planner - Energy Efficient Navigation for India

A production-ready AI-based Energy Efficient EV Route Planner Web App for India, built with Flask (Python) backend and modern HTML/CSS/JS frontend.

![EV Route Planner](screenshots/running_app.png)

## 🚗 Features

### Frontend
- **Modern Dark UI** with glassmorphism styling
- **Three Route Types**: Shortest (🔴 RED), Energy Optimal (🟢 GREEN), Fastest (🟡 YELLOW)
- **Live Statistics Display**:
  - Distance (km)
  - Time (minutes)
  - Energy (kWh)
  - Average Speed (km/h)
  - Battery at Destination with progress bar
- **Real GPS Button**: "Use My Live Location"
- **Autocomplete** for Indian cities (20+ cities)
- **Leaflet.js** interactive map
- **Animated route drawing**
- **EV Charging Stations** displayed on map
- **"Open in Google Maps"** button
- **Low Battery Alert**: Suggests nearest charging station if battery < 20%
- **Fully Responsive** design (mobile-friendly)
- **GPS Status Indicator**: Red = Inactive, Green = Active

### Backend (Flask - Python)
- **OSMnx** integration for road network data (Visakhapatnam, India)
- **NetworkX** for graph operations
- **A* Algorithm** for route calculation
- **Energy Model**: `energy_kwh = distance_km × 0.18`
- **Returns JSON**:
  ```json
  {
    "distance": "km",
    "time": "minutes", 
    "energy": "kWh",
    "avg_speed": "km/h",
    "battery_remaining": "kWh",
    "route_coordinates": [[lat,lng],...],
    "charging_stations": [...]
  }
  ```
- **CORS enabled** for cross-origin requests
- **Automatic city detection** from coordinates

## 📁 Project Structure

```
ev_project/
├── BACKEND/
│   ├── app.py              # Flask backend with A* routing
│   ├── energy_model.py     # ML energy prediction model
│   └── requirements.txt    # Python dependencies
├── FRONTEND/
│   └── index.html          # Complete frontend (HTML/CSS/JS)
├── cache/                  # Cached road networks
├── screenshots/            # App screenshots
└── README.md               # This file
```

## 🛠️ Installation & Running

### Prerequisites
- Python 3.8+
- pip

### Backend Setup

```bash
# Navigate to backend directory
cd BACKEND

# Install dependencies
pip install -r requirements.txt

# Run the Flask server (port 5001)
python app.py
```

### Frontend Setup

```bash
# Navigate to frontend directory (in a new terminal)
cd FRONTEND

# Start HTTP server (port 8000)
python -m http.server 8000
```

### Access the App
Open browser: **http://localhost:8000**

## 🔧 API Endpoints

### POST /calculate_route
Calculate optimal route between two points.

**Request:**
```json
{
  "origin": {"lat": 17.6868, "lng": 83.2185},
  "destination": {"lat": 17.75, "lng": 83.35},
  "vehicle": {
    "battery_capacity_kwh": 60,
    "current_battery_percent": 75
  }
}
```

**Response:**
```json
{
  "status": "success",
  "routes": {
    "shortest": {...},
    "energy_efficient": {...},
    "fastest": {...}
  },
  "charging_stations": [...],
  "low_battery_alert": {...}
}
```

## 🧪 Testing

### Test with curl:
```bash
curl -X POST http://localhost:5001/calculate_route \
  -H "Content-Type: application/json" \
  -d '{
    "origin": {"lat": 17.6868, "lng": 83.2185},
    "destination": {"lat": 17.75, "lng": 83.35},
    "vehicle": {"battery_capacity_kwh": 60, "current_battery_percent": 75}
  }'
```

## 📱 Supported Cities

- Visakhapatnam, AP
- Vijayawada, AP  
- Hyderabad, Telangana
- Mumbai, Maharashtra
- Delhi
- Bangalore, Karnataka
- Chennai, TN
- Kolkata, WB
- Pune, Maharashtra
- And 10+ more cities

## ⚡ Energy Model

The app uses an energy consumption model:
- **Base consumption**: 0.18 kWh per km
- **Battery capacity**: Configurable (default 60 kWh)
- **Low battery threshold**: 20%

## 🔒 Browser Compatibility

- ✅ Chrome
- ✅ Edge  
- ✅ Firefox
- ✅ Safari
- ✅ Mobile browsers (iOS/Android)

## 📄 License

MIT License
