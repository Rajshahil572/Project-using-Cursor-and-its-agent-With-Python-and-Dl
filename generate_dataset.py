"""
Car Price Dataset Generator
Generates a realistic car price dataset with various features
"""
import pandas as pd
import numpy as np
from datetime import datetime

def generate_car_dataset(n_samples=5000):
    """Generate a realistic car price dataset"""
    np.random.seed(42)
    
    # Car brands and models
    brands = ['Toyota', 'Honda', 'Ford', 'BMW', 'Mercedes-Benz', 'Audi', 'Volkswagen', 
              'Hyundai', 'Nissan', 'Chevrolet', 'Kia', 'Mazda', 'Subaru', 'Lexus', 
              'Jeep', 'Volvo', 'Tesla', 'Porsche', 'Jaguar', 'Land Rover']
    
    models = ['Sedan', 'SUV', 'Hatchback', 'Coupe', 'Convertible', 'Wagon', 'Pickup']
    
    # Fuel types
    fuel_types = ['Petrol', 'Diesel', 'Electric', 'Hybrid']
    
    # Transmission types
    transmissions = ['Manual', 'Automatic', 'CVT']
    
    # Owner types
    owner_types = ['First', 'Second', 'Third', 'Fourth & Above']
    
    data = []
    
    for i in range(n_samples):
        brand = np.random.choice(brands)
        model_type = np.random.choice(models)
        fuel = np.random.choice(fuel_types)
        transmission = np.random.choice(transmissions)
        owner = np.random.choice(owner_types)
        
        # Age (years)
        age = np.random.randint(0, 20)
        
        # Kilometers driven (based on age)
        km_driven = int(np.random.normal(age * 15000, age * 5000))
        km_driven = max(0, km_driven)
        
        # Engine size (cc)
        engine_sizes = [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 3000, 3500, 4000]
        engine = np.random.choice(engine_sizes)
        
        # Power (bhp) - correlated with engine size
        power = int(engine * np.random.uniform(0.08, 0.12))
        
        # Seats
        seats = np.random.choice([2, 4, 5, 6, 7, 8])
        
        # Mileage (kmpl) - inversely related to engine size
        mileage = np.random.normal(25 - (engine/1000) * 2, 3)
        mileage = max(8, min(35, mileage))
        
        # Base price calculation (simplified)
        base_price = 0
        
        # Brand premium
        premium_brands = ['BMW', 'Mercedes-Benz', 'Audi', 'Porsche', 'Jaguar', 'Land Rover', 'Lexus', 'Tesla']
        if brand in premium_brands:
            base_price += np.random.uniform(800000, 1500000)
        elif brand in ['Toyota', 'Honda', 'Ford', 'Volkswagen']:
            base_price += np.random.uniform(400000, 800000)
        else:
            base_price += np.random.uniform(200000, 600000)
        
        # Model type premium
        if model_type in ['SUV', 'Convertible']:
            base_price += np.random.uniform(200000, 400000)
        elif model_type == 'Pickup':
            base_price += np.random.uniform(100000, 300000)
        
        # Engine size premium
        base_price += engine * np.random.uniform(50, 150)
        
        # Power premium
        base_price += power * np.random.uniform(2000, 4000)
        
        # Fuel type adjustment
        if fuel == 'Electric':
            base_price += np.random.uniform(300000, 500000)
        elif fuel == 'Hybrid':
            base_price += np.random.uniform(100000, 200000)
        
        # Depreciation based on age
        depreciation_rate = 0.15  # 15% per year
        price = base_price * ((1 - depreciation_rate) ** age)
        
        # Depreciation based on km_driven
        km_depreciation = (km_driven / 100000) * 0.05
        price = price * (1 - km_depreciation)
        
        # Owner type depreciation
        owner_depreciation = {'First': 0, 'Second': 0.05, 'Third': 0.10, 'Fourth & Above': 0.15}
        price = price * (1 - owner_depreciation[owner])
        
        # Add some randomness
        price = price * np.random.uniform(0.85, 1.15)
        
        # Ensure minimum price
        price = max(50000, price)
        
        data.append({
            'brand': brand,
            'model': model_type,
            'age': age,
            'km_driven': km_driven,
            'fuel_type': fuel,
            'transmission': transmission,
            'owner_type': owner,
            'engine': engine,
            'power': power,
            'seats': seats,
            'mileage': round(mileage, 1),
            'price': int(price)
        })
    
    df = pd.DataFrame(data)
    return df

if __name__ == '__main__':
    print("Generating car price dataset...")
    df = generate_car_dataset(5000)
    df.to_csv('data/car_data.csv', index=False)
    print(f"Dataset generated with {len(df)} samples")
    print(f"\nDataset saved to 'data/car_data.csv'")
    print(f"\nDataset Preview:")
    print(df.head())
    print(f"\nDataset Statistics:")
    print(df.describe())

