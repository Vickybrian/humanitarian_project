# sustainable_transport.py
# AI for Sustainable Cities - SDG 11 Transport Solution
# PLP Academy Assignment - Machine Learning for Sustainable Development

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

print("🚍 AI for Sustainable Cities - SDG 11 Transport Solution")
print("=" * 60)

# Generate sample urban transport data
np.random.seed(42)
n_areas = 500

data = {
    'area_id': range(1, n_areas + 1),
    'population_density': np.random.normal(5000, 1500, n_areas),
    'avg_income': np.random.normal(40000, 10000, n_areas),
    'bus_routes': np.random.randint(1, 20, n_areas),
    'bike_lanes_km': np.random.uniform(0, 10, n_areas),
    'car_ownership': np.random.uniform(0.1, 0.9, n_areas),
    'distance_to_center': np.random.uniform(1, 15, n_areas)
}

df = pd.DataFrame(data)

# Calculate target variables (simulating real relationships)
df['public_transport_usage'] = (
    0.4 * df['population_density'] / 1000 +
    0.3 * (1 - df['car_ownership']) * 100 +
    0.2 * df['bus_routes'] +
    0.1 * df['bike_lanes_km'] * 5 +
    np.random.normal(0, 8, n_areas)
)

df['co2_emissions'] = (
    0.6 * df['car_ownership'] * 80 +
    0.3 * df['distance_to_center'] * 3 +
    0.1 * (100 - df['public_transport_usage']) / 2 +
    np.random.normal(0, 12, n_areas)
)

df['transport_efficiency'] = (
    df['public_transport_usage'] * 0.7 - 
    df['co2_emissions'] * 0.3 +
    np.random.normal(50, 15, n_areas)
)

print("📊 Dataset Overview:")
print(f"Number of urban areas analyzed: {len(df)}")
print(f"Average public transport usage: {df['public_transport_usage'].mean():.1f}%")
print(f"Average CO2 emissions: {df['co2_emissions'].mean():.1f}")
print()

# Prepare features for ML
features = ['population_density', 'avg_income', 'bus_routes', 'bike_lanes_km', 'car_ownership', 'distance_to_center']
X = df[features]
y_usage = df['public_transport_usage']
y_emissions = df['co2_emissions']

# Train-test split
X_train, X_test, y_usage_train, y_usage_test = train_test_split(X, y_usage, test_size=0.2, random_state=42)
X_train, X_test, y_emissions_train, y_emissions_test = train_test_split(X, y_emissions, test_size=0.2, random_state=42)

# Train ML models
print("🤖 Training Machine Learning Models...")

# Model for public transport usage
usage_model = RandomForestRegressor(n_estimators=100, random_state=42)
usage_model.fit(X_train, y_usage_train)
usage_predictions = usage_model.predict(X_test)

# Model for CO2 emissions
emissions_model = RandomForestRegressor(n_estimators=100, random_state=42)
emissions_model.fit(X_train, y_emissions_train)
emissions_predictions = emissions_model.predict(X_test)

print("✅ Models trained successfully!")
print()

# Evaluate models
usage_mae = mean_absolute_error(y_usage_test, usage_predictions)
usage_r2 = r2_score(y_usage_test, usage_predictions)

emissions_mae = mean_absolute_error(y_emissions_test, emissions_predictions)
emissions_r2 = r2_score(y_emissions_test, emissions_predictions)

print("📈 Model Performance Results:")
print(f"Public Transport Usage Prediction:")
print(f"  - MAE: {usage_mae:.2f}")
print(f"  - R² Score: {usage_r2:.2f}")

print(f"CO2 Emissions Prediction:")
print(f"  - MAE: {emissions_mae:.2f}")
print(f"  - R² Score: {emissions_r2:.2f}")
print()

# Cluster analysis for urban areas
print("🏙️ Clustering Urban Areas for Targeted Interventions...")
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X)

df['cluster'] = clusters

print("Urban Clusters Identified:")
for i in range(4):
    cluster_data = df[df['cluster'] == i]
    print(f"Cluster {i+1}: {len(cluster_data)} areas")
    print(f"  Avg Transport Usage: {cluster_data['public_transport_usage'].mean():.1f}%")
    print(f"  Avg CO2 Emissions: {cluster_data['co2_emissions'].mean():.1f}")
print()

# Generate AI recommendations
print("💡 AI-Powered Recommendations for Sustainable Transport:")
recommendations = []

for cluster_id in range(4):
    cluster_data = df[df['cluster'] == cluster_id]
    
    avg_usage = cluster_data['public_transport_usage'].mean()
    avg_emissions = cluster_data['co2_emissions'].mean()
    avg_cars = cluster_data['car_ownership'].mean()
    avg_bikes = cluster_data['bike_lanes_km'].mean()
    
    print(f"\n📋 Recommendations for Cluster {cluster_id + 1}:")
    print(f"   Characteristics: {len(cluster_data)} areas, {avg_usage:.1f}% transport usage, {avg_emissions:.1f} emissions")
    
    if avg_usage < 40:
        print("   🚍 PRIORITY: Increase public transport accessibility and frequency")
    if avg_emissions > 70:
        print("   🌱 PRIORITY: Implement emission reduction strategies")
    if avg_cars > 0.7:
        print("   🚗 ACTION: Promote car-sharing and public transport incentives")
    if avg_bikes < 2:
        print("   🚲 ACTION: Expand bike lane infrastructure")
    
    recommendations.append({
        'cluster': cluster_id + 1,
        'priority_actions': 3 if avg_usage < 40 else 2,
        'impact_potential': 'High' if avg_emissions > 70 else 'Medium'
    })

# Create visualization
print("\n📊 Generating Results Visualization...")
plt.figure(figsize=(15, 10))

# Plot 1: Transport usage vs emissions colored by cluster
plt.subplot(2, 2, 1)
scatter = plt.scatter(df['public_transport_usage'], df['co2_emissions'], c=df['cluster'], cmap='viridis', alpha=0.7)
plt.xlabel('Public Transport Usage (%)')
plt.ylabel('CO2 Emissions')
plt.title('Transport Usage vs CO2 Emissions\n(Colored by Cluster)')
plt.colorbar(scatter, label='Cluster')

# Plot 2: Feature importance
plt.subplot(2, 2, 2)
importance = usage_model.feature_importances_
feature_names = features
sorted_idx = np.argsort(importance)

plt.barh(range(len(sorted_idx)), importance[sorted_idx])
plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
plt.xlabel('Feature Importance')
plt.title('Factors Affecting Transport Usage')

# Plot 3: Cluster characteristics
plt.subplot(2, 2, 3)
cluster_usage = [df[df['cluster'] == i]['public_transport_usage'].mean() for i in range(4)]
cluster_emissions = [df[df['cluster'] == i]['co2_emissions'].mean() for i in range(4)]

x = np.arange(4)
width = 0.35

plt.bar(x - width/2, cluster_usage, width, label='Transport Usage (%)', alpha=0.7)
plt.bar(x + width/2, cluster_emissions, width, label='CO2 Emissions', alpha=0.7)
plt.xlabel('Cluster')
plt.title('Average Metrics by Cluster')
plt.legend()

# Plot 4: Model performance
plt.subplot(2, 2, 4)
models = ['Transport Usage', 'CO2 Emissions']
r2_scores = [usage_r2, emissions_r2]

bars = plt.bar(models, r2_scores, color=['skyblue', 'lightcoral'], alpha=0.7)
plt.ylim(0, 1)
plt.ylabel('R² Score')
plt.title('Model Prediction Accuracy')

# Add value labels on bars
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{score:.2f}', 
             ha='center', va='bottom')

plt.tight_layout()
plt.savefig('sdg11_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("=" * 60)
print("🎯 SDG 11 IMPACT SUMMARY")
print("=" * 60)
print(f"✅ Analyzed {len(df)} urban areas")
print(f"✅ Identified 4 distinct urban clusters for targeted action")
print(f"✅ Achieved {usage_r2:.1%} accuracy in transport usage prediction")
print(f"✅ Achieved {emissions_r2:.1%} accuracy in emissions prediction")
print(f"✅ Generated {len(recommendations)} cluster-specific action plans")
print()
print("🌍 This AI solution directly supports SDG 11 by enabling:")
print("   - Data-driven urban transport planning")
print("   - Targeted emission reduction strategies")
print("   - Sustainable mobility optimization")
print("   - Evidence-based policy recommendations")
print()
print("📁 Results saved to 'sdg11_results.png'")
print("🚀 Assignment completed successfully!")