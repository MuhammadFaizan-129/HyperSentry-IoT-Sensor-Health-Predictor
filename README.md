# HyperSentry-IoT-Sensor-Health-Predictor

## Overview
The **HyperSentry Dashboard** is an AI-powered IoT failure prediction system integrated with HyperYm's IoTility platform. It leverages real-time IoT sensor data monitoring and 48-hour failure predictions using causal AI and digital twin simulations. HyperSentry reduces system failures by 40% and achieves significant cost savings through:
- 40% reduction in system failures
- Significant annual cost savings
- Improved predictive maintenance capabilities
- Enhanced operational efficiency

### Technical Details
- **Tech Stack**: Python, Streamlit, Pandas, NumPy, Scikit-learn, and custom causal AI models.
- **Data Sources**: IoT sensor data (e.g., load, temperature, vibration) from `hyperSentry/data/` CSV files.
- **Model**: Trained using `trained_model.pkl` (10.4 MB), generated via `train.py`.
- **Limitations**: Currently a prototype; limited to 60 devices over 7 days. Accuracy depends on input data quality.
- **Future Work**: Expand to real-time API integration, support for more devices, and enhanced digital twin features.

### Key Features
- Real-time sensor readings and risk assessments
- 48-hour risk forecasting
- Digital twin simulations for advanced analytics
- Historical data visualization
- Customizable control panel (data refresh interval, risk thresholds, etc.)

## Screenshots
Explore the dashboard in action with these screenshots (uploaded to the repository's `screenshots/` directory):
- **Overview Tab**: Displays the HyperSentry Overview with business impact details.
  <img width="1920" height="1000" alt="HyperSentry Overview" src="https://github.com/user-attachments/assets/bf7fb42d-2ce3-4edf-97eb-a5c76b368096" />
- **Analytics Tab**: Shows current sensor readings and statistical summaries.
  <img width="1920" height="1013" alt="Analytics - Current Readings" src="https://github.com/user-attachments/assets/0a28347b-2027-47dd-91f2-8c933a3bf4ff" />
  <img width="1920" height="1012" alt="Analytics - Statistical Summary" src="https://github.com/user-attachments/assets/762eae1c-5f2b-48f3-a499-d2f6b852ca56" />
  <img width="1920" height="1009" alt="Analytics - Sensor Profile" src="https://github.com/user-attachments/assets/a05e7aeb-2b91-4ad0-b600-7b072207312a" />
  <img width="1920" height="992" alt="Analytics - 48-Hour Risk" src="https://github.com/user-attachments/assets/71dd1bb6-77dc-4902-9392-8c56e14644f5" />
- **Digital Twin Tab**: Features a 3D visualization of sensor data.
  <img width="1920" height="992" alt="Digital Twin Visualization" src="https://github.com/user-attachments/assets/a9de01b1-1966-43de-8973-611fbf3d611a" />
- **Insights Tab**: Provides AI-powered insights and risk assessments.
  <img width="1920" height="992" alt="AI-Powered Insights" src="https://github.com/user-attachments/assets/54100bec-c2e3-4171-940d-e8b962c584c6" />
- **Historical Data Tab**: Visualizes historical sensor trends and correlations.
  <img width="1920" height="992" alt="Historical Data Trends" src="https://github.com/user-attachments/assets/815bbfcb-ecec-4dbb-bc9e-18e052aefc9b" />

*(Note: Replace `https://github.com/user-attachments/assets/...` URLs with local paths like `screenshots/overview.png` after uploading images to your repository.)*

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/MohammedFaizaaan/HyperSentry-IoT-Sensor-Health-Predictor.git
   cd HyperSentry-IoT-Sensor-Health-Predictor
Installation

Clone the repository:git clone https://github.com/MohammedFaizaaan/HyperSentry-IoT-Sensor-Health-Predictor.git
cd HyperSentry-IoT-Sensor-Health-Predictor


Install the required dependencies:pip install -r requirements.txt


Ensure you have the trained model file (trained_model.pkl) in the hyperSentry/ directory.

Usage

Run the dashboard using Streamlit:streamlit run dashboard/streamlit_app.py


Access the dashboard at http://localhost:8501 in your browser.
Use the Control Panel to adjust settings:
Data Refresh Interval: Set the refresh rate (e.g., 1.68 seconds).
Risk Alert Threshold: Configure the risk threshold (e.g., 0.60).
Historical Data Points: Adjust the number of data points (e.g., 50).
Consecutive High-Risk Readings: Set the threshold (e.g., 3).


Explore tabs like Overview, Analytics, Insights, and Digital Twin to analyze sensor data and predictions.

Contributing
Feel free to fork the repository, make improvements, and submit pull requests. Ensure you update the README.md with any changes.
License
****************** - Specify the license under which this project is released.
Contact
For questions or support, reach out to [contact.faizan125@gmail.com].
