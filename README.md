# Plant Disease Detection Project

An AI-powered web application built with TensorFlow and Streamlit to detect plant diseases from leaf images and provide actionable treatment suggestions.

## Features
- **CNN Classification**: Uses MobileNetV2 (Transfer Learning) for high-accuracy disease detection.
- **Support for Multiple Plants**: Detects diseases in Apple, Corn, Potato, and Tomato.
- **Treatment Advice**: Provides detailed descriptions and suggestions for each detected disease.
- **Beautiful UI**: Interactive and responsive interface built with Streamlit.

## Tech Stack
- **Framework**: TensorFlow / Keras
- **UI**: Streamlit
- **Processing**: Pillow, NumPy
- **Dataset**: PlantVillage (subset used for demo)

## Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd plant-disease-detection
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## Training

If you have a dataset, you can train the model using:
```bash
python train.py
```
Ensure your dataset is organized in subfolders corresponding to the class names defined in `disease_data.py`.

## Deployment

### Deploy to Streamlit Cloud (Recommended)
1. Push this project to a **GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Click "New app" and select your repository.
4. Set the main file path to `app.py`.
5. Click **Deploy**!

## License
MIT License
