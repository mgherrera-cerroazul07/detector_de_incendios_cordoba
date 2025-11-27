
import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
from PIL import Image

# Configuración
st.set_page_config(page_title="Detector de Incendios", page_icon="🔥", layout="wide")
st.markdown("<style>.stApp { background-color: #0E1117; }</style>", unsafe_allow_html=True)

# Cargar modelo
@st.cache_resource
def load_model():
    try: return YOLO('best.pt')
    except: return None

# Barra Lateral
with st.sidebar:
    st.title("🎛️ Configuración")
    confianza = st.slider("Sensibilidad", 0.0, 1.0, 0.4)
    st.info("Sistema de Alerta Temprana - Córdoba")

# Principal
st.title("🔥 Detector de Incendios - Córdoba")
model = load_model()

if model is None:
    st.error("⚠️ Error: Falta el archivo 'best.pt' en el repositorio.")
else:
    uploaded_file = st.file_uploader("Sube un video MP4", type=['mp4'])
    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)
        video_place = st.empty()
        status_place = st.empty()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            results = model(frame, conf=confianza)
            annotated_frame = results[0].plot()
            
            if len(results[0].boxes) > 0:
                status_place.markdown('🚨 **ALERTA: HUMO DETECTADO**')
            else:
                status_place.markdown('✅ **ZONA SEGURA**')
            
            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            video_place.image(frame_rgb, use_container_width=True)
        cap.release()
