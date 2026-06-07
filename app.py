import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os

# --- 1. PAGE CONFIG & THEME STATE ---
st.set_page_config(page_title="Skin Infection Identification & Guidance", layout="wide")

# Initialize theme in session state
if 'theme' not in st.session_state:
    st.session_state.theme = 'Dark' # Defaulting to Dark for the "More Darker" look

# Sidebar Settings
st.sidebar.title("🩺 Control Panel")
st.session_state.theme = st.sidebar.selectbox("UI Theme Mode", ["Dark", "Light"])

def apply_custom_design(mode):
    # DYNAMIC COLOR VARIABLES
    if mode == 'Dark':
        # Deep Charcoal/Navy Overlay for "More Darker" background
        bg_overlay = "rgba(10, 15, 25, 0.92)" 
        text_color = "#E0E6ED"
        card_bg = "rgba(30, 41, 59, 0.7)" # Slate color
        border_color = "rgba(255, 255, 255, 0.1)"
        report_bg = "rgba(15, 23, 42, 0.9)"
    else:
        # Standard Professional Light Medical Look
        bg_overlay = "rgba(240, 245, 250, 0.85)" 
        text_color = "#1E293B"
        card_bg = "rgba(255, 255, 255, 0.6)"
        border_color = "rgba(0, 0, 0, 0.1)"
        report_bg = "rgba(255, 255, 255, 0.95)"

    st.markdown(f"""
        <style>
        /* Main Background with Darkened Medical Pattern */
        .stApp {{
            background-image: linear-gradient({bg_overlay}, {bg_overlay}), 
                              url('https://img.freepik.com/free-vector/clean-medical-background_53876-116875.jpg');
            background-size: cover;
            background-attachment: fixed;
        }}

        /* Glassmorphism Main Container */
        .main-card {{
            background: {card_bg};
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border-radius: 24px;
            padding: 45px;
            border: 1px solid {border_color};
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.3);
            margin-bottom: 30px;
        }}

        /* Analysis Report Box */
        .report-box {{
            background: {report_bg};
            border-radius: 18px;
            padding: 30px;
            border-left: 10px solid #3474B5;
            color: {text_color};
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}

        /* Typography overrides */
        h1, h2, h3, p, span, label, .stMetric {{
            color: {text_color} !important;
            font-family: 'Inter', sans-serif;
        }}

        /* Customizing the file uploader to match dark theme */
        .stFileUploader section {{
            background-color: rgba(255, 255, 255, 0.03);
            border: 1px dashed {border_color};
            border-radius: 15px;
        }}
        </style>
    """, unsafe_allow_html=True)

apply_custom_design(st.session_state.theme)

@st.cache_resource
def load_all_models():
    import os
    model_path = 'skin_model_v2.keras'
    if os.path.isdir(model_path):
        if os.path.exists('skin_model_v2.keras.zip'):
            import shutil
            shutil.copyfile('skin_model_v2.keras.zip', 'fixed_model_v2.keras')
            model_path = 'fixed_model_v2.keras'
    model = tf.keras.models.load_model(model_path)
    model.build((None, 224, 224, 3))
    base_layer = model.get_layer('efficientnetv2-b0')
    last_conv_layer = base_layer.get_layer("top_activation")
    grad_model = tf.keras.models.Model(
        inputs=[base_layer.input],
        outputs=[last_conv_layer.output, base_layer.output]
    )
    return model, grad_model

model, grad_model = load_all_models()

@st.cache_resource
def load_embeddings_db():
    app_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else "."
    embeddings_path = os.path.join(app_dir, "embeddings.npz")
    if not os.path.exists(embeddings_path):
        embeddings_path = r"C:\Users\shriy\Desktop\embeddings.npz"
    if os.path.exists(embeddings_path):
        try:
            db_data = np.load(embeddings_path, allow_pickle=True)
            return db_data['paths'], db_data['labels'], db_data['embeddings']
        except Exception as e:
            return None, None, None
    return None, None, None

db_paths, db_labels, db_embeddings = load_embeddings_db()

# --- DATA MAPPINGS ---
import json
app_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else "."
mappings_path = os.path.join(app_dir, "label_mapping.json")
if not os.path.exists(mappings_path):
    mappings_path = r"C:\Users\shriy\Desktop\label_mapping.json"
temperature = 1.0
try:
    with open(mappings_path, 'r') as f:
        mapping_data = json.load(f)
        class_names = mapping_data["classes"]
        temperature = float(mapping_data.get("temperature", 1.0))
except Exception as e:
    temperature = 1.0
    class_names = [
        "Athlete's Foot", "Atopic Dermatitis", "Basal Cell Carcinoma", "Benign Keratosis", 
        "Burns", "Cellulitis", "Chickenpox", "Cutaneous Larva Migrans", "Eczema", 
        "Healthy Skin", "Impetigo", "Melanocytic Nevi", "Melanoma", "Nail Fungus", 
        "Psoriasis", "Ringworm", "Seborrheic Keratosis", "Shingles", "Warts"
    ]

clinical_guidance_map = {
    "Healthy Skin": {
        "guidance": "No active lesions or pathology detected. Continue regular skin care.",
        "precaution": "Apply broad-spectrum sunscreen (SPF 30+) daily and keep skin hydrated."
    },
    "Burns": {
        "guidance": "Keep the burn area clean and cool. Cover with a sterile, non-stick bandage.",
        "precaution": "Do not pop blisters or apply butter/creams. Seek emergency help for severe burns."
    },
    "Cellulitis": {
        "guidance": "Bacterial skin infection. Elevate the affected limb and keep it clean.",
        "precaution": "Requires prescription oral or IV antibiotics. Seek immediate medical care if redness spreads."
    },
    "Impetigo": {
        "guidance": "Highly contagious bacterial infection. Wash lesions with warm, soapy water.",
        "precaution": "Avoid scratching. Clean crusts gently and apply topical or oral antibiotics as prescribed."
    },
    "Athlete's Foot": {
        "guidance": "Fungal infection of the feet. Keep feet clean, dry, and cool.",
        "precaution": "Use over-the-counter or prescription antifungal creams and avoid sharing socks/shoes."
    },
    "Nail Fungus": {
        "guidance": "Fungal nail infection. Keep nails trimmed short and clean.",
        "precaution": "Avoid nail polish on infected nails and consult a doctor for oral antifungal treatments."
    },
    "Ringworm": {
        "guidance": "Fungal skin infection. Keep the area dry and clean.",
        "precaution": "Apply topical antifungal cream and avoid sharing clothes, towels, or bedding."
    },
    "Cutaneous Larva Migrans": {
        "guidance": "Parasitic skin hookworm infection. Avoid walking barefoot on contaminated soil.",
        "precaution": "Consult a physician for anti-parasitic medications (e.g. albendazole or ivermectin)."
    },
    "Chickenpox": {
        "guidance": "Viral infection. Take cool baths with baking soda or colloidal oatmeal to relieve itching.",
        "precaution": "Avoid scratching to prevent secondary bacterial infection or scarring. Isolate to prevent spread."
    },
    "Shingles": {
        "guidance": "Reactivated shingles virus. Keep rash clean and dry.",
        "precaution": "Seek prompt medical care for antiviral medication (ideally within 72 hours of rash onset)."
    },
    "Eczema": {
        "guidance": "Chronic inflammatory skin condition. Moisturize frequently with thick creams/ointments.",
        "precaution": "Avoid harsh soaps, fragrances, and known triggers. Apply topical steroids as prescribed."
    },
    "Melanoma": {
        "guidance": "Malignant skin cancer. Requires immediate biopsy and surgical intervention.",
        "precaution": "Consult an oncologist or dermatologist immediately. Strictly monitor ABCDE criteria."
    },
    "Atopic Dermatitis": {
        "guidance": "Allergic skin condition. Hydrate skin with regular emollient applications.",
        "precaution": "Avoid scratching to prevent secondary infections. Use mild, soap-free cleansers."
    },
    "Basal Cell Carcinoma": {
        "guidance": "Common slow-growing skin cancer. Requires surgical excision or topical therapy.",
        "precaution": "Consult a dermatologist for removal options. Practice strict sun protection."
    },
    "Melanocytic Nevi": {
        "guidance": "Benign moles. Normal skin structure.",
        "precaution": "Monitor periodically for changes in size, shape, or color using the ABCDE rules."
    },
    "Benign Keratosis": {
        "guidance": "Non-cancerous skin growth. Often cosmetic concern only.",
        "precaution": "No treatment required unless irritated. Can be removed via cryotherapy if needed."
    },
    "Psoriasis": {
        "guidance": "Autoimmune skin condition. Apply topical moisturizers, coal tar, or prescription steroid creams.",
        "precaution": "Avoid stress and skin injuries which trigger flare-ups. Phototherapy may be recommended."
    },
    "Seborrheic Keratosis": {
        "guidance": "Common non-cancerous skin growth. Appears waxy or 'stuck on'.",
        "precaution": "Consult a physician if it grows rapidly, bleeds, or becomes highly irritated."
    },
    "Warts": {
        "guidance": "Viral skin growth (HPV). Over-the-counter salicylic acid or cryotherapy can be used.",
        "precaution": "Highly contagious. Avoid picking warts and wash hands after touching them."
    }
}

def get_risk_explanation(label, score, level, redness, texture):
    if label == "Healthy Skin":
        return "Normal skin presentation. No signs of infection, inflammation, or malignant growths detected. Normal home care is recommended."
        
    explanation = f"Risk is classified as {level} based on a clinical severity score of {score}/100. "
    
    # Add physical descriptors
    descriptors = []
    if redness > 0.4:
        descriptors.append("high vascular redness (erythema)")
    elif redness > 0.15:
        descriptors.append("moderate localized redness")
        
    if texture > 0.4:
        descriptors.append("significant textural irregularity/roughness")
    elif texture > 0.15:
        descriptors.append("slight surface texture irregularity")
        
    if descriptors:
        explanation += "Key features observed in the lesion include: " + ", and ".join(descriptors) + ". "
        
    # Add disease-specific notes
    if level in ["Critical", "High"]:
        explanation += f"The predicted pathogen or condition ({label}) exhibits severe clinical characteristics. A prompt in-person dermatological evaluation or visit to an urgent care facility is highly recommended."
    elif level == "Medium":
        explanation += f"Features match standard clinical profiles of {label}. It is recommended to monitor the area closely for any spreading, changes in shape/color, and consult a physician if symptoms persist."
    else:
        explanation += f"Features indicate a mild or early-stage presentation of {label}. Maintain proper hygiene, avoid scratching the lesion, and monitor for changes."
        
    return explanation

# --- 2. HEADER SECTION ---
st.markdown('<div class="main-card">', unsafe_allow_html=True)
st.title("🛡️ DermaAI Skin Diagnostic Interface")
st.write(f"Advanced Neural Diagnostic Interface — Mode: **{st.session_state.theme}**")

uploaded_file = st.file_uploader("Upload image for deep-scan analysis...", type=["jpg", "png", "jpeg"])
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    orig_img_array = np.array(image)
    img_array = np.array(image.resize((224, 224)))
    img_tensor = tf.convert_to_tensor(np.expand_dims(img_array, axis=0))

    with st.spinner('Neural Network is processing features...'):
        # Inference (returns raw logits since activation=None in model)
        logits = model.predict(img_tensor, verbose=0)
        
        # Calculate raw probabilities (T=1.0)
        exp_logits_raw = np.exp(logits[0] - np.max(logits[0]))
        raw_probs = exp_logits_raw / np.sum(exp_logits_raw)
        
        # Calculate calibrated probabilities (T=temperature)
        scaled_logits = logits[0] / temperature
        exp_logits_cal = np.exp(scaled_logits - np.max(scaled_logits))
        calibrated_probs = exp_logits_cal / np.sum(exp_logits_cal)
        
        pred_idx = np.argmax(calibrated_probs)
        raw_label = class_names[pred_idx]
        
        raw_confidence = float(raw_probs[pred_idx] * 100)
        confidence = float(calibrated_probs[pred_idx] * 100) # Calibrated confidence
        
        # Get 1280-d query embedding from feature model
        feature_inputs_tmp = tf.keras.Input(shape=(224, 224, 3))
        x_feat = feature_inputs_tmp
        for layer in model.layers[:4]:
            x_feat = layer(x_feat)
        feature_model_tmp = tf.keras.models.Model(inputs=feature_inputs_tmp, outputs=x_feat)
        
        query_emb = feature_model_tmp(img_tensor, training=False).numpy()[0]
        query_norm = np.linalg.norm(query_emb)
        if query_norm > 0:
            query_emb = query_emb / query_norm
            
        # Perform similarity search
        top_similarity_score_pct = 0.0
        top_match_label = ""
        if db_embeddings is not None and len(db_embeddings) > 0:
            try:
                sims = np.dot(db_embeddings, query_emb)
                sorted_indices = np.argsort(sims)[::-1]
                top_idx = sorted_indices[0]
                top_similarity_score_pct = float(sims[top_idx] * 100.0)
                top_match_label = db_labels[top_idx]
            except Exception as e:
                pass
                
        # Correction Engine: trust database if match is >=85% and model is unsure
        if top_similarity_score_pct >= 85.0:
            if confidence < 60.0 or raw_label.lower() != top_match_label.lower():
                raw_label = top_match_label
                confidence = top_similarity_score_pct
                if raw_label in class_names:
                    pred_idx = class_names.index(raw_label)
        
        # Load sub-networks for LayerCAM
        # Reconstruct base model
        base_inputs = tf.keras.Input(shape=(224, 224, 3))
        z = base_inputs
        for l in model.layers[:3]:
            z = l(z)
        base_model = tf.keras.models.Model(inputs=base_inputs, outputs=z)
        
        # Reconstruct classifier model
        classifier_inputs = tf.keras.Input(shape=(7, 7, 1280))
        y = classifier_inputs
        for l in model.layers[3:]:
            y = l(y)
        classifier_model = tf.keras.models.Model(inputs=classifier_inputs, outputs=y)

        # LayerCAM XAI
        segmented_area_ratio = 0.0
        cam_high = np.zeros(orig_img_array.shape[:2], dtype=np.float32)
        try:
            conv_outputs = base_model(img_tensor)
            with tf.GradientTape() as tape:
                tape.watch(conv_outputs)
                predictions = classifier_model(conv_outputs)
                loss = predictions[0, pred_idx]
            grads = tape.gradient(loss, conv_outputs)[0]
            activations = conv_outputs[0]
            
            weights = tf.maximum(grads, 0.0)
            cam = tf.reduce_sum(activations * weights, axis=-1).numpy()
            cam = np.maximum(cam, 0.0)
            if cam.max() > 0: cam = cam / cam.max()
            
            cam = np.maximum(cam - 0.35, 0.0)
            if cam.max() > 0: cam = cam / cam.max()
            
            segmented_area_ratio = float(np.sum(cam > 0.0) / cam.size)
            
            h, w, c = orig_img_array.shape
            cam_high = cv2.resize(cam, (w, h))
            blur_k = int(max(11, int(w / 25) | 1))
            cam_high = cv2.GaussianBlur(cam_high, (blur_k, blur_k), 0)
        except Exception as cam_err:
            pass

        # Calculate physical features using cam_high
        redness_factor = 0.0
        texture_factor = 0.0
        concentration_factor = 0.0
        try:
            img_ycrcb = cv2.cvtColor(orig_img_array, cv2.COLOR_RGB2YCrCb)
            cr_chan = img_ycrcb[:, :, 1]
            
            lesion_mask = cam_high > 0.2
            if np.sum(lesion_mask) > 0:
                lesion_cr = np.mean(cr_chan[lesion_mask])
                lower_skin = np.array([0, 133, 77], dtype=np.uint8)
                upper_skin = np.array([255, 173, 127], dtype=np.uint8)
                skin_mask = cv2.inRange(img_ycrcb, lower_skin, upper_skin)
                normal_mask = skin_mask & (~lesion_mask)
                
                if np.sum(normal_mask) > 0:
                    normal_cr = np.mean(cr_chan[normal_mask])
                else:
                    normal_cr = 140.0
                cr_diff = float(lesion_cr - normal_cr)
                redness_factor = float(np.clip(cr_diff / 20.0, 0.0, 1.0))
            
            gray = cv2.cvtColor(orig_img_array, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            if np.sum(lesion_mask) > 0:
                edge_in_lesion = np.sum(edges[lesion_mask] > 0) / np.sum(lesion_mask)
                texture_factor = float(np.clip(edge_in_lesion / 0.15, 0.0, 1.0))
                
            pos_activations = cam_high[cam_high > 0]
            if len(pos_activations) > 0:
                act_std = np.std(pos_activations)
                concentration_factor = float(np.clip(1.0 - act_std, 0.0, 1.0))
        except Exception as e:
            pass

        # Calculate severity score
        base_score = (confidence / 100.0 * 0.6) + (segmented_area_ratio * 0.4)
        physical_modifier = (redness_factor * 0.4) + (texture_factor * 0.4) + (concentration_factor * 0.2)
        final_score_raw = (base_score * 0.7) + (physical_modifier * 0.3)
        severity_score = int(np.clip(final_score_raw * 100, 0, 100))
        
        if raw_label == "Healthy Skin":
            severity_score = 0
            
        if severity_score >= 86:
            severity_level = "Critical"
            alert_hospital = True
        elif severity_score >= 66:
            severity_level = "High"
            alert_hospital = False
        elif severity_score >= 36:
            severity_level = "Medium"
            alert_hospital = False
        else:
            severity_level = "Low"
            alert_hospital = False
            
        # Confidence-gated severity floor
        if confidence < 50.0:
            severity_score = 0
            severity_level = "Low"
            alert_hospital = False
            
        clinical_explanation = get_risk_explanation(
            raw_label, severity_score, severity_level, redness_factor, texture_factor
        )

    # --- 3. RESULTS DISPLAY ---
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("🖼️ Analysis Visualization")
        st.image(image, use_container_width=True, caption="Original Input")
        
        heatmap_color = cv2.applyColorMap(np.uint8(255 * cam_high), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig_img_array, 0.6, heatmap_color, 0.4, 0)
        st.image(overlay, caption="LayerCAM concern localization", use_container_width=True)

    with col2:
        st.markdown(f"""
            <div class="report-box">
                <h2 style="margin-top:0;">Diagnostic Summary</h2>
                <p style="font-size: 1.3em;">Prediction: <b style="color:#3474B5;">{raw_label}</b></p>
                <p style="font-size: 1.0em;">Clinical Sub-type: <b>{raw_label}</b></p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Raw Confidence", f"{raw_confidence:.1f}%")
        m2.metric("Calibrated Confidence", f"{confidence:.1f}%")
        m3.metric("Risk Level", severity_level)
        
        if alert_hospital:
            st.error(f"🚨 **EMERGENCY ALERT:** Critical severity detected. Please seek medical help immediately.\n\n**Justification:** {clinical_explanation}")
        elif raw_label == "Healthy Skin":
            st.success(f"✅ **SYSTEM CHECK:** No abnormalities found. Skin is healthy.\n\n**Justification:** {clinical_explanation}")
        else:
            st.warning(f"⚠️ **CAUTION:** {severity_level} severity detected.\n\n**Justification:** {clinical_explanation}")

        st.divider()
        st.subheader("📋 Guidance & Precautions")
        info = clinical_guidance_map.get(raw_label, {"guidance": "Consult a physician.", "precaution": "Monitor symptoms."})
        st.info(f"**Action Plan:** {info['guidance']}")
        st.warning(f"**Safety Tip:** {info['precaution']}")
        
        if confidence < 50.0:
            st.write("Severity Intensity Index (Insufficient confidence for severity assessment)")
            st.progress(0)
        else:
            st.write(f"Severity Intensity Index ({severity_score}%)")
            st.progress(severity_score / 100)
else:
    st.info("System Online. Awaiting image upload for clinical scan.")