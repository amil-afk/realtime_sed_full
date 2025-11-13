
import streamlit as st
import numpy as np
import torch
import librosa
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase

from model_sed import SEDTransformer
from smoothing import median_smooth, viterbi_decode

SR = 16000
EMOTIONS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = SEDTransformer().to(device).eval()

st.set_page_config(page_title="Real-Time SED", layout="wide")

if "prob_buffer" not in st.session_state:
    st.session_state.prob_buffer = []

if "timeline" not in st.session_state:
    st.session_state.timeline = []

class EmotionProcessor(AudioProcessorBase):
    def recv_audio(self, frames, sample_rate):
        audio = frames.to_ndarray()

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        audio = audio.astype(np.float32)

        if sample_rate != SR:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SR)

        wav = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(wav)
            probs = torch.softmax(logits, dim=-1)
            frame_prob = probs.mean(1).cpu().numpy()[0].tolist()

        st.session_state.prob_buffer.append(frame_prob)
        if len(st.session_state.prob_buffer) > 30:
            st.session_state.prob_buffer.pop(0)

        return frames

st.title("🎤 Real-Time Speech Emotion Diarization (Web Version)")
st.write("Using WebRTC + Transformer SED Model + Viterbi smoothing")

webrtc_streamer(
    key="emotion-sed",
    mode=WebRtcMode.RECVONLY,
    audio_processor_factory=EmotionProcessor,
    media_stream_constraints={
        "audio": {
            "echoCancellation": True,
            "noiseSuppression": True,
            "autoGainControl": True
        },
        "video": False
    },
)

st.subheader("Current Emotion Prediction")

if len(st.session_state.prob_buffer) > 5:
    prob_arr = np.array(st.session_state.prob_buffer)

    prob_smooth = median_smooth(prob_arr, k=5)

    trans = np.full((8, 8), 0.05)
    np.fill_diagonal(trans, 0.90)
    path = viterbi_decode(prob_smooth, trans)

    pred_id = path[-1]
    pred_label = EMOTIONS[pred_id]

    st.success(f"**{pred_label.upper()}**")

    st.session_state.timeline.append(pred_id)
    if len(st.session_state.timeline) > 200:
        st.session_state.timeline.pop(0)

    st.subheader("Emotion Timeline")
    st.line_chart(st.session_state.timeline)

else:
    st.warning("Menunggu audio masuk... Silakan bicara ke microphone.")
