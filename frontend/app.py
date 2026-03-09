"""
Enhanced Streamlit Frontend for Emotion Detection
"""
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Emotion Detection AI",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        font-weight: bold;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-top: 0;
    }
    .emotion-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .emotion-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 10px;
        padding: 20px;
    }
    .emotion-badge {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 8px 15px;
        border-radius: 20px;
        display: inline-block;
        margin: 5px;
        font-size: 14px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

API_URL = "http://localhost:8000"

def check_api():
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False

def get_emotions_list():
    """Get list of all emotions"""
    try:
        response = requests.get(f"{API_URL}/emotions")
        if response.status_code == 200:
            return response.json()['emotions']
    except:
        pass
    return []

def predict_emotion(text, model='auto'):
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": text, "model": model, "top_k": 5}
        )
        if response.status_code == 200:
            return response.json()
        else:
            return None
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

def analyze_paragraph(text):
    """Analyze full paragraph and extract emotions from sentences"""
    try:
        # Split into sentences
        sentences = [s.strip() for s in text.replace('!', '.').replace('?', '.').split('.') if s.strip()]
        
        results = []
        for sentence in sentences:
            if len(sentence) > 5:  # Skip very short fragments
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"text": sentence, "model": "auto", "top_k": 3}
                )
                if response.status_code == 200:
                    result = response.json()
                    results.append({
                        'sentence': sentence,
                        'emotion': result['top_emotion'],
                        'confidence': result['confidence'],
                        'model': result['model_used']
                    })
        
        return results
    except Exception as e:
        st.error(f"Analysis Error: {e}")
        return []

def create_bar_chart(predictions):
    emotions = [p['emotion'] for p in predictions]
    confidences = [p['confidence'] for p in predictions]
    
    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b']
    
    fig = go.Figure(data=[
        go.Bar(
            x=emotions,
            y=confidences,
            marker_color=colors[:len(emotions)],
            text=[f"{c:.0%}" for c in confidences],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Emotion Confidence Scores",
        xaxis_title="Emotion",
        yaxis_title="Confidence",
        yaxis=dict(range=[0, 1]),
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🎭 Emotion Detection AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Powered by Advanced Transformer Models | Detect 20+ Emotions</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        api_status = check_api()
        if api_status:
            st.success("✅ AI Models Online")
        else:
            st.error("❌ API Offline")
            st.info("Start: `python src/api.py`")
            st.stop()
        
        st.markdown("---")
        
        mode = st.selectbox(
            "📊 Analysis Mode",
            ["🔍 Single Text", "📝 Smart Paragraph Analysis", "⚖️ Model Comparison"]
        )
        
        st.markdown("---")
        
        model_option = st.selectbox(
            "🤖 AI Model",
            ["Auto Select (Smart)", "RoBERTa (Accurate)", "DistilBERT (Fast)"]
        )
        
        model_map = {
            "Auto Select (Smart)": "auto",
            "RoBERTa (Accurate)": "roberta",
            "DistilBERT (Fast)": "distilbert"
        }
        selected_model = model_map[model_option]
        
        st.markdown("---")
        
        # Show all emotions
        st.subheader("🎨 Detectable Emotions")
        emotions = get_emotions_list()
        if emotions:
            emotion_html = "".join([f'<span class="emotion-badge">{e}</span>' for e in emotions])
            st.markdown(f'<div>{emotion_html}</div>', unsafe_allow_html=True)
    
    # Main content
    if mode == "🔍 Single Text":
        single_text_mode(selected_model)
    elif mode == "📝 Smart Paragraph Analysis":
        paragraph_mode()
    else:
        comparison_mode()

def single_text_mode(model):
    st.header("🔍 Single Text Analysis")
    
    # Examples in columns
    st.subheader("⚡ Quick Examples")
    cols = st.columns(4)
    
    examples = {
        "😊 Happy": "Today is my birthday and I'm so excited!",
        "😢 Sad": "I'm feeling really down and heartbroken.",
        "😠 Angry": "I'm furious about how I was treated!",
        "😨 Fear": "I'm terrified of what might happen next."
    }
    
    for i, (label, text) in enumerate(examples.items()):
        with cols[i]:
            if st.button(label, use_container_width=True):
                st.session_state['example_text'] = text
    
    text_input = st.text_area(
        "💬 Enter your text:",
        value=st.session_state.get('example_text', ''),
        height=120,
        placeholder="Type or paste your text here..."
    )
    
    if st.button("🚀 Analyze Emotion", type="primary", use_container_width=True):
        if not text_input:
            st.warning("⚠️ Please enter some text")
            return
        
        with st.spinner("🔮 Analyzing emotions..."):
            result = predict_emotion(text_input, model)
        
        if result:
            st.success("✅ Analysis Complete!")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                <div class="emotion-card">
                    <h2>{result['top_emotion'].upper()}</h2>
                    <p>Primary Emotion</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="emotion-card">
                    <h2>{result['confidence']:.0%}</h2>
                    <p>Confidence</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="emotion-card">
                    <h2>{result['model_used'].upper()}</h2>
                    <p>AI Model</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.plotly_chart(create_bar_chart(result['predictions']), use_container_width=True)
            
            st.subheader("📊 Detailed Breakdown")
            pred_df = pd.DataFrame(result['predictions'])
            pred_df['confidence'] = pred_df['confidence'].apply(lambda x: f"{x:.1%}")
            pred_df.columns = ['Emotion', 'Confidence']
            st.dataframe(pred_df, use_container_width=True, hide_index=True)

def paragraph_mode():
    st.header("📝 Smart Paragraph Analysis")
    
    st.info("💡 Paste your full paragraph! The AI will automatically detect emotions in each sentence.")
    
    text_input = st.text_area(
        "📄 Enter your paragraph:",
        height=200,
        placeholder="Paste your full text here. Multiple sentences will be analyzed separately..."
    )
    
    if st.button("🎯 Analyze Paragraph", type="primary", use_container_width=True):
        if not text_input:
            st.warning("⚠️ Please enter some text")
            return
        
        with st.spinner("🔮 Analyzing paragraph..."):
            results = analyze_paragraph(text_input)
        
        if results:
            st.success(f"✅ Analyzed {len(results)} sentences!")
            
            # Overall emotion distribution
            emotion_counts = pd.DataFrame(results)['emotion'].value_counts()
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = px.pie(
                    values=emotion_counts.values,
                    names=emotion_counts.index,
                    title="Overall Emotion Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("📊 Summary")
                st.metric("Total Sentences", len(results))
                st.metric("Dominant Emotion", emotion_counts.index[0])
                avg_conf = sum(r['confidence'] for r in results) / len(results)
                st.metric("Avg Confidence", f"{avg_conf:.0%}")
            
            # Sentence-by-sentence breakdown
            st.subheader("📑 Sentence Analysis")
            for i, result in enumerate(results, 1):
                with st.expander(f"Sentence {i}: {result['sentence'][:60]}..."):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Emotion", result['emotion'].upper())
                    col2.metric("Confidence", f"{result['confidence']:.0%}")
                    col3.metric("Model", result['model'].upper())
                    st.write(f"**Full text:** {result['sentence']}")

def comparison_mode():
    st.header("⚖️ Model Comparison")
    
    st.info("Compare how different AI models analyze the same text")
    
    text_input = st.text_area(
        "💬 Enter text to compare:",
        height=120,
        placeholder="Type your text..."
    )
    
    if st.button("🔬 Compare Models", type="primary", use_container_width=True):
        if not text_input:
            st.warning("⚠️ Please enter some text")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🤖 RoBERTa (Accurate)")
            with st.spinner("Analyzing..."):
                roberta_result = predict_emotion(text_input, 'roberta')
            
            if roberta_result:
                st.metric("Emotion", roberta_result['top_emotion'].upper())
                st.metric("Confidence", f"{roberta_result['confidence']:.0%}")
                st.plotly_chart(
                    create_bar_chart(roberta_result['predictions']),
                    use_container_width=True
                )
        
        with col2:
            st.subheader("⚡ DistilBERT (Fast)")
            with st.spinner("Analyzing..."):
                distilbert_result = predict_emotion(text_input, 'distilbert')
            
            if distilbert_result:
                st.metric("Emotion", distilbert_result['top_emotion'].upper())
                st.metric("Confidence", f"{distilbert_result['confidence']:.0%}")
                st.plotly_chart(
                    create_bar_chart(distilbert_result['predictions']),
                    use_container_width=True
                )
        
        if roberta_result and distilbert_result:
            st.subheader("📊 Comparison Summary")
            
            agreement = roberta_result['top_emotion'] == distilbert_result['top_emotion']
            
            if agreement:
                st.success(f"✅ Both models agree: **{roberta_result['top_emotion'].upper()}**")
            else:
                st.warning(f"⚠️ Models disagree: RoBERTa → **{roberta_result['top_emotion'].upper()}** vs DistilBERT → **{distilbert_result['top_emotion'].upper()}**")

if __name__ == "__main__":
    main()