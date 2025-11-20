import os
import torch
import pandas as pd
import numpy as np
import librosa
import warnings
warnings.filterwarnings('ignore')

# TTS libraries
from TTS.api import TTS

# Voice similarity measurement
try:
    from speechbrain.pretrained import EncoderClassifier
    USE_SPEECHBRAIN = True
except ImportError:
    print("⚠️  SpeechBrain no disponible, usando similitud básica")
    USE_SPEECHBRAIN = False

# --- CONFIGURACIÓN ---
OUTPUT_DIR = "results"
REFERENCE_AUDIO_PATH = "reference_audio.wav"
LANGUAGE = "en"

TEXTS_TO_CLONE = [
    "Artificial intelligence is a powerful tool for the future.",
    "We have cloned this voice using a state-of-the-art acoustic model.",
    "The evaluation of the acoustic similarity is crucial for this practice."
]

# Modelo 1: YourTTS (Zero-Shot Voice Cloning optimizado)
MODEL_1_NAME = "tts_models/multilingual/multi-dataset/your_tts"
MODEL_1_DESCRIPTION = "Coqui-TTS (YourTTS - Zero-Shot)"

# Modelo 2: VITS Multilingüe
MODEL_2_NAME = "tts_models/en/vctk/vits"
MODEL_2_DESCRIPTION = "Coqui-TTS (VITS - VCTK)"

# --- INICIALIZACIÓN ---
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  Usando dispositivo: {device}")

# Inicializar el modelo de similitud de voz
similarity_model = None
if USE_SPEECHBRAIN:
    try:
        print("📊 Cargando modelo de similitud (SpeechBrain)...")
        similarity_model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": device}
        )
        print("✅ Modelo de similitud cargado correctamente")
    except Exception as e:
        print(f"⚠️  Error cargando SpeechBrain: {e}")
        USE_SPEECHBRAIN = False

# DataFrame para resultados
results_df = pd.DataFrame(columns=['Model', 'Text_Index', 'Text', 'Similarity_Score'])

# --- FUNCIONES DE EVALUACIÓN ---

def calculate_similarity_mfcc(reference_path: str, generated_path: str) -> float:
    """
    Calcula similitud usando MFCCs (método básico de respaldo)
    """
    try:
        # Cargar audios
        ref_audio, sr_ref = librosa.load(reference_path, sr=16000)
        gen_audio, sr_gen = librosa.load(generated_path, sr=16000)
        
        # Extraer MFCCs
        ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=sr_ref, n_mfcc=13)
        gen_mfcc = librosa.feature.mfcc(y=gen_audio, sr=sr_gen, n_mfcc=13)
        
        # Promediar en el tiempo
        ref_mfcc_mean = np.mean(ref_mfcc, axis=1)
        gen_mfcc_mean = np.mean(gen_mfcc, axis=1)
        
        # Calcular similitud coseno
        similarity = np.dot(ref_mfcc_mean, gen_mfcc_mean) / (
            np.linalg.norm(ref_mfcc_mean) * np.linalg.norm(gen_mfcc_mean)
        )
        
        return float(similarity)
        
    except Exception as e:
        print(f"  ⚠️  Error calculando similitud MFCC: {e}")
        return 0.0

def calculate_similarity_speechbrain(reference_path: str, generated_path: str) -> float:
    """
    Calcula similitud usando embeddings de SpeechBrain (método avanzado)
    """
    try:
        # Cargar audios
        ref_audio, _ = librosa.load(reference_path, sr=16000)
        gen_audio, _ = librosa.load(generated_path, sr=16000)
        
        # Convertir a tensores y añadir dimensión de batch
        ref_tensor = torch.tensor(ref_audio).unsqueeze(0).to(device)
        gen_tensor = torch.tensor(gen_audio).unsqueeze(0).to(device)
        
        # Obtener embeddings - devuelve (batch, time, embedding_dim)
        ref_embedding = similarity_model.encode_batch(ref_tensor)
        gen_embedding = similarity_model.encode_batch(gen_tensor)
        
        # Los embeddings tienen forma (batch, embedding_dim)
        # Aplanar a 1D si es necesario y normalizar
        ref_vec = ref_embedding.squeeze().flatten()
        gen_vec = gen_embedding.squeeze().flatten()
        
        # Calcular similitud coseno manualmente
        dot_product = torch.dot(ref_vec, gen_vec)
        ref_norm = torch.norm(ref_vec)
        gen_norm = torch.norm(gen_vec)
        
        similarity = dot_product / (ref_norm * gen_norm)
        
        return float(similarity.cpu().item())
        
    except Exception as e:
        print(f"  ⚠️  Error calculando similitud SpeechBrain: {e}")
        print(f"     Usando MFCC como fallback...")
        # Intentar con método de respaldo
        return calculate_similarity_mfcc(reference_path, generated_path)

def calculate_similarity(reference_path: str, generated_path: str) -> float:
    """
    Calcula la similitud de voz usando el mejor método disponible
    """
    if USE_SPEECHBRAIN and similarity_model is not None:
        return calculate_similarity_speechbrain(reference_path, generated_path)
    else:
        return calculate_similarity_mfcc(reference_path, generated_path)

# --- FUNCIÓN DE CLONACIÓN ---

def run_model_cloning(model_name: str, model_desc: str, texts: list, ref_audio: str):
    """
    Ejecuta la clonación de voz con un modelo TTS específico
    """
    print(f"\n{'='*60}")
    print(f"🎤 Modelo: {model_desc}")
    print(f"📦 Path: {model_name}")
    print(f"{'='*60}")
    
    try:
        # Cargar modelo TTS
        print("⏳ Cargando modelo TTS (puede tardar en la primera ejecución)...")
        tts = TTS(model_name).to(device)
        print("✅ Modelo cargado correctamente\n")
        
        for i, text in enumerate(texts):
            output_filename = f"{model_desc.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')}_audio_{i+1}.wav"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            print(f"🔊 Generando audio {i+1}/{len(texts)}: '{text[:50]}...'")
            
            try:
                # Intentar clonación con referencia de voz
                if "your_tts" in model_name:
                    # YourTTS soporta clonación zero-shot directa
                    tts.tts_to_file(
                        text=text,
                        speaker_wav=ref_audio,
                        language=LANGUAGE,
                        file_path=output_path
                    )
                else:
                    # VITS con conversión de voz - necesita speaker
                    tts.tts_with_vc_to_file(
                        text=text,
                        speaker_wav=ref_audio,
                        file_path=output_path,
                        speaker="p225"  # Speaker ID del dataset VCTK
                    )
                
                # Calcular similitud
                similarity_score = calculate_similarity(ref_audio, output_path)
                print(f"   📊 Similitud con referencia: {similarity_score:.4f}")
                
                # Guardar resultado
                new_row = pd.DataFrame([{
                    'Model': model_desc,
                    'Text_Index': i + 1,
                    'Text': text,
                    'Similarity_Score': similarity_score
                }])
                
                global results_df
                results_df = pd.concat([results_df, new_row], ignore_index=True)
                
            except Exception as e:
                print(f"   ❌ Error generando audio: {e}")
                continue
        
        print(f"\n✅ Modelo {model_desc} completado")
        
    except Exception as e:
        print(f"❌ ERROR cargando el modelo {model_desc}: {e}")

# --- EJECUCIÓN PRINCIPAL ---

def main():
    print("\n" + "="*60)
    print("🎙️  SISTEMA DE CLONACIÓN DE VOZ Y EVALUACIÓN")
    print("="*60 + "\n")
    
    # Verificar archivo de referencia
    if not os.path.exists(REFERENCE_AUDIO_PATH):
        print(f"❌ ERROR FATAL: No se encuentra el archivo de referencia:")
        print(f"   {REFERENCE_AUDIO_PATH}")
        print(f"\n💡 Coloca un archivo de audio de referencia en la ruta especificada.")
        return
    
    print(f"✅ Archivo de referencia encontrado: {REFERENCE_AUDIO_PATH}\n")
    
    # Ejecutar modelos
    run_model_cloning(MODEL_1_NAME, MODEL_1_DESCRIPTION, TEXTS_TO_CLONE, REFERENCE_AUDIO_PATH)
    run_model_cloning(MODEL_2_NAME, MODEL_2_DESCRIPTION, TEXTS_TO_CLONE, REFERENCE_AUDIO_PATH)
    
    # Guardar resultados
    if not results_df.empty:
        results_csv_path = os.path.join(OUTPUT_DIR, "evaluation_results.csv")
        results_df.to_csv(results_csv_path, index=False)
        
        print("\n" + "="*60)
        print("📊 RESULTADOS FINALES")
        print("="*60)
        print(results_df.to_string(index=False))
        print(f"\n💾 Resultados guardados en: {results_csv_path}")
        print(f"🎵 Audios generados en: {OUTPUT_DIR}/")
        print("\n✅ Proceso completado exitosamente")
    else:
        print("\n⚠️  No se generaron resultados")

if __name__ == "__main__":
    main()