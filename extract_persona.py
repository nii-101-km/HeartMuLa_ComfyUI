# -*- coding: utf-8 -*-
import torch
import os
import sys
import librosa # Самый надежный способ загрузки аудио
import numpy as np

# Настройка путей ComfyUI
current_dir = os.path.dirname(os.path.abspath(__file__))
comfy_path = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(comfy_path)

from util.heartlib.heartcodec.modeling_heartcodec import HeartCodec

def build_persona_embedding(folder_path, model_path, output_name="persona_embedding.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Путь к папке, где лежат config.json и веса кодека
    
    print(f"### Loading model from {model_path}...")
    encoder = HeartCodec.from_pretrained(model_path)
    encoder.to(device)
    encoder.eval()

    all_vectors = []
    files = [f for f in os.listdir(folder_path) if f.endswith((".mp3", ".wav", ".flac"))]
    
    for file in files:
        path = os.path.join(folder_path, file)
        try:
            # Загружаем через librosa (игнорирует проблемы с FFmpeg/torchcodec)
            # sr=None оставит родной рейт, sr=24000 сразу пересчитает
            y, sr = librosa.load(path, sr=24000, mono=True)
            
            # Превращаем в тензор PyTorch
            waveform = torch.from_numpy(y).unsqueeze(0).to(device) # [1, T]
            
            with torch.no_grad():
                # Вызываем ваш метод encode
                output = encoder.encode(waveform)
                
                # ТАК КАК ВАШ МЕТОД ВОЗВРАЩАЕТ (None, latent):
                if isinstance(output, tuple) and len(output) > 1:
                    emb = output[1] # Берем именно второй элемент
                else:
                    emb = output

                # Дальше стандартная "свертка" по времени
                if emb is not None:
                    # Переводим в float для математики, если там вдруг квантованные целые
                    emb = emb.float() 
                    
                    # Усредняем по всем измерениям, кроме последнего (канала признаков)
                    # Обычно latent имеет форму [1, 1, 128, T] или [1, 128, T]
                    if emb.dim() > 1:
                        # Усредняем по времени (ось T)
                        emb = emb.mean(dim=-1).flatten()
                    
                    # Если после flatten векторов стало много (например, 128 * 1), 
                    # убеждаемся, что берем ровно 128
                    if emb.numel() > 128:
                        # Если там структура [Batch, Dim, Time], после mean останется [Batch, Dim]
                        # Нам нужно просто убедиться, что мы не схлопнули лишнего
                        emb = emb[:128]

                    all_vectors.append(emb.cpu())
                    print(f"### [OK] {file} -> Latent extracted.")
                else:
                    print(f"### [SKIP] {file}. Reason: Latent is None")


                
        except Exception as e:
            print(f"### [SKIP] {file}. Error: {e}")

    if not all_vectors:
        print("### CRITICAL ERROR: Could not extract any vectors!")
        return

    # Финальная сборка
    stack = torch.stack(all_vectors)
    master_vector = torch.mean(stack, dim=0)
    master_vector = torch.nn.functional.normalize(master_vector, p=2, dim=0)
    
    torch.save(master_vector, output_name)
    print(f"\n### SUCCESS! Persona embedding saved to: {output_name}")

if __name__ == "__main__":
    if len(sys.argv) > 2:
        build_persona_embedding(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python extract_persona.py AUDIO_FOLDER MODEL_PATH")
