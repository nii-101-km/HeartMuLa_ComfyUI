import os
import torch
import folder_paths

# Создаем папку для хранения Персон, если её нет
PERSONA_PATH = os.path.join(folder_paths.models_dir, "heartmula", "personas")
os.makedirs(PERSONA_PATH, exist_ok=True)

class HeartMula_PersonaNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("HEARTMULA_PIPE",),
                "lyrics": ("STRING", {"multiline": True, "default": "Your lyrics here..."}),
                "tags": ("STRING", {"default": "pop, female vocal, sharp"}),
                "duration_ms": ("INT", {"default": 30000, "min": 5000, "max": 360000}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.0}),
                "cfg_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 10.0}),
            },
            "optional": {
                "reference_audio": ("AUDIO",), # Сюда подаем запись Эшли
                "persona_name": (os.listdir(PERSONA_PATH) + ["none"],),
                "save_persona_as": ("STRING", {"default": "Custom_Style"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "persona_log")
    FUNCTION = "generate_with_persona"
    CATEGORY = "HeartMuLa"

    def generate_with_persona(self, pipeline, lyrics, tags, duration_ms, 
                              temperature, cfg_scale, reference_audio=None, 
                              persona_name="none", save_persona_as=""):
        
        persona_embed = None
        log = "Using default style"

        # 1. Если подано аудио — извлекаем стиль (режим создания/продолжения)
        if reference_audio is not None:
            # ComfyUI передает аудио как словарь {'waveform': T, 'sample_rate': R}
            waveform = reference_audio["waveform"]
            persona_embed = pipeline.extract_persona(waveform)
            log = f"Extracted persona from audio."
            
            # Сохраняем, если указано имя
            if save_persona_as:
                save_path = os.path.join(PERSONA_PATH, f"{save_persona_as}.pt")
                torch.save(persona_embed.cpu(), save_path)
                log += f" Saved as {save_persona_as}."

        # 2. Если аудио нет, но выбрана сохраненная Персона
        elif persona_name != "none":
            load_path = os.path.join(PERSONA_PATH, persona_name)
            persona_embed = torch.load(load_path).to(pipeline.device)
            log = f"Loaded persona: {persona_name}"

        # 3. Генерация
        model_inputs = pipeline.preprocess(
            {"lyrics": lyrics, "tags": tags}, 
            cfg_scale=cfg_scale, 
            persona_embed=persona_embed
        )
        
        frames = pipeline._forward(
            model_inputs, 
            max_audio_length_ms=duration_ms, 
            temperature=temperature, 
            topk=50, 
            cfg_scale=cfg_scale
        )
        
        # Сохраняем временный файл для вывода
        out_path = os.path.join(folder_paths.get_temp_directory(), "h_mula_out.wav")
        pipeline.postprocess(frames, out_path, keep_model_loaded=True)
        
        # Возвращаем аудио в формате ComfyUI
        import torchaudio
        out_wav, sr = torchaudio.load(out_path)
        return ({"waveform": out_wav.unsqueeze(0), "sample_rate": sr}, log)
