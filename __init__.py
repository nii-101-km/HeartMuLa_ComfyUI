import sys
import types
from importlib.machinery import ModuleSpec
import math

if "torchcodec" not in sys.modules:
    try:
        _m = types.ModuleType("torchcodec")
        _m.__spec__ = ModuleSpec("torchcodec", None, origin="built-in")
        _m.__version__ = "0.2.0"
        _d = types.ModuleType("torchcodec.decoders")
        class MockDecoder: pass
        _d.AudioDecoder = MockDecoder
        _d.VideoDecoder = MockDecoder
        _m.decoders = _d
        sys.modules["torchcodec"] = _m
        sys.modules["torchcodec.decoders"] = _d
    except Exception:
        pass

import gc
import logging
import os
import uuid
import warnings

import numpy as np
import soundfile as sf
import torch
import torchaudio
from transformers import BitsAndBytesConfig
import librosa

import folder_paths

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torchtune").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

current_dir = os.path.dirname(os.path.abspath(__file__))
util_dir = os.path.join(current_dir, "util")
if util_dir not in sys.path:
    sys.path.insert(0, util_dir)

folder_paths.add_model_folder_path("HeartMuLa", os.path.join(folder_paths.models_dir, "HeartMuLa"))
folder_paths.add_model_folder_path("HeartMuLa", os.path.join(current_dir, "util", "heartlib", "ckpt"))

def get_model_base_dir():
    paths = folder_paths.get_folder_paths("HeartMuLa")
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]

MODEL_BASE_DIR = get_model_base_dir()
EMBEDDING_PATH = os.path.join(folder_paths.models_dir, "HeartMuLa", "personas")
os.makedirs(EMBEDDING_PATH, exist_ok=True)

def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def _get_dtype(device: torch.device):
    if device.type == "mps":
        return torch.float32  
    return torch.bfloat16

class HeartMuLaModelManager:
    _instance = None
    _gen_pipes = {}
    _transcribe_pipe = None
    _device = _get_device()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(HeartMuLaModelManager, cls).__new__(cls)
        return cls._instance

    def get_gen_pipeline(self, version="3B", codec_version="oss", quantize_4bit=False):
        if codec_version is None or str(codec_version).lower() == "none" or codec_version == "":
            codec_version = "oss"

        key = (version, codec_version, quantize_4bit)
        if key not in self._gen_pipes:
            from heartlib import HeartMuLaGenPipeline

            model_dtype = _get_dtype(self._device)

            bnb_config = None
            if quantize_4bit:
                if self._device.type != "cuda":
                    print(f"HeartMuLa: 4-bit quantization requires CUDA.")
                else:
                    quant_type = "nf4"
                    try:
                        major, _ = torch.cuda.get_device_capability()
                        if major >= 10:
                            quant_type = "fp4"
                    except: pass

                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type=quant_type,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                    )
            
            self._gen_pipes[key] = HeartMuLaGenPipeline.from_pretrained(
                MODEL_BASE_DIR,
                device=self._device,
                torch_dtype=model_dtype,
                version=version,
                codec_version=codec_version,
                lazy_load=True,
                bnb_config=bnb_config
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        return self._gen_pipes[key]

    def get_transcribe_pipeline(self):
        if self._transcribe_pipe is None:
            from heartlib import HeartTranscriptorPipeline
            self._transcribe_pipe = HeartTranscriptorPipeline.from_pretrained(
                MODEL_BASE_DIR, device=self._device, dtype=torch.float16,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        return self._transcribe_pipe

class HeartMuLa_Generate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lyrics": ("STRING", {"multiline": True, "placeholder": "[Verse]\n..."}),
                "tags": ("STRING", {"multiline": True, "placeholder": "piano,happy,wedding"}),
                "version": (["3B", "7B", "RL-oss-3B-20260123", "3B-happy-new-year"], {"default": "3B-happy-new-year"}),
                "codec_version": (["oss", "oss-20260123"], {"default": "oss"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "max_audio_length_seconds": ("INT", {"default": 240, "min": 10, "max": 600, "step": 1}),
                "topk": ("INT", {"default": 50, "min": 1, "max": 250, "step": 1}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.0, "step": 0.01}),
                "cfg_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 10.0, "step": 0.1}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "offload_mode": (["auto", "aggressive"], {"default": "auto"}),
                "quantize_4bit": ("BOOLEAN", {"default": False}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            },
            "optional": {
                "embedding": ("HEART_EMBEDDING",),
                "optional_latent": ("HEARTMULA_LATENT",), 
            }
        }

    RETURN_TYPES = ("AUDIO", "HEARTMULA_LATENT")
    RETURN_NAMES = ("audio_output", "latent")
    FUNCTION = "generate"
    CATEGORY = "HeartMuLa"

    def generate(self, lyrics, tags, version, codec_version, seed, max_audio_length_seconds, 
                     topk, temperature, cfg_scale, keep_model_loaded, offload_mode="auto", 
                     quantize_4bit=False, strength=1.0, embedding=None, optional_latent=None):
        
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed & 0xFFFFFFFF)
        max_audio_length_ms = int(max_audio_length_seconds * 1000)
        manager = HeartMuLaModelManager()
        pipe = manager.get_gen_pipeline(version, codec_version=codec_version, quantize_4bit=quantize_4bit)
        
        active_embed = None
        if embedding is not None:
            active_embed = embedding.to(pipe.device)

        output_dir = folder_paths.get_output_directory()
        filename = f"heartmula_gen_{uuid.uuid4().hex}.wav"
        out_path = os.path.join(output_dir, filename)

        frames = None 

        try:
            with torch.inference_mode():
                frames = pipe({"lyrics": lyrics, "tags": tags}, 
                     max_audio_length_ms=max_audio_length_ms, 
                     save_path=out_path, topk=topk, 
                     temperature=temperature, cfg_scale=cfg_scale, 
                     keep_model_loaded=keep_model_loaded, 
                     offload_mode=offload_mode,
                     embed=active_embed,
                     strength=strength,
                     initial_tokens=optional_latent)
        except Exception as e:
            print(f"Generation failed: {e}")
            raise e
        finally:
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            gc.collect()

        try:
            waveform, sample_rate = torchaudio.load(out_path)
            waveform = waveform.float()
            if waveform.ndim == 2: waveform = waveform.unsqueeze(0)
        except Exception:
            waveform_np, sample_rate = sf.read(out_path)
            if waveform_np.ndim == 1: waveform_np = waveform_np[np.newaxis, :]
            else: waveform_np = waveform_np.T
            waveform = torch.from_numpy(waveform_np).float()
            if waveform.ndim == 2: waveform = waveform.unsqueeze(0)

        audio_output = {"waveform": waveform, "sample_rate": sample_rate}
        return (audio_output, frames)

class HeartMuLa_Transcribe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_input": ("AUDIO",),
                "temperature_tuple": ("STRING", {"default": "0.0,0.1,0.2,0.4"}),
                "no_speech_threshold": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05}),
                "logprob_threshold": ("FLOAT", {"default": -1.0, "min": -5.0, "max": 5.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("lyrics_text",)
    FUNCTION = "transcribe"
    CATEGORY = "HeartMuLa"

    def transcribe(self, audio_input, temperature_tuple, no_speech_threshold, logprob_threshold):
        try:
            torchaudio.set_audio_backend("soundfile")
        except: pass

        if isinstance(audio_input, dict):
            waveform, sr = audio_input["waveform"], audio_input["sample_rate"]
        else:
            sr, waveform = audio_input
            if isinstance(waveform, np.ndarray): waveform = torch.from_numpy(waveform)

        if waveform.ndim == 3: waveform = waveform.squeeze(0)
        elif waveform.ndim == 1: waveform = waveform.unsqueeze(0)

        waveform = waveform.to(torch.float32).cpu()
        output_dir = folder_paths.get_temp_directory()
        os.makedirs(output_dir, exist_ok=True)
        temp_path = os.path.join(output_dir, f"hm_trans_{uuid.uuid4().hex}.wav")

        wav_np = waveform.numpy()
        if wav_np.ndim == 2: wav_np = wav_np.T
        sf.write(temp_path, wav_np, sr)

        try:
            temp_tuple = tuple(float(x.strip()) for x in temperature_tuple.split(","))
        except: temp_tuple = (0.0, 0.1, 0.2, 0.4)

        manager = HeartMuLaModelManager()
        pipe = manager.get_transcribe_pipeline()

        try:
            with torch.inference_mode():
                result = pipe(temp_path, temperature=temp_tuple, no_speech_threshold=no_speech_threshold, logprob_threshold=logprob_threshold, task="transcribe")
        finally:
            if os.path.exists(temp_path): os.remove(temp_path)
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            gc.collect()

        text = result if isinstance(result, str) else result.get("text", str(result))
        return (text,)

class HeartMuLa_LatentTrim:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("HEARTMULA_LATENT",),
                "end_trim_seconds": ("FLOAT", {"default": 10.0, "min": 0.0, "step": 0.08}),
            },
            "optional": {
                "start_trim_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 0.1}),
            }
        }
    RETURN_TYPES = ("HEARTMULA_LATENT",)
    FUNCTION = "trim"
    CATEGORY = "HeartMuLa/Latent"

    def trim(self, latent, end_trim_seconds, start_trim_seconds=0.0):

        FRAME_STEP = 0.08
        BLOCK_SIZE = 8
        QUANT_STEP = FRAME_STEP * BLOCK_SIZE

        start_idx = math.floor(start_trim_seconds / QUANT_STEP) * BLOCK_SIZE
        end_idx = math.floor(end_trim_seconds / QUANT_STEP) * BLOCK_SIZE
        
        if end_idx > latent.shape[1]:
            end_idx = latent.shape[1]
        if start_idx >= end_idx:
            start_idx = max(0, end_idx - 1)

        trimmed = latent[:, start_idx:end_idx]
        
        print(f"HeartMuLa Latent: Cut window from {start_trim_seconds}s to {end_trim_seconds}s")
        return (trimmed,)

    


class HeartMuLa_LatentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("HEARTMULA_LATENT",),
                "filename_prefix": ("STRING", {"default": "HeartMuLa_Latent"}),
                "add_timestamp": ("BOOLEAN", {"default": True}),
            }
        }
    
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filepath",)
    FUNCTION = "save"
    CATEGORY = "HeartMuLa/Latent"

    def save(self, latent, filename_prefix, add_timestamp):
        if latent is None:
            raise ValueError("ERROR: Latent is None. Check generation!")

        output_dir = folder_paths.get_output_directory()
        
        if add_timestamp:
            import datetime
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{filename_prefix}_{ts}.pt"
        else:
            counter = 1
            filename = f"{filename_prefix}_{counter:05d}.pt"
            while os.path.exists(os.path.join(output_dir, filename)):
                counter += 1
                filename = f"{filename_prefix}_{counter:05d}.pt"

        full_path = os.path.join(output_dir, filename)

        latent_tensor = latent
        if isinstance(latent, dict):
            latent_tensor = latent.get("samples", latent.get("latent", latent))

        torch.save(latent_tensor.cpu(), full_path)
        
        print(f"### [HeartMuLa] Latent saved to: {full_path}")
        return (full_path,)


class HeartMuLa_LatentLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "filename": ("STRING", {"default": "latent_song.pt"}),
            }
        }
    RETURN_TYPES = ("HEARTMULA_LATENT",)
    FUNCTION = "load"
    CATEGORY = "HeartMuLa/Latent"

    def load(self, filename):
        path = os.path.join(folder_paths.get_output_directory(), filename)
        latent = torch.load(path)
        return (latent,)

class HeartMuLaEmbeddingBlend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "embedding_1": ("HEART_EMBEDDING",),
                "embedding_2": ("HEART_EMBEDDING",),
                "weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("HEART_EMBEDDING",)
    FUNCTION = "blend"
    CATEGORY = "HeartMuLa/Embedding"

    def blend(self, embedding_1, embedding_2, weight):
        
        blended_embedding = (1.0 - weight) * embedding_1 + weight * embedding_2
        
        return (blended_embedding,)

class HeartMuLa_EmbeddingExtractor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "version": (["3B", "7B", "RL-oss-3B-20260123", "3B-happy-new-year"], {"default": "3B-happy-new-year"}),
                "save_as": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("HEART_EMBEDDING",)
    RETURN_NAMES = ("persona_embedding",)
    FUNCTION = "extract"
    CATEGORY = "HeartMuLa/Embedding"

    def extract(self, audio, version, save_as):
        manager = HeartMuLaModelManager()
        pipe = manager.get_gen_pipeline(version)
        
        waveform = audio["waveform"]
        if waveform.ndim == 3: # (Batch, Channels, Samples)
            waveform = waveform.squeeze(0)
            
        with torch.no_grad():
            persona_embed = pipe.extract_embed(waveform)
            
        if save_as:
            path = os.path.join(EMBEDDING_PATH, f"{save_as}.pt")
            torch.save(persona_embed.cpu(), path)
            print(f"### [HeartMuLa] Persona saved to: {path}")
            
        return (persona_embed,)

class HeartMuLa_EmbeddingSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "embedding": ("HEART_EMBEDDING",),
                "filename": ("STRING", {"default": "blended_embedding"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filepath",)
    FUNCTION = "save"
    CATEGORY = "HeartMuLa/Embedding"
    OUTPUT_NODE = True

    def save(self, embedding, filename):
        if not os.path.exists(EMBEDDING_PATH):
            os.makedirs(EMBEDDING_PATH, exist_ok=True)
            
        clean_name = "".join([c for c in filename if c.isalpha() or c.isdigit() or c in (' ', '_')]).strip()
        path = os.path.join(EMBEDDING_PATH, f"{clean_name}.pt")
        
        torch.save(embedding.cpu(), path)
        print(f"### [HeartMuLa] Saved embedding to: {path}")
        
        return (path,)

class HeartMuLa_EmbeddingLoad:
    @classmethod
    def INPUT_TYPES(cls):
        if not os.path.exists(EMBEDDING_PATH):
            os.makedirs(EMBEDDING_PATH, exist_ok=True)
            
        file_list = [f for f in os.listdir(EMBEDDING_PATH) if f.endswith('.pt')]
        if not file_list:
            file_list = ["none_found"]

        return {
            "required": {
                "embedding_file": (file_list,),
            }
        }

    RETURN_TYPES = ("HEART_EMBEDDING",)
    RETURN_NAMES = ("embedding",)
    FUNCTION = "load"
    CATEGORY = "HeartMuLa/Embedding"

    def load(self, embedding_file):
        if embedding_file == "none_found":
            raise ValueError("No persona files found in models/HeartMuLa/personas/")
            
        path = os.path.join(EMBEDDING_PATH, embedding_file)
        embedding = torch.load(path)
        
        print(f"### [HeartMuLa] Loaded persona: {embedding_file}")
        return (embedding,)

class HeartMuLa_PersonaFolderBuilder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": "path"}),
                "codec_version": (["oss-20260123", "oss"], {"default": "oss-20260123"}),
            }
        }

    RETURN_TYPES = ("HEART_EMBEDDING",)
    RETURN_NAMES = ("embedding",)
    FUNCTION = "build_soul"
    CATEGORY = "HeartMuLa/Embedding"

    def build_soul(self, folder_path, codec_version):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model_path = os.path.join(folder_paths.models_dir, "HeartMuLa", f"HeartCodec-{codec_version}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Codec model not found at {model_path}")

        print(f"### [HeartMuLa] Initializing Encoder from {model_path}...")
        from .util.heartlib.heartcodec.modeling_heartcodec import HeartCodec
        encoder = HeartCodec.from_pretrained(model_path)
        encoder.to(device)
        encoder.eval()

        all_vectors = []
        files = [f for f in os.listdir(folder_path) if f.endswith((".mp3", ".wav", ".flac"))]
        
        if not files:
            raise ValueError(f"No audio files found in {folder_path}")

        for file in files:
            path = os.path.join(folder_path, file)
            try:
                y, sr = librosa.load(path, sr=24000, mono=True)
                waveform = torch.from_numpy(y).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = encoder.encode(waveform)
                    emb = output[1] if isinstance(output, tuple) else output

                    if emb is not None:
                        emb = emb.float()
                        if emb.dim() > 1:
                            emb = emb.mean(dim=-1).flatten()
                        
                        if emb.numel() > 128:
                            emb = emb[:128]

                        all_vectors.append(emb.cpu())
                        print(f"### [OK] {file} processed.")
            except Exception as e:
                print(f"### [SKIP] {file}. Error: {e}")

        if not all_vectors:
            raise RuntimeError("Failed to extract any vectors from the folder.")

        stack = torch.stack(all_vectors)
        master_vector = torch.mean(stack, dim=0)
        master_vector = torch.nn.functional.normalize(master_vector, p=2, dim=0)
        
        if not os.path.exists(EMBEDDING_PATH):
            os.makedirs(EMBEDDING_PATH, exist_ok=True)
        
        print(f"### SUCCESS! 'Digital Soul' saved.")
        return (master_vector,)



NODE_CLASS_MAPPINGS = {
    "HeartMuLa_Generate": HeartMuLa_Generate,
    "HeartMuLa_Transcribe": HeartMuLa_Transcribe,
    "HeartMuLa_LatentTrim": HeartMuLa_LatentTrim,
    "HeartMuLa_LatentSave": HeartMuLa_LatentSave,
    "HeartMuLa_LatentLoad": HeartMuLa_LatentLoad,
    "HeartMuLaEmbeddingBlend": HeartMuLaEmbeddingBlend,
    "HeartMuLa_EmbeddingExtractor": HeartMuLa_EmbeddingExtractor,
    "HeartMuLa_EmbeddingSave": HeartMuLa_EmbeddingSave,
    "HeartMuLa_EmbeddingLoad": HeartMuLa_EmbeddingLoad,
    "HeartMuLa_PersonaFolderBuilder": HeartMuLa_PersonaFolderBuilder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HeartMuLa_Generate": "HeartMuLa Music Generator",
    "HeartMuLa_Transcribe": "HeartMuLa Lyrics Transcriber",
    "HeartMuLa_LatentTrim": "HeartMuLa Latent Trim (Extension)",
    "HeartMuLa_LatentSave": "HeartMuLa Latent Save",
    "HeartMuLa_LatentLoad": "HeartMuLa Latent Load",
    "HeartMuLaEmbeddingBlend": "🧬HeartMuLa Embedding Blender",
    "HeartMuLa_EmbeddingExtractor": "HeartMuLa Embedding Extractor",
    "HeartMuLa_EmbeddingSave": "HeartMuLa Embedding Save",
    "HeartMuLa_EmbeddingLoad": "HeartMuLa Embedding Load",
    "HeartMuLa_PersonaFolderBuilder": "✨ HeartMuLa Persona Soul Builder (Folder)",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

print(f"### [HeartMuLa] Successfully loaded {len(NODE_CLASS_MAPPINGS)} nodes.")
