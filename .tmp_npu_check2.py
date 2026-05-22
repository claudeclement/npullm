from npullm.inference import NPUInferenceEngine
from npullm.cli import load_config

eng = NPUInferenceEngine(load_config())
eng.load_model(r"C:\Users\xluna\.npullm\models\tinyllama\openvino_model.xml", device="NPU")
print("loaded_device=", eng.device)
parts = []
for chunk in eng.generate(prompt="Q: What is 2+2? A:", max_tokens=24, temperature=0.2, top_p=0.9, top_k=40, stream=True):
    if chunk.get("done"):
        break
    parts.append(chunk.get("text", ""))
print("answer=", "".join(parts).strip())
print("tokens_generated=", eng.stats.tokens_generated)
print("tps=", round(eng.stats.tokens_per_second, 2))
